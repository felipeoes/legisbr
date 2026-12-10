"""Buffered HTTP responses with rate limiting and retries."""

from __future__ import annotations

import asyncio
import bisect
import codecs
import inspect
import ipaddress
import json
import logging
import math
import random
import re
import socket
import ssl
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC
from email.message import Message
from email.utils import parsedate_to_datetime
from functools import cached_property
from typing import Any
from urllib.parse import urljoin, urlsplit

import aiohttp
import aiohttp.abc
from bs4 import BeautifulSoup
from bs4.dammit import EncodingDetector
from multidict import CIMultiDict
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception_type,
    stop_after_attempt,
)

from legisbr.core.images import ImageCache
from legisbr.core.proxy import ProxyService

logger = logging.getLogger(__name__)

# How long a proxy that failed to connect or answer sits out before another try.
_PROXY_REST = 5 * 60
_PROXY_INSTALL_HINT = "Install proxy support with: pip install 'legisbr[proxy]'"
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_MAX_REDIRECTS = 10


def _load_proxy_module() -> Any:
    try:
        import aiohttp_socks
    except ImportError as exc:
        raise ImportError(_PROXY_INSTALL_HINT) from exc
    return aiohttp_socks


def _clean_reason(reason: str | None) -> str:
    """Convert surrogateescaped Latin-1 HTTP reason phrases into valid UTF-8 text."""
    if not reason:
        return "Request failed"
    try:
        reason.encode("utf-8")
        return reason
    except UnicodeEncodeError:
        return "".join(
            chr(ord(ch) - 0xDC00)
            if 0xDC80 <= ord(ch) <= 0xDCFF
            else ("\ufffd" if 0xD800 <= ord(ch) <= 0xDFFF else ch)
            for ch in reason
        )


class _BlockedAddressError(ValueError):
    """Non-retryable SSRF error raised when a host resolves to a non-public IP."""


class ResponseTooLargeError(ValueError):
    """Non-retryable error raised when an HTTP response exceeds configured byte limits."""


def _check_public_ip(host: str) -> None:
    """Reject private, loopback, link-local, reserved, multicast, unspecified, or non-global IPs."""
    raw = host.split("%", 1)[0]
    addr = ipaddress.ip_address(raw)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_reserved
        or addr.is_multicast
        or addr.is_unspecified
        or not addr.is_global
    ):
        raise _BlockedAddressError(f"Blocked non-public IP address: {host}")


def _validate_literal_ip(url: str) -> None:
    """Reject literal non-public IP hosts before aiohttp bypasses the DNS resolver."""
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return
    if not host:
        return
    raw = host.split("%", 1)[0]
    try:
        ipaddress.ip_address(raw)
    except ValueError:
        return
    _check_public_ip(host)


class _PublicOnlyResolver(aiohttp.abc.AbstractResolver):
    """DNS resolver wrapper rejecting non-global/private IP addresses."""

    def __init__(self, inner: aiohttp.abc.AbstractResolver | None = None) -> None:
        self._inner: aiohttp.abc.AbstractResolver = inner or aiohttp.DefaultResolver()

    async def resolve(
        self,
        host: str,
        port: int = 0,
        family: socket.AddressFamily = socket.AF_INET,
    ) -> list[aiohttp.abc.ResolveResult]:
        results = await self._inner.resolve(host, port, family=family)
        for entry in results:
            _check_public_ip(str(entry["host"]))
        return results

    async def close(self) -> None:
        await self._inner.close()


class RateLimiter:
    """Strict burst=1 GCRA rate limiter (lock-free while sleeping, cancellation-safe)."""

    def __init__(self, requests_per_second: float) -> None:
        if not math.isfinite(requests_per_second) or requests_per_second <= 0:
            raise ValueError("rps must be positive")
        self.requests_per_second = requests_per_second
        self._interval = 1.0 / requests_per_second
        self._next_slot = 0.0
        self._cancelled: list[tuple[float, float]] = []
        self._lock = asyncio.Lock()

    def set_rate(self, rps: float) -> None:
        if not math.isfinite(rps) or rps <= 0:
            raise ValueError("rps must be positive")
        self.requests_per_second = rps
        self._interval = 1.0 / rps

    def _reserve_slot(self, now: float) -> tuple[float, float]:
        while self._cancelled and self._cancelled[0][0] < now:
            self._cancelled.pop(0)
        if self._cancelled:
            return self._cancelled.pop(0)
        slot = max(now, self._next_slot)
        slot_end = slot + self._interval
        self._next_slot = slot_end
        return slot, slot_end

    def _reclaim_slot(self, slot: float, slot_end: float) -> None:
        bisect.insort(self._cancelled, (slot, slot_end))
        while self._cancelled:
            tail_slot, tail_end = self._cancelled[-1]
            eps = max(self._interval, abs(tail_end - tail_slot)) * 1e-9 + 1e-12
            if abs(tail_end - self._next_slot) > eps:
                break
            self._cancelled.pop()
            self._next_slot = tail_slot

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            slot, slot_end = self._reserve_slot(now)
        delay = slot - now
        if delay > 0:
            try:
                await asyncio.sleep(delay)
            except asyncio.CancelledError:
                self._reclaim_slot(slot, slot_end)
                raise


class HttpError(Exception):
    def __init__(self, url: str, status: int | None, reason: str) -> None:
        self.url, self.status, self.reason = (url, status, reason)
        super().__init__(f"{url}: HTTP {status}: {reason}")


class _RetryableError(HttpError):
    def __init__(
        self,
        url: str,
        status: int | None,
        reason: str,
        *,
        retry_after: float | None = None,
        failed_proxy: str | None = None,
    ) -> None:
        super().__init__(url, status, reason)
        self.retry_after = retry_after
        self.failed_proxy = failed_proxy


@dataclass(slots=True)
class _HostCooldown:
    resume_at: float = 0.0
    streak: int = 0
    last_triggered: float = -math.inf
    ok_since_429: int = 0
    base_rps: float = 0.0


def _extract_host(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def _parse_retry_after(headers: Any) -> float | None:
    if headers is None:
        return None
    raw = (
        headers if isinstance(headers, str) else _lookup_header(headers, "retry-after")
    )
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        delay = float(cleaned)
    except ValueError:
        try:
            dt = parsedate_to_datetime(cleaned)
            if dt is None:
                return None
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            delay = max(0.0, dt.timestamp() - time.time())
        except (TypeError, ValueError, IndexError, OverflowError, OSError):
            return None
    if not math.isfinite(delay) or delay < 0:
        return None
    return min(delay, 60.0)


def _retry_backoff(attempt: int) -> float:
    return min(30.0, 1.0 * (2 ** min(max(0, attempt - 1), 5))) + random.uniform(
        0.0, 1.5
    )


_CHARSET_HEAD_BYTES = 8192
_VALID_MEDIA_TYPE_RE = re.compile(
    r"^[!#$%&'*+\-.^_`|~0-9a-zA-Z]+/[!#$%&'*+\-.^_`|~0-9a-zA-Z]+$"
)
_HEADER_CHARSET_RE = re.compile(
    r';\s*charset\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s;,]+))', re.IGNORECASE
)
_HEADER_FILENAME_RE = re.compile(
    r';\s*filename\s*=\s*(?:"([^"\\]*)"|([^\s;]+))', re.IGNORECASE
)


def _valid_charset(name: str | None) -> str | None:
    if not name:
        return None
    cleaned = name.strip().lower()
    if not cleaned:
        return None
    try:
        info = codecs.lookup(cleaned)
    except LookupError:
        return None
    if not getattr(info, "_is_text_encoding", True):
        return None
    return cleaned


def _lookup_header(headers: Any, name: str) -> str | None:
    if isinstance(headers, CIMultiDict):
        return headers.get(name)
    value = headers.get(name)
    if value is not None:
        return value
    target = name.lower()
    for key, val in headers.items():
        if key.lower() == target:
            return val
    return None


@dataclass(frozen=True)
class Response:
    url: str
    status: int
    headers: dict[str, str]
    content: bytes

    def _get_header(self, name: str) -> str | None:
        return _lookup_header(self.headers, name)

    def _header_charset(self) -> str | None:
        raw_ct = self._get_header("content-type")
        if not raw_ct or ";" not in raw_ct:
            return None
        if "charset*=" in raw_ct.lower():
            msg = Message()
            msg["Content-Type"] = raw_ct
            return _valid_charset(msg.get_content_charset())
        match = _HEADER_CHARSET_RE.search(raw_ct)
        if not match:
            return None
        value = (
            match.group(1)
            if match.group(1) is not None
            else match.group(2)
            if match.group(2) is not None
            else match.group(3)
        )
        return _valid_charset(value)

    @cached_property
    def charset(self) -> str:
        head = self.content[:_CHARSET_HEAD_BYTES]
        is_html = "json" not in self.content_type
        charset = (
            self._header_charset()
            or _valid_charset(EncodingDetector.strip_byte_order_mark(head)[1])
            # JSON may embed whole HTML documents; their <meta> doesn't describe the JSON.
            or _valid_charset(
                EncodingDetector.find_declared_encoding(
                    head, is_html=is_html, search_entire_document=is_html
                )
            )
        )
        decoded: str | None = None
        if not charset:
            # Like browsers: UTF-8 when valid, else windows-1252. bs4's chardet guess
            # varies per page (RS link pages came out windows-1250).
            try:
                decoded = self.content.decode("utf-8")
                charset = "utf-8"
            except UnicodeDecodeError:
                charset = "cp1252"
        charset = charset.lower()
        canonical = codecs.lookup(charset).name
        # Browsers (WHATWG) decode Latin-1/ASCII labels as windows-1252; Ceará relies on it.
        if canonical in {"iso8859-1", "ascii"}:
            return "cp1252"
        if head.startswith(b"\xef\xbb\xbf") and canonical == "utf-8":
            return "utf-8-sig"
        if (head.startswith(b"\xff\xfe\x00\x00") and canonical == "utf-32-le") or (
            head.startswith(b"\x00\x00\xfe\xff") and canonical == "utf-32-be"
        ):
            return "utf-32"
        if (head.startswith(b"\xff\xfe") and canonical == "utf-16-le") or (
            head.startswith(b"\xfe\xff") and canonical == "utf-16-be"
        ):
            return "utf-16"
        if decoded is not None:
            self.__dict__["text"] = decoded
        return charset

    @cached_property
    def text(self) -> str:
        charset = self.charset
        cached = self.__dict__.get("text")
        if cached is not None:
            return cached
        try:
            return self.content.decode(charset, errors="replace")
        except LookupError:
            return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.text)

    def soup(self) -> BeautifulSoup:
        if self.charset in {"utf-16", "utf-32"}:
            return BeautifulSoup(self.text, "lxml")
        return BeautifulSoup(self.content, "lxml", from_encoding=self.charset)

    @cached_property
    def content_type(self) -> str:
        raw_ct = self._get_header("content-type")
        if not raw_ct:
            return "text/plain"
        media_type = raw_ct.split(";", 1)[0].strip().lower()
        if _VALID_MEDIA_TYPE_RE.fullmatch(media_type):
            return media_type
        return "text/plain"

    @cached_property
    def filename(self) -> str:
        raw_cd = self._get_header("content-disposition")
        if not raw_cd:
            return "document"
        if "filename*=" not in raw_cd.lower() and "\\" not in raw_cd:
            match = _HEADER_FILENAME_RE.search(raw_cd)
            if match:
                name = match.group(1) if match.group(1) is not None else match.group(2)
                return name or "document"
            return "document"
        msg = Message()
        msg["Content-Disposition"] = raw_cd
        return msg.get_filename() or "document"


def _validate_positive_bytes(value: int | None, name: str) -> None:
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, int) or value < 1
    ):
        raise ValueError(f"{name} must be positive")


async def _read_response_body(
    response: Any,
    url: str,
    max_bytes: int | None,
) -> bytes:
    if max_bytes is None:
        return await response.read()
    raw_cl = _lookup_header(response.headers, "content-length")
    if isinstance(raw_cl, str):
        try:
            declared = int(raw_cl.strip())
        except ValueError:
            declared = None
        if declared is not None and declared > max_bytes:
            close_fn = getattr(response, "close", None)
            if callable(close_fn):
                close_fn()
            raise ResponseTooLargeError(
                f"{url}: Content-Length {declared} exceeds limit of {max_bytes} bytes"
            )
    stream = getattr(response, "content", None)
    if isinstance(stream, aiohttp.StreamReader):
        chunk_iter = stream.iter_chunked(65536)
    else:
        iter_chunked = getattr(stream, "iter_chunked", None)
        chunk_iter = (
            iter_chunked(65536)
            if callable(iter_chunked) and inspect.isasyncgenfunction(iter_chunked)
            else None
        )
    if chunk_iter is not None:
        chunks: list[bytes] = []
        total = 0
        async for chunk in chunk_iter:
            total += len(chunk)
            if total > max_bytes:
                close_fn = getattr(response, "close", None)
                if callable(close_fn):
                    close_fn()
                raise ResponseTooLargeError(
                    f"{url}: response body exceeded limit of {max_bytes} bytes"
                )
            chunks.append(chunk)
        return b"".join(chunks)
    content = await response.read()
    if len(content) > max_bytes:
        raise ResponseTooLargeError(
            f"{url}: response body exceeded limit of {max_bytes} bytes"
        )
    return content


class HttpClient:
    def __init__(
        self,
        rps: float = 10,
        max_retries: int = 6,
        proxy_service: ProxyService | None = None,
        verify_ssl: bool = True,
        legacy_tls_ciphers: bool = False,
        disable_cookies: bool = False,
        proxy_timeout: int = 15,
        pause_on_403: float = 0,
        max_connections: int = 100,
        max_connections_per_host: int = 32,
        ttl_dns_cache: int = 300,
        image_cache: ImageCache | None = None,
        url_validator: Callable[[str], None] | None = None,
        block_private_ips: bool = False,
        max_response_bytes: int | None = None,
    ) -> None:
        if max_retries < 1:
            raise ValueError("max_retries must be positive")
        if not math.isfinite(pause_on_403) or pause_on_403 < 0:
            raise ValueError("pause_on_403 must be non-negative")
        _validate_positive_bytes(max_response_bytes, "max_response_bytes")
        if block_private_ips and proxy_service is not None:
            raise ValueError("block_private_ips cannot be combined with proxy_service")
        self.max_retries = max_retries
        self.max_response_bytes = max_response_bytes
        self.verify_ssl = verify_ssl
        self.legacy_tls_ciphers = legacy_tls_ciphers
        self._rps = rps
        self.limiter = RateLimiter(rps)
        self._default_limiter = self.limiter
        self._host_limiters: dict[str, RateLimiter] = {}
        self._host_rps_overrides: dict[str, float] = {}
        self._host_cooldowns: dict[str, _HostCooldown] = {}
        # Sites limit each IP, so every proxy gets its own budget.
        self._proxy_limiters: dict[str, RateLimiter] = {}
        # For sites whose 403 blocks the whole client for a while: every direct request
        # waits this many seconds instead of failing against the block. A blocked proxy
        # rests that long instead.
        self.pause_on_403 = pause_on_403
        self._resume_at = 0.0
        self.proxy_service = proxy_service
        self._ssl_ctx = ssl.create_default_context()
        if not verify_ssl:
            self._ssl_ctx.check_hostname = False
            self._ssl_ctx.verify_mode = ssl.CERT_NONE
            self._ssl_ctx.set_ciphers("DEFAULT@SECLEVEL=1")
        elif legacy_tls_ciphers:
            # legislabahia.ba.gov.br has a valid cert but only offers TLS 1.2 static
            # RSA, which OpenSSL 3.5+ rejects without DEFAULT@SECLEVEL=1.
            self._ssl_ctx.set_ciphers("DEFAULT@SECLEVEL=1")
        # Proxies are untrusted: always verify using one shared verified context.
        if verify_ssl:
            self._proxy_ssl_ctx = self._ssl_ctx
        else:
            self._proxy_ssl_ctx = ssl.create_default_context()
            if legacy_tls_ciphers:
                self._proxy_ssl_ctx.set_ciphers("DEFAULT@SECLEVEL=1")
        self.headers = {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/145.0.0.0 Safari/537.36"
        }
        self._disable_cookies = disable_cookies
        self._proxy_timeout = proxy_timeout
        self._max_connections = max_connections
        self._max_connections_per_host = max_connections_per_host
        self._ttl_dns_cache = ttl_dns_cache
        self.image_cache = image_cache if image_cache is not None else ImageCache()
        self.url_validator = url_validator
        self.block_private_ips = block_private_ips
        self._default_session: aiohttp.ClientSession | None = None
        self._proxy_sessions: dict[str, aiohttp.ClientSession] = {}
        self._inflight_proxies: dict[str, int] = {}
        self._session_lock = asyncio.Lock()
        self.stats = {"requests": 0, "retries": 0, "bytes": 0}

    def _validate_target_url(self, target_url: str) -> None:
        if self.url_validator is not None:
            self.url_validator(target_url)
        if self.block_private_ips:
            _validate_literal_ip(target_url)

    async def _prune_retired_proxies(self, current_proxy: str | None = None) -> None:
        """Close and drop cached sessions/limiters for proxies rotated out of ProxyService."""
        if not self.proxy_service or not (self._proxy_sessions or self._proxy_limiters):
            return
        if not getattr(self.proxy_service, "_loaded", True):
            return
        raw_proxies = getattr(self.proxy_service, "proxies", None)
        if raw_proxies is None:
            return
        active = {p if "://" in p else f"http://{p}" for p in raw_proxies}
        if current_proxy:
            active.add(current_proxy)

        retired_sessions: list[aiohttp.ClientSession] = []
        async with self._session_lock:
            in_flight = {p for p, count in self._inflight_proxies.items() if count > 0}
            keep = active | in_flight
            for stale in [p for p in self._proxy_limiters if p not in keep]:
                self._proxy_limiters.pop(stale, None)
            for stale in [p for p in self._proxy_sessions if p not in keep]:
                session = self._proxy_sessions.pop(stale, None)
                if session is not None and not session.closed:
                    retired_sessions.append(session)
        if retired_sessions:
            await asyncio.gather(
                *(s.close() for s in retired_sessions), return_exceptions=True
            )

    def set_host_rps(self, host: str, rps: float) -> None:
        normalized = host.strip().lower()
        if not normalized:
            raise ValueError("host must be non-empty")
        limiter = RateLimiter(rps)
        self._host_rps_overrides[normalized] = rps
        self._host_limiters[normalized] = limiter
        self._host_cooldowns.pop(normalized, None)

    def _direct_limiter(self, url: str) -> RateLimiter:
        if self.limiter is not self._default_limiter:
            return self.limiter
        host = _extract_host(url)
        if not host:
            return self.limiter
        limiter = self._host_limiters.get(host)
        if limiter is None:
            override_rps = self._host_rps_overrides.get(host)
            if override_rps is not None:
                limiter = RateLimiter(override_rps)
            else:
                limiter = (
                    self.limiter
                    if not self._host_limiters and "" not in self._host_cooldowns
                    else RateLimiter(self._rps)
                )
            self._host_limiters[host] = limiter
        return limiter

    def _pause_remaining(self, host: str) -> float:
        now = time.monotonic()
        resume_at = self._resume_at
        if resume_at > 0.0 and now >= resume_at:
            self._resume_at = 0.0
            resume_at = 0.0
        if (state := self._host_cooldowns.get(host)) is not None:
            if state.resume_at > resume_at:
                resume_at = state.resume_at
        if resume_at <= 0.0:
            return 0.0
        remaining = resume_at - now
        return remaining if remaining > 0.0 else 0.0

    def _record_429(
        self,
        host: str,
        direct_limiter: Any,
        sent_at: float,
        retry_after: float | None,
    ) -> float:
        now = time.monotonic()
        state = self._host_cooldowns.get(host)
        if state is None:
            state = _HostCooldown()
            self._host_cooldowns[host] = state
        if sent_at > state.last_triggered:
            state.streak += 1
            state.last_triggered = now
            state.ok_since_429 = 0
            if state.streak == 1:
                base_pause = max(retry_after, 1.0) if retry_after is not None else 2.0
            else:
                base_pause = max(
                    retry_after or 0.0,
                    min(60.0, 2.0 * (2 ** min(state.streak - 1, 5))),
                )
            pause = min(60.0, base_pause + random.uniform(0.0, 0.5))
            state.resume_at = max(state.resume_at, now + pause)

            target_limiter = (
                self._host_limiters.get(host, direct_limiter)
                if host and self.limiter is self._default_limiter
                else direct_limiter
            )
            if isinstance(target_limiter, RateLimiter):
                if (
                    host
                    and self.limiter is self._default_limiter
                    and target_limiter is self._default_limiter
                ):
                    target_limiter = RateLimiter(target_limiter.requests_per_second)
                    self._host_limiters[host] = target_limiter
                old_rps = target_limiter.requests_per_second
                if state.base_rps <= 0.0:
                    state.base_rps = old_rps
                new_rps = max(min(state.base_rps, 0.25), old_rps * 0.6)
                target_limiter.set_rate(new_rps)
                logger.warning(
                    "HTTP 429 from %s (wave %d); pausing host for %.2fs (rps %.2f -> %.2f)",
                    host or "<unknown>",
                    state.streak,
                    pause,
                    old_rps,
                    new_rps,
                )
            else:
                logger.warning(
                    "HTTP 429 from %s (wave %d); pausing host for %.2fs",
                    host or "<unknown>",
                    state.streak,
                    pause,
                )
        elif retry_after is not None:
            state.resume_at = max(state.resume_at, now + min(60.0, retry_after))
        return max(retry_after or 0.0, max(0.0, state.resume_at - time.monotonic()))

    def _record_ok(
        self,
        host: str,
        direct_limiter: Any,
        sent_at: float,
    ) -> None:
        state = self._host_cooldowns.get(host)
        if state is None or sent_at <= state.last_triggered:
            return
        state.streak = 0
        state.ok_since_429 += 1
        target_limiter = (
            self._host_limiters.get(host, direct_limiter)
            if host and self.limiter is self._default_limiter
            else direct_limiter
        )
        if state.ok_since_429 >= 50:
            state.ok_since_429 = 0
            if isinstance(target_limiter, RateLimiter) and state.base_rps > 0.0:
                new_rps = min(state.base_rps, target_limiter.requests_per_second * 1.1)
                target_limiter.set_rate(new_rps)
        at_base = (
            not isinstance(target_limiter, RateLimiter)
            or state.base_rps <= 0.0
            or target_limiter.requests_per_second >= state.base_rps
        )
        if at_base and time.monotonic() >= state.resume_at:
            self._host_cooldowns.pop(host, None)

    def _has_other_healthy_proxy(self, failed_proxy: str | None) -> bool:
        if not failed_proxy or self.proxy_service is None:
            return False
        raw_proxies = getattr(self.proxy_service, "proxies", None)
        if not raw_proxies:
            return False
        resting = getattr(self.proxy_service, "_resting", {})
        now = time.monotonic()
        for raw in raw_proxies:
            candidate = raw if "://" in raw else f"http://{raw}"
            if candidate != failed_proxy and resting.get(candidate, 0.0) <= now:
                return True
        return False

    def _retry_wait(self, retry_state: RetryCallState) -> float:
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        attempt = retry_state.attempt_number
        if isinstance(exc, _RetryableError):
            if exc.failed_proxy and self._has_other_healthy_proxy(exc.failed_proxy):
                delay = 0.1
            elif exc.retry_after is not None:
                delay = exc.retry_after
            else:
                delay = _retry_backoff(attempt)
            logger.debug(
                "Retrying %s (attempt %d/%d) in %.2fs: %s",
                exc.url,
                attempt + 1,
                self.max_retries,
                delay,
                exc.reason,
            )
            return delay
        return _retry_backoff(attempt)

    async def _ensure_session(self, proxy: str | None = None) -> aiohttp.ClientSession:
        if not proxy:
            if self._default_session is not None and not self._default_session.closed:
                return self._default_session
        else:
            cached = self._proxy_sessions.get(proxy)
            if cached is not None and not cached.closed:
                return cached
        async with self._session_lock:
            session = (
                self._proxy_sessions.get(proxy) if proxy else self._default_session
            )
            if session is None or session.closed:
                if proxy:
                    # Proxies are untrusted: always verify, so none can alter a page.
                    proxy_mod = _load_proxy_module()
                    connector = proxy_mod.ProxyConnector.from_url(
                        proxy, ssl=self._proxy_ssl_ctx
                    )
                else:
                    connector_kwargs: dict[str, Any] = {
                        "ssl": self._ssl_ctx,
                        "limit": self._max_connections,
                        "limit_per_host": self._max_connections_per_host,
                        "ttl_dns_cache": self._ttl_dns_cache,
                    }
                    if self.block_private_ips:
                        connector_kwargs["resolver"] = _PublicOnlyResolver()
                    connector = aiohttp.TCPConnector(**connector_kwargs)
                session = aiohttp.ClientSession(
                    headers=self.headers,
                    connector=connector,
                    cookie_jar=aiohttp.DummyCookieJar()
                    if self._disable_cookies
                    else None,
                )
                if proxy:
                    self._proxy_sessions[proxy] = session
                else:
                    self._default_session = session
            return session

    async def request(
        self,
        url: str,
        method: str = "GET",
        *,
        ok_statuses: tuple[int, ...] = (),
        timeout: float = 120,
        use_proxy: bool = True,
        max_bytes: int | None = None,
        **kwargs: Any,
    ) -> Response:
        _validate_positive_bytes(max_bytes, "max_bytes")
        if max_bytes is None:
            byte_limit = self.max_response_bytes
        elif self.max_response_bytes is None:
            byte_limit = max_bytes
        else:
            byte_limit = min(self.max_response_bytes, max_bytes)
        manual_redirects = (
            self.url_validator is not None or self.block_private_ips
        ) and kwargs.get("allow_redirects", True) is not False

        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(self.max_retries),
            wait=self._retry_wait,
            retry=retry_if_exception_type(_RetryableError),
            reraise=True,
        ):
            with attempt:
                self.stats["requests"] += 1
                self.stats["retries"] += attempt.retry_state.attempt_number > 1
                self._validate_target_url(url)
                if self.block_private_ips and self.proxy_service and use_proxy:
                    raise ValueError(
                        "block_private_ips cannot be combined with proxy_service"
                    )
                proxy = (
                    await self.proxy_service.get_proxy()
                    if self.proxy_service and use_proxy
                    else None
                )
                if proxy:
                    self._inflight_proxies[proxy] = (
                        self._inflight_proxies.get(proxy, 0) + 1
                    )
                try:
                    if self.proxy_service and use_proxy:
                        await self._prune_retired_proxies(proxy)
                    retry_errors: tuple[type[BaseException], ...] = (
                        aiohttp.ClientError,
                        asyncio.IncompleteReadError,
                        TimeoutError,
                        ConnectionError,
                    )
                    host = "" if proxy else _extract_host(url)
                    direct_limiter: Any = None
                    if proxy:
                        proxy_mod = _load_proxy_module()
                        retry_errors += (
                            proxy_mod.ProxyError,
                            proxy_mod.ProxyConnectionError,
                            proxy_mod.ProxyTimeoutError,
                        )
                        limiter = self._proxy_limiters.get(proxy)
                        if limiter is None:
                            limiter = RateLimiter(self.limiter.requests_per_second)
                            self._proxy_limiters[proxy] = limiter
                        await limiter.acquire()
                    else:
                        direct_limiter = self._direct_limiter(url)
                        if self._resume_at == 0.0 and not self._host_cooldowns:
                            await direct_limiter.acquire()
                            # Checked after the limiter: a block or limiter swap may occur while waiting.
                            active_limiter = self._direct_limiter(url)
                            if (
                                self._resume_at != 0.0
                                or self._host_cooldowns
                                or active_limiter is not direct_limiter
                            ):
                                need_acquire = active_limiter is not direct_limiter
                                while True:
                                    pause = self._pause_remaining(host)
                                    if pause > 0.0:
                                        await asyncio.sleep(pause)
                                        need_acquire = True
                                        continue
                                    active_limiter = self._direct_limiter(url)
                                    if (
                                        not need_acquire
                                        and active_limiter is direct_limiter
                                    ):
                                        break
                                    direct_limiter = active_limiter
                                    await direct_limiter.acquire()
                                    need_acquire = False
                        else:
                            while True:
                                pause = self._pause_remaining(host)
                                if pause > 0.0:
                                    await asyncio.sleep(pause)
                                    continue
                                direct_limiter = self._direct_limiter(url)
                                await direct_limiter.acquire()
                                if (
                                    self._pause_remaining(host) <= 0.0
                                    and self._direct_limiter(url) is direct_limiter
                                ):
                                    break

                    try:
                        session = await self._ensure_session(proxy)
                    except ValueError as exc:
                        if proxy:
                            self.proxy_service.suspend(
                                proxy, _PROXY_REST, type(exc).__name__
                            )
                            raise _RetryableError(
                                url,
                                None,
                                str(exc) or type(exc).__name__,
                                failed_proxy=proxy,
                            ) from exc
                        raise
                    except retry_errors as exc:
                        if proxy:
                            self.proxy_service.suspend(
                                proxy, _PROXY_REST, type(exc).__name__
                            )
                        raise _RetryableError(
                            url,
                            None,
                            str(exc) or type(exc).__name__,
                            failed_proxy=proxy,
                        ) from exc

                    if proxy:
                        request_timeout = aiohttp.ClientTimeout(
                            total=timeout, connect=self._proxy_timeout
                        )
                    else:
                        is_numeric = isinstance(
                            timeout, (int, float)
                        ) and not isinstance(timeout, bool)
                        request_timeout = aiohttp.ClientTimeout(
                            total=timeout,
                            sock_connect=min(15.0, timeout) if is_numeric else None,
                            sock_read=(
                                (min(45.0, timeout) if timeout <= 120 else timeout)
                                if is_numeric
                                else None
                            ),
                        )
                    current_url = url
                    current_method = method
                    req_kwargs = (
                        {**kwargs, "allow_redirects": False}
                        if manual_redirects
                        else dict(kwargs)
                    )
                    redirects = 0

                    while True:
                        if redirects > 0:
                            self._validate_target_url(current_url)
                        current_host = (
                            ""
                            if proxy
                            else (
                                host
                                if current_url == url
                                else _extract_host(current_url)
                            )
                        )
                        current_limiter = (
                            None
                            if proxy
                            else (
                                direct_limiter
                                if current_host == host
                                else self._direct_limiter(current_url)
                            )
                        )
                        sent_at = 0.0 if proxy else time.monotonic()
                        try:
                            async with session.request(
                                current_method,
                                current_url,
                                timeout=request_timeout,
                                **req_kwargs,
                            ) as response:
                                if (
                                    manual_redirects
                                    and response.status in _REDIRECT_STATUSES
                                    and response.status not in ok_statuses
                                ):
                                    location = _lookup_header(
                                        response.headers, "location"
                                    )
                                    if location:
                                        redirects += 1
                                        if redirects > _MAX_REDIRECTS:
                                            raise HttpError(
                                                current_url,
                                                response.status,
                                                f"Too many redirects (>{_MAX_REDIRECTS})",
                                            )
                                        current_url = urljoin(current_url, location)
                                        if response.status == 303 or (
                                            response.status in (301, 302)
                                            and current_method.upper() == "POST"
                                        ):
                                            current_method = "GET"
                                            req_kwargs.pop("data", None)
                                            req_kwargs.pop("json", None)
                                        req_kwargs.pop("params", None)
                                        continue

                                if (
                                    response.status >= 400
                                    and response.status not in ok_statuses
                                ):
                                    if response.status == 429:
                                        retry_after = _parse_retry_after(
                                            response.headers
                                        )
                                        if proxy:
                                            assert self.proxy_service is not None
                                            self.proxy_service.suspend(
                                                proxy,
                                                retry_after or 30.0,
                                                "HTTP 429",
                                            )
                                            raise _RetryableError(
                                                current_url,
                                                429,
                                                _clean_reason(response.reason),
                                                retry_after=retry_after,
                                                failed_proxy=proxy,
                                            )
                                        effective_retry_after = self._record_429(
                                            current_host,
                                            current_limiter,
                                            sent_at,
                                            retry_after,
                                        )
                                        raise _RetryableError(
                                            current_url,
                                            429,
                                            _clean_reason(response.reason),
                                            retry_after=effective_retry_after,
                                        )
                                    if response.status == 403:
                                        if proxy:
                                            self.proxy_service.suspend(
                                                proxy,
                                                self.pause_on_403 or _PROXY_REST,
                                                "HTTP 403",
                                            )
                                            raise _RetryableError(
                                                current_url,
                                                403,
                                                "proxy blocked",
                                                failed_proxy=proxy,
                                            )
                                        if self.pause_on_403 > 0:
                                            logger.warning(
                                                f"HTTP 403 from {current_url}; pausing requests for {self.pause_on_403:.0f}s"
                                            )
                                            self._resume_at = (
                                                time.monotonic() + self.pause_on_403
                                            )
                                    retryable = response.status in {
                                        408,
                                        500,
                                        502,
                                        503,
                                        504,
                                    } or (
                                        response.status == 403 and self.pause_on_403 > 0
                                    )
                                    if retryable:
                                        raise _RetryableError(
                                            current_url,
                                            response.status,
                                            _clean_reason(response.reason),
                                            retry_after=_parse_retry_after(
                                                response.headers
                                            ),
                                            failed_proxy=None,
                                        )
                                    raise HttpError(
                                        current_url,
                                        response.status,
                                        _clean_reason(response.reason),
                                    )
                                content = await _read_response_body(
                                    response, current_url, byte_limit
                                )
                                self.stats["bytes"] += len(content)
                                if (
                                    not proxy
                                    and self._host_cooldowns
                                    and 200 <= response.status < 400
                                    and current_host in self._host_cooldowns
                                ):
                                    self._record_ok(
                                        current_host, current_limiter, sent_at
                                    )
                                return Response(
                                    str(response.url),
                                    response.status,
                                    CIMultiDict(response.headers),
                                    content,
                                )
                        except aiohttp.InvalidURL as exc:
                            raise HttpError(current_url, None, str(exc)) from exc
                        except retry_errors as exc:
                            if proxy:
                                self.proxy_service.suspend(
                                    proxy, _PROXY_REST, type(exc).__name__
                                )
                            raise _RetryableError(
                                current_url,
                                None,
                                str(exc) or type(exc).__name__,
                                failed_proxy=proxy,
                            ) from exc
                finally:
                    if proxy:
                        remaining = self._inflight_proxies.get(proxy, 1) - 1
                        if remaining <= 0:
                            self._inflight_proxies.pop(proxy, None)
                        else:
                            self._inflight_proxies[proxy] = remaining
        raise AssertionError("Retry loop did not execute")

    async def close(self) -> None:
        sessions = list(self._proxy_sessions.values())
        if self._default_session is not None:
            sessions.append(self._default_session)
        results = await asyncio.gather(
            *(s.close() for s in sessions), return_exceptions=True
        )
        self._proxy_sessions.clear()
        self._proxy_limiters.clear()
        self._host_limiters.clear()
        self._host_cooldowns.clear()
        self._inflight_proxies.clear()
        self._default_session = None
        if self.proxy_service:
            await self.proxy_service.cleanup()
        failures = [r for r in results if isinstance(r, Exception)]
        if failures:
            raise ExceptionGroup("HTTP cleanup failed", failures)
