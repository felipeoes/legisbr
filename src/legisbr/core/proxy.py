from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import aiohttp

logger = logging.getLogger(__name__)

_ALLOWED_PROXY_SCHEMES = frozenset(
    {"http", "https", "socks4", "socks4a", "socks5", "socks5h"}
)
_ENDPOINT_TIMEOUT = aiohttp.ClientTimeout(total=15)
_MAX_ENDPOINT_BYTES = 5 * 1024 * 1024


def _with_scheme(proxy: str) -> str:
    return proxy if "://" in proxy else f"http://{proxy}"


def _normalize_proxy(raw: str) -> str | None:
    """Validate and normalize a single proxy entry, returning None if malformed."""
    text = raw.strip()
    if not text or text.startswith("#") or any(ch.isspace() for ch in text):
        return None
    has_scheme = "://" in text
    candidate = _with_scheme(text)
    try:
        parsed = urlsplit(candidate)
        port = parsed.port
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_PROXY_SCHEMES or not parsed.hostname:
        return None
    if port is not None and not (1 <= port <= 65535):
        return None
    if not has_scheme and port is None:
        return None
    return f"{scheme}://{candidate.split('://', 1)[1]}"


def _parse_proxy_list(content: str) -> list[str]:
    """Parse, validate, and deduplicate proxies from JSON or newline-separated text."""
    stripped = content.strip()
    if not stripped:
        return []
    raw_items: list[str] | None = None
    if stripped[0] in ("{", "["):
        try:
            data = json.loads(stripped)
        except ValueError:
            data = None
        if isinstance(data, list):
            raw_items = [item for item in data if isinstance(item, str)]
        elif isinstance(data, dict):
            proxies_val = data.get("proxies")
            if isinstance(proxies_val, list):
                raw_items = [item for item in proxies_val if isinstance(item, str)]
            else:
                return []
        elif data is not None:
            return []
    if raw_items is None:
        raw_items = content.splitlines()

    seen: set[str] = set()
    normalized: list[str] = []
    for item in raw_items:
        proxy = _normalize_proxy(item)
        if proxy and proxy not in seen:
            seen.add(proxy)
            normalized.append(proxy)
    return normalized


def _redact_endpoint(endpoint: str) -> str:
    """Return only the endpoint hostname (never credentials, paths, or query tokens)."""
    try:
        return urlsplit(endpoint).hostname or "endpoint"
    except ValueError:
        return "endpoint"


def _safe_endpoint_error(exc: Exception, endpoint: str, label: str) -> str:
    msg = str(exc) or type(exc).__name__
    msg = msg.replace(endpoint, label)
    try:
        parts = urlsplit(endpoint)
        for secret in (
            parts.username,
            parts.password,
            parts.query,
            parts.path if parts.path not in ("", "/") else None,
        ):
            if secret and secret in msg:
                msg = msg.replace(secret, "***")
    except ValueError:
        pass
    return msg


async def _read_bounded_endpoint_text(response: Any, max_bytes: int) -> str:
    """Read proxy endpoint text while enforcing *max_bytes* before buffering."""
    headers = getattr(response, "headers", None)
    if headers is not None and hasattr(headers, "get"):
        raw_cl = headers.get("Content-Length") or headers.get("content-length")
        if isinstance(raw_cl, str):
            try:
                declared = int(raw_cl.strip())
            except ValueError:
                declared = None
            if declared is not None and declared > max_bytes:
                close_fn = getattr(response, "close", None)
                if callable(close_fn):
                    close_fn()
                raise ValueError(
                    f"Proxy endpoint response too large ({declared} > {max_bytes} bytes)"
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
                raise ValueError(
                    f"Proxy endpoint response exceeded limit of {max_bytes} bytes"
                )
            chunks.append(chunk)
        charset = getattr(response, "charset", None)
        encoding = charset if isinstance(charset, str) and charset else "utf-8"
        return b"".join(chunks).decode(encoding, errors="replace")
    text = await response.text()
    if len(text.encode("utf-8")) > max_bytes:
        raise ValueError(f"Proxy endpoint response exceeded limit of {max_bytes} bytes")
    return text


class ProxyService:
    """Service to load and provide proxies from a file or an endpoint."""

    def __init__(self, config: dict) -> None:
        """
        Initialize the ProxyService.

        Args:
            config: A dictionary containing either 'file_path' or 'endpoint'.
        """
        self.config = config
        self.proxies: list[str] = []
        self._file_proxies: list[str] = []
        self._endpoint_proxies: list[str] = []
        self._loaded = False
        self._next_reload = 0.0
        self._load_lock = asyncio.Lock()
        self._session: aiohttp.ClientSession | None = None
        # Failed proxies rest until this time.monotonic(); free proxies flap.
        self._resting: dict[str, float] = {}
        self._turn = 0

    async def _load_proxies(self) -> None:
        """Internal method to load proxies from the configured source(s).

        When both 'file_path' and 'endpoint' are configured, proxies from both
        sources are combined and deduplicated.
        """
        now = time.monotonic()
        if self._loaded and now < self._next_reload:
            return
        async with self._load_lock:
            now = time.monotonic()
            ttl = self.config.get("ttl", 60)
            if self._loaded and now < self._next_reload:
                return
            logger.debug("Reloading proxies...")
            file_path = self.config.get("file_path")
            endpoint = self.config.get("endpoint")
            sources: list[str] = []
            succeeded_sources = 0
            failed_sources = 0
            if file_path:
                try:
                    content = await asyncio.to_thread(
                        Path(file_path).read_text, encoding="utf-8"
                    )
                    self._file_proxies = _parse_proxy_list(content)
                    sources.append(f"file ({len(self._file_proxies)})")
                    succeeded_sources += 1
                except Exception as e:
                    failed_sources += 1
                    if self._file_proxies:
                        sources.append(f"file (cached {len(self._file_proxies)})")
                    logger.error(f"Failed to load proxies from {file_path}: {e}")
            else:
                self._file_proxies = []
            if endpoint:
                endpoint_label = _redact_endpoint(endpoint)
                try:
                    if self._session is None or self._session.closed:
                        self._session = aiohttp.ClientSession()
                    async with self._session.get(
                        endpoint, timeout=_ENDPOINT_TIMEOUT
                    ) as response:
                        if response.status == 200:
                            content = await _read_bounded_endpoint_text(
                                response, _MAX_ENDPOINT_BYTES
                            )
                            self._endpoint_proxies = _parse_proxy_list(content)
                            sources.append(f"endpoint ({len(self._endpoint_proxies)})")
                            succeeded_sources += 1
                        else:
                            failed_sources += 1
                            if self._endpoint_proxies:
                                sources.append(
                                    f"endpoint (cached {len(self._endpoint_proxies)})"
                                )
                            logger.error(
                                "Failed to load proxies from endpoint %s: HTTP %s",
                                endpoint_label,
                                response.status,
                            )
                except Exception as e:
                    failed_sources += 1
                    if self._endpoint_proxies:
                        sources.append(
                            f"endpoint (cached {len(self._endpoint_proxies)})"
                        )
                    logger.error(
                        "Failed to load proxies from endpoint %s: %s",
                        endpoint_label,
                        _safe_endpoint_error(e, endpoint, endpoint_label),
                    )
            else:
                self._endpoint_proxies = []

            now_after = time.monotonic()
            if not file_path and not endpoint:
                logger.warning("No 'file_path' or 'endpoint' provided in proxy_config.")
                self._loaded = True
                self._next_reload = now_after + ttl
                return

            if succeeded_sources > 0:
                unique_proxies = list(
                    dict.fromkeys([*self._file_proxies, *self._endpoint_proxies])
                )
                self.proxies = unique_proxies
                active_set = set(unique_proxies)
                self._resting = {
                    p: until
                    for p, until in self._resting.items()
                    if p in active_set and until > now_after
                }
                if self.proxies:
                    source_str = " + ".join(sources)
                    logger.info(
                        f"Loaded {len(self.proxies)} unique proxies from {source_str}."
                    )
                else:
                    logger.warning("No proxies loaded.")
                self._loaded = True
                self._next_reload = now_after + (
                    min(ttl, 10) if failed_sources > 0 else ttl
                )
            else:
                # Transient reload failure: keep previous pool and retry sooner.
                self._resting = {
                    p: until for p, until in self._resting.items() if until > now_after
                }
                self._loaded = True
                self._next_reload = now_after + min(ttl, 10)

    async def get_proxy(self) -> str | None:
        """Next live proxy in turn (e.g. 'http://ip:port'), or None when none is left.

        Round robin spreads requests evenly, so per-proxy rate limits never leave
        workers queued on one proxy while others idle.
        """
        await self._load_proxies()
        now = time.monotonic()
        live = [
            p for p in map(_with_scheme, self.proxies) if self._resting.get(p, 0) <= now
        ]
        if not live:
            return None
        self._turn += 1
        return live[(self._turn - 1) % len(live)]

    def suspend(self, proxy: str, seconds: float, reason: str) -> None:
        """Take a failed or blocked proxy out of rotation for a while."""
        proxy = _with_scheme(proxy.strip())
        now = time.monotonic()
        self._resting[proxy] = now + seconds
        listed = [_with_scheme(p) for p in self.proxies]
        left = sum(self._resting.get(p, 0) <= now for p in listed)
        # Its position, not its address: shows whether failures cluster on a few.
        number = listed.index(proxy) + 1 if proxy in listed else "?"
        logger.warning(
            f"Proxy #{number} failed ({reason}); resting it {seconds / 60:.0f} min, "
            f"{left} in rotation"
        )

    async def cleanup(self) -> None:
        """Close the reusable HTTP session used for endpoint reloads."""
        if self._session and (not self._session.closed):
            await self._session.close()
        self._session = None
