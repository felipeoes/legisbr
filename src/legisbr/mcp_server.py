"""Optional Model Context Protocol (MCP) server for querying Brazilian legislation."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import posixpath
import re
import secrets
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal
from urllib.parse import unquote, urljoin, urlsplit

from legisbr.core.archive import AsyncArchiveIndex
from legisbr.core.query import NormRef
from legisbr.registry import ScraperSpec, Source, get_spec
from legisbr.registry import sources as registry_sources

logger = logging.getLogger(__name__)

_LIVE_FETCH_DISABLED_MSG = (
    "Live fetching is disabled; start the server with --allow-live-fetch"
)
_MCP_INSTALL_HINT = "Install MCP support with: pip install 'legisbr[mcp]'"

_MAX_SEARCH_LIMIT = 50
_MAX_LIVE_SEARCH_LIMIT = 20
_MAX_CHARS = 200_000
_MAX_CACHED_REFS = 512
_REF_TTL_SECONDS = 30 * 60
_MAX_LIVE_RESPONSE_BYTES = 100 * 1024 * 1024
_ALLOWED_PORTS: frozenset[int] = frozenset({80, 443})
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

_URL_KEY_TOKENS: tuple[str, ...] = ("url", "link", "href", "uri", "src", "endpoint")
_PROSE_META_KEYS: frozenset[str] = frozenset(
    {
        "title",
        "summary",
        "ementa",
        "descricao",
        "situation",
        "type",
        "source",
        "number",
        "date",
        "publication",
        "subject",
        "indexation",
        "tags",
        "origin",
    }
)
_URI_SCHEME_RE = re.compile(
    r"^(?:https?|file|ftp|ftps|gopher|data|javascript|dict|ldap|ldaps|sftp|tftp|ssh|ws|wss):",
    re.IGNORECASE,
)

# Official portal domain suffixes per registered source code (verified against each
# scraper's base_url and live document links, preventing SSRF and cross-domain hijacks).
_SOURCE_ALLOWED_DOMAINS: dict[Source, tuple[str, ...]] = {
    Source.FEDERAL: ("camara.leg.br",),
    Source.CONAMA: ("conama.mma.gov.br",),
    Source.ICMBIO: (
        "in.gov.br",
        "icmbio.gov.br",
        "www.gov.br",
        "app.powerbi.com",
        "wabi-brazil-south-api.analysis.windows.net",
    ),
    Source.AC: ("legis.ac.gov.br",),
    Source.AL: ("sefaz.al.gov.br",),
    Source.AM: ("imprensaoficial.am.gov.br",),
    Source.AP: ("al.ap.leg.br",),
    Source.BA: ("legislabahia.ba.gov.br",),
    Source.CE: ("al.ce.gov.br",),
    Source.DF: ("sinj.df.gov.br",),
    Source.ES: ("al.es.gov.br", "conteudo.seg.es.gov.br"),
    Source.GO: ("casacivil.go.gov.br",),
    Source.MA: ("al.ma.leg.br",),
    Source.MS: ("aacpdappls.net.ms.gov.br",),
    Source.MT: ("al.mt.gov.br",),
    Source.MG: ("almg.gov.br",),
    Source.PA: ("alepa.pa.gov.br",),
    Source.PB: ("al.pb.leg.br",),
    Source.PR: (
        "legislacao.pr.gov.br",
        "webservices.assembleia.pr.leg.br",
        "api.dioe.pr.gov.br",
    ),
    Source.PE: ("alepe.pe.gov.br",),
    Source.PI: ("al.pi.leg.br",),
    Source.RJ: ("alerj.rj.gov.br",),
    Source.RN: ("al.rn.leg.br",),
    Source.RS: ("al.rs.gov.br",),
    Source.RO: ("casacivil.ro.gov.br",),
    Source.RR: ("al.rr.leg.br",),
    Source.SC: ("alesc.sc.gov.br",),
    Source.SP: ("al.sp.gov.br", "imprensaoficial.com.br"),
    Source.SE: ("legislacao.se.gov.br", "pge.se.gov.br"),
    Source.TO: ("al.to.leg.br",),
}

# Shared multi-agency hosts require strict path-prefix scoping to prevent SSRF to
# unrelated government services hosted on the same domain.
_HOST_ALLOWED_PATH_PREFIXES: dict[str, tuple[str, ...]] = {
    "www.gov.br": ("/icmbio",),
}


_ALL_ALLOWED_DOMAINS: tuple[str, ...] = tuple(
    dict.fromkeys(
        domain for domains in _SOURCE_ALLOWED_DOMAINS.values() for domain in domains
    )
)


def _allowed_domains_for_source(spec: ScraperSpec) -> tuple[str, ...]:
    """Return allowed official portal domain suffixes for *spec*."""
    domains = _SOURCE_ALLOWED_DOMAINS.get(spec.code)
    if domains:
        return domains
    base_url = getattr(spec.load_cls(), "base_url", "")
    host = (urlsplit(base_url).hostname or "").removesuffix(".").lower()
    if not host:
        raise ValueError(
            f"No allowed official domain configured for source {spec.code!r}"
        )
    return (host,)


def _validate_http_url(
    raw_url: str,
    *,
    allowed_domains: tuple[str, ...],
    base_url: str = "",
    label: str = "official portals",
) -> None:
    """Reject non-HTTP(S), non-standard ports, private/local IPs, and off-domain URLs."""
    if not raw_url or raw_url != raw_url.strip():
        raise ValueError("Invalid URL in ref")
    if "\\" in raw_url or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_url):
        raise ValueError("Invalid control characters or backslash in ref URL")
    if raw_url.startswith("//"):
        raise ValueError("Protocol-relative URLs are not allowed in ref")

    parsed = urlsplit(raw_url)
    if not parsed.scheme:
        if parsed.netloc:
            raise ValueError("URL in ref is missing scheme")
        if not base_url:
            raise ValueError("Relative URL in ref cannot be resolved for this source")
        parsed = urlsplit(urljoin(base_url, raw_url))

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"Disallowed URL scheme in ref: {scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("URL userinfo credentials are not allowed in ref")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Invalid port in ref URL") from exc
    if port is not None and port not in _ALLOWED_PORTS:
        raise ValueError(f"Disallowed port in ref URL: {port}")

    host = (parsed.hostname or "").removesuffix(".").lower()
    if not host:
        raise ValueError("URL in ref is missing hostname")
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        raise ValueError(f"Local/internal hostname is not allowed in ref: {host!r}")

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None:
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
            or not ip.is_global
        ):
            raise ValueError(
                f"Private, loopback, or link-local IP address is not allowed in ref: {host!r}"
            )
        raise ValueError(f"IP literal host is not allowed in ref: {host!r}")

    if not any(
        host == domain or host.endswith(f".{domain}") for domain in allowed_domains
    ):
        raise ValueError(
            f"URL host {host!r} is not an allowed official portal domain for {label}"
        )

    for scoped_host, prefixes in _HOST_ALLOWED_PATH_PREFIXES.items():
        if host != scoped_host and not host.endswith(f".{scoped_host}"):
            continue
        raw_path = parsed.path
        candidates = [raw_path]
        decoded = raw_path
        for _ in range(3):
            nxt = unquote(decoded)
            if nxt == decoded:
                break
            candidates.append(nxt)
            decoded = nxt
        for candidate in candidates:
            if "\\" in candidate or any(seg == ".." for seg in candidate.split("/")):
                raise ValueError(
                    f"URL path {raw_path!r} on {host!r} is not allowed for {label}"
                )
            normalized = posixpath.normpath(candidate or "/").lower()
            if not any(
                normalized == prefix or normalized.startswith(f"{prefix}/")
                for prefix in prefixes
            ):
                raise ValueError(
                    f"URL path {raw_path!r} on {host!r} is not within allowed paths "
                    f"{prefixes} for {label}"
                )


def _validate_live_url(
    raw_url: str,
    *,
    spec: ScraperSpec,
    allowed_domains: tuple[str, ...],
) -> None:
    """Reject non-HTTP(S), private/local/metadata IPs, and off-domain URLs for *spec*."""
    base_url = ""
    if raw_url and "://" not in raw_url and not raw_url.startswith("//"):
        base_url = getattr(spec.load_cls(), "base_url", "")
    _validate_http_url(
        raw_url,
        allowed_domains=allowed_domains,
        base_url=base_url,
        label=f"{spec.name} ({spec.code})",
    )


def _validate_portal_url(raw_url: str) -> None:
    """Validate every outbound HTTP URL/redirect against official portal domains."""
    _validate_http_url(
        raw_url,
        allowed_domains=_ALL_ALLOWED_DOMAINS,
        label="official legislation portals",
    )


def _make_source_url_validator(
    code: Source, domains: tuple[str, ...]
) -> Callable[[str], None]:
    label = f"official portal ({code.value})"

    def _validate(raw_url: str) -> None:
        _validate_http_url(raw_url, allowed_domains=domains, label=label)

    return _validate


_SOURCE_URL_VALIDATORS: Mapping[Source, Callable[[str], None]] = MappingProxyType(
    {
        code: _make_source_url_validator(code, domains)
        for code, domains in _SOURCE_ALLOWED_DOMAINS.items()
    }
)


def _validate_ref_urls(
    value: Any,
    *,
    spec: ScraperSpec,
    allowed_domains: tuple[str, ...],
    is_url_key: bool = False,
) -> bool:
    """Recursively validate URL fields inside *value*; returns True iff a URL key was checked."""
    if isinstance(value, dict):
        found = False
        for key, item in value.items():
            key_lower = str(key).lower()
            if key_lower in _PROSE_META_KEYS:
                continue
            child_is_url = any(tok in key_lower for tok in _URL_KEY_TOKENS)
            if _validate_ref_urls(
                item,
                spec=spec,
                allowed_domains=allowed_domains,
                is_url_key=child_is_url,
            ):
                found = True
        return found
    if isinstance(value, list | tuple):
        found = False
        for item in value:
            if _validate_ref_urls(
                item,
                spec=spec,
                allowed_domains=allowed_domains,
                is_url_key=is_url_key,
            ):
                found = True
        return found
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return False
        if is_url_key:
            _validate_live_url(value, spec=spec, allowed_domains=allowed_domains)
            return True
        if not any(ch.isspace() for ch in stripped) and (
            "://" in stripped
            or stripped.startswith("//")
            or _URI_SCHEME_RE.match(stripped)
        ):
            _validate_live_url(value, spec=spec, allowed_domains=allowed_domains)
    return False


def _load_mcp_server_class() -> tuple[type[Any], int]:
    """Lazy-import MCP server class supporting both mcp 2.x and mcp 1.x."""
    try:
        from mcp.server.mcpserver import MCPServer

        return MCPServer, 2
    except ImportError:
        pass
    try:
        from mcp.server.fastmcp import FastMCP

        return FastMCP, 1
    except ImportError as exc:
        raise ImportError(_MCP_INSTALL_HINT) from exc


def _default_client_factory() -> Any:
    from legisbr.client import AsyncClient

    return AsyncClient(
        url_validator=_SOURCE_URL_VALIDATORS,
        block_private_ips=True,
        max_response_bytes=_MAX_LIVE_RESPONSE_BYTES,
    )


def _clamp_max_chars(max_chars: int) -> int:
    return max(1, min(int(max_chars), _MAX_CHARS))


def _truncate_markdown(doc: dict[str, Any], *, max_chars: int | None) -> dict[str, Any]:
    result = dict(doc)
    text = str(result.get("text_markdown", ""))
    total_chars = len(text)
    if max_chars is not None:
        capped = _clamp_max_chars(max_chars)
        if total_chars > capped:
            result["text_markdown"] = text[:capped]
            result["truncated"] = True
        else:
            result["truncated"] = False
    else:
        result["truncated"] = False
    result["total_chars"] = total_chars
    return result


def create_mcp_server(
    data_dir: str | Path | None = None,
    *,
    databases: Sequence[str | Path] | Mapping[str, str | Path] | None = None,
    allow_live_fetch: bool = False,
    client_factory: Callable[[], Any] | None = None,
    server_kwargs: Mapping[str, Any] | None = None,
) -> Any:
    """Build a configured MCP server exposing local archive and optional live tools."""
    server_cls, _ = _load_mcp_server_class()

    def _make_index() -> AsyncArchiveIndex:
        if databases is not None:
            return AsyncArchiveIndex(data_dir, databases=databases)
        return AsyncArchiveIndex(data_dir)

    index: AsyncArchiveIndex | None = _make_index()
    active_lifespans = 0
    make_client = client_factory or _default_client_factory

    shared_client: Any | None = None
    client_lock = asyncio.Lock()
    ref_cache: OrderedDict[str, tuple[str, dict[str, Any], float]] = OrderedDict()

    def _get_index() -> AsyncArchiveIndex:
        nonlocal index
        if index is None:
            index = _make_index()
        return index

    def _prune_expired_refs(now: float) -> None:
        expired = [tok for tok, (_, _, exp) in ref_cache.items() if exp <= now]
        for tok in expired:
            ref_cache.pop(tok, None)

    async def _get_live_client() -> Any:
        nonlocal shared_client
        if shared_client is not None:
            return shared_client
        async with client_lock:
            if shared_client is None:
                client = make_client()
                await client.__aenter__()
                shared_client = client
            return shared_client

    async def _close_live_client() -> None:
        nonlocal shared_client
        async with client_lock:
            client = shared_client
            shared_client = None
        if client is not None:
            await client.__aexit__(None, None, None)

    async def _close_resources() -> None:
        nonlocal index
        current_index = index
        index = None
        ref_cache.clear()
        try:
            await _close_live_client()
        finally:
            if current_index is not None:
                await current_index.aclose()

    @asynccontextmanager
    async def _lifespan(_server: Any) -> AsyncIterator[None]:
        nonlocal active_lifespans
        active_lifespans += 1
        try:
            yield
        finally:
            active_lifespans = max(0, active_lifespans - 1)
            if active_lifespans == 0:
                await _close_resources()

    instructions = (
        "Query archived Brazilian federal, state, and environmental legislation "
        "stored in local SQLite FTS5 databases. Use list_sources to inspect "
        "jurisdictions and archive coverage, search_legislation for BM25 full-text "
        "search with snippets, and get_legislation to fetch a specific norm."
    )
    server = server_cls(
        "legisbr",
        instructions=instructions,
        lifespan=_lifespan,
        **(dict(server_kwargs) if server_kwargs else {}),
    )
    # Expose explicit async cleanup hook for callers/tests invoking tools outside run().
    server.aclose = _close_resources

    @server.tool()
    async def list_sources() -> list[dict[str, Any]]:
        """List all 30 registered Brazilian legislation sources with local archive counts."""
        archived_entries = await _get_index().sources()
        archived_by_key: dict[str, dict[str, Any]] = {}
        for entry in archived_entries:
            key = entry["source"].lower()
            archived_by_key[key] = entry
            try:
                spec = get_spec(entry["source"])
            except ValueError:
                continue
            archived_by_key[spec.name.lower()] = entry

        results: list[dict[str, Any]] = []
        for info in registry_sources():
            matched = archived_by_key.get(info.name.lower()) or archived_by_key.get(
                info.code.lower()
            )
            results.append(
                {
                    "code": info.code,
                    "name": info.name,
                    "aliases": list(info.aliases),
                    "scope": info.scope,
                    "start_year": info.start_year,
                    "uses_pdf": info.uses_pdf,
                    "capabilities": asdict(info.capabilities),
                    "archived_documents": matched["documents"] if matched else 0,
                    "fts_enabled": matched["fts_enabled"] if matched else False,
                    "min_year": matched["min_year"] if matched else None,
                    "max_year": matched["max_year"] if matched else None,
                }
            )
        return results

    @server.tool()
    async def search_legislation(
        query: str,
        sources: list[str] | None = None,
        year: int | None = None,
        doc_type: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """BM25 full-text search across local legislation archives (metadata + snippets only)."""
        requested_limit = int(limit)
        if requested_limit <= 0:
            return []
        capped_limit = min(requested_limit, _MAX_SEARCH_LIMIT)
        hits = await _get_index().query(
            query,
            sources=sources,
            year=year,
            doc_type=doc_type,
            limit=capped_limit,
        )
        return [asdict(hit) for hit in hits]

    @server.tool()
    async def get_legislation(
        source: str,
        doc_id: int,
        max_chars: int = 50000,
    ) -> dict[str, Any] | None:
        """Retrieve a full archived norm by source and integer id, truncating safely at max_chars."""
        capped_chars = _clamp_max_chars(max_chars)
        doc = await _get_index().get(source, int(doc_id))
        if doc is None:
            return None
        return _truncate_markdown(doc, max_chars=capped_chars)

    @server.tool()
    async def live_search_norms(
        source: str,
        year: int | None = None,
        number: str | None = None,
        doc_type: str | None = None,
        text: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Query an official legislation portal live using strict native server-side filters."""
        if not allow_live_fetch:
            raise PermissionError(_LIVE_FETCH_DISABLED_MSG)
        spec = get_spec(source)
        requested_limit = int(limit)
        if requested_limit <= 0:
            return []
        capped_limit = min(requested_limit, _MAX_LIVE_SEARCH_LIMIT)
        refs: list[dict[str, Any]] = []
        client = await _get_live_client()
        results = await client.search(
            source,
            year=year,
            number=number,
            type=doc_type,
            text=text,
            limit=capped_limit,
            strict_native=True,
        )
        now = time.monotonic()
        _prune_expired_refs(now)
        expires_at = now + _REF_TTL_SECONDS
        for ref in results:
            if isinstance(ref, NormRef):
                stored = ref.raw_payload()
                public = ref.to_dict()
            else:
                stored = dict(ref)
                public = dict(ref)
            token = secrets.token_urlsafe(16)
            ref_cache[token] = (spec.code, stored, expires_at)
            while len(ref_cache) > _MAX_CACHED_REFS:
                ref_cache.popitem(last=False)
            refs.append({**public, "_ref_id": token})
            if len(refs) >= capped_limit:
                break
        return refs

    @server.tool()
    async def live_fetch_norm(
        source: str,
        ref: dict[str, Any],
        max_chars: int = 50000,
    ) -> dict[str, Any]:
        """Fetch and convert a single norm reference live from an official legislation portal."""
        if not allow_live_fetch:
            raise PermissionError(_LIVE_FETCH_DISABLED_MSG)
        spec = get_spec(source)
        if spec.capabilities.heavy_setup:
            raise ValueError(
                f"Live fetching is not supported for {spec.name} ({spec.code}) "
                "because it requires heavy full-catalog setup"
            )
        capped_chars = _clamp_max_chars(max_chars)
        ref_payload = dict(ref)
        ref_id = ref_payload.pop("_ref_id", None)
        if ref_id is None and set(ref_payload.keys()) == {"ref_id"}:
            ref_id = ref_payload.pop("ref_id", None)

        allowed_domains = _allowed_domains_for_source(spec)
        if ref_payload:
            _validate_ref_urls(ref_payload, spec=spec, allowed_domains=allowed_domains)

        if ref_id is not None:
            now = time.monotonic()
            token = str(ref_id)
            cached = ref_cache.get(token)
            if cached is None or cached[0] != spec.code or cached[2] <= now:
                if cached is not None and cached[2] <= now:
                    ref_cache.pop(token, None)
                raise ValueError(
                    f"Unknown or expired ref handle for source {spec.name} ({spec.code})"
                )
            ref_cache.move_to_end(token)
            cached_raw = cached[1]
            use_cached = not ref_payload
            if not use_cached:
                cached_url = str(
                    cached_raw.get("document_url") or cached_raw.get("url") or ""
                ).strip()
                provided_url = str(
                    ref_payload.get("document_url") or ref_payload.get("url") or ""
                ).strip()
                use_cached = not provided_url or provided_url == cached_url
            if use_cached:
                ref_payload = dict(cached_raw)
                if isinstance(ref_payload.get("document_url"), str):
                    ref_payload["document_url"] = ref_payload["document_url"].strip()

        if not str(ref_payload.get("document_url") or "").strip() and ref_payload.get(
            "url"
        ):
            ref_payload["document_url"] = str(ref_payload["url"]).strip()

        has_url = _validate_ref_urls(
            ref_payload, spec=spec, allowed_domains=allowed_domains
        )
        if not has_url or not str(ref_payload.get("document_url") or "").strip():
            raise ValueError("Ref is missing a valid document_url")

        client = await _get_live_client()
        doc = await client.fetch_ref(source, ref_payload)
        if hasattr(doc, "model_dump"):
            payload = doc.model_dump()
        else:
            payload = {
                k: v for k, v in dict(doc).items() if k not in {"raw", "raw_ext"}
            }
        return _truncate_markdown(payload, max_chars=capped_chars)

    return server


def run_mcp_server(
    data_dir: str | Path | None = None,
    *,
    databases: Sequence[str | Path] | Mapping[str, str | Path] | None = None,
    allow_live_fetch: bool = False,
    transport: Literal["stdio", "streamable-http"] = "stdio",
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Create and run the `legisbr` MCP server on stdio or streamable-http."""
    if transport not in {"stdio", "streamable-http"}:
        raise ValueError("transport must be 'stdio' or 'streamable-http'")
    host = host.strip().lower()
    _, major = _load_mcp_server_class()
    if transport == "streamable-http" and host not in _LOOPBACK_HOSTS:
        live_note = " with --allow-live-fetch enabled" if allow_live_fetch else ""
        logger.warning(
            "Starting unauthenticated MCP streamable-http server on non-loopback host "
            "%s:%d%s; DNS rebinding protection is disabled by MCP on non-loopback binds",
            host,
            port,
            live_note,
        )
    server_kwargs = (
        {"host": host, "port": port}
        if transport == "streamable-http" and major < 2
        else None
    )
    create_kwargs: dict[str, Any] = {
        "allow_live_fetch": allow_live_fetch,
        "server_kwargs": server_kwargs,
    }
    if databases is not None:
        create_kwargs["databases"] = databases
    server = create_mcp_server(data_dir, **create_kwargs)
    if transport == "stdio":
        server.run(transport="stdio")
        return
    if major >= 2:
        server.run(transport="streamable-http", host=host, port=port)
        return
    server.run(transport="streamable-http")
