"""Tests for the optional legisbr MCP server tools and live-fetch guardrails."""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from legisbr.core.document import Document
from legisbr.core.query import NormRef, Query, SearchResults
from legisbr.core.store import Store
from legisbr.mcp_server import create_mcp_server, run_mcp_server


def _make_doc(**kwargs: Any) -> Document:
    defaults: dict[str, Any] = {
        "year": 2024,
        "title": "Lei Ordinária nº 1/2024",
        "type": "Lei",
        "situation": "Vigente",
        "summary": "Dispõe sobre organização administrativa.",
        "document_url": "https://example.org/lei/1",
        "text_markdown": (
            "Art. 1º Esta lei estabelece diretrizes sobre a Constituição "
            "estadual e a administração pública."
        ),
    }
    defaults.update(kwargs)
    return Document(**defaults)


def _extract_tool_result(result: Any) -> Any:
    """Normalize return payloads across mcp 2.x CallToolResult and mcp 1.x tuples."""
    if hasattr(result, "structured_content") and result.structured_content is not None:
        sc = result.structured_content
        if isinstance(sc, dict) and set(sc.keys()) == {"result"}:
            return sc["result"]
        return sc
    if isinstance(result, tuple) and len(result) == 2:
        _, structured = result
        if isinstance(structured, dict) and set(structured.keys()) == {"result"}:
            return structured["result"]
        return structured
    blocks = getattr(result, "content", result)
    if not blocks:
        return None
    if len(blocks) == 1 and hasattr(blocks[0], "text"):
        return json.loads(blocks[0].text)
    return [json.loads(block.text) for block in blocks if hasattr(block, "text")]


async def _build_archive(data_dir: Path) -> None:
    async with Store(data_dir / "ACRE" / "documents.db", fts=True, source="ACRE") as ac:
        await ac.save(
            _make_doc(
                year=2023,
                title="Lei da Constituição Estadual do Acre",
                type="Lei",
                document_url="https://ac.gov.br/lei/10",
                text_markdown=(
                    "Art. 1º Protege a Constituição e a floresta amazônica "
                    "com transparência administrativa."
                ),
            )
        )
    async with Store(
        data_dir / "SAO_PAULO" / "documents.db", fts=True, source="SAO_PAULO"
    ) as sp:
        await sp.save(
            _make_doc(
                year=2024,
                title="Lei de Mobilidade Paulista",
                type="Lei",
                document_url="https://sp.gov.br/lei/20",
                text_markdown="Art. 1º " + ("transporte público metropolitano " * 300),
            )
        )
        await sp.save(
            _make_doc(
                year=2024,
                title="Decreto Ambiental Paulista",
                type="Decreto",
                document_url="https://sp.gov.br/dec/21",
                text_markdown=(
                    "Art. 1º Estabelece regras de preservação ambiental e "
                    "recursos hídricos."
                ),
            )
        )


class _FakeClient:
    def __init__(self) -> None:
        self.search_calls: list[dict[str, Any]] = []
        self.fetch_calls: list[tuple[str, dict[str, Any]]] = []
        self.enter_count = 0
        self.exit_count = 0

    async def __aenter__(self) -> _FakeClient:
        self.enter_count += 1
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self.exit_count += 1

    async def search(
        self,
        source: str,
        *,
        year: int | None = None,
        years: int | range | None = None,
        number: str | int | None = None,
        type: str | None = None,
        text: str | None = None,
        situation: str | None = None,
        limit: int | None = 20,
        strict_native: bool = False,
    ) -> SearchResults:
        effective_year = year if year is not None else years
        self.search_calls.append(
            {
                "source": source,
                "year": year,
                "number": number,
                "type": type,
                "text": text,
                "situation": situation,
                "limit": limit,
                "strict_native": strict_native,
            }
        )
        items = [
            NormRef.from_raw(
                source,
                {
                    "title": f"Lei nº {number or idx}/{effective_year or 2024}",
                    "year": effective_year or 2024,
                    "type": type or "Lei",
                    "situation": "Vigente",
                    "document_url": (
                        f"https://www2.camara.leg.br/legin/fed/lei/"
                        f"{effective_year or 2024}/lei-{idx}.html"
                    ),
                    "_internal_link": (
                        f"https://www2.camara.leg.br/legin/fed/lei/"
                        f"{effective_year or 2024}/lei-{idx}-texto.html"
                    ),
                },
            )
            for idx in range(1, 30)
        ]
        if limit is not None:
            items = items[:limit]
        return SearchResults(
            source=source,
            query=Query(
                years=effective_year,
                number=number,
                type=type,
                text=text,
                situation=situation,
                limit=limit,
            ),
            items=tuple(items),
        )

    async def fetch_ref(self, source: str, ref: dict[str, Any]) -> Document:
        self.fetch_calls.append((source, dict(ref)))
        return _make_doc(
            year=int(ref.get("year", 2024)),
            title=str(ref.get("title", "Lei Live")),
            document_url=str(
                ref.get("document_url", "https://www2.camara.leg.br/legin/fed/lei/1")
            ),
            text_markdown="Art. 1º " + ("Texto normativo oficial completo. " * 20),
            raw=b"%PDF-1.4 secret-raw-bytes",
            raw_ext=".pdf",
        )


async def test_mcp_server_registers_all_five_tools_and_lists_sources(tmp_path):
    await _build_archive(tmp_path)
    server = create_mcp_server(tmp_path)

    tools = await server.list_tools()
    assert {tool.name for tool in tools} == {
        "list_sources",
        "search_legislation",
        "get_legislation",
        "live_search_norms",
        "live_fetch_norm",
    }

    sources = _extract_tool_result(await server.call_tool("list_sources", {}))
    assert len(sources) == 30
    by_code = {item["code"]: item for item in sources}
    assert by_code["ac"]["name"] == "ACRE"
    assert by_code["ac"]["archived_documents"] == 1
    assert by_code["ac"]["fts_enabled"] is True
    assert by_code["sp"]["archived_documents"] == 2
    assert by_code["sp"]["min_year"] == 2024
    assert by_code["mg"]["archived_documents"] == 0
    assert by_code["federal"]["capabilities"]["native_text"] is True
    assert "Camara" in by_code["federal"]["aliases"]
    assert "camara" not in by_code


async def test_mcp_search_legislation_and_get_legislation_truncation(tmp_path):
    await _build_archive(tmp_path)
    server = create_mcp_server(tmp_path)

    # Diacritic-insensitive BM25 search with snippets and NO full body dump.
    hits = _extract_tool_result(
        await server.call_tool("search_legislation", {"query": "constituicao"})
    )
    assert len(hits) == 1
    hit = hits[0]
    assert hit["source"] == "ACRE"
    assert "[" in hit["snippet"] and "]" in hit["snippet"]
    assert "text_markdown" not in hit

    # Source alias ("sp" -> SAO_PAULO) and doc_type filter work cleanly.
    sp_hits = _extract_tool_result(
        await server.call_tool(
            "search_legislation",
            {
                "query": "hidricos",
                "sources": ["sp"],
                "year": 2024,
                "doc_type": "Decreto",
                "limit": 999,
            },
        )
    )
    assert len(sp_hits) == 1
    assert sp_hits[0]["source"] == "SAO_PAULO"

    # Full get_legislation without truncation.
    full_doc = _extract_tool_result(
        await server.call_tool("get_legislation", {"source": "ac", "doc_id": hit["id"]})
    )
    assert full_doc is not None
    assert full_doc["truncated"] is False
    assert "Constituição" in full_doc["text_markdown"]
    assert full_doc["total_chars"] == len(full_doc["text_markdown"])

    # Truncation enforced when document exceeds max_chars.
    long_hits = _extract_tool_result(
        await server.call_tool(
            "search_legislation", {"query": "metropolitano", "sources": ["SP"]}
        )
    )
    assert len(long_hits) == 1
    truncated_doc = _extract_tool_result(
        await server.call_tool(
            "get_legislation",
            {"source": "SAO_PAULO", "doc_id": long_hits[0]["id"], "max_chars": 120},
        )
    )
    assert truncated_doc is not None
    assert truncated_doc["truncated"] is True
    assert len(truncated_doc["text_markdown"]) == 120
    assert truncated_doc["total_chars"] > 120

    # Missing document returns None.
    missing = _extract_tool_result(
        await server.call_tool("get_legislation", {"source": "ACRE", "doc_id": 9999})
    )
    assert missing is None


async def test_mcp_live_tools_disabled_by_default_and_strict_native_when_enabled(
    tmp_path,
):
    await _build_archive(tmp_path)
    fake_client = _FakeClient()

    # Disabled by default: both live tools must refuse execution.
    ro_server = create_mcp_server(
        tmp_path, allow_live_fetch=False, client_factory=lambda: fake_client
    )
    for tool_name, args in (
        ("live_search_norms", {"source": "sp", "year": 2024}),
        (
            "live_fetch_norm",
            {"source": "sp", "ref": {"document_url": "https://example.org/1"}},
        ),
    ):
        with pytest.raises(Exception) as exc_info:
            await ro_server.call_tool(tool_name, args)
        cause = exc_info.value.__cause__ or exc_info.value
        assert isinstance(cause, PermissionError) or "--allow-live-fetch" in str(
            exc_info.value
        )
    assert fake_client.search_calls == []
    assert fake_client.fetch_calls == []

    # Enabled: live_search_norms enforces strict_native=True, caps limit <= 20,
    # and reuses a single server-scoped Client across calls until closed.
    factory_calls = 0

    def _make_fake_client() -> _FakeClient:
        nonlocal factory_calls
        factory_calls += 1
        return fake_client

    live_server = create_mcp_server(
        tmp_path, allow_live_fetch=True, client_factory=_make_fake_client
    )
    assert factory_calls == 0
    refs = _extract_tool_result(
        await live_server.call_tool(
            "live_search_norms",
            {
                "source": "federal",
                "year": 2024,
                "number": "123",
                "doc_type": "Lei",
                "text": "educacao",
                "limit": 100,
            },
        )
    )
    assert len(refs) == 20
    assert len(fake_client.search_calls) == 1
    assert fake_client.search_calls[0] == {
        "source": "federal",
        "year": 2024,
        "number": "123",
        "type": "Lei",
        "text": "educacao",
        "situation": None,
        "limit": 20,
        "strict_native": True,
    }
    assert factory_calls == 1
    assert fake_client.enter_count == 1
    assert fake_client.exit_count == 0
    assert "_internal_link" not in refs[0]

    # live_fetch_norm reuses the same AsyncClient, restores cached raw keys, excludes raw, and enforces max_chars.
    fetched = _extract_tool_result(
        await live_server.call_tool(
            "live_fetch_norm",
            {"source": "federal", "ref": refs[0], "max_chars": 80},
        )
    )
    assert factory_calls == 1
    assert fake_client.enter_count == 1
    assert len(fake_client.fetch_calls) == 1
    assert "_ref_id" not in fake_client.fetch_calls[0][1]
    assert "_internal_link" in fake_client.fetch_calls[0][1]
    assert "raw" not in fetched and "raw_ext" not in fetched
    assert fetched["truncated"] is True
    assert len(fetched["text_markdown"]) == 80
    assert fetched["total_chars"] > 80

    # Tampered URL alongside valid _ref_id is still rejected by SSRF validation!
    with pytest.raises(Exception):
        await live_server.call_tool(
            "live_fetch_norm",
            {
                "source": "federal",
                "ref": {
                    "_ref_id": refs[0]["_ref_id"],
                    "document_url": "http://169.254.169.254/latest/meta-data/",
                },
            },
        )
    assert len(fake_client.fetch_calls) == 1

    # Server-issued opaque ref handle works cleanly (including via portal alias "camara").
    by_handle = _extract_tool_result(
        await live_server.call_tool(
            "live_fetch_norm",
            {
                "source": "camara",
                "ref": {"_ref_id": refs[0]["_ref_id"]},
                "max_chars": 50,
            },
        )
    )
    assert len(fake_client.fetch_calls) == 2
    assert by_handle["truncated"] is True
    assert len(by_handle["text_markdown"]) == 50

    await live_server.aclose()
    assert fake_client.exit_count == 1


@pytest.mark.parametrize(
    ("source", "bad_ref"),
    [
        ("sp", {"document_url": "http://169.254.169.254/latest/meta-data/"}),
        ("sp", {"text_url": "http://169.254.169.254/latest/meta-data/"}),
        ("ac", {"document_url": "http://127.0.0.1:8080/internal"}),
        ("federal", {"metadata_url": "http://localhost:9000/secret"}),
        ("pb", {"_pdf_link": "http://10.0.0.1/admin.pdf"}),
        ("ba", {"_html_link": "http://172.16.0.1/secret.html"}),
        ("rj", {"_html_link": "http://192.168.1.1/router"}),
        ("ms", {"_html_link": "http://[::1]/loopback"}),
        ("sp", {"document_url": "http://[fe80::1]/linklocal"}),
        ("sp", {"document_url": "http://[fc00::1]/ula"}),
        ("ac", {"document_url": "file:///etc/passwd"}),
        ("federal", {"document_url": "gopher://127.0.0.1:6379/_INFO"}),
        ("sp", {"document_url": "//169.254.169.254/latest/meta-data/"}),
        ("federal", {"document_url": "https://www2.camara.leg.br@127.0.0.1/hijack"}),
        ("federal", {"document_url": "https://evil.example.com/norma/1"}),
        ("federal", {"document_url": "https://www.al.sp.gov.br/norma/1"}),
        ("camara", {"document_url": "https://www.al.sp.gov.br/norma/1"}),
        ("sp", {"document_url": "https://www.al.sp.gov.br.evil.com/norma/1"}),
        ("federal", {"document_url": "https://www2.camara.leg.br:22/norma/1"}),
        ("federal", {"document_url": "https://www2.camara.leg.br:6379/norma/1"}),
        ("federal", {"document_url": "https://www2.camara.leg.br:99999/norma/1"}),
        ("federal", {"document_url": "https://www2.camara.leg.br../norma/1"}),
    ],
    ids=[
        "metadata-ip-doc",
        "metadata-ip-text-url",
        "loopback-v4",
        "localhost",
        "rfc1918-10",
        "rfc1918-172",
        "rfc1918-192",
        "loopback-v6",
        "link-local-v6",
        "ula-v6",
        "file-scheme",
        "gopher-scheme",
        "protocol-relative",
        "userinfo-bypass",
        "external-domain",
        "cross-source-domain",
        "cross-source-domain-camara-alias",
        "suffix-spoof",
        "disallowed-port-ssh",
        "disallowed-port-redis",
        "invalid-port-overflow",
        "double-trailing-dot",
    ],
)
async def test_mcp_live_fetch_norm_blocks_ssrf_and_cross_domain_hijacks(
    tmp_path, source, bad_ref
):
    fake_client = _FakeClient()
    server = create_mcp_server(
        tmp_path, allow_live_fetch=True, client_factory=lambda: fake_client
    )
    try:
        with pytest.raises(Exception) as exc_info:
            await server.call_tool(
                "live_fetch_norm", {"source": source, "ref": bad_ref}
            )
        cause = exc_info.value.__cause__ or exc_info.value
        assert (
            isinstance(cause, ValueError)
            or "not allowed" in str(exc_info.value)
            or "allowed" in str(exc_info.value)
        )
        assert fake_client.fetch_calls == []
    finally:
        await server.aclose()


async def test_mcp_max_chars_clamping_and_heavy_setup_rejection(tmp_path, monkeypatch):
    from dataclasses import replace

    from legisbr import mcp_server as mcp_mod
    from legisbr.core.query import SearchCapabilities
    from legisbr.registry import get_spec as real_get_spec

    await _build_archive(tmp_path)
    fake_client = _FakeClient()
    server = create_mcp_server(
        tmp_path, allow_live_fetch=True, client_factory=lambda: fake_client
    )
    try:
        # Negative and zero max_chars must clamp to 1 (never bypass truncation).
        hits = _extract_tool_result(
            await server.call_tool(
                "search_legislation", {"query": "metropolitano", "sources": ["SP"]}
            )
        )
        doc_id = hits[0]["id"]
        for bad_max in (-1, 0):
            local_doc = _extract_tool_result(
                await server.call_tool(
                    "get_legislation",
                    {"source": "sp", "doc_id": doc_id, "max_chars": bad_max},
                )
            )
            assert local_doc["truncated"] is True
            assert len(local_doc["text_markdown"]) == 1

            live_doc = _extract_tool_result(
                await server.call_tool(
                    "live_fetch_norm",
                    {
                        "source": "federal",
                        "ref": {
                            "document_url": "https://www2.camara.leg.br/legin/fed/lei/2024/lei-1.html"
                        },
                        "max_chars": bad_max,
                    },
                )
            )
            assert live_doc["truncated"] is True
            assert len(live_doc["text_markdown"]) == 1

        # A heavy_setup source must be rejected before calling client.fetch_ref().
        heavy_spec = replace(
            real_get_spec("ce"), capabilities=SearchCapabilities(heavy_setup=True)
        )
        monkeypatch.setattr(
            mcp_mod,
            "get_spec",
            lambda name: (
                heavy_spec
                if str(name).lower() in {"ce", "ceara"}
                else real_get_spec(name)
            ),
        )
        before = len(fake_client.fetch_calls)
        with pytest.raises(Exception) as exc_info:
            await server.call_tool(
                "live_fetch_norm",
                {
                    "source": "ce",
                    "ref": {"document_url": "https://www.al.ce.gov.br/legislativo/1"},
                },
            )
        cause = exc_info.value.__cause__ or exc_info.value
        assert isinstance(cause, ValueError) or "heavy" in str(exc_info.value).lower()
        assert len(fake_client.fetch_calls) == before
    finally:
        await server.aclose()


async def test_mcp_alias_resolution_does_not_open_unrelated_archive_dbs(
    tmp_path, monkeypatch
):
    from legisbr.core import archive as archive_mod

    await _build_archive(tmp_path)
    opened: list[Path] = []
    real_open = archive_mod._open_readonly

    def spy_open(path: Path):
        opened.append(path)
        return real_open(path)

    monkeypatch.setattr(archive_mod, "_open_readonly", spy_open)
    server = create_mcp_server(tmp_path)
    try:
        hits = _extract_tool_result(
            await server.call_tool(
                "search_legislation", {"query": "hidricos", "sources": ["sp"]}
            )
        )
        assert len(hits) == 1
        assert [p.parent.name for p in opened] == ["SAO_PAULO"]
        assert not any(p.parent.name == "ACRE" for p in opened)

        # Follow-up get_legislation on the same server reuses the cached SAO_PAULO connection.
        opened.clear()
        doc = _extract_tool_result(
            await server.call_tool(
                "get_legislation", {"source": "sp", "doc_id": hits[0]["id"]}
            )
        )
        assert doc is not None
        assert opened == []
    finally:
        await server.aclose()

    # On a fresh server, get_legislation opens only SAO_PAULO and never ACRE.
    opened.clear()
    fresh_server = create_mcp_server(tmp_path)
    try:
        doc2 = _extract_tool_result(
            await fresh_server.call_tool(
                "get_legislation", {"source": "sp", "doc_id": hits[0]["id"]}
            )
        )
        assert doc2 is not None
        assert [p.parent.name for p in opened] == ["SAO_PAULO"]
    finally:
        await fresh_server.aclose()


async def test_mcp_server_aclose_and_lifespan_close_archive_index(
    tmp_path, monkeypatch
):
    from legisbr import mcp_server as mcp_mod

    await _build_archive(tmp_path)
    created_indexes: list[Any] = []
    real_async_index = mcp_mod.AsyncArchiveIndex

    def spy_index(*args: Any, **kwargs: Any) -> Any:
        idx = real_async_index(*args, **kwargs)
        created_indexes.append(idx)
        return idx

    monkeypatch.setattr(mcp_mod, "AsyncArchiveIndex", spy_index)

    server = create_mcp_server(tmp_path)
    assert len(created_indexes) == 1
    idx = created_indexes[0]

    # Populate cached connections via list_sources, then verify server.aclose() clears them.
    _extract_tool_result(await server.call_tool("list_sources", {}))
    assert len(idx._index._conn_cache) == 2
    await server.aclose()
    assert idx._index._conn_cache == {}

    # Also verify the MCP lifespan shutdown hook closes cached archive connections
    # on a fresh server instance, and assert the lifespan hook is actually found!
    server2 = create_mcp_server(tmp_path)
    idx2 = created_indexes[1]
    lifespan_fn = (
        getattr(server2, "_lifespan", None)
        or getattr(getattr(server2, "settings", None), "lifespan", None)
        or getattr(getattr(server2, "_lowlevel_server", None), "lifespan", None)
        or getattr(getattr(server2, "_mcp_server", None), "lifespan", None)
    )
    assert lifespan_fn is not None
    _extract_tool_result(await server2.call_tool("list_sources", {}))
    assert len(idx2._index._conn_cache) == 2
    async with lifespan_fn(server2):
        assert len(idx2._index._conn_cache) == 2
    assert idx2._index._conn_cache == {}


def test_mcp_allowed_domains_cover_all_registered_sources():
    from urllib.parse import urlparse

    from legisbr.mcp_server import (
        _SOURCE_ALLOWED_DOMAINS,
        _allowed_domains_for_source,
        _validate_live_url,
    )
    from legisbr.registry import SCRAPERS, Source

    assert set(_SOURCE_ALLOWED_DOMAINS.keys()) == set(Source)
    for spec in SCRAPERS:
        assert spec.code in _SOURCE_ALLOWED_DOMAINS
        domains = _allowed_domains_for_source(spec)
        assert domains, f"Missing allowed domains for {spec.code}"
        base_url = getattr(spec.load_cls(), "base_url", "")
        parsed = urlparse(base_url)
        assert parsed.scheme in {"http", "https"}
        _validate_live_url(base_url, spec=spec, allowed_domains=domains)


def test_mcp_missing_sdk_raises_clear_install_hint(monkeypatch, tmp_path):
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "mcp" or name.startswith("mcp."):
            raise ImportError("No module named 'mcp'")
        return real_import(name, globals, locals, fromlist, level)

    for mod in [m for m in list(sys.modules) if m == "mcp" or m.startswith("mcp.")]:
        monkeypatch.delitem(sys.modules, mod, raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(ImportError, match=r"pip install 'legisbr\[mcp\]'"):
        create_mcp_server(tmp_path)


def test_run_mcp_server_dispatches_transports(monkeypatch, tmp_path):
    from legisbr import mcp_server as mod

    calls: list[tuple[str, dict[str, Any]]] = []

    class _DummyServer:
        def run(self, transport: str = "stdio", **kwargs: Any) -> None:
            calls.append((transport, kwargs))

    monkeypatch.setattr(mod, "_load_mcp_server_class", lambda: (_DummyServer, 2))
    monkeypatch.setattr(mod, "create_mcp_server", lambda *a, **kw: _DummyServer())

    run_mcp_server(tmp_path, transport="stdio")
    run_mcp_server(
        tmp_path,
        allow_live_fetch=True,
        transport="streamable-http",
        host="0.0.0.0",
        port=9090,
    )
    assert calls == [
        ("stdio", {}),
        ("streamable-http", {"host": "0.0.0.0", "port": 9090}),
    ]

    with pytest.raises(ValueError, match="transport must be"):
        run_mcp_server(tmp_path, transport="invalid")  # type: ignore[arg-type]


async def test_mcp_default_client_factory_wires_ssrf_guards_and_blocks_redirects():
    from unittest.mock import AsyncMock, MagicMock

    from legisbr.mcp_server import _default_client_factory
    from legisbr.registry import get_spec

    async with _default_client_factory() as client:
        assert client.block_private_ips is True
        assert client.url_validator is not None
        http = client._get_http_client(get_spec("federal"))
        assert http.block_private_ips is True
        assert http.url_validator is not None

        # Simulate a 302 redirect from an allowlisted portal to cloud metadata IP.
        redirect_resp = MagicMock()
        redirect_resp.status = 302
        redirect_resp.reason = "Found"
        redirect_resp.url = "https://www2.camara.leg.br/redirect"
        redirect_resp.headers = {"Location": "http://169.254.169.254/latest/meta-data/"}

        class _RedirectCM:
            async def __aenter__(self):
                return redirect_resp

            async def __aexit__(self, *exc):
                return None

        fake_session = MagicMock()
        fake_session.closed = False
        fake_session.close = AsyncMock()
        fake_session.request = MagicMock(return_value=_RedirectCM())
        http._default_session = fake_session

        with pytest.raises(ValueError, match="not allowed|Private"):
            await http.request("https://www2.camara.leg.br/redirect")
        assert fake_session.request.call_count == 1
        assert fake_session.request.call_args.kwargs.get("allow_redirects") is False


async def test_mcp_evicted_and_expired_ref_id_raises_and_zero_limit_and_empty_ref(
    tmp_path, monkeypatch
):
    from legisbr import mcp_server as mcp_mod

    await _build_archive(tmp_path)
    fake_client = _FakeClient()
    monkeypatch.setattr(mcp_mod, "_MAX_CACHED_REFS", 2)
    server = create_mcp_server(
        tmp_path, allow_live_fetch=True, client_factory=lambda: fake_client
    )
    try:
        # limit <= 0 returns [] without hitting DB or live client.
        assert (
            _extract_tool_result(
                await server.call_tool(
                    "search_legislation", {"query": "constituicao", "limit": 0}
                )
            )
            == []
        )
        assert (
            _extract_tool_result(
                await server.call_tool(
                    "live_search_norms", {"source": "federal", "year": 2024, "limit": 0}
                )
            )
            == []
        )
        assert fake_client.search_calls == []

        # Empty ref={} is rejected before calling client.fetch_ref().
        with pytest.raises(Exception) as exc_info:
            await server.call_tool("live_fetch_norm", {"source": "federal", "ref": {}})
        cause = exc_info.value.__cause__ or exc_info.value
        assert isinstance(cause, ValueError) and "document_url" in str(cause)
        assert fake_client.fetch_calls == []

        # Fetch 3 refs with max cache size 2 -> first ref handle is evicted.
        refs = _extract_tool_result(
            await server.call_tool(
                "live_search_norms", {"source": "federal", "year": 2024, "limit": 3}
            )
        )
        assert len(refs) == 3
        evicted_full_ref = refs[0]
        # Passing the full evicted dict (with _ref_id + public fields) MUST raise expired-handle error!
        with pytest.raises(Exception) as exc_info:
            await server.call_tool(
                "live_fetch_norm", {"source": "federal", "ref": evicted_full_ref}
            )
        cause = exc_info.value.__cause__ or exc_info.value
        assert "Unknown or expired ref handle" in str(cause)
        assert fake_client.fetch_calls == []

        # Expire TTL on remaining handles and confirm they fail cleanly.
        now = mcp_mod.time.monotonic()
        monkeypatch.setattr(
            mcp_mod.time, "monotonic", lambda: now + mcp_mod._REF_TTL_SECONDS + 10.0
        )
        with pytest.raises(Exception) as exc_info:
            await server.call_tool(
                "live_fetch_norm", {"source": "federal", "ref": refs[-1]}
            )
        cause = exc_info.value.__cause__ or exc_info.value
        assert "Unknown or expired ref handle" in str(cause)
        assert fake_client.fetch_calls == []
    finally:
        await server.aclose()


def test_run_mcp_server_warns_non_loopback_and_passes_host_to_mcp_v1_init(
    monkeypatch, tmp_path, caplog
):
    import logging

    from legisbr import mcp_server as mod

    v1_init_kwargs: list[dict[str, Any]] = []
    v1_run_calls: list[dict[str, Any]] = []

    class _FakeFastMCP:
        def __init__(self, name: str, **kwargs: Any) -> None:
            v1_init_kwargs.append({"name": name, **kwargs})

        def tool(self):
            def _dec(fn):
                return fn

            return _dec

        def run(self, **kwargs: Any) -> None:
            v1_run_calls.append(kwargs)

    monkeypatch.setattr(mod, "_load_mcp_server_class", lambda: (_FakeFastMCP, 1))

    with caplog.at_level(logging.WARNING, logger="legisbr.mcp_server"):
        run_mcp_server(
            tmp_path,
            allow_live_fetch=True,
            transport="streamable-http",
            host="0.0.0.0",
            port=9001,
        )

    assert len(v1_init_kwargs) == 1
    assert v1_init_kwargs[0]["host"] == "0.0.0.0"
    assert v1_init_kwargs[0]["port"] == 9001
    assert v1_run_calls == [{"transport": "streamable-http"}]
    assert any("0.0.0.0" in rec.message for rec in caplog.records)


def test_mcp_server_has_no_sync_discover_helper():
    from legisbr import mcp_server as mod
    from legisbr.core.archive import AsyncArchiveIndex

    assert not hasattr(mod, "_resolve_archive_source")
    assert not hasattr(AsyncArchiveIndex, "_discover")


async def test_mcp_hybrid_and_minio_hosts_allowed_and_gov_br_path_scoped(tmp_path):
    from legisbr.mcp_server import _validate_portal_url

    fake_client = _FakeClient()
    server = create_mcp_server(
        tmp_path, allow_live_fetch=True, client_factory=lambda: fake_client
    )
    try:
        allowed_cases = [
            ("pr", "http://webservices.assembleia.pr.leg.br/api/public/normas/1"),
            ("pr", "https://api.dioe.pr.gov.br/api/v1/normas/2024/1"),
            ("es", "https://conteudo.seg.es.gov.br/APINormas/AtoNormativo/123"),
            ("se", "https://api.staging.pge.se.gov.br/minio/legison/norma-1.pdf"),
            ("icmbio", "https://www.gov.br/icmbio"),
            ("icmbio", "https://www.gov.br/icmbio/"),
            (
                "icmbio",
                "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/2024/portaria%201.pdf",
            ),
        ]
        for source, url in allowed_cases:
            _validate_portal_url(url)
            fetched = _extract_tool_result(
                await server.call_tool(
                    "live_fetch_norm",
                    {"source": source, "ref": {"document_url": url}},
                )
            )
            assert fetched["document_url"] == url
        assert len(fake_client.fetch_calls) == len(allowed_cases)

        # Non-/icmbio/ www.gov.br URLs and traversal/prefix-confusion tricks MUST be rejected
        # both by live_fetch_norm and by _validate_portal_url (redirect validator).
        blocked_gov_br = [
            "https://www.gov.br/",
            "https://www.gov.br",
            "https://www.gov.br/saude/pt-br/assuntos/normas",
            "https://www.gov.br/icmbio-evil/portaria.pdf",
            "https://www.gov.br/icmbio/../saude/secret",
            "https://www.gov.br/icmbio/%2e%2e/saude/secret",
            "https://www.gov.br/icmbio/%252e%252e/saude/secret",
            "https://www.gov.br/icmbio;../saude",
            "https://www.gov.br/icmbio/a/%5c../saude",
        ]
        before_calls = len(fake_client.fetch_calls)
        for bad_url in blocked_gov_br:
            with pytest.raises(ValueError, match="not allowed|allowed paths"):
                _validate_portal_url(bad_url)
            with pytest.raises(Exception) as exc_info:
                await server.call_tool(
                    "live_fetch_norm",
                    {"source": "icmbio", "ref": {"document_url": bad_url}},
                )
            cause = exc_info.value.__cause__ or exc_info.value
            assert isinstance(cause, ValueError) or "allowed" in str(exc_info.value)

        # Cross-source isolation: www.gov.br/icmbio is rejected for non-ICMBIO sources.
        with pytest.raises(Exception):
            await server.call_tool(
                "live_fetch_norm",
                {
                    "source": "federal",
                    "ref": {
                        "document_url": "https://www.gov.br/icmbio/pt-br/portaria.pdf"
                    },
                },
            )
        assert len(fake_client.fetch_calls) == before_calls
    finally:
        await server.aclose()


async def test_mcp_validate_ref_urls_allows_prose_metadata_and_strips_cached_url(
    tmp_path,
):
    """#10: Portuguese 'Data:' / URLs in prose metadata must not trigger false SSRF errors,
    non-URL fields must not satisfy has_url, and padded cached document_url still merges _ref_id."""

    class _ProseMetaClient(_FakeClient):
        async def search(self, source: str, **kwargs: Any) -> SearchResults:
            item = NormRef.from_raw(
                source,
                {
                    "title": "Lei nº 1/2024 - Data: 01/01/2024",
                    "year": 2024,
                    "type": "Lei",
                    "situation": "Vigente",
                    "summary": (
                        "Data: 01/01/2024 - Dispõe sobre publicação no portal "
                        "https://www.planalto.gov.br/ccivil_03/leis/l1.htm"
                    ),
                    "date": "Data: 01/01/2024",
                    "publication": "DOU https://www.in.gov.br/web/dou/-/lei-1",
                    # Leading/trailing whitespace in raw scraper output must still match stripped url.
                    "document_url": "  https://www2.camara.leg.br/legin/fed/lei/2024/lei-1.html  ",
                    "_internal_link": "https://www2.camara.leg.br/legin/fed/lei/2024/lei-1-texto.html",
                },
            )
            return SearchResults(source=source, query=Query(), items=(item,))

    fake_client = _ProseMetaClient()
    server = create_mcp_server(
        tmp_path, allow_live_fetch=True, client_factory=lambda: fake_client
    )
    try:
        refs = _extract_tool_result(
            await server.call_tool(
                "live_search_norms", {"source": "federal", "year": 2024, "limit": 1}
            )
        )
        assert len(refs) == 1

        # 1. Fetching via the returned dict (with _ref_id + prose metadata + padded raw document_url)
        #    succeeds and restores _internal_link.
        fetched = _extract_tool_result(
            await server.call_tool(
                "live_fetch_norm", {"source": "federal", "ref": refs[0]}
            )
        )
        assert fetched["title"] == refs[0]["title"]
        assert "_internal_link" in fake_client.fetch_calls[-1][1]
        assert fake_client.fetch_calls[-1][1]["document_url"] == (
            "https://www2.camara.leg.br/legin/fed/lei/2024/lei-1.html"
        )

        # 2. Fetching by bare handle {"_ref_id": ...} also succeeds with prose metadata & padded URL.
        fetched_by_id = _extract_tool_result(
            await server.call_tool(
                "live_fetch_norm",
                {"source": "federal", "ref": {"_ref_id": refs[0]["_ref_id"]}},
            )
        )
        assert fetched_by_id["document_url"] == (
            "https://www2.camara.leg.br/legin/fed/lei/2024/lei-1.html"
        )

        # 3. Direct ref with Portuguese "Data:" and prose URL in summary/unknown text field succeeds.
        direct_ref = {
            "document_url": "https://www2.camara.leg.br/legin/fed/lei/2024/lei-2.html",
            "title": "Lei nº 2/2024",
            "summary": "Data: 15/03/2024 - Ver https://www.planalto.gov.br/ccivil_03/",
            "notes": "Data: 15/03/2024 nota livre com https://example.org/info",
        }
        fetched_direct = _extract_tool_result(
            await server.call_tool(
                "live_fetch_norm", {"source": "federal", "ref": direct_ref}
            )
        )
        assert fetched_direct["document_url"] == direct_ref["document_url"]

        # 4. Non-URL fields must NOT satisfy has_url when document_url is missing.
        before = len(fake_client.fetch_calls)
        for missing_url_ref in (
            {"summary": "https://www2.camara.leg.br/legin/fed/lei/2024/lei-1.html"},
            {
                "custom_field": "https://www2.camara.leg.br/legin/fed/lei/2024/lei-1.html"
            },
        ):
            with pytest.raises(Exception) as exc_info:
                await server.call_tool(
                    "live_fetch_norm", {"source": "federal", "ref": missing_url_ref}
                )
            cause = exc_info.value.__cause__ or exc_info.value
            assert isinstance(cause, ValueError) and "document_url" in str(cause)

        # 5. Standalone SSRF URL in an unknown non-URL field (no whitespace) is still rejected.
        for ssrf_ref in (
            {
                "document_url": "https://www2.camara.leg.br/legin/fed/lei/2024/lei-1.html",
                "custom_field": "http://169.254.169.254/latest/meta-data/",
            },
            {
                "document_url": "https://www2.camara.leg.br/legin/fed/lei/2024/lei-1.html",
                "custom_field": "file:///etc/passwd",
            },
        ):
            with pytest.raises(Exception):
                await server.call_tool(
                    "live_fetch_norm", {"source": "federal", "ref": ssrf_ref}
                )
        assert len(fake_client.fetch_calls) == before
    finally:
        await server.aclose()


async def test_mcp_lifespan_supports_sequential_and_concurrent_sessions(
    tmp_path, monkeypatch
):
    """#11: Refcounted _lifespan + lazy _get_index() survives mcp 1.x multi-session lifespans."""
    from legisbr import mcp_server as mcp_mod

    await _build_archive(tmp_path)
    created_indexes: list[Any] = []
    real_async_index = mcp_mod.AsyncArchiveIndex

    def spy_index(*args: Any, **kwargs: Any) -> Any:
        idx = real_async_index(*args, **kwargs)
        created_indexes.append(idx)
        return idx

    monkeypatch.setattr(mcp_mod, "AsyncArchiveIndex", spy_index)

    fake_clients: list[_FakeClient] = []

    def make_client() -> _FakeClient:
        c = _FakeClient()
        fake_clients.append(c)
        return c

    server = create_mcp_server(
        tmp_path, allow_live_fetch=True, client_factory=make_client
    )
    lifespan_fn = (
        getattr(server, "_lifespan", None)
        or getattr(getattr(server, "settings", None), "lifespan", None)
        or getattr(getattr(server, "_lowlevel_server", None), "lifespan", None)
        or getattr(getattr(server, "_mcp_server", None), "lifespan", None)
    )
    assert lifespan_fn is not None

    # 1. Sequential sessions (mcp 1.x session 1 closes, then session 2 opens):
    async with lifespan_fn(server):
        s1 = _extract_tool_result(await server.call_tool("list_sources", {}))
        assert len(s1) == 30
        _extract_tool_result(
            await server.call_tool(
                "live_search_norms", {"source": "federal", "year": 2024, "limit": 1}
            )
        )
    assert created_indexes[0]._index._closed is True
    assert fake_clients[0].exit_count == 1

    # Session 2 lazily recreates AsyncArchiveIndex & live client cleanly.
    async with lifespan_fn(server):
        s2 = _extract_tool_result(await server.call_tool("list_sources", {}))
        assert len(s2) == 30
        hits = _extract_tool_result(
            await server.call_tool("search_legislation", {"query": "constituicao"})
        )
        assert len(hits) == 1
        doc = _extract_tool_result(
            await server.call_tool(
                "get_legislation", {"source": "ac", "doc_id": hits[0]["id"]}
            )
        )
        assert doc is not None
    assert len(created_indexes) == 2
    assert created_indexes[1]._index._closed is True

    # 2. Overlapping concurrent sessions: Session 1 exit must NOT close resources while Session 2 is active.
    cm1 = lifespan_fn(server)
    cm2 = lifespan_fn(server)
    await cm1.__aenter__()
    await cm2.__aenter__()
    _extract_tool_result(await server.call_tool("list_sources", {}))
    _extract_tool_result(
        await server.call_tool(
            "live_search_norms", {"source": "federal", "year": 2024, "limit": 1}
        )
    )
    idx_active = created_indexes[-1]
    client_active = fake_clients[-1]
    # Session 1 disconnects while Session 2 is still running:
    await cm1.__aexit__(None, None, None)
    assert idx_active._index._closed is False
    assert client_active.exit_count == 0
    hits_during = _extract_tool_result(
        await server.call_tool("search_legislation", {"query": "hidricos"})
    )
    assert len(hits_during) == 1
    # Session 2 disconnects -> refcount drops to 0 -> both close cleanly.
    await cm2.__aexit__(None, None, None)
    assert idx_active._index._closed is True
    assert client_active.exit_count == 1


async def test_mcp_create_and_run_accept_explicit_databases_mapping(
    tmp_path, monkeypatch
):
    """#29: create_mcp_server / run_mcp_server support multi-root databases mapping."""
    from legisbr import mcp_server as mod

    state_root = tmp_path / "states"
    env_root = tmp_path / "env"
    async with Store(
        state_root / "ACRE" / "documents.db", fts=True, source="ACRE"
    ) as s:
        await s.save(
            _make_doc(
                year=2024,
                title="Lei Estadual do Acre",
                document_url="https://legis.ac.gov.br/1",
                text_markdown=(
                    "Art. 1º Protege a floresta amazônica acreana e os recursos "
                    "naturais estaduais."
                ),
            )
        )
    async with Store(
        env_root / "CONAMA" / "documents.db", fts=True, source="CONAMA"
    ) as c:
        await c.save(
            _make_doc(
                year=2024,
                title="Resolução CONAMA",
                document_url="https://conama.mma.gov.br/1",
                text_markdown=(
                    "Art. 1º Dispõe sobre licenciamento ambiental federal e "
                    "proteção dos biomas."
                ),
            )
        )

    databases = {
        "ACRE": state_root / "ACRE" / "documents.db",
        "CONAMA": env_root / "CONAMA" / "documents.db",
    }
    server = create_mcp_server(databases=databases)
    try:
        sources = _extract_tool_result(await server.call_tool("list_sources", {}))
        by_code = {item["code"]: item for item in sources}
        assert by_code["ac"]["archived_documents"] == 1
        assert by_code["conama"]["archived_documents"] == 1
        hits = _extract_tool_result(
            await server.call_tool("search_legislation", {"query": "licenciamento"})
        )
        assert len(hits) == 1 and hits[0]["source"] == "CONAMA"
    finally:
        await server.aclose()

    captured: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    class _DummyServer:
        def run(self, transport: str = "stdio", **kwargs: Any) -> None:
            return None

    def spy_create(*args: Any, **kwargs: Any) -> _DummyServer:
        captured.append((args, kwargs))
        return _DummyServer()

    monkeypatch.setattr(mod, "_load_mcp_server_class", lambda: (_DummyServer, 2))
    monkeypatch.setattr(mod, "create_mcp_server", spy_create)
    run_mcp_server(None, databases=databases, transport="stdio")
    assert len(captured) == 1
    assert captured[0][0] == (None,)
    assert captured[0][1]["databases"] == databases


async def test_mcp_default_client_factory_configures_max_response_bytes():
    from unittest.mock import AsyncMock, MagicMock

    from legisbr.core.http import ResponseTooLargeError
    from legisbr.mcp_server import _default_client_factory
    from legisbr.registry import get_spec

    expected_cap = 100 * 1024 * 1024
    async with _default_client_factory() as client:
        assert client.max_response_bytes == expected_cap
        http = client._get_http_client(get_spec("federal"))
        assert http.max_response_bytes == expected_cap

        oversized_resp = MagicMock()
        oversized_resp.status = 200
        oversized_resp.reason = "OK"
        oversized_resp.url = "https://www2.camara.leg.br/legin/fed/lei/2024/huge.pdf"
        oversized_resp.headers = {
            "Content-Type": "application/pdf",
            "Content-Length": str(expected_cap + 1),
        }
        oversized_resp.content = None
        oversized_resp.close = MagicMock()
        oversized_resp.read = AsyncMock(
            side_effect=AssertionError("Oversized response body must not be read")
        )

        class _RespCM:
            async def __aenter__(self):
                return oversized_resp

            async def __aexit__(self, *exc):
                return None

        fake_session = MagicMock()
        fake_session.closed = False
        fake_session.close = AsyncMock()
        fake_session.request = MagicMock(return_value=_RespCM())
        http._default_session = fake_session

        with pytest.raises(ResponseTooLargeError, match="exceeds limit"):
            await http.request("https://www2.camara.leg.br/legin/fed/lei/2024/huge.pdf")
        oversized_resp.close.assert_called_once()


def test_run_mcp_server_normalizes_loopback_host_preserving_dns_rebinding_protection(
    monkeypatch, tmp_path, caplog
):
    """#9: Uppercase/padded loopback hosts normalize before warning check & mcp 1.x/2.x bind."""
    import logging

    from legisbr import mcp_server as mod

    run_calls: list[tuple[str, dict[str, Any]]] = []
    create_calls: list[dict[str, Any]] = []

    class _DummyServer:
        def run(self, transport: str = "stdio", **kwargs: Any) -> None:
            run_calls.append((transport, kwargs))

    # mcp 2.x path: normalized host passed to server.run().
    with monkeypatch.context() as mp:
        mp.setattr(mod, "_load_mcp_server_class", lambda: (_DummyServer, 2))
        mp.setattr(mod, "create_mcp_server", lambda *a, **kw: _DummyServer())

        with caplog.at_level(logging.WARNING, logger="legisbr.mcp_server"):
            run_mcp_server(
                tmp_path,
                transport="streamable-http",
                host=" LOCALHOST ",
                port=8080,
            )
            run_mcp_server(
                tmp_path,
                transport="streamable-http",
                host=" 127.0.0.1 ",
                port=8081,
            )

    assert run_calls == [
        ("streamable-http", {"host": "localhost", "port": 8080}),
        ("streamable-http", {"host": "127.0.0.1", "port": 8081}),
    ]
    assert not caplog.records

    # mcp 1.x path: normalized host passed via server_kwargs to FastMCP.__init__().
    run_calls_v1: list[tuple[str, dict[str, Any]]] = []

    class _DummyServerV1:
        def run(self, transport: str = "stdio", **kwargs: Any) -> None:
            run_calls_v1.append((transport, kwargs))

    def _capture_create(*_a: Any, **kw: Any) -> _DummyServerV1:
        create_calls.append(kw)
        return _DummyServerV1()

    with monkeypatch.context() as mp:
        mp.setattr(mod, "_load_mcp_server_class", lambda: (_DummyServerV1, 1))
        mp.setattr(mod, "create_mcp_server", _capture_create)

        with caplog.at_level(logging.WARNING, logger="legisbr.mcp_server"):
            run_mcp_server(
                tmp_path,
                transport="streamable-http",
                host=" LOCALHOST ",
                port=8080,
            )
            run_mcp_server(
                tmp_path,
                transport="streamable-http",
                host=" 127.0.0.1 ",
                port=8081,
            )

    assert [c["server_kwargs"] for c in create_calls] == [
        {"host": "localhost", "port": 8080},
        {"host": "127.0.0.1", "port": 8081},
    ]
    assert run_calls_v1 == [("streamable-http", {}), ("streamable-http", {})]
    assert not caplog.records

    # Verify normalized host works with the real installed mcp package (2.x MCPServer or 1.x FastMCP).
    _, real_major = mod._load_mcp_server_class()
    if real_major >= 2:
        real_server = create_mcp_server(tmp_path)
        if hasattr(real_server, "streamable_http_app"):
            real_server.streamable_http_app(host=run_calls[0][1]["host"])
            sec = real_server._lowlevel_server._session_manager.security_settings
            assert sec is not None and sec.enable_dns_rebinding_protection is True
    else:
        real_server = create_mcp_server(
            tmp_path, server_kwargs={"host": "localhost", "port": 8080}
        )
        assert real_server.settings.host == "localhost"
        assert real_server.settings.port == 8080
        if hasattr(real_server, "streamable_http_app"):
            real_server.streamable_http_app()
        sec = getattr(real_server.settings, "transport_security", None)
        if sec is not None:
            assert sec.enable_dns_rebinding_protection is True


async def test_mcp_default_client_factory_enforces_per_source_redirect_isolation():
    """#28: Outbound HTTP redirects/secondary fetches stay isolated to the active source's domains."""
    from unittest.mock import AsyncMock, MagicMock

    from legisbr.mcp_server import _default_client_factory
    from legisbr.registry import get_spec

    async with _default_client_factory() as client:
        fed_http = client._get_http_client(get_spec("federal"))
        icmbio_http = client._get_http_client(get_spec("icmbio"))

        # Federal HttpClient rejects cross-source redirects to SP, ICMBio, and PowerBI.
        for cross_target in (
            "https://www.al.sp.gov.br/norma/1",
            "https://www.gov.br/icmbio/pt-br/portaria.pdf",
            "https://app.powerbi.com/view?r=abc",
        ):
            redirect_resp = MagicMock()
            redirect_resp.status = 302
            redirect_resp.reason = "Found"
            redirect_resp.url = "https://www2.camara.leg.br/redirect"
            redirect_resp.headers = {"Location": cross_target}

            class _RedirectCM:
                def __init__(self, resp):
                    self._resp = resp

                async def __aenter__(self):
                    return self._resp

                async def __aexit__(self, *exc):
                    return None

            fake_session = MagicMock()
            fake_session.closed = False
            fake_session.close = AsyncMock()
            fake_session.request = MagicMock(return_value=_RedirectCM(redirect_resp))
            fed_http._default_session = fake_session

            with pytest.raises(
                ValueError, match="not an allowed official portal domain"
            ):
                await fed_http.request("https://www2.camara.leg.br/redirect")
            assert fake_session.request.call_count == 1

        # ICMBio HttpClient allows /icmbio on www.gov.br but rejects camara.leg.br.
        assert icmbio_http.url_validator is not None
        icmbio_http.url_validator("https://www.gov.br/icmbio/pt-br/portaria.pdf")
        with pytest.raises(ValueError, match="not an allowed official portal domain"):
            icmbio_http.url_validator("https://www2.camara.leg.br/legin/1")


async def test_mcp_ref_id_no_payload_pollution_blank_doc_url_and_cache_clear_on_close(
    tmp_path,
):
    """#29 + nice-to-have: _ref_id uses clean cached_raw, blank/missing document_url handled, aclose clears ref_cache."""
    fake_client = _FakeClient()
    server = create_mcp_server(
        tmp_path, allow_live_fetch=True, client_factory=lambda: fake_client
    )
    try:
        refs = _extract_tool_result(
            await server.call_tool(
                "live_search_norms", {"source": "federal", "year": 2024, "limit": 1}
            )
        )
        assert len(refs) == 1

        # 1. Echoing full live_search_norms dict uses clean cached_raw (no source/url/number=None pollution).
        await server.call_tool("live_fetch_norm", {"source": "federal", "ref": refs[0]})
        sent_echoed = fake_client.fetch_calls[-1][1]
        assert "source" not in sent_echoed
        assert "url" not in sent_echoed
        assert "number" not in sent_echoed
        assert "_internal_link" in sent_echoed

        # 2. Tampered _pdf_link alongside valid _ref_id is STILL rejected before using cache.
        before = len(fake_client.fetch_calls)
        with pytest.raises(Exception):
            await server.call_tool(
                "live_fetch_norm",
                {
                    "source": "federal",
                    "ref": {
                        "_ref_id": refs[0]["_ref_id"],
                        "_pdf_link": "http://169.254.169.254/secret.pdf",
                    },
                },
            )
        assert len(fake_client.fetch_calls) == before

        # 3. Blank document_url alongside valid url copies url -> document_url (both with & without _ref_id).
        await server.call_tool(
            "live_fetch_norm",
            {
                "source": "federal",
                "ref": {
                    "_ref_id": refs[0]["_ref_id"],
                    "document_url": "",
                    "url": refs[0]["url"],
                },
            },
        )
        assert fake_client.fetch_calls[-1][1]["document_url"] == refs[0]["url"]

        direct_url = "https://www2.camara.leg.br/legin/fed/lei/2024/lei-77.html"
        await server.call_tool(
            "live_fetch_norm",
            {
                "source": "federal",
                "ref": {"document_url": "", "url": direct_url},
            },
        )
        assert fake_client.fetch_calls[-1][1]["document_url"] == direct_url

        # 4. Arbitrary *_url key without document_url/url is rejected.
        before = len(fake_client.fetch_calls)
        with pytest.raises(Exception) as exc_info:
            await server.call_tool(
                "live_fetch_norm",
                {
                    "source": "federal",
                    "ref": {"other_url": direct_url},
                },
            )
        cause = exc_info.value.__cause__ or exc_info.value
        assert isinstance(cause, ValueError) and "document_url" in str(cause)
        assert len(fake_client.fetch_calls) == before

        # 5. aclose() clears ref_cache so old handles fail in subsequent sessions.
        saved_token = refs[0]["_ref_id"]
        await server.aclose()
        with pytest.raises(Exception) as exc_info:
            await server.call_tool(
                "live_fetch_norm",
                {"source": "federal", "ref": {"_ref_id": saved_token}},
            )
        cause = exc_info.value.__cause__ or exc_info.value
        assert "Unknown or expired ref handle" in str(cause)
    finally:
        await server.aclose()
