"""Regression tests for the Sergipe LegisOn API scraper, built from trimmed live responses."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlsplit

import pytest
from conftest import make_scraper
from parser_assertions import ScraperClassTests

from legisbr.core.document import Document
from legisbr.core.http import Response
from legisbr.core.scraper import DEFAULT_VALID_SITUATION
from legisbr.scrapers.states.se import (
    API_URL,
    INVALID_SITUATIONS,
    SITUATIONS,
    TYPES,
    VALID_SITUATIONS,
    SergipeLegsonScraper,
)

FIXTURES = Path(__file__).parents[2] / "fixtures" / "sergipe"
PDF_TEXT = "LEI COMPLEMENTAR Nº 222\n\nArt. 1º Fica alterado o § 4º do art. 17 da Lei Complementar nº 204."
FOOTER = (
    "\n\nEste texto não substitui o publicado no Diário Oficial do Estado\n\n5\n\n"
    "Extraído do Portal de Legislação do Governo de Sergipe - LegisOn https://legislacao.se.gov.br/\n"
)


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _response(payload: object, pagination: dict | None = None) -> Response:
    headers = {"Content-Type": "application/json"}
    if pagination is not None:
        headers["x-pagination"] = json.dumps(pagination)
    return Response(
        "https://api.legislacao.se.gov.br/api/v1/public/acts",
        200,
        headers,
        json.dumps(payload).encode(),
    )


def _listing_page(page: int, total_pages: int) -> Response:
    payload = _load("acts_lei_ordinaria_2012_p1.json")
    for act in payload["data"]:
        act["id"] += page * 1000
    return _response(payload, {"page": page, "totalPages": total_pages})


class TestConstants:
    def test_types_are_api_ids(self):
        assert TYPES == {
            "Lei Ordinária": 3,
            "Lei Complementar": 2,
            "Decreto": 4,
            "Emenda Constitucional": 8,
        }

    def test_situations(self):
        assert VALID_SITUATIONS == {1: "Em Vigor"}
        assert INVALID_SITUATIONS == {2: "Revogado", 3: "Declarado Inconstitucional"}
        assert SITUATIONS == VALID_SITUATIONS | INVALID_SITUATIONS


class TestClassAttributes(ScraperClassTests):
    SCRAPER_CLS = SergipeLegsonScraper
    STATE_NAME = "Sergipe"


class TestListType:
    async def test_paginates_and_builds_refs(self):
        scraper = make_scraper(SergipeLegsonScraper)

        async def request(url: str) -> Response:
            return _listing_page(int(parse_qs(urlsplit(url).query)["Page"][0]), 3)

        scraper.http.request = AsyncMock(side_effect=request)
        refs = [ref async for ref in scraper.list_type(2012, "Lei Ordinária", 3)]

        queries = [
            parse_qs(urlsplit(c.args[0]).query)
            for c in scraper.http.request.await_args_list
        ]
        assert sorted(q["Page"][0] for q in queries) == ["1", "2", "3"]
        assert all(
            q["Year"] == ["2012"] and q["TypeAct"] == ["3"] and q["Quantity"] == ["50"]
            for q in queries
        )
        assert len(refs) == 6
        assert refs[0] == {
            "year": 2012,
            "type": "Lei Ordinária",
            "title": "Lei Ordinária 7495 de 2012",
            "summary": "Reconhece de Utilidade Pública Estadual a ASSOCIAÇÃO COMUNITÁRIA BOM JESUS DOS NAVEGANTES, com sede e foro na Cidade de Barra dos Coqueiros - SE.",
            "number": "7495",
            "date": "2012-12-18",
            "publication_date": "2012-12-28",
            "document_url": f"{API_URL}/9364/act",
        }

    async def test_empty_type_yields_nothing(self):
        scraper = make_scraper(SergipeLegsonScraper)
        payload = {"success": True, "statusCode": 200, "data": []}
        scraper.http.request = AsyncMock(
            return_value=_response(payload, {"totalItens": 0, "totalPages": 0})
        )
        assert [
            ref async for ref in scraper.list_type(2012, "Emenda Constitucional", 8)
        ] == []
        assert scraper.http.request.await_count == 1

    @pytest.mark.parametrize(
        ("payload", "pagination"),
        [
            ({"success": True, "data": []}, None),
            ({"success": False, "statusCode": 500, "data": None}, {"totalPages": 0}),
            ({"success": True, "data": {"id": 1}}, {"totalPages": 1}),
            ([], {"totalPages": 1}),
        ],
    )
    async def test_malformed_listing_raises(self, payload, pagination):
        scraper = make_scraper(SergipeLegsonScraper)
        scraper.http.request = AsyncMock(return_value=_response(payload, pagination))
        with pytest.raises(ValueError, match="Malformed Sergipe listing"):
            [ref async for ref in scraper.list_type(2012, "Lei Ordinária", 3)]


def _ref(act_id: int) -> dict:
    return {
        "year": 2012,
        "type": "Lei Complementar",
        "title": "Lei Complementar 222 de 2012",
        "summary": "listing summary",
        "number": "222",
        "date": "2012-05-31",
        "publication_date": "2012-06-01",
        "document_url": f"{API_URL}/{act_id}/act",
    }


class TestFetch:
    async def test_prefers_consolidated_pdf_and_keeps_stable_url(self):
        act = _load("act_263.json")
        scraper = make_scraper(
            SergipeLegsonScraper,
            download=AsyncMock(return_value=(PDF_TEXT + FOOTER, b"%PDF-1.4", ".pdf")),
        )
        scraper.http.request = AsyncMock(return_value=_response(act))

        doc = await scraper.fetch(_ref(263))

        scraper.http.request.assert_awaited_once_with(
            f"{API_URL}/263/act", ok_statuses=(500,)
        )
        scraper.download.assert_awaited_once_with(
            act["data"]["arquivoAtualizadoPdf"]["caminho"]
        )
        assert isinstance(doc, Document)
        assert doc.document_url == f"{API_URL}/263/act"
        assert doc.situation == "Em Vigor"
        assert doc.summary.startswith(
            "Altera o § 4º do art. 17 da Lei Complementar nº 204"
        )
        assert doc.text_markdown == PDF_TEXT
        assert (doc.raw, doc.raw_ext) == (b"%PDF-1.4", ".pdf")
        assert doc.model_dump()["number"] == "222"

    async def test_falls_back_to_original_pdf(self):
        act = _load("act_460.json")
        act["data"]["idSituacao"] = None
        scraper = make_scraper(
            SergipeLegsonScraper,
            download=AsyncMock(return_value=(PDF_TEXT, b"%PDF-1.3", ".pdf")),
        )
        scraper.http.request = AsyncMock(return_value=_response(act))

        doc = await scraper.fetch(_ref(460))

        scraper.download.assert_awaited_once_with(act["data"]["arquivo"]["caminho"])
        assert doc.situation == DEFAULT_VALID_SITUATION

    async def test_revoked_situation(self):
        act = _load("act_460.json")
        act["data"]["idSituacao"] = 2
        scraper = make_scraper(
            SergipeLegsonScraper,
            download=AsyncMock(return_value=(PDF_TEXT, b"%PDF-1.3", ".pdf")),
        )
        scraper.http.request = AsyncMock(return_value=_response(act))
        assert (await scraper.fetch(_ref(460))).situation == "Revogado"

    async def test_act_without_file_raises(self):
        act = _load("act_460.json")
        act["data"]["arquivo"] = None
        scraper = make_scraper(SergipeLegsonScraper)
        scraper.http.request = AsyncMock(return_value=_response(act))
        with pytest.raises(ValueError, match="no PDF"):
            await scraper.fetch(_ref(460))

    async def test_list_type_handles_none_act_date(self):
        scraper = make_scraper(SergipeLegsonScraper)
        payload = _load("acts_lei_ordinaria_2012_p1.json")
        payload["data"][0]["actDate"] = None
        scraper.http.request = AsyncMock(
            return_value=_response(payload, {"page": 1, "totalPages": 1})
        )
        refs = [ref async for ref in scraper.list_type(2012, "Lei Ordinária", 3)]
        assert refs[0]["date"] == ""

    async def test_fetch_guards_unknown_situation_missing_summary_act_and_caminho(self):
        act = _load("act_460.json")
        act["data"]["idSituacao"] = 99
        act["data"]["ementa"] = None
        scraper = make_scraper(
            SergipeLegsonScraper,
            download=AsyncMock(return_value=(PDF_TEXT, b"%PDF-1.3", ".pdf")),
        )
        scraper.http.request = AsyncMock(return_value=_response(act))
        ref_no_summary = {k: v for k, v in _ref(460).items() if k != "summary"}
        doc = await scraper.fetch(ref_no_summary)
        assert doc.situation == DEFAULT_VALID_SITUATION
        assert doc.summary == ""

        # Missing act data raises ValueError.
        scraper.http.request = AsyncMock(return_value=_response({"data": None}))
        with pytest.raises(ValueError, match="Malformed Sergipe act"):
            await scraper.fetch(_ref(460))

        # File object without caminho raises ValueError.
        act_no_caminho = _load("act_460.json")
        act_no_caminho["data"]["arquivoAtualizadoPdf"] = None
        act_no_caminho["data"]["arquivo"] = {"caminho": ""}
        scraper.http.request = AsyncMock(return_value=_response(act_no_caminho))
        with pytest.raises(ValueError, match="no PDF"):
            await scraper.fetch(_ref(460))

    async def test_minio_object_not_found_500_fails_immediately_without_retries(self):
        from legisbr.core.http import HttpClient, HttpError
        from legisbr.core.store import Store

        class _FakeResp:
            def __init__(self, url: str, status: int, body: bytes) -> None:
                self.url = url
                self.status = status
                self.reason = "Internal Server Error"
                self.headers = {"Content-Type": "text/plain"}
                self._body = body

            async def __aenter__(self) -> _FakeResp:
                return self

            async def __aexit__(self, *args: object) -> None:
                return None

            async def read(self) -> bytes:
                return self._body

        class _FakeSession:
            def __init__(self, responses: list[tuple[int, bytes]]) -> None:
                self.responses = responses
                self.calls = 0

            def request(self, _method: str, url: str, **_kwargs: object) -> _FakeResp:
                idx = min(self.calls, len(self.responses) - 1)
                self.calls += 1
                status, body = self.responses[idx]
                return _FakeResp(url, status, body)

        http = HttpClient(rps=1000, max_retries=3)
        session = _FakeSession(
            [
                (
                    500,
                    b'{"error":"Minio.Exceptions.ObjectNotFoundException: Object does not exist"}',
                )
            ]
        )
        http._ensure_session = AsyncMock(return_value=session)
        scraper = SergipeLegsonScraper(
            store=Store(":memory:"), http=http, years=range(2012, 2013)
        )
        with pytest.raises(ValueError, match="Sergipe act PDF missing in MinIO"):
            await scraper.fetch(_ref(999))
        assert session.calls == 1
        assert http.stats["requests"] == 1
        assert http.stats["retries"] == 0

        # Transient non-MinIO 500 re-issues without ok_statuses=(500,) and recovers via HttpClient retries.
        act_bytes = json.dumps(_load("act_263.json")).encode()
        http_recover = HttpClient(rps=1000, max_retries=3)
        http_recover._retry_wait = lambda _rs: 0.0
        session_recover = _FakeSession(
            [
                (500, b"Database timeout"),
                (500, b"Database timeout"),
                (200, act_bytes),
            ]
        )
        http_recover._ensure_session = AsyncMock(return_value=session_recover)
        scraper_recover = SergipeLegsonScraper(
            store=Store(":memory:"), http=http_recover, years=range(2012, 2013)
        )
        scraper_recover.download = AsyncMock(
            return_value=(PDF_TEXT, b"%PDF-1.4", ".pdf")
        )
        recovered = await scraper_recover.fetch(_ref(263))
        assert isinstance(recovered, Document)
        assert recovered.document_url == f"{API_URL}/263/act"
        assert session_recover.calls == 3
        assert http_recover.stats["requests"] == 3
        assert http_recover.stats["retries"] == 1

        # Persistent non-MinIO 500 exhausts full HttpClient retries and raises HttpError.
        http2 = HttpClient(rps=1000, max_retries=3)
        http2._retry_wait = lambda _rs: 0.0
        session2 = _FakeSession([(500, b"Database timeout")])
        http2._ensure_session = AsyncMock(return_value=session2)
        scraper2 = SergipeLegsonScraper(
            store=Store(":memory:"), http=http2, years=range(2012, 2013)
        )
        with pytest.raises(HttpError) as exc_info:
            await scraper2.fetch(_ref(998))
        assert exc_info.value.status == 500
        assert session2.calls == 4
        assert http2.stats["requests"] == 4
        assert http2.stats["retries"] == 2

    async def test_minio_download_concurrency_capped_at_6_under_16_workers(self):
        import asyncio

        from legisbr.core.http import HttpClient
        from legisbr.core.store import Store

        act = _load("act_263.json")
        http = HttpClient(rps=1000, max_retries=1)
        api_active = 0
        max_api_active = 0
        minio_active = 0
        max_minio_active = 0

        async def fake_request(url: str, **_kwargs: object) -> Response:
            nonlocal api_active, max_api_active
            if "/acts?" in url:
                q = parse_qs(urlsplit(url).query)
                if q["TypeAct"] != ["2"]:
                    return _response(
                        {"success": True, "statusCode": 200, "data": []},
                        {"page": 1, "totalPages": 0},
                    )
                data = [
                    {
                        "id": 1000 + i,
                        "number": str(i),
                        "summary": f"Lei {i}",
                        "actDate": "2012-05-31T00:00:00",
                        "publicationDate": "2012-06-01T00:00:00",
                    }
                    for i in range(1, 25)
                ]
                return _response(
                    {"success": True, "statusCode": 200, "data": data},
                    {"page": 1, "totalPages": 1},
                )
            api_active += 1
            max_api_active = max(max_api_active, api_active)
            try:
                await asyncio.sleep(0.01)
                return _response(act)
            finally:
                api_active -= 1

        async def fake_download(_url: str) -> tuple[str, bytes, str]:
            nonlocal minio_active, max_minio_active
            minio_active += 1
            max_minio_active = max(max_minio_active, minio_active)
            try:
                await asyncio.sleep(0.03)
                return (PDF_TEXT, b"%PDF-1.4", ".pdf")
            finally:
                minio_active -= 1

        http.request = AsyncMock(side_effect=fake_request)
        scraper = SergipeLegsonScraper(
            store=Store(":memory:", save_raw=False),
            http=http,
            years=range(2012, 2013),
            workers=16,
        )
        scraper.download = AsyncMock(side_effect=fake_download)

        async with scraper:
            result = await scraper.run()

        assert result.docs == 24
        assert result.errors == 0
        assert max_minio_active == 6
        assert max_api_active > 6


class TestSearchRefs:
    def test_declares_native_year_type_number_capabilities(self):
        from legisbr.core.query import SearchCapabilities

        assert "capabilities" in SergipeLegsonScraper.__dict__
        assert SergipeLegsonScraper.capabilities == SearchCapabilities(
            native_year=True, native_type=True, native_number=True
        )

    async def test_search_refs_with_number_and_type_uses_act_details(self):
        from legisbr.core.query import Query

        act = _load("act_263.json")
        scraper = make_scraper(SergipeLegsonScraper)
        scraper.http.request = AsyncMock(return_value=_response(act))

        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2012, type="Lei Complementar", number="222"),
                strict_native=True,
            )
        ]

        assert len(refs) == 1
        assert refs[0]["document_url"] == f"{API_URL}/263/act"
        assert refs[0]["number"] == "222"
        assert refs[0]["year"] == 2012
        assert refs[0]["type"] == "Lei Complementar"
        assert refs[0]["situation"] == "Em Vigor"
        scraper.http.request.assert_awaited_once_with(
            f"{API_URL}/act/details?Number=222&ActTypeId=2",
            ok_statuses=(404,),
        )

    async def test_search_refs_with_number_only_probes_types_and_handles_404(self):
        from legisbr.core.query import Query

        act = _load("act_263.json")
        not_found = Response(
            f"{API_URL}/act/details",
            404,
            {"Content-Type": "application/json"},
            json.dumps(
                {
                    "success": False,
                    "statusCode": 404,
                    "data": None,
                    "message": "Ato não encontrado",
                }
            ).encode(),
        )

        async def request(url: str, **_kwargs: object) -> Response:
            if "ActTypeId=2" in url:
                return _response(act)
            return not_found

        scraper = make_scraper(SergipeLegsonScraper)
        scraper.http.request = AsyncMock(side_effect=request)

        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(number="222/2012"), strict_native=True
            )
        ]
        assert len(refs) == 1
        assert refs[0]["document_url"] == f"{API_URL}/263/act"
        called_urls = [c.args[0] for c in scraper.http.request.await_args_list]
        assert all("/act/details?Number=222&ActTypeId=" in u for u in called_urls)
        assert len(called_urls) == len(TYPES)

    async def test_search_refs_without_number_falls_back_to_super_and_strict_native(
        self,
    ):
        from legisbr.core.query import Query, UnsupportedQueryError

        scraper = make_scraper(SergipeLegsonScraper)
        with pytest.raises(UnsupportedQueryError):
            [
                ref
                async for ref in scraper.search_refs(
                    Query(years=2012, text="tributo"), strict_native=True
                )
            ]

        assert [
            ref
            async for ref in scraper.search_refs(
                Query(number="222", type="TipoInexistente"), strict_native=True
            )
        ] == []
        scraper.http.request.assert_not_awaited()

        scraper.http.request = AsyncMock(return_value=_listing_page(1, 1))
        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2012, type="Lei Ordinária"), strict_native=True
            )
        ]
        assert len(refs) == 2
        assert "/acts?" in scraper.http.request.await_args.args[0]

    async def test_search_refs_early_break_cancels_in_flight_paginate_tasks(self):
        import asyncio
        from contextlib import aclosing

        from legisbr.core.query import Query

        scraper = make_scraper(SergipeLegsonScraper, workers=4)
        page2_started = asyncio.Event()
        page2_cancelled = False

        async def fake_request(url: str, **_kwargs: object) -> Response:
            nonlocal page2_cancelled
            page = int(parse_qs(urlsplit(url).query)["Page"][0])
            if page == 1:
                return _listing_page(1, 5)
            if page == 2:
                page2_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                if page == 2:
                    page2_cancelled = True
                raise

        scraper.http.request = AsyncMock(side_effect=fake_request)
        async with aclosing(
            scraper.search_refs(
                Query(years=2012, type="Lei Ordinária", limit=None),
                strict_native=True,
            )
        ) as stream:
            first = await anext(stream)
            assert first["year"] == 2012
            await asyncio.wait_for(page2_started.wait(), timeout=2.0)

        assert page2_cancelled is True


class TestCleanLegisonMarkdown:
    def test_removes_portal_footer_and_disclaimer(self):
        scraper = make_scraper(SergipeLegsonScraper)
        result = scraper._clean_legison_markdown(PDF_TEXT + FOOTER)
        assert "LegisOn" not in result and "não substitui" not in result
        assert result == PDF_TEXT

    @pytest.mark.parametrize(
        "footer",
        [
            "Extraído do Portal de Legislação do Governo de Sergipe - LegisOn https://legislacao.se.gov.b",
            "Extraído do Portal de Legislação do Governo de Sergipe - LegisOn ",
        ],
    )
    def test_removes_truncated_portal_footer(self, footer):
        scraper = make_scraper(SergipeLegsonScraper)
        assert (
            scraper._clean_legison_markdown(f"{PDF_TEXT}\n\n{footer}\n\nArt. 4º")
            == f"{PDF_TEXT}\n\nArt. 4º"
        )

    def test_collapses_multiple_newlines(self):
        scraper = make_scraper(SergipeLegsonScraper)
        assert (
            scraper._clean_legison_markdown("Linha 1.\n\n\n\n\nLinha 2.")
            == "Linha 1.\n\nLinha 2."
        )


@pytest.mark.integration
async def test_live_listing_and_fetch(integration_scraper_factory):
    async with integration_scraper_factory(SergipeLegsonScraper, year=2012) as scraper:
        refs = [ref async for ref in scraper.list_type(2012, "Lei Complementar", 2)]
        assert len(refs) == 8
        doc = await scraper.fetch(refs[0])
        assert isinstance(doc, Document) and doc.raw_ext == ".pdf"
        assert doc.document_url == refs[0]["document_url"]
