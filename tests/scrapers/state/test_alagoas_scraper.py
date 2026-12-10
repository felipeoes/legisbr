"Parser and metadata regression tests for alagoas_scraper."

from __future__ import annotations

import base64
import io
import zipfile
from unittest.mock import AsyncMock, MagicMock

import pytest
from conftest import make_mock_json_response, make_scraper
from parser_assertions import TypesConstantTests

from legisbr.scrapers.states.al import TYPES, AlagoasSefazScraper


def _make_scraper(**kwargs) -> AlagoasSefazScraper:
    """Instantiate AlagoasSefazScraper with injected dependencies."""
    return make_scraper(
        AlagoasSefazScraper,
        view_doc_url="https://gcs2.sefaz.al.gov.br/sfz-gcs-api/api/documentos/visualizarDocumento?",
        **kwargs,
    )


def _sample_row(**overrides) -> dict:
    base = {
        "setor": None,
        "categoria": {"descricao": "Gabinete Civil"},
        "tipoDocumento": {"descricao": "Decreto"},
        "numeroDocumento": 107,
        "dataPublicacao": "1942-12-31",
        "localPublicacaoDocumento": None,
        "dataDocumento": None,
        "descricaoCabecalho": None,
        "textoEmenta": "DISPÕE SOBRE ALGO.",
        "dataAlteracao": None,
        "listaParticaoDocumento": None,
        "listaImagemDocumento": None,
        "link": {"acess": "1", "key": "dDpCfi0+I1c=", "highlight": None},
        "generoDocumento": None,
        "imagemInicial": None,
        "_year": 1942,
    }
    base.update(overrides)
    return base


class TestTypesConstant(TypesConstantTests):
    TYPES = TYPES
    EXPECTED_COUNT = 8
    REQUIRED_KEYS = {"Constituição Estadual", "Decreto"}
    REQUIRE_INT_VALUES = False

    def test_typo_is_fixed(self):
        """'Constituição' must be spelled correctly, not 'Consituição'."""
        assert "Consituição Estadual" not in TYPES
        assert "Constituição Estadual" in TYPES

    def test_decreto_maps_to_tip002(self):
        assert TYPES["Decreto"] == "TIP002"

    def test_lei_ordinaria_maps_to_tip043(self):
        assert TYPES["Lei Ordinária"] == "TIP043"


class TestBuildParams:
    def test_no_especieLegislativa_key(self):
        scraper = _make_scraper()
        params = scraper._build_params(2000)
        assert "especieLegislativa" not in params

    def test_periodo_inicial_contains_year(self):
        scraper = _make_scraper()
        params = scraper._build_params(1942)
        assert "1942-01-01" in params["periodoInicial"]

    def test_periodo_final_contains_year(self):
        scraper = _make_scraper()
        params = scraper._build_params(1942)
        assert "1942-12-31" in params["periodoFinal"]

    def test_codigo_categoria_is_cat017(self):
        scraper = _make_scraper()
        params = scraper._build_params(2000)
        assert params["codigoCategoria"] == "CAT017"

    def test_numero_is_none(self):
        scraper = _make_scraper()
        params = scraper._build_params(2000)
        assert params["numero"] is None

    def test_codigo_setor_is_none(self):
        scraper = _make_scraper()
        params = scraper._build_params(2000)
        assert params["codigoSetor"] is None


class TestBuildUrl:
    def test_page_1_returns_bare_base_url(self):
        scraper = _make_scraper()
        assert scraper._build_url(1) == scraper.base_url

    def test_default_page_is_1(self):
        scraper = _make_scraper()
        assert scraper._build_url() == scraper.base_url

    def test_page_2_appends_pagina_2(self):
        scraper = _make_scraper()
        url = scraper._build_url(2)
        assert url == scraper.base_url + "?pagina=2"

    def test_page_20_appends_pagina_20(self):
        scraper = _make_scraper()
        url = scraper._build_url(20)
        assert url.endswith("?pagina=20")

    def test_no_pagina_param_for_page_1(self):
        scraper = _make_scraper()
        assert "pagina" not in scraper._build_url(1)


class TestDisclaimerLineRegex:
    def test_strips_bold_wrapped_disclaimer_without_leaving_orphan_asterisks(self):
        from legisbr.scrapers.states.al import _DISCLAIMER_LINE_RE

        text = (
            "Art. 1º Fica instituído o programa.\n\n"
            "Governador\n\n"
            "**Este texto não substitui o publicado no DOE do dia 01.01.2012.**"
        )
        cleaned = _DISCLAIMER_LINE_RE.sub("", text).strip()
        assert cleaned == "Art. 1º Fica instituído o programa.\n\nGovernador"
        assert "**" not in cleaned

    def test_strips_plain_and_italic_disclaimers(self):
        from legisbr.scrapers.states.al import _DISCLAIMER_LINE_RE

        for line in (
            "Este texto não substitui o publicado no DOE.",
            "*Esta texto nao substitui o publicado no DOE.*",
            "*** Este texto não substitui o publicado no DOE.***",
        ):
            cleaned = _DISCLAIMER_LINE_RE.sub("", f"Governador\n\n{line}").strip()
            assert cleaned == "Governador"


class TestFetchPdfExecutorAndPre2000NonPdf:
    @staticmethod
    def _doc_payload(raw_bytes: bytes, filename: str = "decreto_001.pdf") -> dict:
        return {
            "arquivo": {
                "base64": base64.b64encode(raw_bytes).decode(),
                "nomeArquivo": filename,
            }
        }

    async def test_forwards_pdf_executor_and_workers_for_post_and_pre_2000(
        self, monkeypatch
    ):
        from legisbr.scrapers.states import al as al_mod

        fake_b2m = AsyncMock(
            return_value="Art. 1º " + "Texto da norma alagoana válido. " * 4
        )
        monkeypatch.setattr(al_mod, "bytes_to_markdown", fake_b2m)

        scraper = _make_scraper(pdf_executor="thread", pdf_workers=2, ocr=None)
        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response(self._doc_payload(b"%PDF-1.4 fake"))
        )

        for year in (2020, 1995):
            fake_b2m.reset_mock()
            doc = await scraper.fetch(_sample_row(_year=year))
            assert doc is not None
            assert fake_b2m.await_args.kwargs["pdf_executor"] == "thread"
            assert fake_b2m.await_args.kwargs["pdf_workers"] == 2

    async def test_pre_2000_non_pdf_skips_ocr_pdf_and_uses_bytes_to_markdown(
        self, monkeypatch
    ):
        from legisbr.scrapers.states import al as al_mod

        fake_b2m = AsyncMock(
            return_value="Art. 1º " + "Texto da norma alagoana em DOCX/HTML. " * 4
        )
        monkeypatch.setattr(al_mod, "bytes_to_markdown", fake_b2m)
        ocr = AsyncMock()
        ocr.pdf = AsyncMock(side_effect=AssertionError("ocr.pdf must not be called"))

        # Test both HTML and DOCX disguised under a .pdf filename.
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("word/document.xml", "<w:document/>")
        cases = [
            (b"<html><body><p>Art. 1o</p></body></html>", ".html"),
            (buf.getvalue(), ".docx"),
        ]
        for raw_bytes, expected_ext in cases:
            fake_b2m.reset_mock()
            scraper = _make_scraper(pdf_executor="thread", pdf_workers=4, ocr=ocr)
            scraper.http.request = AsyncMock(
                return_value=make_mock_json_response(
                    self._doc_payload(raw_bytes, filename="decreto_1995.pdf")
                )
            )
            doc = await scraper.fetch(_sample_row(_year=1995))
            assert doc is not None
            assert doc.raw_ext == expected_ext
            ocr.pdf.assert_not_awaited()
            assert fake_b2m.await_args.kwargs["pdf_executor"] == "thread"
            assert fake_b2m.await_args.kwargs["pdf_workers"] == 4

    async def test_fetch_chains_original_exception(self):
        scraper = _make_scraper()
        root_exc = RuntimeError("decode boom")
        scraper.http.request = AsyncMock(side_effect=root_exc)
        with pytest.raises(ValueError, match="decode boom") as exc_info:
            await scraper.fetch(_sample_row(_year=2020))
        assert exc_info.value.__cause__ is root_exc


class TestAlagoasRegressions:
    async def test_list_documents_emits_summary_number_situation_and_guards_nulls(self):
        from legisbr.core.scraper import DEFAULT_VALID_SITUATION

        scraper = _make_scraper()
        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response(
                {"registrosTotais": 0, "registrosPorPagina": 10, "documentos": None}
            )
        )
        assert [r async for r in scraper.list_documents(2020)] == []

        row_missing_link = _sample_row(link=None, numeroDocumento=99)
        row_ok = _sample_row(numeroDocumento=107, textoEmenta="DISPÕE SOBRE ALGO.")
        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response(
                {
                    "registrosTotais": 2,
                    "registrosPorPagina": 10,
                    "documentos": [row_missing_link, row_ok],
                }
            )
        )
        refs = [r async for r in scraper.list_documents(2020)]
        assert len(refs) == 1
        assert refs[0]["summary"] == "DISPÕE SOBRE ALGO."
        assert refs[0]["number"] == 107
        assert refs[0]["situation"] == DEFAULT_VALID_SITUATION

    async def test_fetch_reads_year_and_document_url_fallback_with_consistent_situation(
        self, monkeypatch
    ):
        from legisbr.core.scraper import DEFAULT_VALID_SITUATION
        from legisbr.scrapers.states import al as al_mod

        fake_b2m = AsyncMock(
            return_value="Art. 1º " + "Texto da norma alagoana válido. " * 4
        )
        monkeypatch.setattr(al_mod, "bytes_to_markdown", fake_b2m)
        scraper = _make_scraper()
        payload = {
            "arquivo": {
                "base64": base64.b64encode(b"%PDF-1.4 fake").decode(),
                "nomeArquivo": "decreto_2022.pdf",
            }
        }
        scraper.http.request = AsyncMock(return_value=make_mock_json_response(payload))
        url = "https://gcs2.sefaz.al.gov.br/sfz-gcs-api/api/documentos/visualizarDocumento?acess=1&key=abc"
        doc = await scraper.fetch(
            {
                "year": 2022,
                "numeroDocumento": 42,
                "tipoDocumento": {"descricao": "Decreto"},
                "textoEmenta": "Ementa teste.",
                "document_url": url,
            }
        )
        assert doc is not None
        assert doc.year == 2022
        assert doc.document_url == url
        assert doc.situation == DEFAULT_VALID_SITUATION

    async def test_fetch_fast_fails_deterministic_jhipster_500_in_single_attempt(
        self, monkeypatch
    ):
        import json
        from contextlib import asynccontextmanager

        from legisbr.core.http import HttpClient
        from legisbr.core.store import Store

        jhipster_500 = json.dumps(
            {
                "title": "Internal Server Error",
                "status": 500,
                "path": "/api/documentos/visualizarDocumento",
                "message": "error.http.500",
            }
        ).encode()
        attempts = 0

        class _FakeSession:
            closed = False

            @asynccontextmanager
            async def request(self, _method: str, url: str, **_kwargs):
                nonlocal attempts
                attempts += 1
                resp = MagicMock()
                resp.url = url
                resp.status = 500
                resp.reason = "Internal Server Error"
                resp.headers = {"Content-Type": "application/problem+json"}
                resp.read = AsyncMock(return_value=jhipster_500)
                yield resp

            async def close(self) -> None:
                self.closed = True

        http = HttpClient(rps=1000, max_retries=5)
        fake_session = _FakeSession()
        monkeypatch.setattr(
            http, "_ensure_session", AsyncMock(return_value=fake_session)
        )
        scraper = AlagoasSefazScraper(
            store=Store(":memory:"), http=http, years=range(2020, 2021)
        )

        with pytest.raises(
            ValueError, match=r"SEFAZ AL broken document key \(HTTP 500\)"
        ):
            await scraper.fetch(_sample_row(_year=2020))

        assert attempts == 1
        assert http.stats["requests"] == 1
        assert http.stats["retries"] == 0

    async def test_fetch_transient_non_jhipster_500_retries_via_http_client_and_recovers(
        self, monkeypatch
    ):
        import json
        from contextlib import asynccontextmanager

        from legisbr.core.http import HttpClient, HttpError
        from legisbr.core.store import Store
        from legisbr.scrapers.states import al as al_mod

        fake_b2m = AsyncMock(
            return_value="Art. 1º " + "Texto da norma alagoana válido. " * 4
        )
        monkeypatch.setattr(al_mod, "bytes_to_markdown", fake_b2m)

        ok_payload = json.dumps(
            {
                "arquivo": {
                    "base64": base64.b64encode(b"%PDF-1.4 fake").decode(),
                    "nomeArquivo": "decreto_2020.pdf",
                }
            }
        ).encode()

        def _make_session(responses: list[tuple[int, str, bytes]]):
            calls = 0

            class _FakeSession:
                closed = False

                @asynccontextmanager
                async def request(self, _method: str, url: str, **_kwargs):
                    nonlocal calls
                    idx = min(calls, len(responses) - 1)
                    calls += 1
                    status, content_type, body = responses[idx]
                    resp = MagicMock()
                    resp.url = url
                    resp.status = status
                    resp.reason = "OK" if status == 200 else "Internal Server Error"
                    resp.headers = {"Content-Type": content_type}
                    resp.read = AsyncMock(return_value=body)
                    yield resp

                async def close(self) -> None:
                    self.closed = True

                @property
                def call_count(self) -> int:
                    return calls

            return _FakeSession()

        # (a) Recovers on attempt 2 (first attempt of re-issued request without ok_statuses).
        http = HttpClient(rps=1000, max_retries=3)
        http._retry_wait = lambda _rs: 0.0
        session = _make_session(
            [
                (500, "text/html", b"<html>500 Transient Error</html>"),
                (200, "application/json", ok_payload),
            ]
        )
        monkeypatch.setattr(http, "_ensure_session", AsyncMock(return_value=session))
        scraper = AlagoasSefazScraper(
            store=Store(":memory:"), http=http, years=range(2020, 2021)
        )
        doc = await scraper.fetch(_sample_row(_year=2020))
        assert doc is not None
        assert session.call_count == 2
        assert http.stats["requests"] == 2

        # (b) Transient 500 across attempt 2 triggers HttpClient backoff retry and recovers on attempt 3.
        http_backoff = HttpClient(rps=1000, max_retries=3)
        http_backoff._retry_wait = lambda _rs: 0.0
        session_backoff = _make_session(
            [
                (500, "text/html", b"<html>500 Transient 1</html>"),
                (500, "text/html", b"<html>500 Transient 2</html>"),
                (200, "application/json", ok_payload),
            ]
        )
        monkeypatch.setattr(
            http_backoff, "_ensure_session", AsyncMock(return_value=session_backoff)
        )
        scraper_backoff = AlagoasSefazScraper(
            store=Store(":memory:"), http=http_backoff, years=range(2020, 2021)
        )
        doc_backoff = await scraper_backoff.fetch(_sample_row(_year=2020))
        assert doc_backoff is not None
        assert session_backoff.call_count == 3
        assert http_backoff.stats["retries"] == 1

        # (c) Persistent non-JHipster 500 exhausts HttpClient retries and raises HttpError.
        http_fail = HttpClient(rps=1000, max_retries=2)
        http_fail._retry_wait = lambda _rs: 0.0
        session_fail = _make_session([(500, "text/html", b"<html>500 Error</html>")])
        monkeypatch.setattr(
            http_fail, "_ensure_session", AsyncMock(return_value=session_fail)
        )
        scraper_fail = AlagoasSefazScraper(
            store=Store(":memory:"), http=http_fail, years=range(2020, 2021)
        )
        with pytest.raises(HttpError) as exc_info:
            await scraper_fail.fetch(_sample_row(_year=2020))
        assert exc_info.value.status == 500
        assert session_fail.call_count == 3
        assert http_fail.stats["retries"] == 1


class TestAlagoasSearchRefs:
    def test_declares_native_year_type_number_capabilities(self):
        from legisbr.core.query import SearchCapabilities

        assert "capabilities" in AlagoasSefazScraper.__dict__
        assert AlagoasSefazScraper.capabilities == SearchCapabilities(
            native_year=True, native_type=True, native_number=True
        )

    async def test_search_refs_sends_native_numero_and_especie_legislativa(self):
        from legisbr.core.query import Query

        scraper = _make_scraper()
        row = _sample_row(
            numeroDocumento=107,
            tipoDocumento={"descricao": "Decreto"},
            dataPublicacao="2024-03-10",
            textoEmenta="DISPÕE SOBRE ICMS.",
        )
        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response(
                {"registrosTotais": 1, "registrosPorPagina": 10, "documentos": [row]}
            )
        )

        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2024, type="Decreto", number="00.107"), strict_native=True
            )
        ]

        assert len(refs) == 1
        assert refs[0]["number"] == 107
        assert refs[0]["type"] == "Decreto"
        assert refs[0]["year"] == 2024
        call = scraper.http.request.await_args
        assert call.args[0] == scraper.base_url
        assert call.kwargs["method"] == "POST"
        sent = call.kwargs["json"]
        assert sent["numero"] == "107"
        assert sent["especieLegislativa"] == "TIP002"
        assert sent["periodoInicial"] == "2024-01-01T00:00:00.000-0300"
        assert sent["periodoFinal"] == "2024-12-31T00:00:00.000-0300"

    async def test_search_refs_without_year_infers_year_and_matches_diacritic_type(
        self,
    ):
        from legisbr.core.query import Query

        scraper = _make_scraper()
        row = _sample_row(
            numeroDocumento=9200,
            tipoDocumento={"descricao": "Lei Ordinária"},
            dataPublicacao="2024-04-05",
            textoEmenta="CONSIDERA DE UTILIDADE PÚBLICA.",
        )
        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response(
                {"registrosTotais": 1, "registrosPorPagina": 10, "documentos": [row]}
            )
        )

        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(number="9.200/2024", type="lei ordinaria"), strict_native=True
            )
        ]

        assert len(refs) == 1
        assert refs[0]["year"] == 2024
        assert refs[0]["title"] == "Lei Ordinária 9200 de 2024"
        sent = scraper.http.request.await_args.kwargs["json"]
        assert sent["numero"] == "9200"
        assert sent["especieLegislativa"] == "TIP043"
        assert sent["periodoInicial"] is None
        assert sent["periodoFinal"] is None

    async def test_search_refs_enforces_strict_native_unknown_type_and_limit(self):
        from legisbr.core.query import Query, UnsupportedQueryError

        scraper = _make_scraper()
        with pytest.raises(UnsupportedQueryError):
            [
                ref
                async for ref in scraper.search_refs(
                    Query(years=2024, text="icms"), strict_native=True
                )
            ]

        # Unknown type returns empty with zero HTTP calls.
        assert [
            ref
            async for ref in scraper.search_refs(
                Query(years=2024, type="TipoInexistente"), strict_native=True
            )
        ] == []
        scraper.http.request.assert_not_awaited()

        # Non-strict text filter post-filters across pages and stops at limit.
        page1 = make_mock_json_response(
            {
                "registrosTotais": 20,
                "registrosPorPagina": 10,
                "documentos": [
                    _sample_row(numeroDocumento=1, textoEmenta="Outro assunto."),
                    _sample_row(numeroDocumento=2, textoEmenta="Trata de ICMS."),
                ],
            }
        )
        page2 = make_mock_json_response(
            {
                "registrosTotais": 20,
                "registrosPorPagina": 10,
                "documentos": [
                    _sample_row(numeroDocumento=3, textoEmenta="ICMS estadual."),
                    _sample_row(numeroDocumento=4, textoEmenta="ICMS adicional."),
                ],
            }
        )
        scraper.http.request = AsyncMock(side_effect=[page1, page2])
        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2024, text="icms", limit=2), strict_native=False
            )
        ]
        assert [r["number"] for r in refs] == [2, 3]
        assert scraper.http.request.await_count == 2
        assert (
            "especieLegislativa"
            not in scraper.http.request.await_args_list[0].kwargs["json"]
        )

    async def test_list_documents_recovers_from_duplicate_page_echo(self):
        scraper = _make_scraper(workers=16)
        row1 = _sample_row(numeroDocumento=1, link={"acess": "1", "key": "k1"})
        row2 = _sample_row(numeroDocumento=2, link={"acess": "1", "key": "k2"})
        page2_calls = 0

        async def fake_request(url: str, **_kwargs):
            nonlocal page2_calls
            if "pagina=2" in url:
                page2_calls += 1
                # First call echoes page 1's row; serial retry returns the real page 2.
                rows = [row1] if page2_calls == 1 else [row2]
                return make_mock_json_response(
                    {
                        "registrosTotais": 20,
                        "registrosPorPagina": 10,
                        "documentos": rows,
                    }
                )
            return make_mock_json_response(
                {"registrosTotais": 20, "registrosPorPagina": 10, "documentos": [row1]}
            )

        scraper.http.request = AsyncMock(side_effect=fake_request)
        refs = [r async for r in scraper.list_documents(2012)]
        assert [r["number"] for r in refs] == [1, 2]
        assert page2_calls == 2

    async def test_list_documents_records_duplicate_page_retry_failure_without_aborting(
        self,
    ):
        from legisbr.core.http import HttpError
        from legisbr.core.sink import ErrorRecord, NullSink

        recorded: list[ErrorRecord] = []
        scraper = _make_scraper(workers=16, store=NullSink(on_error=recorded.append))
        row1 = _sample_row(numeroDocumento=1, link={"acess": "1", "key": "k1"})
        row3 = _sample_row(numeroDocumento=3, link={"acess": "1", "key": "k3"})
        page2_calls = 0

        async def fake_request(url: str, **_kwargs):
            nonlocal page2_calls
            if "pagina=2" in url:
                page2_calls += 1
                if page2_calls == 1:
                    return make_mock_json_response(
                        {
                            "registrosTotais": 30,
                            "registrosPorPagina": 10,
                            "documentos": [row1],
                        }
                    )
                raise HttpError(url, 503, "Service Unavailable")
            if "pagina=3" in url:
                return make_mock_json_response(
                    {
                        "registrosTotais": 30,
                        "registrosPorPagina": 10,
                        "documentos": [row3],
                    }
                )
            return make_mock_json_response(
                {"registrosTotais": 30, "registrosPorPagina": 10, "documentos": [row1]}
            )

        scraper.http.request = AsyncMock(side_effect=fake_request)
        refs = [r async for r in scraper.list_documents(2012)]
        assert [r["number"] for r in refs] == [1, 3]
        assert page2_calls == 2
        assert scraper._result.errors == 1
        assert len(recorded) == 1
        assert recorded[0].title == "listing page 2"
        assert "503" in recorded[0].message

    @pytest.mark.parametrize(
        "bad_payload",
        [
            {"erro": "sessao expirada"},
            {"documentos": None},
            {"documentos": "invalid"},
            ["not-a-dict"],
        ],
    )
    async def test_fetch_page_norms_rejects_malformed_json(self, bad_payload):
        scraper = _make_scraper()
        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response(bad_payload)
        )
        with pytest.raises(ValueError, match="Malformed Alagoas listing response"):
            await scraper._fetch_page_norms(2, scraper._build_params(2020))

    async def test_iter_year_refs_narrows_types_natively_via_especie_legislativa(self):
        scraper = _make_scraper()
        row = _sample_row(
            numeroDocumento=107,
            tipoDocumento={"descricao": "Decreto"},
            dataPublicacao="2024-03-10",
        )
        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response(
                {"registrosTotais": 1, "registrosPorPagina": 10, "documentos": [row]}
            )
        )
        refs = [r async for r in scraper._iter_year_refs(2024, ["Decreto"])]
        assert len(refs) == 1
        assert refs[0]["type"] == "Decreto"
        sent = scraper.http.request.await_args.kwargs["json"]
        assert sent["especieLegislativa"] == "TIP002"

        # Unknown type makes zero HTTP requests.
        scraper.http.request.reset_mock()
        assert [
            r async for r in scraper._iter_year_refs(2024, ["TipoInexistente"])
        ] == []
        scraper.http.request.assert_not_awaited()

    @pytest.mark.parametrize(
        ("title", "expected"),
        [
            ("DECRETO Nº 1.234/2020", "Decreto"),
            ("Decreto Autônomo nº 10/2020", "Decreto Autônomo"),
            ("Lei Complementar nº 45/2019", "Lei Complementar"),
            ("Lei Delegada nº 10/2018", "Lei Delegada"),
            ("Lei Ordinária nº 8.000/2020", "Lei Ordinária"),
            ("Lei nº 8.001/2020", "Lei Ordinária"),
            ("Emenda Constitucional nº 12/2021", "Emenda Constitucional"),
            ("Constituição Estadual de 1989", "Constituição Estadual"),
            ("Ementário de 2020", "Ementário"),
            ("Documento sem prefixo conhecido", ""),
        ],
    )
    def test_infer_type_from_title(self, title: str, expected: str):
        assert AlagoasSefazScraper._infer_type_from_title(title) == expected

    async def test_fetch_infers_type_when_desconhecido_guards_year_zero_and_passes_doc_link(
        self, monkeypatch
    ):
        from legisbr.scrapers.states import al as al_mod

        fake_b2m = AsyncMock(
            return_value="Art. 1º " + "Texto da norma alagoana válido. " * 4
        )
        monkeypatch.setattr(al_mod, "bytes_to_markdown", fake_b2m)
        ocr = AsyncMock()
        ocr.pdf = AsyncMock(
            side_effect=AssertionError("ocr.pdf must not run for year=0")
        )

        scraper = _make_scraper(ocr=ocr)
        payload = {
            "arquivo": {
                "base64": base64.b64encode(b"%PDF-1.4 fake").decode(),
                "nomeArquivo": "decreto_2022.pdf",
            }
        }
        scraper.http.request = AsyncMock(return_value=make_mock_json_response(payload))
        row = _sample_row(tipoDocumento=None, dataPublicacao="")
        ref = scraper._row_to_ref(row, 0)
        assert ref is not None
        assert ref["type"] == "Desconhecido"

        doc = await scraper.fetch(ref)
        assert doc is not None
        assert doc.type == "Decreto"
        ocr.pdf.assert_not_awaited()
        assert fake_b2m.await_args.args[2] == ref["document_url"]
        assert fake_b2m.await_args.args[2] != scraper.base_url
