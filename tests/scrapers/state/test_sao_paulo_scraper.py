"""Regression tests for the São Paulo (ALESP) API scraper, built from captured responses."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlsplit

import pytest
from conftest import make_mock_json_response, make_mock_response, make_scraper
from parser_assertions import (
    ScraperClassTests,
    SituationsConstantTests,
    TypesConstantTests,
)

from legisbr.scrapers.states.sp import (
    INVALID_SITUATIONS,
    SITUATIONS,
    TYPES,
    VALID_SITUATIONS,
    SaoPauloAlespScraper,
)

FIXTURES = Path(__file__).parents[2] / "fixtures" / "sao_paulo"
LISTING = json.loads(
    (FIXTURES / "normas_2012_situacao1_page0.json").read_text(encoding="utf-8")
)


def _empty_listing() -> dict:
    return {**LISTING, "content": [], "totalElements": 0, "totalPages": 0}


def _query(url: str) -> dict[str, str]:
    return {key: values[0] for key, values in parse_qs(urlsplit(url).query).items()}


async def _refs(scraper: SaoPauloAlespScraper, year: int = 2012) -> list[dict]:
    return [ref async for ref in scraper.list_documents(year)]


class TestTypesConstant(TypesConstantTests):
    TYPES = TYPES
    EXPECTED_COUNT = 14
    REQUIRED_KEYS = {"Decreto", "Lei", "Lei Complementar", "Constituição Estadual"}
    REQUIRE_INT_VALUES = True


class TestSituationsConstants(SituationsConstantTests):
    SITUATIONS = SITUATIONS
    EXPECTED_TYPE = dict
    EXPECTED_EMPTY = False

    def test_situations_is_union(self):
        assert SITUATIONS == {**VALID_SITUATIONS, **INVALID_SITUATIONS}
        assert VALID_SITUATIONS == {"Sem revogação expressa": 1}
        assert INVALID_SITUATIONS["Revogada"] == 5


class TestClassAttributes(ScraperClassTests):
    SCRAPER_CLS = SaoPauloAlespScraper
    STATE_NAME = "São Paulo"


class TestListing:
    async def test_lists_each_situation_and_every_page(self):
        def respond(url: str) -> object:
            query = _query(url)
            if query["idsSituacao"] != "1":
                return make_mock_json_response(_empty_listing())
            return make_mock_json_response(
                LISTING if query["page"] == "0" else {**LISTING, "content": []}
            )

        scraper = make_scraper(SaoPauloAlespScraper)
        scraper.http.request = AsyncMock(side_effect=respond)
        refs = await _refs(scraper)

        queries = [
            _query(call.args[0]) for call in scraper.http.request.await_args_list
        ]
        # 6 situations; situation 1 has 1528 norms → 4 pages of 500.
        assert len(queries) == 6 + 3
        assert {q["idsSituacao"] for q in queries} == {str(i) for i in range(1, 7)}
        assert sorted(q["page"] for q in queries if q["idsSituacao"] == "1") == [
            "0",
            "1",
            "2",
            "3",
        ]
        assert all(q["ano"] == "2012" and q["size"] == "500" for q in queries)
        assert len(refs) == 4

    async def test_ref_carries_listing_metadata(self):
        def respond(url: str) -> object:
            query = _query(url)
            if query["idsSituacao"] != "5":
                return make_mock_json_response(_empty_listing())
            return make_mock_json_response({**LISTING, "totalElements": 4})

        scraper = make_scraper(SaoPauloAlespScraper)
        scraper.http.request = AsyncMock(side_effect=respond)
        lei, _ato, decreto, no_text = await _refs(scraper)

        assert lei["year"] == 2012
        assert lei["title"] == "Lei nº 14.924, de 28/12/2012"
        assert lei["type"] == "Lei"
        assert lei["situation"] == "Revogada"
        assert lei["summary"].startswith("Dispõe sobre o subsídio do Governador")
        assert lei["number"] == "14924"
        assert lei["date"] == "28/12/2012"
        assert lei["document_url"] == "https://www.al.sp.gov.br/norma/169098"
        assert lei["text_url"].endswith("/lei/2012/lei-14924-28.12.2012.html")
        assert decreto["type"] == "Decreto"
        assert decreto["text_url"].endswith(".pdf")
        assert no_text["text_url"] is None

    async def test_malformed_listing_raises(self):
        scraper = make_scraper(SaoPauloAlespScraper)
        for body in ({}, {"content": None, "totalElements": 1}, []):
            scraper.http.request = AsyncMock(return_value=make_mock_json_response(body))
            with pytest.raises(ValueError, match="Malformed"):
                [ref async for ref in scraper._list_situation(2012, "Revogada", 5)]

    async def test_html_listing_response_raises(self):
        scraper = make_scraper(SaoPauloAlespScraper)
        scraper.http.request = AsyncMock(
            return_value=make_mock_response("<html>erro</html>")
        )
        with pytest.raises(json.JSONDecodeError):
            [ref async for ref in scraper._list_situation(2012, "Revogada", 5)]

    async def test_failed_situation_is_recorded_and_others_continue(self):
        def respond(url: str) -> object:
            if _query(url)["idsSituacao"] == "1":
                return make_mock_json_response({})
            return make_mock_json_response({**LISTING, "totalElements": 4})

        scraper = make_scraper(SaoPauloAlespScraper)
        scraper.http.request = AsyncMock(side_effect=respond)
        scraper.error = AsyncMock()
        refs = await _refs(scraper)

        assert len(refs) == 4 * 5
        scraper.error.assert_awaited_once()
        assert scraper.error.await_args.args[0]["situation"] == "Sem revogação expressa"


def _ref(**overrides: object) -> dict:
    return {
        "year": 2012,
        "type": "Ato do Presidente",
        "title": "Ato do Presidente nº 83, de 20/12/2012",
        "summary": "Convoca suplente para tomar posse como Deputado titular",
        "situation": "Sem revogação expressa",
        "document_url": "https://www.al.sp.gov.br/norma/169110",
        "text_url": "https://www.al.sp.gov.br/repositorio/legislacao/ato.do.presidente/2012/ato.do.presidente-83-20.12.2012.html",
        **overrides,
    }


class TestFetch:
    async def test_html_decodes_meta_charset_and_strips_site_header(self):
        body = (FIXTURES / "ato.do.presidente-83-20.12.2012.html").read_bytes()
        scraper = make_scraper(SaoPauloAlespScraper)
        scraper.http.request = AsyncMock(return_value=make_mock_response(body))
        doc = await scraper.fetch(_ref())

        scraper.http.request.assert_awaited_once_with(_ref()["text_url"])
        assert "DO ESTADO DE SÃO PAULO" in doc.text_markdown
        assert "ORLANDO JOSÉ BOLÇONE" in doc.text_markdown
        assert "LogoDECO" not in doc.text_markdown
        assert doc.document_url == "https://www.al.sp.gov.br/norma/169110"
        assert doc.text_url == _ref()["text_url"]
        assert (doc.type, doc.situation) == (
            "Ato do Presidente",
            "Sem revogação expressa",
        )
        assert doc.raw == body
        assert doc.raw_ext == ".html"

    async def test_html_keeps_links_to_other_norms(self):
        body = (FIXTURES / "lei-14924-28.12.2012.html").read_bytes()
        scraper = make_scraper(SaoPauloAlespScraper)
        scraper.http.request = AsyncMock(return_value=make_mock_response(body))
        doc = await scraper.fetch(
            _ref(type="Lei", text_url="https://example.org/lei-14924.html")
        )

        assert "Ficha informativa" not in doc.text_markdown
        assert "Assembleia Legislativa do Estado de São Paulo" not in doc.text_markdown
        assert doc.text_markdown.startswith("# LEI Nº 14.924")  # no <head> front matter
        assert "Lei complementar nº 802, de 7 de dezembro de 1995" in doc.text_markdown

    async def test_pdf_text_is_downloaded(self):
        from unittest.mock import patch

        pdf_url = "https://www.al.sp.gov.br/repositorio/legislacao/decreto/2012/decreto-58791-21.12.2012.pdf"
        markdown = "Texto do decreto convertido do PDF. " * 5
        scraper = make_scraper(SaoPauloAlespScraper)
        scraper.http.request = AsyncMock(
            return_value=make_mock_response(b"%PDF-1.5", content_type="application/pdf")
        )
        with patch(
            "legisbr.scrapers.states.sp.bytes_to_markdown",
            new=AsyncMock(return_value=markdown),
        ):
            doc = await scraper.fetch(_ref(type="Decreto", text_url=pdf_url))

        scraper.http.request.assert_awaited_once_with(pdf_url)
        assert doc.text_markdown == markdown.strip()
        assert (doc.raw, doc.raw_ext) == (b"%PDF-1.5", ".pdf")
        assert doc.document_url == "https://www.al.sp.gov.br/norma/169110"

    async def test_norm_without_text_fails_visibly(self):
        scraper = make_scraper(SaoPauloAlespScraper)
        with pytest.raises(ValueError, match="no text"):
            await scraper.fetch(_ref(text_url=None))

    def test_row_to_ref_strips_html_tags_from_summary(self):
        row = {
            "idNorma": 166919,
            "tipo": "Decreto",
            "nomeNorma": "Decreto nº 58.584, de 2012",
            "dsEmenta": (
                "Dispõe sobre percentual (<a data-idAnotacao='1' "
                "href='https://www.al.sp.gov.br/norma/1'>Lei nº 12.345</a>)."
            ),
            "ano": 2012,
        }
        ref = SaoPauloAlespScraper._row_to_ref(
            row, year=2012, situation="Sem revogação expressa"
        )
        assert ref["summary"] == "Dispõe sobre percentual (Lei nº 12.345)."
        assert "<a" not in ref["summary"]

    async def test_html_strips_texto_compilado_nav_link(self):
        body = (
            '<html><body><a href="http://www.al.sp.gov.br">ALESP</a>'
            '<a href="/norma/?id=166919">Ficha informativa</a>'
            '<a href="compilacao-resolucao-885.html">Texto compilado</a>'
            "<h1>RESOLUÇÃO Nº 885</h1>"
            "<p>Artigo 1º Fica criada a comissão estadual de teste.</p>"
            "</body></html>"
        ).encode("utf-8")
        scraper = make_scraper(SaoPauloAlespScraper)
        scraper.http.request = AsyncMock(return_value=make_mock_response(body))
        doc = await scraper.fetch(_ref(type="Resolução da Alesp"))
        assert "Texto compilado" not in doc.text_markdown
        assert "Ficha informativa" not in doc.text_markdown
        assert "RESOLUÇÃO Nº 885" in doc.text_markdown

    async def test_fetch_sniffs_pdf_with_query_params_in_single_request(self):
        from unittest.mock import patch

        pdf_url = "https://www.al.sp.gov.br/repositorio/decreto.pdf?token=abc123"
        markdown = "Texto do decreto convertido do PDF paulista. " * 5
        scraper = make_scraper(SaoPauloAlespScraper)
        scraper.http.request = AsyncMock(
            return_value=make_mock_response(
                b"%PDF-1.5 fake", content_type="application/pdf"
            )
        )
        with patch(
            "legisbr.scrapers.states.sp.bytes_to_markdown",
            new=AsyncMock(return_value=markdown),
        ):
            doc = await scraper.fetch(_ref(type="Decreto", text_url=pdf_url))
        scraper.http.request.assert_awaited_once_with(pdf_url)
        assert doc.text_markdown == markdown.strip()
        assert (doc.raw, doc.raw_ext) == (b"%PDF-1.5 fake", ".pdf")

    async def test_missing_text_url_key_raises_value_error(self):
        scraper = make_scraper(SaoPauloAlespScraper)
        ref = _ref()
        del ref["text_url"]
        with pytest.raises(ValueError, match="no text"):
            await scraper.fetch(ref)

    async def test_fetch_routes_binary_containers_and_images_through_bytes_to_markdown(
        self,
    ):
        import io
        import zipfile
        from unittest.mock import patch

        png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w") as zf:
            zf.writestr("anexo.txt", "conteudo")
        zip_bytes = zip_buf.getvalue()
        odt_buf = io.BytesIO()
        with zipfile.ZipFile(odt_buf, "w") as zf:
            zf.writestr("mimetype", "application/vnd.oasis.opendocument.text")
            zf.writestr("content.xml", "<office:document-content/>")
            zf.writestr("META-INF/manifest.xml", "<manifest:manifest/>")
        odt_bytes = odt_buf.getvalue()
        markdown = "Texto convertido de anexo paulista com conteúdo suficiente. " * 2

        # Raster image bytes must go through bytes_to_markdown rather than HTML decoding.
        scraper = make_scraper(SaoPauloAlespScraper)
        scraper.http.request = AsyncMock(
            return_value=make_mock_response(png_bytes, content_type="image/png")
        )
        with patch(
            "legisbr.scrapers.states.sp.bytes_to_markdown",
            new=AsyncMock(return_value=markdown),
        ) as mock_b2m:
            doc = await scraper.fetch(
                _ref(
                    type="Decreto",
                    text_url="https://www.al.sp.gov.br/repositorio/anexo.png",
                )
            )
        mock_b2m.assert_awaited_once()
        assert doc.text_markdown == markdown.strip()
        assert doc.raw == png_bytes

        # Generic ZIP and ODT archives must route through bytes_to_markdown and fail visibly.
        for payload, ext_name in ((zip_bytes, "anexo.zip"), (odt_bytes, "anexo.odt")):
            scraper_bin = make_scraper(SaoPauloAlespScraper)
            scraper_bin.http.request = AsyncMock(
                return_value=make_mock_response(
                    payload, content_type="application/octet-stream"
                )
            )
            with pytest.raises(ValueError, match="Unsupported Office/ZIP format"):
                await scraper_bin.fetch(
                    _ref(
                        type="Decreto",
                        text_url=f"https://www.al.sp.gov.br/repositorio/{ext_name}",
                    )
                )

    async def test_list_documents_early_break_cancels_in_flight_paginate_tasks(self):
        import asyncio
        from contextlib import aclosing

        scraper = make_scraper(SaoPauloAlespScraper, workers=4)
        page2_started = asyncio.Event()
        page2_cancelled = False

        async def fake_request(url: str, **_kwargs):
            nonlocal page2_cancelled
            page = int(_query(url)["page"])
            if page == 0:
                return make_mock_json_response(
                    {
                        **LISTING,
                        "content": [LISTING["content"][0]],
                        "totalElements": 3000,
                    }
                )
            if page == 1:
                page2_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                if page == 1:
                    page2_cancelled = True
                raise

        scraper.http.request = AsyncMock(side_effect=fake_request)
        async with aclosing(scraper.list_documents(2012)) as stream:
            first = await anext(stream)
            assert first["year"] == 2012
            await asyncio.wait_for(page2_started.wait(), timeout=2.0)

        assert page2_cancelled is True

    async def test_iter_year_refs_narrows_types_natively_via_id_tipo_norma(self):
        scraper = make_scraper(SaoPauloAlespScraper)
        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response(
                {**LISTING, "content": [LISTING["content"][0]], "totalElements": 1}
            )
        )
        refs = [r async for r in scraper._iter_year_refs(2012, ["Lei"])]
        assert len(refs) == len(SITUATIONS)
        assert all(
            _query(call.args[0]).get("idTipoNorma") == str(TYPES["Lei"])
            for call in scraper.http.request.await_args_list
        )

        # Unknown type makes zero HTTP requests.
        scraper.http.request.reset_mock()
        assert [
            r async for r in scraper._iter_year_refs(2012, ["TipoInexistente"])
        ] == []
        scraper.http.request.assert_not_awaited()


class TestSearchRefs:
    async def test_normalizes_number_and_handles_situation_aliases_substrings_and_unknowns(
        self,
    ):
        from legisbr.core.query import Query

        scraper = make_scraper(SaoPauloAlespScraper)
        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response(
                {**LISTING, "content": [LISTING["content"][0]], "totalElements": 1}
            )
        )
        # Dotted number normalized + alias "Não consta revogação expressa" -> idsSituacao=1.
        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(
                    years=2012,
                    number="14.924",
                    situation="Não consta revogação expressa",
                ),
                strict_native=True,
            )
        ]
        assert len(refs) == 1
        q = _query(scraper.http.request.await_args.args[0])
        assert q["numero"] == "14924"
        assert q["idsSituacao"] == "1"

        # Diacritic-insensitive substring matching multiple situations ("eficacia" -> 3 & 4).
        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response(
                {**LISTING, "content": [LISTING["content"][0]], "totalElements": 1}
            )
        )
        refs_multi = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2012, situation="eficacia"), strict_native=True
            )
        ]
        called_sits = {
            _query(call.args[0])["idsSituacao"]
            for call in scraper.http.request.await_args_list
        }
        assert called_sits == {"3", "4"}
        assert {r["situation"] for r in refs_multi} == {
            "Eficácia suspensa",
            "Eficácia exaurida",
        }

        # Non-matching situation returns early with 0 results and 0 HTTP calls.
        scraper.http.request = AsyncMock()
        refs_none = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2012, situation="SituacaoInexistente"), strict_native=True
            )
        ]
        assert refs_none == []
        scraper.http.request.assert_not_awaited()

    async def test_empty_content_breaks_pagination_and_empty_ano_is_guarded(self):
        from legisbr.core.query import Query

        scraper = make_scraper(SaoPauloAlespScraper)
        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response({"content": [], "totalElements": 1500})
        )
        refs = [
            ref
            async for ref in scraper.search_refs(Query(years=2012), strict_native=True)
        ]
        assert refs == []
        assert scraper.http.request.await_count == 1

        row = {
            "idNorma": 1,
            "tipo": "Lei",
            "nomeNorma": "Lei nº 1/2012",
            "ano": "",
            "data": "28/12/2012",
        }
        parsed = SaoPauloAlespScraper._row_to_ref(
            row, year=None, situation="Sem revogação expressa"
        )
        assert parsed["year"] == 2012

    async def test_search_refs_reports_malformed_row_via_on_error_and_continues(self):
        from legisbr.core.query import Query

        good_row = LISTING["content"][0]
        bad_row = {"tipo": "Lei", "nomeNorma": "Broken row without idNorma"}
        errors: list[tuple[dict, Exception]] = []
        scraper = make_scraper(SaoPauloAlespScraper)
        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response(
                {**LISTING, "content": [bad_row, good_row], "totalElements": 2}
            )
        )
        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2012, situation="Sem revogação expressa"),
                strict_native=True,
                on_error=lambda err_ref, exc: errors.append((err_ref, exc)),
            )
        ]
        assert len(refs) == 1
        assert refs[0]["document_url"].endswith(f"/norma/{good_row['idNorma']}")
        assert len(errors) == 1
        assert isinstance(errors[0][1], KeyError)


@pytest.mark.integration
async def test_live_2012_listing_matches_type_counts():
    from legisbr.core.http import HttpClient
    from legisbr.core.store import Store

    async with SaoPauloAlespScraper(
        store=Store(":memory:"), http=HttpClient(rps=2), years=range(2012, 2013)
    ) as scraper:
        refs = await _refs(scraper)
        doc = await scraper.fetch(
            next(r for r in refs if r["type"] == "Lei Complementar")
        )
    counts = {t: sum(r["type"] == t for r in refs) for t in ("Lei", "Decreto")}
    assert len(refs) == 1656
    assert counts == {"Lei": 239, "Decreto": 1103}
    assert doc.raw_ext == ".html"
