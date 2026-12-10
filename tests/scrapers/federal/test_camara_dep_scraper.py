"Parser and metadata regression tests for camara_dep_scraper."

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from bs4 import BeautifulSoup
from conftest import make_mock_response, make_scraper

from legisbr.core.sink import NullSink
from legisbr.scrapers.federal.camara import TYPES, CamaraDepScraper

TEST_YEAR = 2020
TEST_TYPE = "Decreto"
TEST_TYPE_ID = TYPES[TEST_TYPE]
PER_PAGE = 20


def build_unit_scraper():
    return make_scraper(CamaraDepScraper)


def test_types_dict_completeness():
    """TYPES must contain 'Decreto' and other key legislative types."""
    required = [
        "Decreto",
        "Lei Ordinária",
        "Lei Complementar",
        "Decreto-Lei",
        "Emenda Constitucional",
        "Medida Provisória",
        "Decreto Legislativo",
        "Ato da Mesa",
        "Ato do Presidente Sem Número",
        "Ato da Presidência Sem Número",
        "Decisão da Mesa Sem Número",
        "Resolução",
        "Ato",
        "Ato Sem Número",
    ]
    for t in required:
        assert t in TYPES, f"TYPES missing required key: {t!r}"


class TestTypeResolution:
    def test_resolve_norm_type_prefers_metadata_slug(self):
        scraper = build_unit_scraper()
        assert (
            scraper._resolve_norm_type(
                "Lei nº 15.323, de 6 de Janeiro de 2026",
                metadata_url="https://www2.camara.leg.br/legin/fed/lei/2026/lei-15323-6-janeiro-2026-798626-norma-pl.html",
            )
            == "Lei Ordinária"
        )

    def test_resolve_norm_type_maps_slug_only_titles(self):
        scraper = build_unit_scraper()
        assert (
            scraper._resolve_norm_type(
                "Carta de Lei  de 29 de Novembro de 1808",
                metadata_url="https://www2.camara.leg.br/legin/fed/carlei_sn/anterioresa1824/cartadelei-40273-29-novembro-1808-572462-norma-pe.html",
            )
            == "Carta de Lei"
        )


class TestListingParsing:
    def test_parse_export_documents_extracts_metadata(self):
        scraper = build_unit_scraper()
        soup = BeautifulSoup(
            '\n            <html><body>\n              <div id="impressaoPDF">\n                <ul class="busca-resultados">\n                  <li>\n                    <a href="https://www2.camara.leg.br/legin/fed/decret/example-norma.html">\n                      Decreto nº 1\n                    </a>\n                    <p><span class="bold color-gray">Ementa:</span> Dispõe sobre teste.</p>\n                    <p><span class="bold color-gray">Situação: </span>Não consta revogação expressa</p>\n                  </li>\n                </ul>\n              </div>\n            </body></html>\n            ',
            "lxml",
        )
        docs = scraper._parse_export_documents(soup)
        assert docs == [
            {
                "title": "Decreto nº 1",
                "summary": "Dispõe sobre teste.",
                "metadata_url": "https://www2.camara.leg.br/legin/fed/decret/example-norma.html",
                "situation": "Não consta revogação expressa",
            }
        ]


class TestExtractTotalResults:
    """Unit tests for CamaraDepScraper._extract_total_results."""

    @staticmethod
    def _wrap(inner_html: str) -> BeautifulSoup:
        return BeautifulSoup(f"<html><body>{inner_html}</body></html>", "lxml")

    def test_extracts_count_from_well_formed_div(self):
        soup = self._wrap(
            '<div class="busca-info__resultado busca-info__resultado--informado">  Foram encontrados 42</div>'
        )
        assert CamaraDepScraper._extract_total_results(soup) == 42

    def test_returns_none_when_div_missing(self):
        soup = self._wrap("<p>nothing here</p>")
        assert CamaraDepScraper._extract_total_results(soup) is None

    def test_returns_none_when_text_has_no_number(self):
        soup = self._wrap(
            '<div class="busca-info__resultado busca-info__resultado--informado">  Nenhum documento encontrado</div>'
        )
        assert CamaraDepScraper._extract_total_results(soup) is None

    def test_extracts_large_count(self):
        soup = self._wrap(
            '<div class="busca-info__resultado busca-info__resultado--informado">  Encontrados 12345</div>'
        )
        assert CamaraDepScraper._extract_total_results(soup) == 12345


class TestParseListingPageDocuments:
    """Unit tests for CamaraDepScraper._parse_listing_page_documents."""

    def test_parses_single_result_item(self):
        scraper = build_unit_scraper()
        soup = BeautifulSoup(
            '\n            <ul>\n              <li class="busca-resultados__item">\n                <h3 class="busca-resultados__cabecalho">\n                  <a href="https://www2.camara.leg.br/legin/fed/decret/2020/norma.html">\n                    Decreto nº 10.000\n                  </a>\n                </h3>\n                <p class="busca-resultados__descricao js-fade-read-more">\n                  Ementa: Dispõe sobre coisas.\n                </p>\n                <p class="busca-resultados__situacao">\n                  Situação: Não consta revogação expressa\n                </p>\n              </li>\n            </ul>\n            ',
            "lxml",
        )
        docs = scraper._parse_listing_page_documents(soup)
        assert len(docs) == 1
        assert docs[0]["title"] == "Decreto nº 10.000"
        assert docs[0]["summary"] == "Dispõe sobre coisas."
        assert docs[0]["situation"] == "Não consta revogação expressa"
        assert docs[0]["metadata_url"].endswith("norma.html")

    def test_skips_items_without_heading(self):
        scraper = build_unit_scraper()
        soup = BeautifulSoup(
            '\n            <ul>\n              <li class="busca-resultados__item">\n                <p>No heading here</p>\n              </li>\n            </ul>\n            ',
            "lxml",
        )
        assert scraper._parse_listing_page_documents(soup) == []

    def test_skips_items_without_anchor(self):
        scraper = build_unit_scraper()
        soup = BeautifulSoup(
            '\n            <ul>\n              <li class="busca-resultados__item">\n                <h3 class="busca-resultados__cabecalho">\n                  Plain text, no link\n                </h3>\n              </li>\n            </ul>\n            ',
            "lxml",
        )
        assert scraper._parse_listing_page_documents(soup) == []

    def test_handles_missing_summary_and_situation(self):
        scraper = build_unit_scraper()
        soup = BeautifulSoup(
            '\n            <ul>\n              <li class="busca-resultados__item">\n                <h3 class="busca-resultados__cabecalho">\n                  <a href="https://example.com/doc">Decreto nº 5</a>\n                </h3>\n              </li>\n            </ul>\n            ',
            "lxml",
        )
        docs = scraper._parse_listing_page_documents(soup)
        assert len(docs) == 1
        assert docs[0]["summary"] == ""
        assert docs[0]["situation"] == ""

    def test_parses_multiple_items(self):
        scraper = build_unit_scraper()
        soup = BeautifulSoup(
            '\n            <ul>\n              <li class="busca-resultados__item">\n                <h3 class="busca-resultados__cabecalho">\n                  <a href="https://example.com/d1">Lei nº 1</a>\n                </h3>\n              </li>\n              <li class="busca-resultados__item">\n                <h3 class="busca-resultados__cabecalho">\n                  <a href="https://example.com/d2">Lei nº 2</a>\n                </h3>\n              </li>\n            </ul>\n            ',
            "lxml",
        )
        docs = scraper._parse_listing_page_documents(soup)
        assert len(docs) == 2
        assert docs[0]["title"] == "Lei nº 1"
        assert docs[1]["title"] == "Lei nº 2"


class TestFacetsAndDeterministicListing:
    def test_extract_type_facets_parses_refine_busca_links(self):
        soup = BeautifulSoup(
            """
            <html><body>
              <aside class="refine-busca">
                <a href="https://www.camara.leg.br/legislacao/busca?tipo=Decreto Legislativo&ano=2012">
                  Decreto Legislativo 590 filtros encontrados
                </a>
                <a href="https://www.camara.leg.br/legislacao/busca?tipo=Lei Ordinária&ano=2012">
                  Lei Ordinária 193 filtros encontrados
                </a>
                <a href="https://www.camara.leg.br/legislacao/busca?tipo=&ano=2012">Todos 783</a>
              </aside>
            </body></html>
            """,
            "lxml",
        )
        facets = CamaraDepScraper._extract_type_facets(soup)
        assert facets == [
            ("Decreto+Legislativo", 590),
            ("Lei+Ordin%C3%A1ria", 193),
        ]

    @pytest.mark.asyncio
    async def test_list_documents_uses_export_for_small_year(self):
        scraper = build_unit_scraper()
        listing_html = """
        <html><body>
          <div class="busca-info__resultado busca-info__resultado--informado">Foram encontrados 25</div>
        </body></html>
        """
        export_items = "".join(
            f'<li><a href="https://www2.camara.leg.br/legin/fed/lei/2012/lei-{i}.html">Lei nº {i}</a>'
            f"<p>Ementa: Ementa {i}.</p><p>Situação: Vigente</p></li>"
            for i in range(1, 26)
        )
        export_html = f'<html><body><div id="impressaoPDF"><ul>{export_items}</ul></div></body></html>'

        async def fake_request(url: str, **_kw):
            if "busca/exportar?" in url:
                return make_mock_response(export_html)
            return make_mock_response(listing_html)

        scraper.http.request = AsyncMock(side_effect=fake_request)
        refs = [r async for r in scraper.list_documents(2012)]
        assert len(refs) == 25
        assert scraper._result.errors == 0
        assert any(
            "busca/exportar?" in call.args[0]
            for call in scraper.http.request.await_args_list
        )

    @pytest.mark.asyncio
    async def test_list_documents_partitions_by_facets_and_bisects_large_type(self):
        scraper = build_unit_scraper()
        year_html = """
        <html><body>
          <div class="busca-info__resultado busca-info__resultado--informado">Foram encontrados 305</div>
          <aside class="refine-busca">
            <a href="https://www.camara.leg.br/legislacao/busca?tipo=Decreto Legislativo&ano=2012">
              Decreto Legislativo 302 filtros encontrados
            </a>
            <a href="https://www.camara.leg.br/legislacao/busca?tipo=Lei Ordinária&ano=2012">
              Lei Ordinária 3 filtros encontrados
            </a>
          </aside>
        </body></html>
        """

        def _make_export(prefix: str, start: int, count: int) -> str:
            lis = "".join(
                f'<li><a href="https://www2.camara.leg.br/legin/fed/{prefix}/2012/{prefix}-{i}.html">'
                f"Norma {prefix} {i}</a><p>Ementa: E {i}.</p></li>"
                for i in range(start, start + count)
            )
            return (
                f'<html><body><div id="impressaoPDF"><ul>{lis}</ul></div></body></html>'
            )

        async def fake_request(url: str, **_kw):
            if "tipo=&" in url or url.endswith("tipo="):
                return make_mock_response(year_html)
            if "tipo=Lei+Ordin%C3%A1ria" in url:
                return make_mock_response(_make_export("lei", 1, 3))
            if "dataInicio=01/01/2012&dataFim=31/12/2012" in url:
                return make_mock_response(
                    '<div class="busca-info__resultado busca-info__resultado--informado">302</div>'
                )
            if "dataInicio=01/01/2012&dataFim=01/07/2012" in url:
                if "exportar" in url:
                    return make_mock_response(_make_export("decleg", 1, 150))
                return make_mock_response(
                    '<div class="busca-info__resultado busca-info__resultado--informado">150</div>'
                )
            if "dataInicio=02/07/2012&dataFim=31/12/2012" in url:
                if "exportar" in url:
                    return make_mock_response(_make_export("decleg", 151, 152))
                return make_mock_response(
                    '<div class="busca-info__resultado busca-info__resultado--informado">152</div>'
                )
            raise AssertionError(f"Unexpected URL: {url}")

        scraper.http.request = AsyncMock(side_effect=fake_request)
        refs = [r async for r in scraper.list_documents(2012)]
        assert len(refs) == 305
        assert len({r["document_url"] for r in refs}) == 305
        assert scraper._result.errors == 0

    @pytest.mark.asyncio
    async def test_list_documents_records_error_when_unique_count_short(self):
        scraper = make_scraper(CamaraDepScraper, store=NullSink())
        listing_html = """
        <html><body>
          <div class="busca-info__resultado busca-info__resultado--informado">Foram encontrados 5</div>
          <ul>
            <li class="busca-resultados__item">
              <h3 class="busca-resultados__cabecalho">
                <a href="https://www2.camara.leg.br/legin/fed/lei/2012/lei-1.html">Lei nº 1</a>
              </h3>
            </li>
          </ul>
        </body></html>
        """
        scraper.http.request = AsyncMock(return_value=make_mock_response(listing_html))
        refs = [r async for r in scraper.list_documents(2012)]
        assert len(refs) == 1
        assert scraper._result.errors == 1


class TestFetchFormattingAndEmenta:
    @pytest.mark.asyncio
    async def test_fetch_separates_dir_amended_articles_and_drops_nested_ementa(self):
        scraper = build_unit_scraper()
        summary = "Altera dispositivos do Regulamento dos Serviços de Radiodifusão."
        doc_html = f"""
        <html><body>
          <div id="content">
            <h1>Decreto nº 7.670, de 16 de Janeiro de 2012</h1>
            <p class="ementa"><p>{summary}</p></p>
            <div class="texto">
              <p>A PRESIDENTA DA REPÚBLICA decreta:</p>
              <p>Art. 1º O regulamento passa a vigorar com as seguintes alterações:</p>
              <dir>"Art. 28. Texto do artigo vinte e oito." (NR)</dir><dir>"Art. 29. Texto do artigo vinte e nove." (NR)</dir>
            </div>
          </div>
        </body></html>
        """
        text_url = "https://www2.camara.leg.br/legin/fed/decret/2012/decreto-7670-publicacaooriginal.html"
        scraper.http.request = AsyncMock(return_value=make_mock_response(doc_html))
        scraper._get_document_text_link = AsyncMock(
            return_value={
                "title": "Decreto nº 7.670, de 16 de Janeiro de 2012",
                "_norm_type": "Decreto",
                "summary": summary,
                "situation": "Não consta revogação expressa",
                "metadata_url": "https://www2.camara.leg.br/legin/fed/decret/2012/decreto-7670-norma.html",
                "document_url": text_url,
            }
        )
        doc = await scraper.fetch(
            {
                "year": 2012,
                "type": "Decreto",
                "title": "Decreto nº 7.670, de 16 de Janeiro de 2012",
                "summary": summary,
                "situation": "Não consta revogação expressa",
                "metadata_url": "https://www2.camara.leg.br/legin/fed/decret/2012/decreto-7670-norma.html",
            }
        )
        assert doc is not None
        assert summary not in doc.text_markdown
        assert '(NR)"Art. 29' not in doc.text_markdown
        assert '"Art. 28.' in doc.text_markdown
        assert '"Art. 29.' in doc.text_markdown
        # Verify Art. 28 and Art. 29 are on separate lines.
        for line in doc.text_markdown.splitlines():
            assert not ("Art. 28." in line and "Art. 29." in line)

    @pytest.mark.asyncio
    async def test_fetch_empty_ementa_preserves_art1_when_summary_empty(self):
        scraper = build_unit_scraper()
        doc_html = """
        <html><body>
          <div class="texto">
            <p class="ementa"></p>
            <p>Art. 1º Fica instituído o programa federal de incentivo à pesquisa científica.</p>
            <p class="ementa"></p>
            <p>Artigo 2º O programa atenderá todas as regiões do país.</p>
            <p class="ementa"></p>
            <p>§ 1º O regulamento disporá sobre os critérios de seleção.</p>
          </div>
        </body></html>
        """
        text_url = "https://www2.camara.leg.br/legin/fed/lei/2012/lei-1-publicacaooriginal.html"
        scraper.http.request = AsyncMock(return_value=make_mock_response(doc_html))
        scraper._get_document_text_link = AsyncMock(
            return_value={
                "title": "Lei nº 1, de 2012",
                "_norm_type": "Lei Ordinária",
                "summary": "",
                "situation": "Não consta revogação expressa",
                "metadata_url": "https://www2.camara.leg.br/legin/fed/lei/2012/lei-1-norma.html",
                "document_url": text_url,
            }
        )
        doc = await scraper.fetch(
            {
                "year": 2012,
                "type": "Lei Ordinária",
                "title": "Lei nº 1, de 2012",
                "summary": "",
                "situation": "Não consta revogação expressa",
                "metadata_url": "https://www2.camara.leg.br/legin/fed/lei/2012/lei-1-norma.html",
            }
        )
        assert doc is not None
        assert "Art. 1º Fica instituído" in doc.text_markdown
        assert "Artigo 2º O programa" in doc.text_markdown
        assert "§ 1º O regulamento" in doc.text_markdown

    @pytest.mark.asyncio
    async def test_fetch_pdf_downloads_once_and_forwards_pdf_executor(
        self, monkeypatch
    ):
        from legisbr.scrapers.federal import camara as camara_mod

        scraper = make_scraper(CamaraDepScraper, pdf_executor="thread", pdf_workers=2)
        pdf_bytes = b"%PDF-1.4\nfake pdf payload"
        text_url = "https://www2.camara.leg.br/legin/fed/lei/2012/lei-2.pdf"
        scraper.http.request = AsyncMock(
            return_value=make_mock_response(pdf_bytes, content_type="application/pdf")
        )
        scraper._get_document_text_link = AsyncMock(
            return_value={
                "title": "Lei nº 2, de 2012",
                "_norm_type": "Lei Ordinária",
                "summary": "Ementa teste.",
                "situation": "Não consta revogação expressa",
                "metadata_url": "https://www2.camara.leg.br/legin/fed/lei/2012/lei-2-norma.html",
                "document_url": text_url,
            }
        )
        fake_b2m = AsyncMock(
            return_value="Art. 1º Texto da norma federal extraído do PDF com sucesso."
        )
        monkeypatch.setattr(camara_mod, "bytes_to_markdown", fake_b2m)

        doc = await scraper.fetch(
            {
                "year": 2012,
                "type": "Lei Ordinária",
                "title": "Lei nº 2, de 2012",
                "summary": "Ementa teste.",
                "situation": "Não consta revogação expressa",
                "metadata_url": "https://www2.camara.leg.br/legin/fed/lei/2012/lei-2-norma.html",
            }
        )
        assert doc is not None
        assert scraper.http.request.await_count == 1
        assert doc.raw == pdf_bytes
        assert doc.raw_ext == ".pdf"
        assert fake_b2m.await_args.kwargs["pdf_executor"] == "thread"
        assert fake_b2m.await_args.kwargs["pdf_workers"] == 2

    @pytest.mark.asyncio
    async def test_list_documents_reraises_cancelled_error_from_facets(self):
        scraper = build_unit_scraper()
        year_html = """
        <html><body>
          <div class="busca-info__resultado busca-info__resultado--informado">Foram encontrados 305</div>
          <aside class="refine-busca">
            <a href="https://www.camara.leg.br/legislacao/busca?tipo=Decreto&ano=2012">
              Decreto 305 filtros encontrados
            </a>
          </aside>
        </body></html>
        """
        scraper.http.request = AsyncMock(return_value=make_mock_response(year_html))
        scraper._collect_slice = AsyncMock(side_effect=asyncio.CancelledError())
        with pytest.raises(asyncio.CancelledError):
            _ = [r async for r in scraper.list_documents(2012)]

    @pytest.mark.asyncio
    async def test_fetch_chains_original_exception_cause(self):
        scraper = build_unit_scraper()
        scraper._get_document_text_link = AsyncMock(
            return_value={
                "title": "Lei nº 3, de 2012",
                "_norm_type": "Lei Ordinária",
                "summary": "",
                "situation": "Não consta revogação expressa",
                "metadata_url": "https://www2.camara.leg.br/legin/fed/lei/2012/lei-3-norma.html",
                "document_url": "https://www2.camara.leg.br/legin/fed/lei/2012/lei-3.html",
            }
        )
        root_exc = RuntimeError("boom")
        scraper.http.request = AsyncMock(side_effect=root_exc)
        with pytest.raises(ValueError, match="boom") as exc_info:
            await scraper.fetch(
                {
                    "year": 2012,
                    "type": "Lei Ordinária",
                    "title": "Lei nº 3, de 2012",
                    "summary": "",
                    "situation": "Não consta revogação expressa",
                    "metadata_url": "https://www2.camara.leg.br/legin/fed/lei/2012/lei-3-norma.html",
                }
            )
        assert exc_info.value.__cause__ is root_exc


class TestCamaraRegressions:
    def test_alvara_and_all_types_urls_are_properly_encoded(self):
        scraper = build_unit_scraper()
        assert TYPES["Alvará"] == "Alvar%C3%A1"
        for val in TYPES.values():
            url = scraper._format_search_url("2024", val)
            assert url.isascii(), f"Non-ASCII URL for {val!r}: {url}"
            assert "%25" not in url, f"Double-encoded URL for {val!r}: {url}"

    def test_extract_total_results_strips_thousands_dots(self):
        soup = BeautifulSoup(
            '<div class="busca-info__resultado busca-info__resultado--informado">Foram encontrados 1.234</div>',
            "lxml",
        )
        assert CamaraDepScraper._extract_total_results(soup) == 1234

    @pytest.mark.asyncio
    async def test_collect_by_date_range_raises_when_sub_total_none(self):
        from datetime import date

        scraper = build_unit_scraper()
        scraper.http.request = AsyncMock(
            return_value=make_mock_response("<html><body>Erro</body></html>")
        )
        with pytest.raises(ValueError, match="result count"):
            await scraper._collect_by_date_range(
                2020, "", date(2020, 1, 1), date(2020, 1, 31)
            )

    @pytest.mark.asyncio
    async def test_relative_hrefs_resolved_and_document_url_fallback(self):
        scraper = build_unit_scraper()
        listing_soup = BeautifulSoup(
            '<ul><li class="busca-resultados__item">'
            '<h3 class="busca-resultados__cabecalho">'
            '<a href="/legin/fed/lei/2020/lei-1.html">Lei nº 1</a>'
            "</h3></li></ul>",
            "lxml",
        )
        docs = scraper._parse_listing_page_documents(listing_soup)
        assert (
            docs[0]["metadata_url"]
            == "https://www.camara.leg.br/legin/fed/lei/2020/lei-1.html"
        )

        export_soup = BeautifulSoup(
            '<div id="impressaoPDF"><ul><li><a href="/legin/fed/lei/2020/lei-2.html">Lei nº 2</a></li></ul></div>',
            "lxml",
        )
        edocs = scraper._parse_export_documents(export_soup)
        assert (
            edocs[0]["metadata_url"]
            == "https://www.camara.leg.br/legin/fed/lei/2020/lei-2.html"
        )

        # Fallback to document_url in _get_document_text_link when metadata_url is omitted
        meta_url = "https://www2.camara.leg.br/legin/fed/lei/2020/lei-1-norma.html"
        scraper.http.request = AsyncMock(
            return_value=make_mock_response(
                '<div class="sessao"><a href="lei-1-publicacaooriginal.html">Texto - Publicação Original</a></div>'
            )
        )
        resolved = await scraper._get_document_text_link(
            {"title": "Lei nº 1", "document_url": meta_url}, "Lei Ordinária"
        )
        scraper.http.request.assert_awaited_once_with(meta_url)
        assert (
            resolved["document_url"]
            == "https://www2.camara.leg.br/legin/fed/lei/2020/lei-1-publicacaooriginal.html"
        )

    @pytest.mark.asyncio
    async def test_search_refs_dedupes_normalizes_number_and_prefers_url_year(self):
        from urllib.parse import parse_qs, urlsplit

        from legisbr.core.query import Query

        scraper = build_unit_scraper()
        assert (
            CamaraDepScraper._extract_year_from_ref(
                {
                    "title": "Lei nº 14.133, altera norma de 2024",
                    "metadata_url": "https://www2.camara.leg.br/legin/fed/lei/2021/lei-14133.html",
                }
            )
            == 2021
        )

        page1 = """
        <html><body>
          <div class="busca-info__resultado busca-info__resultado--informado">Mostrando 1-20 de 25</div>
          <ul>
            <li class="busca-resultados__item">
              <h3 class="busca-resultados__cabecalho">
                <a href="https://www2.camara.leg.br/legin/fed/lei/2021/lei-14133.html">Lei nº 14.133, de 2021</a>
              </h3>
            </li>
          </ul>
        </body></html>
        """
        page2 = """
        <html><body>
          <ul>
            <li class="busca-resultados__item">
              <h3 class="busca-resultados__cabecalho">
                <a href="https://www2.camara.leg.br/legin/fed/lei/2021/lei-14133.html">Lei nº 14.133, de 2021</a>
              </h3>
            </li>
          </ul>
        </body></html>
        """
        scraper.http.request = AsyncMock(
            side_effect=[make_mock_response(page1), make_mock_response(page2)]
        )
        refs = [
            r
            async for r in scraper.search_refs(
                Query(years=2021, number="14.133", limit=10), strict_native=True
            )
        ]
        assert len(refs) == 1
        qs = parse_qs(
            urlsplit(scraper.http.request.await_args_list[0].args[0]).query,
            keep_blank_values=True,
        )
        assert qs["numero"] == ["14133"]

    @pytest.mark.asyncio
    async def test_search_refs_reports_malformed_page_and_accepts_empty_marker(self):
        from legisbr.core.query import Query

        scraper = build_unit_scraper()
        # 1) Unparseable error page with no count, no items, and no empty-results marker -> reported error
        scraper.http.request = AsyncMock(
            return_value=make_mock_response(
                "<html><body><h1>Serviço temporariamente indisponível</h1></body></html>"
            )
        )
        errors: list[Exception] = []
        refs = [
            r
            async for r in scraper.search_refs(
                Query(years=2024, number="999999"),
                strict_native=True,
                on_error=lambda _ref, exc: errors.append(exc),
            )
        ]
        assert refs == []
        assert len(errors) == 1
        assert isinstance(errors[0], ValueError)

        # 2) Explicit empty-results banner -> clean empty result with zero errors
        scraper.http.request = AsyncMock(
            return_value=make_mock_response(
                '<html><body><div class="busca-info__resultado busca-info__resultado--informado">  Nenhum documento encontrado</div></body></html>'
            )
        )
        errors.clear()
        refs = [
            r
            async for r in scraper.search_refs(
                Query(years=2024, number="999999"),
                strict_native=True,
                on_error=lambda _ref, exc: errors.append(exc),
            )
        ]
        assert refs == []
        assert errors == []

    @pytest.mark.asyncio
    async def test_empty_banner_in_list_documents_and_date_bisection_returns_empty(
        self,
    ):
        from datetime import date

        empty_html = (
            "<html><body>"
            '<div class="busca-info__resultado busca-info__resultado--informado">'
            "Nenhum documento encontrado</div>"
            "</body></html>"
        )
        scraper = build_unit_scraper()
        scraper.http.request = AsyncMock(return_value=make_mock_response(empty_html))

        refs = [r async for r in scraper.list_documents(1808)]
        assert refs == []

        sub_docs = await scraper._collect_by_date_range(
            2024, "Decreto", date(2024, 1, 1), date(2024, 1, 7)
        )
        assert sub_docs == []

        # Truly malformed HTML without empty banner still raises ValueError.
        scraper.http.request = AsyncMock(
            return_value=make_mock_response(
                "<html><body><h1>Erro 500</h1></body></html>"
            )
        )
        with pytest.raises(ValueError, match="result count"):
            _ = [r async for r in scraper.list_documents(2024)]
        with pytest.raises(ValueError, match="result count"):
            await scraper._collect_by_date_range(
                2024, "Decreto", date(2024, 1, 1), date(2024, 1, 7)
            )

    @pytest.mark.asyncio
    async def test_iter_year_refs_narrows_natively_by_types(self):
        from urllib.parse import parse_qs, urlsplit

        page_html = """
        <html><body>
          <div class="busca-info__resultado busca-info__resultado--informado">Mostrando 1-1 de 1</div>
          <ul>
            <li class="busca-resultados__item">
              <h3 class="busca-resultados__cabecalho">
                <a href="https://www2.camara.leg.br/legin/fed/emecon/2024/emendaconstitucional-133.html">
                  Emenda Constitucional nº 133, de 2024
                </a>
              </h3>
            </li>
          </ul>
        </body></html>
        """
        scraper = build_unit_scraper()
        scraper.http.request = AsyncMock(return_value=make_mock_response(page_html))

        refs = [
            r async for r in scraper._iter_year_refs(2024, ["Emenda Constitucional"])
        ]
        assert len(refs) == 1
        assert refs[0]["type"] == "Emenda Constitucional"
        assert scraper.http.request.await_count == 1
        qs = parse_qs(
            urlsplit(scraper.http.request.await_args.args[0]).query,
            keep_blank_values=True,
        )
        assert qs["ano"] == ["2024"]
        assert qs["tipo"] == ["Emenda Constitucional"]
