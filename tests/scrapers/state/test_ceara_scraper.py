"Parser and metadata regression tests for ceara_scraper."

from __future__ import annotations

from collections import defaultdict
from unittest.mock import AsyncMock

import pytest
from bs4 import BeautifulSoup
from conftest import make_mock_response, make_scraper
from parser_assertions import (
    ScraperClassTests,
    SituationsConstantTests,
    TypesConstantTests,
)

from legisbr.core.http import HttpError
from legisbr.scrapers.states.ce import SITUATIONS, TYPES, CearaAleceScraper


def _make_scraper(**kwargs) -> CearaAleceScraper:
    """Instantiate CearaAleceScraper with injected dependencies."""
    defaults = {
        "params": {"categoria": "", "page": 1},
        "_prefetched_docs": defaultdict(lambda: defaultdict(list)),
        "year_start": 1968,
        "year_end": 2026,
    }
    defaults.update(kwargs)
    return make_scraper(CearaAleceScraper, **defaults)


def _make_paginated_html(count: int = 3, norm_type: str = "Ato Normativo") -> str:
    """Build HTML for paginated scraper pages (6-td rows)."""
    rows = ""
    for i in range(1, count + 1):
        rows += f'\n        <tr>\n            <td>{i:04d}/2020</td>\n            <td>2020-01-{i:02d}</td>\n            <td>Ementa do ato {i}</td>\n            <td>Aprovado</td>\n            <td>Publicado</td>\n            <td><a href="https://www.al.ce.gov.br/doc/{i}">Ver</a></td>\n        </tr>'
    return f"<html><body><table><tr><th>Nr</th></tr>{rows}</table></body></html>"


def _make_static_index_html(
    count: int = 2, norm_type: str = "Emenda Constitucional"
) -> str:
    """Build HTML for static index pages (tds[0]=title with link, tds[1]=summary)."""
    rows = ""
    for i in range(1, count + 1):
        rows += f'\n        <tr>\n            <td><a href="emenda{i}.htm">Emenda Constitucional Nº {i}, DE 01.06.20{i:02d}</a></td>\n            <td>Ementa emenda {i}</td>\n        </tr>'
    return f"<html><body><table><tr><th>Título</th><th>Ementa</th></tr>{rows}</table></body></html>"


class TestTypesConstant(TypesConstantTests):
    TYPES = TYPES
    EXPECTED_COUNT = 7
    REQUIRED_KEYS = {"Emenda Constitucional", "Lei Complementar", "Lei Ordinária"}
    REQUIRE_INT_VALUES = False


class TestSituationsConstant(SituationsConstantTests):
    SITUATIONS = SITUATIONS
    EXPECTED_TYPE = dict
    EXPECTED_EMPTY = False

    def test_nao_consta_key_present(self):
        assert "Não consta" in SITUATIONS


class TestClassAttributes(ScraperClassTests):
    SCRAPER_CLS = CearaAleceScraper
    STATE_NAME = "Ceara"

    def test_paginated_types_class_set(self):
        assert CearaAleceScraper.PAGINATED_TYPES == {
            "Ato Deliberativo",
            "Ato Normativo",
            "Resolução",
        }

    def test_static_index_types_class_set(self):
        assert CearaAleceScraper.STATIC_INDEX_TYPES == {
            "Emenda Constitucional",
            "Lei Complementar",
            "Decreto Legislativo",
        }

    def test_parallel_types_enabled_without_overriding_list_documents(self):
        from legisbr.core.scraper import BaseScraper

        assert CearaAleceScraper.parallel_types is True
        assert CearaAleceScraper.list_documents is BaseScraper.list_documents


class TestFormatSearchUrl:
    def test_contains_categoria_param(self):
        scraper = _make_scraper()
        url = scraper._format_search_url("ato-normativo", 1)
        assert "categoria=ato-normativo" in url

    def test_contains_page_param(self):
        scraper = _make_scraper()
        url = scraper._format_search_url("resolucao", 3)
        assert "page=3" in url

    def test_base_url_included(self):
        scraper = _make_scraper()
        url = scraper._format_search_url("ato-normativo", 1)
        assert "al.ce.gov.br" in url

    def test_no_shared_mutation(self):
        scraper = _make_scraper()
        url1 = scraper._format_search_url("ato-normativo", 1)
        url2 = scraper._format_search_url("resolucao", 2)
        assert "ato-normativo" in url1
        assert "resolucao" in url2
        assert "ato-normativo" not in url2


class TestConstructUrl:
    def test_https_passthrough(self):
        scraper = _make_scraper()
        url = scraper.construct_url(
            "Lei Ordinária", "https://example.com/lei.htm", 2020
        )
        assert url == "https://example.com/lei.htm"

    def test_http_normalized_to_https(self):
        scraper = _make_scraper()
        url = scraper.construct_url(
            "Lei Ordinária",
            "http://www2.al.ce.gov.br/legislativo/legislacao5/leis85/11120.htm",
            1985,
        )
        assert (
            url == "https://www2.al.ce.gov.br/legislativo/legislacao5/leis85/11120.htm"
        )

    def test_file_protocol_rewrite(self):
        scraper = _make_scraper()
        link = "file:///\\\\10.85.100.8\\10.85.100.8\\legislativo\\legislacao5\\leis2014\\15517.htm"
        url = scraper.construct_url("Emenda Constitucional", link, None)
        assert "al.ce.gov.br" in url
        assert "15517.htm" in url
        assert "file://" not in url

    def test_lei_complementar_base_url(self):
        scraper = _make_scraper()
        url = scraper.construct_url("Lei Complementar", "lc001.htm", None)
        assert "al.ce.gov.br" in url
        assert "ementario" in url

    def test_decreto_legislativo_base_url(self):
        scraper = _make_scraper()
        url = scraper.construct_url("Decreto Legislativo", "decleg001.htm", None)
        assert "decleg" in url

    def test_lei_ordinaria_injects_year_folder(self):
        scraper = _make_scraper()
        url = scraper.construct_url("Lei Ordinária", "lei001.htm", 2020)
        assert "leis2020" in url
        assert "lei001.htm" in url


class TestGetDocsLinks:
    @pytest.mark.asyncio
    async def test_happy_path_returns_docs(self):
        scraper = _make_scraper()
        html = _make_paginated_html(3, "Ato Normativo")
        soup = BeautifulSoup(html, "lxml")
        docs = await scraper._get_docs_links(
            "Ato Normativo", "https://example.com", soup=soup
        )
        assert len(docs) == 3
        for doc in docs:
            assert "title" in doc
            assert "year" in doc
            assert "document_url" in doc
            assert "summary" in doc

    @pytest.mark.asyncio
    async def test_empty_tag_returns_empty(self):
        scraper = _make_scraper()
        html = '<html><body><p class="mt-5">Nenhum dado localizado</p></body></html>'
        soup = BeautifulSoup(html, "lxml")
        docs = await scraper._get_docs_links(
            "Ato Normativo", "https://example.com", soup=soup
        )
        assert docs == []

    @pytest.mark.asyncio
    async def test_title_includes_norm_type(self):
        scraper = _make_scraper()
        html = _make_paginated_html(1, "Resolução")
        soup = BeautifulSoup(html, "lxml")
        docs = await scraper._get_docs_links(
            "Resolução", "https://example.com", soup=soup
        )
        assert len(docs) == 1
        assert docs[0]["title"].startswith("Resolução")

    @pytest.mark.asyncio
    async def test_second_table_preferred(self):
        """When 2+ tables exist the second is used."""
        scraper = _make_scraper()
        inner = _make_paginated_html(2, "Ato Normativo")
        html = (
            f"<html><body><table><tr><td>dummy</td></tr></table>{inner}</body></html>"
        )
        soup = BeautifulSoup(html, "lxml")
        docs = await scraper._get_docs_links(
            "Ato Normativo", "https://example.com", soup=soup
        )
        assert len(docs) == 2


class TestGetDocsLinksMalformedRows:
    """Rows that don't match the expected 6-td format are silently skipped."""

    @pytest.mark.asyncio
    async def test_rows_with_wrong_td_count_are_skipped(self):
        """Only rows with exactly 6 <td> cells are parsed; others are ignored."""
        scraper = _make_scraper()
        html = '<html><body><table><tr><th>Nr</th></tr><tr><td>0001/2020</td><td>2020-01-01</td><td>Ementa</td><td>Ok</td><td>Ok</td><td><a href="https://example.com/1">Ver</a></td></tr><tr><td>Bad</td><td>only two</td></tr><tr><td>Single</td></tr><tr><td>0002/2020</td><td>2020-01-02</td><td>Ementa 2</td><td>Ok</td><td>Ok</td><td><a href="https://example.com/2">Ver</a></td></tr></table></body></html>'
        soup = BeautifulSoup(html, "lxml")
        docs = await scraper._get_docs_links(
            "Ato Normativo", "https://example.com", soup=soup
        )
        assert len(docs) == 2
        assert docs[0]["document_url"] == "https://example.com/1"
        assert docs[1]["document_url"] == "https://example.com/2"

    @pytest.mark.asyncio
    async def test_header_only_table_returns_empty(self):
        """A table containing only header rows (no data rows with 6 tds) returns []."""
        scraper = _make_scraper()
        html = "<html><body><table><tr><th>Nr</th><th>Data</th><th>Ementa</th><th>Situação</th><th>Pub</th><th>Link</th></tr></table></body></html>"
        soup = BeautifulSoup(html, "lxml")
        docs = await scraper._get_docs_links(
            "Ato Normativo", "https://example.com", soup=soup
        )
        assert docs == []


_TEXT = "Art. 1º O governador do estado decreta a presente lei. " * 5


def _ref(**extra) -> dict:
    return {
        "year": 2012,
        "title": "Lei Complementar nº 120",
        "situation": "Não consta revogação expressa",
        "summary": "",
        **extra,
    }


class TestFetchOverHttp:
    async def test_paginated_type_uses_visualizar_page(self):
        scraper = _make_scraper()
        body = f'<html><body><div class="card-body"><p>{_TEXT}</p></div></body></html>'.encode()
        scraper.http.request = AsyncMock(return_value=make_mock_response(body))
        doc = await scraper.fetch(
            _ref(
                type="Resolução",
                document_url="https://www.al.ce.gov.br/legislativo/leis-e-normativos-internos/1205",
            )
        )
        url = "https://www.al.ce.gov.br/legislativo/leis-e-normativos-internos/1205/visualizar"
        scraper.http.request.assert_awaited_once_with(url)
        assert doc.document_url == url and "Art. 1º" in doc.text_markdown
        assert doc.raw == body and doc.raw_ext == ".html"

    async def test_static_index_type_uses_word_page(self):
        scraper = _make_scraper()
        body = f'<html><body><div class="Section1"><p>{_TEXT}</p></div></body></html>'.encode()
        scraper.http.request = AsyncMock(return_value=make_mock_response(body))
        doc = await scraper.fetch(
            _ref(
                type="Lei Complementar",
                document_url="https://www2.al.ce.gov.br/legislativo/ementario/lc120.htm",
                _html_link="lc120.htm",
            )
        )
        url = "https://www2.al.ce.gov.br/legislativo/ementario/lc120.htm"
        scraper.http.request.assert_awaited_once_with(url)
        assert doc.document_url == url and "Art. 1º" in doc.text_markdown
        assert doc.raw == body and doc.raw_ext == ".html"

    async def test_missing_static_page_fails_visibly(self):
        scraper = _make_scraper()
        scraper.http.request = AsyncMock(
            side_effect=HttpError("dl508", 404, "Not Found")
        )
        with pytest.raises(HttpError):
            await scraper.fetch(
                _ref(
                    type="Decreto Legislativo", document_url="x", _html_link="dl508.htm"
                )
            )

    async def test_image_only_static_page_uses_http_ocr_and_skips_spacers(self):
        ocr = AsyncMock()
        ocr.images = AsyncMock(return_value=_TEXT)
        scraper = _make_scraper(ocr=ocr)
        html = (
            b'<html><body><div class="Section1">'
            b'<img src="spacer.gif"><img src="page1.png">'
            b"</div></body></html>"
        )
        spacer = b"GIF89a" + b"\x00" * 20
        scan = b"\x89PNG\r\n\x1a\n" + b"\xff" * 256
        scraper.http.request = AsyncMock(
            side_effect=[
                make_mock_response(html),
                make_mock_response(spacer, content_type="image/gif"),
                make_mock_response(scan, content_type="image/png"),
            ]
        )
        doc = await scraper.fetch(
            _ref(
                type="Lei Complementar",
                document_url="https://www2.al.ce.gov.br/legislativo/ementario/lc120.htm",
                _html_link="lc120.htm",
            )
        )
        ocr.images.assert_awaited_once_with([scan])
        assert "Art. 1º" in doc.text_markdown
        assert doc.raw == html and doc.raw_ext == ".html"

    async def test_paginated_strips_alece_header_logo(self):
        scraper = _make_scraper()
        body = (
            '<html><body><div class="card-body">'
            '<img src="https://www.al.ce.gov.br/img/logo.jpg" alt="Logo ALECE">'
            f"<p>{_TEXT}</p></div></body></html>"
        ).encode()
        scraper.http.request = AsyncMock(return_value=make_mock_response(body))
        doc = await scraper.fetch(
            _ref(
                type="Resolução",
                document_url="https://www.al.ce.gov.br/legislativo/leis-e-normativos-internos/1205",
            )
        )
        assert scraper.http.request.await_count == 1
        assert "logo.jpg" not in doc.text_markdown
        assert "data:image/" not in doc.text_markdown

    async def test_static_strips_multiline_disclaimer_and_normalizes_summary(self):
        scraper = _make_scraper()
        index_html = (
            "<html><body><table><tr><th>T</th><th>E</th></tr>"
            '<tr><td><a href="15141.htm">LEI 15.141</a></td>'
            "<td>AUTORIZA\n  O PODER EXECUTIVO\n  A DOAR IMÓVEIS.</td></tr>"
            "</table></body></html>"
        )
        scraper.http.request = AsyncMock(return_value=make_mock_response(index_html))
        docs = await scraper._get_laws_constitution_amendments_docs_links(
            "https://www2.al.ce.gov.br/legislativo/e12.htm", "Lei Ordinária"
        )
        assert docs[0]["summary"] == "AUTORIZA O PODER EXECUTIVO A DOAR IMÓVEIS."

        page_html = (
            '<html><body><div class="Section1">'
            f"<p>{_TEXT}</p>"
            "<p><span>O\r\ntexto desta Lei não substitui o publicado no Diário Oficial.</span></p>"
            "</div></body></html>"
        ).encode()
        scraper.http.request = AsyncMock(return_value=make_mock_response(page_html))
        doc = await scraper.fetch(
            _ref(
                type="Lei Ordinária",
                document_url="https://www2.al.ce.gov.br/legislativo/legislacao5/leis2012/15141.htm",
                _html_link="15141.htm",
            )
        )
        assert "não substitui" not in doc.text_markdown

    async def test_static_preserves_operative_article_matching_o_texto_desta_lei(self):
        scraper = _make_scraper()
        page_html = (
            '<html><body><div class="Section1">'
            f"<p>{_TEXT}</p>"
            "<p>Art. 5º O texto desta Lei entra em vigor na data de sua publicação.</p>"
            "<p>Art. 6º O texto desta Lei não substitui a legislação federal aplicável.</p>"
            "<p><span>O\r\ntexto desta Lei não substitui o publicado no Diário Oficial.</span></p>"
            "</div></body></html>"
        ).encode()
        scraper.http.request = AsyncMock(return_value=make_mock_response(page_html))
        doc = await scraper.fetch(
            _ref(
                type="Lei Ordinária",
                document_url="https://www2.al.ce.gov.br/legislativo/legislacao5/leis2012/15141.htm",
                _html_link="15141.htm",
            )
        )
        assert (
            "Art. 5º O texto desta Lei entra em vigor na data de sua publicação."
            in doc.text_markdown
        )
        assert (
            "Art. 6º O texto desta Lei não substitui a legislação federal aplicável."
            in doc.text_markdown
        )
        assert "publicado no Diário Oficial" not in doc.text_markdown

    async def test_static_does_not_delete_container_div_with_disclaimer(self):
        scraper = _make_scraper()
        page_html = (
            '<html><body><div class="Section1">'
            "O texto desta Lei não substitui o publicado no Diário Oficial."
            f"<p>{_TEXT}</p>"
            "</div></body></html>"
        ).encode()
        scraper.http.request = AsyncMock(return_value=make_mock_response(page_html))
        doc = await scraper.fetch(
            _ref(
                type="Lei Ordinária",
                document_url="https://www2.al.ce.gov.br/legislativo/legislacao5/leis2012/15142.htm",
                _html_link="15142.htm",
            )
        )
        assert "Art. 1º" in doc.text_markdown
        assert "não substitui" not in doc.text_markdown

    async def test_ocr_embedded_images_resolves_relative_http_prefixed_filename(self):
        ocr = AsyncMock()
        ocr.images = AsyncMock(return_value=_TEXT)
        scraper = _make_scraper(ocr=ocr)
        html = b'<html><body><div class="Section1"><img src="http_scan.png"></div></body></html>'
        scan = b"\x89PNG\r\n\x1a\n" + b"\xff" * 256
        scraper.http.request = AsyncMock(
            side_effect=[
                make_mock_response(html),
                make_mock_response(scan, content_type="image/png"),
            ]
        )
        doc = await scraper.fetch(
            _ref(
                type="Lei Complementar",
                document_url="https://www2.al.ce.gov.br/legislativo/ementario/lc120.htm",
                _html_link="lc120.htm",
            )
        )
        assert doc is not None
        assert (
            scraper.http.request.await_args_list[1].args[0]
            == "https://www2.al.ce.gov.br/legislativo/ementario/http_scan.png"
        )

    async def test_image_only_static_page_without_ocr_fails_visibly(self):
        scraper = _make_scraper(ocr=None)
        html = b'<html><body><div class="Section1"><img src="page1.png"></div></body></html>'
        scan = b"\x89PNG\r\n\x1a\n" + b"\xff" * 256
        scraper.http.request = AsyncMock(
            side_effect=[
                make_mock_response(html),
                make_mock_response(scan, content_type="image/png"),
            ]
        )
        with pytest.raises(ValueError, match="empty|short"):
            await scraper.fetch(
                _ref(
                    type="Lei Complementar",
                    document_url="https://www2.al.ce.gov.br/legislativo/ementario/lc120.htm",
                    _html_link="lc120.htm",
                )
            )

    async def test_empty_static_page_with_no_images_fails_visibly(self):
        ocr = AsyncMock()
        ocr.images = AsyncMock(return_value=_TEXT)
        scraper = _make_scraper(ocr=ocr)
        html = b'<html><body><div class="Section1"><p>   </p></div></body></html>'
        scraper.http.request = AsyncMock(return_value=make_mock_response(html))
        with pytest.raises(ValueError, match="empty|short"):
            await scraper.fetch(
                _ref(
                    type="Lei Complementar",
                    document_url="https://www2.al.ce.gov.br/legislativo/ementario/lc120.htm",
                    _html_link="lc120.htm",
                )
            )
        ocr.images.assert_not_awaited()


class TestCearaRegressions:
    async def test_capabilities_and_setup_makes_zero_http_requests(self):
        from legisbr.core.query import SearchCapabilities
        from legisbr.core.scraper import BaseScraper

        assert CearaAleceScraper.capabilities == SearchCapabilities(
            native_year=True, native_type=True
        )
        assert CearaAleceScraper.capabilities.heavy_setup is False
        assert CearaAleceScraper.list_documents is BaseScraper.list_documents

        scraper = make_scraper(CearaAleceScraper)
        scraper.http.request = AsyncMock(
            side_effect=AssertionError("setup() must not perform HTTP requests")
        )
        await scraper.setup()
        scraper.http.request.assert_not_awaited()

    async def test_single_year_paginated_uses_texto_filter_and_drops_non_matching_years(
        self,
    ):
        from legisbr.core.query import Query

        scraper = make_scraper(CearaAleceScraper, years=range(2024, 2025))
        page1_html = (
            "<html><body><table><tr><th>Nr</th></tr>"
            "<tr><td>0001/2024</td><td>2024-01-01</td><td>Ementa 2024</td>"
            '<td>Ok</td><td>Ok</td><td><a href="https://www.al.ce.gov.br/doc/1">Ver</a></td></tr>'
            "<tr><td>0009/2025</td><td>2025-01-01</td><td>Altera norma de 2024</td>"
            '<td>Ok</td><td>Ok</td><td><a href="https://www.al.ce.gov.br/doc/9">Ver</a></td></tr>'
            "</table>"
            '<ul class="pagination">'
            '<li><a href="?categoria=ato-normativo&amp;texto=2024&amp;page=2">2</a></li>'
            '<li><a href="?categoria=ato-normativo&amp;texto=2024&amp;page=1">1</a></li>'
            "</ul></body></html>"
        )
        page2_html = (
            "<html><body><table><tr><th>Nr</th></tr>"
            "<tr><td>0002/2024</td><td>2024-01-02</td><td>Ementa 2</td>"
            '<td>Ok</td><td>Ok</td><td><a href="https://www.al.ce.gov.br/doc/2">Ver</a></td></tr>'
            "</table></body></html>"
        )
        seen_urls: list[str] = []

        async def fake_request(url: str, **_kw):
            seen_urls.append(url)
            if "page=2" in url:
                return make_mock_response(page2_html)
            return make_mock_response(page1_html)

        scraper.http.request = AsyncMock(side_effect=fake_request)
        refs = [
            r async for r in scraper.list_type(2024, "Ato Normativo", "ato-normativo")
        ]
        assert [r["document_url"] for r in refs] == [
            "https://www.al.ce.gov.br/doc/1",
            "https://www.al.ce.gov.br/doc/2",
        ]
        assert all("texto=2024" in url for url in seen_urls)
        assert len(seen_urls) == 2

        # search_refs on a full-history scraper must ALSO use ?texto={year} and narrow type!
        full_scraper = make_scraper(CearaAleceScraper, years=range(1968, 2027))
        search_urls: list[str] = []

        async def fake_search_req(url: str, **_kw):
            search_urls.append(url)
            return make_mock_response(page2_html)

        full_scraper.http.request = AsyncMock(side_effect=fake_search_req)
        found = [
            r
            async for r in full_scraper.search_refs(
                Query(years=2024, type="Resolução"), strict_native=True
            )
        ]
        assert len(found) == 1
        assert found[0]["type"] == "Resolução"
        assert len(search_urls) == 1
        assert "categoria=resolucao" in search_urls[0]
        assert "texto=2024" in search_urls[0]

    async def test_full_history_paginated_stops_early_and_caches_per_category(self):
        from legisbr.core.document import Document
        from legisbr.core.sink import NullSink

        p1 = (
            "<html><body><table><tr><th>Nr</th></tr>"
            "<tr><td>0001/2024</td><td>2024-01-01</td><td>A</td>"
            '<td>Ok</td><td>Ok</td><td><a href="https://www.al.ce.gov.br/doc/24">Ver</a></td></tr>'
            "</table>"
            '<ul class="pagination">'
            '<li><a href="?categoria=ato-normativo&amp;page=3">3</a></li>'
            "</ul></body></html>"
        )
        p2 = (
            "<html><body><table><tr><th>Nr</th></tr>"
            "<tr><td>0001/1989</td><td>1989-01-01</td><td>Old</td>"
            '<td>Ok</td><td>Ok</td><td><a href="https://www.al.ce.gov.br/doc/89">Ver</a></td></tr>'
            "</table></body></html>"
        )

        async def _fake_fetch(ref: dict) -> Document:
            return Document(
                year=int(ref["year"]),
                title=ref["title"],
                type=ref["type"],
                situation=ref["situation"],
                summary=ref.get("summary", ""),
                document_url=ref["document_url"],
                text_markdown=_TEXT,
            )

        # (a) run() with >30 years uses the descending full-catalog scan and caches across all years.
        scraper_run = make_scraper(
            CearaAleceScraper, years=range(1990, 2025), store=NullSink()
        )
        requested_run: list[str] = []

        async def fake_request_run(url: str, **_kw):
            requested_run.append(url)
            if "page=1" in url:
                return make_mock_response(p1)
            if "page=2" in url:
                return make_mock_response(p2)
            raise AssertionError(f"Should have stopped before fetching {url}")

        scraper_run.http.request = AsyncMock(side_effect=fake_request_run)
        scraper_run.fetch = AsyncMock(side_effect=_fake_fetch)
        result = await scraper_run.run(types=["Ato Normativo"])
        assert result.docs == 1
        assert result.errors == 0
        # Page 3 never requested; remaining 34 years served entirely from cache.
        assert len(requested_run) == 2
        assert all("texto=" not in u for u in requested_run)

        # (b) stream() with >30 years also uses the descending full-catalog cache.
        scraper_stream = make_scraper(
            CearaAleceScraper, years=range(1990, 2025), store=NullSink()
        )
        requested_stream: list[str] = []

        async def fake_request_stream(url: str, **_kw):
            requested_stream.append(url)
            if "page=1" in url:
                return make_mock_response(p1)
            if "page=2" in url:
                return make_mock_response(p2)
            raise AssertionError(f"Should have stopped before fetching {url}")

        scraper_stream.http.request = AsyncMock(side_effect=fake_request_stream)
        scraper_stream.fetch = AsyncMock(side_effect=_fake_fetch)
        async with scraper_stream.stream(types=["Ato Normativo"]) as docs:
            streamed = [doc async for doc in docs]
        assert len(streamed) == 1
        assert len(requested_stream) == 2
        assert all("texto=" not in u for u in requested_stream)

    async def test_list_refs_and_direct_list_type_use_fast_texto_query_even_with_full_years(
        self, monkeypatch
    ):
        from legisbr.client import AsyncClient
        from legisbr.registry import get_spec

        page_html = (
            "<html><body><table><tr><th>Nr</th></tr>"
            "<tr><td>0001/2024</td><td>2024-01-01</td><td>Ementa 2024</td>"
            '<td>Ok</td><td>Ok</td><td><a href="https://www.al.ce.gov.br/doc/24">Ver</a></td></tr>'
            "<tr><td>0009/2025</td><td>2025-01-01</td><td>Menciona 2024</td>"
            '<td>Ok</td><td>Ok</td><td><a href="https://www.al.ce.gov.br/doc/25">Ver</a></td></tr>'
            "</table></body></html>"
        )

        # Direct list_type() on a full-history scraper (>30 years) uses fast ?texto=2024.
        full_scraper = make_scraper(CearaAleceScraper, years=range(1968, 2027))
        direct_urls: list[str] = []

        async def fake_direct(url: str, **_kw):
            direct_urls.append(url)
            return make_mock_response(page_html)

        full_scraper.http.request = AsyncMock(side_effect=fake_direct)
        direct_refs = [
            r
            async for r in full_scraper.list_type(
                2024, "Ato Normativo", "ato-normativo"
            )
        ]
        assert [r["document_url"] for r in direct_refs] == [
            "https://www.al.ce.gov.br/doc/24"
        ]
        assert len(direct_urls) == 1
        assert "texto=2024" in direct_urls[0]

        # client.list_refs("ce", year=2024) constructs default spec.years (>30 years)
        # and must also use fast ?texto=2024 rather than scanning the full catalog.
        client_urls: list[str] = []

        async def fake_client_req(url: str, **_kw):
            client_urls.append(url)
            return make_mock_response(page_html)

        async with AsyncClient() as client:
            ce_http = client._get_http_client(get_spec("ce"))
            monkeypatch.setattr(
                ce_http, "request", AsyncMock(side_effect=fake_client_req)
            )
            listed = [
                ref
                async for ref in client.list_refs(
                    "ce", year=2024, types=["Ato Normativo"]
                )
            ]

        assert len(listed) == 1
        assert listed[0].url == "https://www.al.ce.gov.br/doc/24"
        assert len(client_urls) == 1
        assert "categoria=ato-normativo" in client_urls[0]
        assert "texto=2024" in client_urls[0]

    async def test_static_and_lei_ordinaria_indexes_load_lazily_once_under_concurrency(
        self,
    ):
        import asyncio

        scraper = make_scraper(CearaAleceScraper, years=range(2023, 2025))
        static_html = (
            "<html><body><table><tr><th>T</th><th>E</th></tr>"
            '<tr><td><a href="lc10.htm">LC Nº 10, de 01.06.2024</a></td><td>Ementa LC</td></tr>'
            "</table></body></html>"
        )
        lei_years_html = (
            '<table class="MsoNormalTable"><tr><th>Ano</th></tr>'
            '<tr><td><a href="LEIS2024.htm">2024</a></td></tr></table>'
        )
        lei_2024_html = (
            "<html><body><table><tr><th>T</th><th>E</th></tr>"
            '<tr><td><a href="18000.htm">LEI 18.000</a></td><td>Ementa LO</td></tr>'
            "</table></body></html>"
        )
        calls: list[str] = []

        async def fake_request(url: str, **_kw):
            calls.append(url)
            await asyncio.sleep(0.01)
            if "ementario/lc.htm" in url:
                return make_mock_response(static_html)
            if "lei_ordinaria.htm" in url:
                return make_mock_response(lei_years_html)
            if "LEIS2024.htm" in url:
                return make_mock_response(lei_2024_html)
            raise AssertionError(f"Unexpected URL: {url}")

        scraper.http.request = AsyncMock(side_effect=fake_request)

        async def collect(year: int, norm_type: str, val: str) -> list[dict]:
            return [r async for r in scraper.list_type(year, norm_type, val)]

        r_lc1, r_lc2 = await asyncio.gather(
            collect(2024, "Lei Complementar", TYPES["Lei Complementar"]),
            collect(2023, "Lei Complementar", TYPES["Lei Complementar"]),
        )
        assert len(r_lc1) == 1 and r_lc2 == []
        assert sum("ementario/lc.htm" in u for u in calls) == 1

        r_lo1, r_lo2 = await asyncio.gather(
            collect(2024, "Lei Ordinária", TYPES["Lei Ordinária"]),
            collect(2023, "Lei Ordinária", TYPES["Lei Ordinária"]),
        )
        assert len(r_lo1) == 1 and r_lo2 == []
        assert sum("lei_ordinaria.htm" in u for u in calls) == 1

    async def test_fetch_does_not_mutate_input_guards_visualizar_and_falls_back_to_document_url(
        self,
    ):
        scraper = _make_scraper()
        body = f'<html><body><div class="card-body"><p>{_TEXT}</p></div></body></html>'.encode()
        scraper.http.request = AsyncMock(return_value=make_mock_response(body))
        orig_ref = _ref(
            type="Resolução",
            document_url="https://www.al.ce.gov.br/legislativo/leis-e-normativos-internos/1205/visualizar",
        )
        snapshot = dict(orig_ref)
        doc = await scraper.fetch(orig_ref)
        assert orig_ref == snapshot
        assert doc.document_url.endswith("/1205/visualizar")
        assert not doc.document_url.endswith("/visualizar/visualizar")

        # Static doc fallback to document_url when _html_link is absent
        static_body = f'<html><body><div class="Section1"><p>{_TEXT}</p></div></body></html>'.encode()
        scraper.http.request = AsyncMock(return_value=make_mock_response(static_body))
        static_url = "https://www2.al.ce.gov.br/legislativo/ementario/lc120.htm"
        static_doc = await scraper.fetch(
            _ref(type="Lei Complementar", document_url=static_url)
        )
        scraper.http.request.assert_awaited_once_with(static_url)
        assert static_doc.document_url == static_url

    async def test_guards_empty_tables_malformed_rows_and_none_year(self):
        scraper = _make_scraper()
        with pytest.raises(ValueError, match="Malformed Ceará"):
            await scraper._get_docs_links(
                "Ato Normativo",
                "https://example.org",
                soup=BeautifulSoup("<html><body></body></html>", "lxml"),
            )
        assert (
            await scraper._get_docs_links(
                "Ato Normativo",
                "https://example.org",
                soup=BeautifulSoup(
                    '<html><body><p class="mt-5">Nenhum dado localizado.</p></body></html>',
                    "lxml",
                ),
            )
            == []
        )
        bad_paginated = BeautifulSoup(
            "<html><body><table>"
            "<tr><td>sembarra</td><td>d</td><td>e</td><td>s</td><td>p</td><td><a>nohref</a></td></tr>"
            "<tr><td>001/abc</td><td>d</td><td>e</td><td>s</td><td>p</td><td><a href='/x'>x</a></td></tr>"
            "</table></body></html>",
            "lxml",
        )
        assert (
            await scraper._get_docs_links(
                "Ato Normativo", "https://example.org", soup=bad_paginated
            )
            == []
        )

        # Relative href in paginated listing is resolved against base_url.
        rel_paginated = BeautifulSoup(
            "<html><body><table>"
            "<tr><td>0001/2024</td><td>2024-01-01</td><td>Ementa</td>"
            '<td>Ok</td><td>Ok</td><td><a href="/legislativo/doc/1">Ver</a></td></tr>'
            "</table></body></html>",
            "lxml",
        )
        rel_docs = await scraper._get_docs_links(
            "Ato Normativo", "https://example.org", soup=rel_paginated
        )
        assert len(rel_docs) == 1
        assert (
            rel_docs[0]["document_url"] == "https://www.al.ce.gov.br/legislativo/doc/1"
        )

        scraper.http.request = AsyncMock(
            return_value=make_mock_response("<html><body></body></html>")
        )
        with pytest.raises(ValueError, match="Malformed Ceará"):
            await scraper._fetch_lei_ordinaria_years()
        with pytest.raises(ValueError, match="Malformed Ceará"):
            await scraper._get_laws_constitution_amendments_docs_links(
                "https://example.org", "Lei Ordinária"
            )
        scraper.http.request = AsyncMock(
            return_value=make_mock_response(
                "<html><body><table><tr><th>T</th><th>E</th></tr><tr><td>only1</td></tr></table></body></html>"
            )
        )
        assert (
            await scraper._get_laws_constitution_amendments_docs_links(
                "https://example.org", "Lei Ordinária"
            )
            == []
        )
        with pytest.raises(ValueError, match="Year"):
            scraper.construct_url("Lei Ordinária", "lei1.htm", None)

    async def test_malformed_static_and_lei_ordinaria_pages_are_not_cached(self):
        scraper = make_scraper(CearaAleceScraper, years=range(2024, 2025))
        scraper.http.request = AsyncMock(
            return_value=make_mock_response("<html><body>maintenance</body></html>")
        )

        with pytest.raises(ValueError, match="Malformed Ceará"):
            await scraper._ensure_lei_ordinaria_years()
        assert scraper._lei_ordinaria_years is None

        with pytest.raises(ValueError, match="Malformed Ceará"):
            await scraper._ensure_static_category(
                "Lei Complementar", "ementario/lc.htm"
            )
        assert "Lei Complementar" not in scraper._loaded_categories

    async def test_ocr_embedded_images_enforces_max_bytes_and_skips_non_raster(self):
        from legisbr.core.images import DEFAULT_MAX_IMAGE_BYTES

        png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 128
        svg_bytes = b'<svg xmlns="http://www.w3.org/2000/svg">' + b" " * 128 + b"</svg>"
        html_bytes = b"<html><body>" + b"Not Found " * 20 + b"</body></html>"

        ocr = AsyncMock()
        ocr.images = AsyncMock(
            return_value="Art. 1º Texto extraído via OCR de imagem cearense válida."
        )
        scraper = make_scraper(CearaAleceScraper, ocr=ocr)
        calls: list[tuple[str, dict]] = []

        async def fake_request(url: str, **kwargs):
            calls.append((url, kwargs))
            if url.endswith("soft404.png"):
                return make_mock_response(html_bytes, content_type="text/html")
            if url.endswith("vector.svg"):
                return make_mock_response(svg_bytes, content_type="image/svg+xml")
            return make_mock_response(png_bytes, content_type="image/png")

        scraper.http.request = AsyncMock(side_effect=fake_request)
        soup = BeautifulSoup(
            "<html><body>"
            '<img src="soft404.png"/>'
            '<img src="vector.svg"/>'
            '<img src="page1.png"/>'
            "</body></html>",
            "lxml",
        )
        md = await scraper._ocr_embedded_images(
            soup, "https://www2.al.ce.gov.br/legislativo/lei1.htm"
        )
        assert md is not None
        assert md.startswith("Art. 1º")
        assert len(calls) == 3
        assert all(kw.get("max_bytes") == DEFAULT_MAX_IMAGE_BYTES for _, kw in calls)
        ocr.images.assert_awaited_once_with([png_bytes])

    async def test_ensure_paginated_category_is_atomic_on_partial_page_failure(self):
        from legisbr.core.http import HttpError

        p1 = (
            "<html><body><table><tr><th>Nr</th></tr>"
            "<tr><td>0001/2024</td><td>2024-01-01</td><td>Ato 1</td>"
            '<td>Ok</td><td>Ok</td><td><a href="https://www.al.ce.gov.br/doc/1">Ver</a></td></tr>'
            "</table>"
            '<ul class="pagination">'
            '<li><a href="?categoria=ato-normativo&amp;page=2">2</a></li>'
            "</ul></body></html>"
        )
        p2 = (
            "<html><body><table><tr><th>Nr</th></tr>"
            "<tr><td>0002/2024</td><td>2024-01-02</td><td>Ato 2</td>"
            '<td>Ok</td><td>Ok</td><td><a href="https://www.al.ce.gov.br/doc/2">Ver</a></td></tr>'
            "</table></body></html>"
        )
        scraper = make_scraper(CearaAleceScraper, years=range(2024, 2025))
        fail_page2 = True

        async def fake_request(url: str, **_kw):
            if "page=2" in url:
                if fail_page2:
                    raise HttpError(url, 503, "transient")
                return make_mock_response(p2)
            return make_mock_response(p1)

        scraper.http.request = AsyncMock(side_effect=fake_request)

        with pytest.raises(HttpError):
            await scraper._ensure_paginated_category("Ato Normativo", "ato-normativo")
        assert "Ato Normativo" not in scraper._loaded_categories
        assert scraper._prefetched_docs == {}

        fail_page2 = False
        await scraper._ensure_paginated_category("Ato Normativo", "ato-normativo")
        assert "Ato Normativo" in scraper._loaded_categories
        cached = scraper._prefetched_docs[2024]["Ato Normativo"]
        assert [r["document_url"] for r in cached] == [
            "https://www.al.ce.gov.br/doc/1",
            "https://www.al.ce.gov.br/doc/2",
        ]
