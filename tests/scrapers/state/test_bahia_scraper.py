"Parser and metadata regression tests for bahia_scraper."

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlsplit

import pytest
from bs4 import BeautifulSoup
from conftest import make_mock_response, make_scraper
from parser_assertions import (
    ScraperClassTests,
    SituationsConstantTests,
    TypesConstantTests,
)

from legisbr.scrapers.states.ba import SITUATIONS, TYPES, BahiaLegislaScraper

FIXTURES = Path(__file__).parents[2] / "fixtures" / "bahia"


def _html(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def _make_scraper(**kwargs) -> BahiaLegislaScraper:
    """Instantiate BahiaLegislaScraper with injected dependencies."""
    return make_scraper(BahiaLegislaScraper, **kwargs)


def _make_listing_soup(
    rows: list[tuple[str, str, str]], *, last_page_index: int | None = None
) -> BeautifulSoup:
    """Build a Bahia listing table from (href, title, category) rows."""
    trs = ""
    for href, title, category in rows:
        trs += f'<tr><td><b>{title}</b><a href="{href}">{title}</a></td><td>{category}</td></tr>'
    pagination = ""
    if last_page_index is not None:
        pagination = f'<ul class="pagination js-pager__items"><li class="pager__item pager__item--last"><a href="?page={last_page_index}">Ultimo</a></li></ul>'
    return BeautifulSoup(
        f"<html><body><table><tbody>{trs}</tbody></table>{pagination}</body></html>",
        "lxml",
    )


def _make_doc_soup(
    *,
    category: str = "Leis Ordinárias",
    body_html: str = "<p>" + "Texto da lei. " * 30 + "</p>",
    revogado_span: bool = False,
    revogado_div_text: str = "",
) -> bytes:
    """Build a minimal document page for Bahia (returns bytes)."""
    revogado_span_html = (
        '<span class="revogado">revogado</span>' if revogado_span else ""
    )
    revogado_div_html = (
        f'<div class="alteracao">{revogado_div_text}</div>' if revogado_div_text else ""
    )
    return f'<html><body>\n        <div class="field--name-field-categoria-doc"><div class="field--item">{category}</div></div>\n        <div class="field--name-field-numero-doc"><div class="field--item">001</div></div>\n        <div class="field--name-field-data-doc"><div class="field--item">2022-01-01</div></div>\n        <div class="field--name-field-data-de-publicacao-no-doe"><div class="field--item">2022-01-05</div></div>\n        <div class="field--name-field-ementa"><div class="field--item">Ementa da lei.</div></div>\n        <div class="field--name-body">\n            {revogado_span_html}\n            {revogado_div_html}\n            {body_html}\n        </div>\n    </body></html>'.encode()


class TestTypesConstant(TypesConstantTests):
    TYPES = TYPES
    EXPECTED_COUNT = 16
    REQUIRED_KEYS = {"Lei Complementar", "Constituição Estadual Atual 1989"}
    REQUIRE_INT_VALUES = True


class TestSituationsConstant(SituationsConstantTests):
    SITUATIONS = SITUATIONS
    EXPECTED_TYPE = dict
    EXPECTED_EMPTY = True


class TestClassAttributes(ScraperClassTests):
    SCRAPER_CLS = BahiaLegislaScraper
    STATE_NAME = "Bahia"

    def test_situations_is_empty_in_instance(self):
        scraper = _make_scraper()
        assert scraper.situations == {}

    def test_revogado_regex_set(self):
        assert hasattr(BahiaLegislaScraper, "_REVOGADO_RE")


class TestNormalizeType:
    def test_maps_plural_site_label(self):
        scraper = _make_scraper()
        assert scraper._normalize_type("Leis Ordinárias") == "Lei Ordinária"

    def test_maps_decretos_numerados_to_decreto(self):
        scraper = _make_scraper()
        assert scraper._normalize_type("Decretos Numerados") == "Decreto"

    def test_unknown_type_returns_cleaned_label(self):
        scraper = _make_scraper()
        assert scraper._normalize_type("  Tipo   Especial  ") == "Tipo Especial"


class TestBuildSearchUrl:
    def test_url_contains_categoria_when_provided(self):
        scraper = _make_scraper()
        url = scraper._build_search_url(7, 2022, 0)
        assert "categoria" in url
        assert "7" in url

    def test_url_omits_categoria_for_year_only_query(self):
        scraper = _make_scraper()
        url = scraper._build_search_url(None, 2022, 0)
        assert "categoria" not in url

    def test_url_contains_year_bounds_and_page(self):
        scraper = _make_scraper()
        url = scraper._build_search_url(None, 2022, 3)
        assert "2022-01-01" in url
        assert "2022-12-31" in url
        assert "page=3" in url
        assert url.startswith(scraper.base_url)


class TestGetDocsLinks:
    @pytest.mark.asyncio
    async def test_happy_path_returns_docs_with_normalized_type(self):
        scraper = _make_scraper()
        soup = _make_listing_soup(
            [
                ("/doc/1", "Lei Ordinária 001/2022", "Leis Ordinárias"),
                ("/doc/2", "Decreto 002/2022", "Decretos Numerados"),
            ]
        )
        scraper.http.request = AsyncMock(return_value=make_mock_response(str(soup)))
        docs = await scraper._get_docs_links("http://example.com")
        assert len(docs) == 2
        assert docs[0]["title"] == "Lei Ordinária 001/2022"
        assert docs[0]["_html_link"] == "/doc/1"
        assert docs[0]["type"] == "Lei Ordinária"
        assert docs[1]["type"] == "Decreto"

    @pytest.mark.asyncio
    async def test_real_empty_result_returns_empty(self):
        scraper = _make_scraper()
        soup = BeautifulSoup(_html("listing_empty.html"), "lxml")
        assert await scraper._get_docs_links("http://example.com", soup=soup) == []
        assert scraper._get_total_pages(soup) == 1

    @pytest.mark.asyncio
    async def test_views_empty_without_message_raises(self):
        scraper = _make_scraper()
        html = _html("listing_empty.html").replace("Nenhum resultado encontrado", "")
        with pytest.raises(ValueError, match="No document rows"):
            await scraper._get_docs_links(
                "http://example.com", soup=BeautifulSoup(html, "lxml")
            )

    @pytest.mark.asyncio
    async def test_no_tbody_raises(self):
        scraper = _make_scraper()
        soup = BeautifulSoup("<html><body><div>nothing</div></body></html>", "lxml")
        scraper.http.request = AsyncMock(return_value=make_mock_response(str(soup)))
        with pytest.raises(ValueError, match="No results table"):
            await scraper._get_docs_links("http://example.com")

    @pytest.mark.asyncio
    async def test_rows_without_documents_raise(self):
        scraper = _make_scraper()
        soup = BeautifulSoup(
            "<html><body><table><tbody><tr><td>only one</td></tr></tbody></table></body></html>",
            "lxml",
        )
        scraper.http.request = AsyncMock(return_value=make_mock_response(str(soup)))
        with pytest.raises(ValueError, match="No document rows"):
            await scraper._get_docs_links("http://example.com")

    @pytest.mark.asyncio
    async def test_passed_soup_skips_fetch(self):
        scraper = _make_scraper()
        soup = _make_listing_soup([("/doc/1", "Lei 001", "Leis Ordinárias")])
        docs = await scraper._get_docs_links("http://example.com", soup=soup)
        assert len(docs) == 1
        scraper.http.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_real_listing_rows(self):
        scraper = _make_scraper()
        soup = BeautifulSoup(_html("listing_2012_p0.html"), "lxml")
        docs = await scraper._get_docs_links("http://example.com", soup=soup)
        assert docs[0] == {
            "title": "DECRETO SIMPLES DOE 29 e 30.12.2012",
            "type": "Decreto Simples",
            "_html_link": "/documentos/decreto-simples-doe-29-e-30122012",
        }
        assert len(docs) == 3


class TestPagination:
    def test_real_pager_gives_57_pages(self):
        soup = BeautifulSoup(_html("listing_2012_p0.html"), "lxml")
        assert _make_scraper()._get_total_pages(soup) == 57

    def test_header_total_without_pager_raises(self):
        soup = BeautifulSoup(_html("listing_2012_p0.html"), "lxml")
        soup.find("ul", class_="pagination").decompose()
        with pytest.raises(ValueError, match="no pager"):
            _make_scraper()._get_total_pages(soup)

    @pytest.mark.asyncio
    async def test_list_documents_fetches_every_page(self):
        scraper = _make_scraper()
        page = make_mock_response(_html("listing_2012_p0.html"))
        scraper.http.request = AsyncMock(return_value=page)
        refs = [ref async for ref in scraper.list_documents(2012)]
        pages = [
            parse_qs(urlsplit(call.args[0]).query)["page"]
            for call in scraper.http.request.await_args_list
        ]
        assert pages == [[str(p)] for p in range(57)]
        assert len(refs) == 57 * 3
        assert refs[0]["document_url"] == (
            "https://www.legislabahia.ba.gov.br/documentos/decreto-simples-doe-29-e-30122012"
        )


class TestFetch:
    @pytest.mark.asyncio
    async def test_real_document_metadata(self):
        scraper = _make_scraper()
        body = (FIXTURES / "document_lei_12616_2012.html").read_bytes()
        scraper.http.request = AsyncMock(return_value=make_mock_response(body))
        doc = await scraper.fetch(
            {
                "title": "LEI Nº 12.616 DE 28 DE DEZEMBRO DE 2012",
                "type": "Lei Ordinária",
                "year": 2012,
                "situation": "Não consta revogação expressa",
                "_html_link": "/documentos/lei-no-12616-de-28-de-dezembro-de-2012",
            }
        )
        assert doc.document_url == (
            "https://www.legislabahia.ba.gov.br/documentos/lei-no-12616-de-28-de-dezembro-de-2012"
        )
        assert doc.type == "Lei Ordinária"
        assert doc.norm_number == "12616"
        assert doc.date == "sexta-feira, 28 de Dezembro de 2012"
        assert doc.summary.startswith("Altera a Lei nº 11.371")
        assert "Art. 1º - Fica revogado o § 1º" in doc.text_markdown
        assert doc.summary not in doc.text_markdown
        assert doc.raw_ext == ".html"
        assert "_html_link" not in doc.model_dump()

    @pytest.mark.asyncio
    async def test_preserves_data_tables_and_unwraps_emptycellstyle_layout_table(self):
        scraper = _make_scraper()
        body_html = """
        <p>Art. 1º Ficam estabelecidas as alíquotas conforme tabela abaixo:</p>
        <table>
          <tr><th>Código</th><th>Descrição</th><th>Alíquota</th></tr>
          <tr><td>01</td><td>Produto A</td><td>12%</td></tr>
          <tr><td>02</td><td>Produto B</td><td>18%</td></tr>
        </table>
        <table>
          <tr><td><p class="EMPTYCELLSTYLE">&nbsp;</p><p>Art. 2º Texto em tabela de layout antiga.</p></td></tr>
        </table>
        """
        raw = _make_doc_soup(body_html=body_html)
        scraper.http.request = AsyncMock(return_value=make_mock_response(raw))
        doc = await scraper.fetch(
            {
                "title": "LEI Nº 12.609 DE 2012",
                "type": "Lei Ordinária",
                "year": 2012,
                "situation": "Não consta revogação expressa",
                "_html_link": "/documentos/lei-12609",
            }
        )
        assert doc is not None
        assert re.search(r"\|\s*01\s*\|\s*Produto A\s*\|\s*12%\s*\|", doc.text_markdown)
        assert re.search(r"\|\s*02\s*\|\s*Produto B\s*\|\s*18%\s*\|", doc.text_markdown)
        assert "Art. 2º Texto em tabela de layout antiga." in doc.text_markdown

    @pytest.mark.asyncio
    async def test_preserves_multi_column_data_table_containing_emptycellstyle(self):
        scraper = _make_scraper()
        body_html = """
        <p>Art. 1º Ficam estabelecidas as alíquotas conforme tabela abaixo:</p>
        <table>
          <tr><th>Código</th><th>Descrição</th><th>Alíquota</th></tr>
          <tr><td>01</td><td><p class="EMPTYCELLSTYLE">&nbsp;</p></td><td>12%</td></tr>
          <tr><td>02</td><td>Produto B</td><td>18%</td></tr>
        </table>
        <table>
          <tr><td><p class="EMPTYCELLSTYLE">&nbsp;</p></td><td><p>Art. 2º Texto em wrapper de 1 linha.</p></td></tr>
        </table>
        """
        raw = _make_doc_soup(body_html=body_html)
        scraper.http.request = AsyncMock(return_value=make_mock_response(raw))
        doc = await scraper.fetch(
            {
                "title": "LEI Nº 12.610 DE 2012",
                "type": "Lei Ordinária",
                "year": 2012,
                "situation": "Não consta revogação expressa",
                "_html_link": "/documentos/lei-12610",
            }
        )
        assert doc is not None
        assert re.search(r"\|\s*01\s*\|\s*\|\s*12%\s*\|", doc.text_markdown)
        assert re.search(r"\|\s*02\s*\|\s*Produto B\s*\|\s*18%\s*\|", doc.text_markdown)
        assert "Art. 2º Texto em wrapper de 1 linha." in doc.text_markdown
        assert not any(
            line.startswith("|") and "Art. 2º" in line
            for line in doc.text_markdown.splitlines()
        )

    @pytest.mark.asyncio
    async def test_strip_revogado_preserves_article_numbers_and_avoids_partial_false_positives(
        self,
    ):
        scraper = _make_scraper()
        body_html = """
        <div class="epigrafe">DECRETO Nº 14.024 DE 06 DE JUNHO DE 2012</div>
        <div class="artpar">Art. 1º - Regulamenta a política estadual de meio ambiente.</div>
        <p><b>&lt;Revogado&gt; Art. 179</b> - A Câmara de Compensação Ambiental...</p>
        <p><span class="REVOGADO"><b><span>&lt;REVOGADO&gt;</span></b></span> § 3º - O deferimento do pedido...</p>
        <p><span>&lt;Revogado&gt; § 2º</span> - A multa será aplicada em dobro.</p>
        <p class="Alteracao">Art. 179 revogado pelo art. 8º do Decreto nº 15.682/2014.</p>
        """
        raw = _make_doc_soup(body_html=body_html)
        scraper.http.request = AsyncMock(return_value=make_mock_response(raw))
        doc = await scraper.fetch(
            {
                "title": "DECRETO Nº 14.024 DE 06 DE JUNHO DE 2012",
                "type": "Decreto",
                "year": 2012,
                "situation": "Não consta revogação expressa",
                "_html_link": "/documentos/decreto-14024",
            }
        )
        assert doc is not None
        # Partial revocation must NOT flag the whole norm as Revogado.
        assert doc.situation == "Não consta revogação expressa"
        # Article and paragraph numbers adjacent to <Revogado> must survive intact!
        assert "Art. 179" in doc.text_markdown
        assert "§ 3º" in doc.text_markdown
        assert "§ 2º" in doc.text_markdown
        assert "<Revogado>" not in doc.text_markdown
        assert "<REVOGADO>" not in doc.text_markdown

    @pytest.mark.asyncio
    async def test_detects_title_revogado_gif_strips_rule_gifs_and_replaces_badges(
        self,
    ):
        scraper = _make_scraper()
        body_html = """
        <div class="epigrafe"><img src="/sites/default/files/images/Revogado.gif" alt=""/>DECRETO Nº 13.992 DE 17 DE MAIO DE 2012</div>
        <p><img src="/sites/default/files/arquivo_documentos/DECS2009_ABRILimage0019.gif" alt=""/></p>
        <p><img src="/sites/default/files/images/Republica%C3%A7%C3%A3o.gif" alt=""/>Republicação no DOE.</p>
        <p>&amp;nbs</p>
        <div class="artpar">Art. 1º - Fica aprovado o regulamento estadual de compras.</div>
        """
        raw = _make_doc_soup(body_html=body_html)
        scraper.http.request = AsyncMock(return_value=make_mock_response(raw))
        doc = await scraper.fetch(
            {
                "title": "DECRETO Nº 13.992 DE 17 DE MAIO DE 2012",
                "type": "Decreto",
                "year": 2012,
                "situation": "Não consta revogação expressa",
                "_html_link": "/documentos/decreto-13992",
            }
        )
        assert doc is not None
        assert doc.situation == "Revogado"
        assert "[Revogado]" in doc.text_markdown
        assert "[Republicação]" in doc.text_markdown
        assert "DECS2009_ABRILimage0019.gif" not in doc.text_markdown
        assert "Revogado.gif" not in doc.text_markdown
        assert "&nbs" not in doc.text_markdown

    @pytest.mark.asyncio
    async def test_unwraps_broken_unclosed_anchor_and_nested_edn_link(self):
        scraper = _make_scraper()
        body_html = """
        <div class="artpar">Art. 5º - Regra anterior <a href="#_edn1">[i]</a>.</div>
        <a href="broken">
          <div class="capitulo">CAPÍTULO III</div>
          <div class="artpar">Art. 6º - Compete ao titular do órgão.</div>
          <div class="artpar">Art. 7º - Fica instituído o comitê gestor.</div>
        </a>
        """
        raw = _make_doc_soup(body_html=body_html)
        scraper.http.request = AsyncMock(return_value=make_mock_response(raw))
        doc = await scraper.fetch(
            {
                "title": "DECRETO Nº 13.869 DE 02 DE ABRIL DE 2012",
                "type": "Decreto",
                "year": 2012,
                "situation": "Não consta revogação expressa",
                "_html_link": "/documentos/decreto-13869",
            }
        )
        assert doc is not None
        assert "[[i]](#_edn1)" not in doc.text_markdown
        assert any(
            "Art. 6º" in ln and "Art. 7º" not in ln
            for ln in doc.text_markdown.splitlines()
        )
        assert "Art. 7º" in doc.text_markdown

    def test_get_total_pages_handles_dot_formatted_total_without_pager(self):
        soup = BeautifulSoup(
            '<html><body><div class="view-header">1 - 20 de 1.138</div>'
            "<table><tbody><tr><td>a</td><td>b</td></tr></tbody></table></body></html>",
            "lxml",
        )
        with pytest.raises(ValueError, match="no pager"):
            _make_scraper()._get_total_pages(soup)

    @pytest.mark.asyncio
    async def test_fetch_falls_back_to_document_url_and_uses_response_charset(self):
        scraper = _make_scraper()
        cp1252_body = (
            '<html><body><div class="field--name-body">'
            "<p>Art. 1\xba Disp\xf5e sobre a prote\xe7\xe3o ambiental na Bahia com texto longo e v\xe1lido.</p>"
            "</div></body></html>"
        ).encode("cp1252")
        url = "https://www.legislabahia.ba.gov.br/documentos/lei-cp1252"
        scraper.http.request = AsyncMock(
            return_value=make_mock_response(
                cp1252_body, content_type="text/html; charset=windows-1252"
            )
        )
        doc = await scraper.fetch(
            {
                "title": "LEI Nº 1",
                "type": "Lei Ordinária",
                "year": 2012,
                "situation": "Não consta revogação expressa",
                "document_url": url,
            }
        )
        assert doc is not None
        assert doc.document_url == url
        assert "Dispõe sobre a proteção" in doc.text_markdown

    @pytest.mark.asyncio
    async def test_combined_listing_and_fetch_caps_inflight_requests_at_4(self):
        import asyncio

        from legisbr.core.http import HttpClient
        from legisbr.core.store import Store

        http = HttpClient(rps=1000, max_retries=1)
        active = 0
        max_active = 0

        async def fake_request(url: str, **_kw):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            try:
                await asyncio.sleep(0.01)
                if "/documentos?" in url:
                    page_idx = int(parse_qs(urlsplit(url).query)["page"][0])
                    rows = [
                        (
                            f"/documentos/doc-{page_idx}-{i}",
                            f"LEI Nº {page_idx * 10 + i}",
                            "Leis Ordinárias",
                        )
                        for i in range(3)
                    ]
                    soup = _make_listing_soup(rows, last_page_index=9)
                    return make_mock_response(str(soup))
                return make_mock_response(_make_doc_soup())
            finally:
                active -= 1

        http.request = AsyncMock(side_effect=fake_request)
        scraper = BahiaLegislaScraper(
            store=Store(":memory:", save_raw=False),
            http=http,
            years=range(2012, 2013),
            workers=8,
        )
        async with scraper:
            result = await scraper.run()

        assert result.docs == 30
        assert result.errors == 0
        assert max_active == 4

    @pytest.mark.asyncio
    async def test_listing_capped_at_2_while_combined_inflight_reaches_4(self):
        import asyncio

        from legisbr.core.http import HttpClient
        from legisbr.core.store import Store

        http = HttpClient(rps=1000, max_retries=1)
        active_total = 0
        max_active_total = 0
        active_listing = 0
        max_active_listing = 0

        async def fake_request(url: str, **_kw):
            nonlocal active_total, max_active_total, active_listing, max_active_listing
            is_listing = "/documentos?" in url
            active_total += 1
            max_active_total = max(max_active_total, active_total)
            if is_listing:
                active_listing += 1
                max_active_listing = max(max_active_listing, active_listing)
            try:
                await asyncio.sleep(0.02 if is_listing else 0.015)
                if is_listing:
                    page_idx = int(parse_qs(urlsplit(url).query)["page"][0])
                    rows = [
                        (
                            f"/documentos/doc-{page_idx}-{i}",
                            f"LEI Nº {page_idx * 10 + i}",
                            "Leis Ordinárias",
                        )
                        for i in range(3)
                    ]
                    soup = _make_listing_soup(rows, last_page_index=9)
                    return make_mock_response(str(soup))
                return make_mock_response(_make_doc_soup())
            finally:
                if is_listing:
                    active_listing -= 1
                active_total -= 1

        http.request = AsyncMock(side_effect=fake_request)
        scraper = BahiaLegislaScraper(
            store=Store(":memory:", save_raw=False),
            http=http,
            years=range(2012, 2013),
            workers=8,
        )
        async with scraper:
            result = await scraper.run()

        assert result.docs == 30
        assert result.errors == 0
        assert max_active_listing == 2
        assert max_active_total == 4

    @pytest.mark.asyncio
    async def test_fetch_caps_embedded_image_downloads_at_inflight_semaphore(self):
        import asyncio

        from legisbr.core.images import DEFAULT_MAX_IMAGE_BYTES

        png_bytes = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
            b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        imgs = "".join(
            f'<img src="/sites/default/files/img_{i}.png"/>' for i in range(8)
        )
        html = (
            '<html><body><div class="field--name-body">'
            "<p>Art. 1º Norma baiana com múltiplas imagens em anexo para teste de concorrência.</p>"
            f"{imgs}</div></body></html>"
        )
        scraper = _make_scraper(workers=8)
        active = 0
        max_active = 0
        img_max_bytes: list[int | None] = []

        async def fake_request(url: str, **kwargs):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            try:
                await asyncio.sleep(0.015)
                if url.endswith(".png"):
                    img_max_bytes.append(kwargs.get("max_bytes"))
                    return make_mock_response(png_bytes, content_type="image/png")
                return make_mock_response(html)
            finally:
                active -= 1

        scraper.http.request = AsyncMock(side_effect=fake_request)
        doc = await scraper.fetch(
            {
                "title": "LEI Nº 10",
                "type": "Lei Ordinária",
                "year": 2024,
                "situation": "Não consta revogação expressa",
                "_html_link": "/documentos/lei-10",
            }
        )
        assert doc is not None
        assert len(img_max_bytes) == 8
        assert all(mb == DEFAULT_MAX_IMAGE_BYTES for mb in img_max_bytes)
        assert max_active <= 4

    def test_decorative_divider_img_anchors_height_css_property(self):
        soup = BeautifulSoup(
            '<img id="a" src="/a.png" style="min-height: 10px; width: 200px"/>'
            '<img id="b" src="/b.png" style="line-height: 8px; width: 200px"/>'
            '<img id="c" src="/c.png" style="max-height: 6px"/>'
            '<img id="d" src="/d.png" style="height: 6px"/>'
            '<img id="e" src="/e.png" style="width: 100px; height: 8px"/>'
            '<img id="f" src="/f.png" style="width:100px;height:10px"/>',
            "lxml",
        )
        assert (
            BahiaLegislaScraper._is_decorative_divider_img(soup.find(id="a")) is False
        )
        assert (
            BahiaLegislaScraper._is_decorative_divider_img(soup.find(id="b")) is False
        )
        assert (
            BahiaLegislaScraper._is_decorative_divider_img(soup.find(id="c")) is False
        )
        assert BahiaLegislaScraper._is_decorative_divider_img(soup.find(id="d")) is True
        assert BahiaLegislaScraper._is_decorative_divider_img(soup.find(id="e")) is True
        assert BahiaLegislaScraper._is_decorative_divider_img(soup.find(id="f")) is True
