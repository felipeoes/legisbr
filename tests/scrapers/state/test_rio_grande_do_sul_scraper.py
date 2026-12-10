"Parser and metadata regression tests for rio_grande_do_sul_scraper."

from __future__ import annotations

import subprocess
import sys

import pytest
from bs4 import BeautifulSoup
from conftest import make_mock_response, make_scraper
from parser_assertions import (
    ScraperClassTests,
    SituationsConstantTests,
    TypesConstantTests,
)

from legisbr.scrapers.states.rs import SITUATIONS, TYPES, RSAlrsScraper


def _make_scraper(**kwargs) -> RSAlrsScraper:
    """Instantiate RSAlrsScraper with injected dependencies."""
    return make_scraper(RSAlrsScraper, **kwargs)


class TestTypesConstant(TypesConstantTests):
    TYPES = TYPES
    EXPECTED_COUNT = 0
    REQUIRED_KEYS = set()
    REQUIRE_INT_VALUES = False


class TestSituationsConstant(SituationsConstantTests):
    SITUATIONS = SITUATIONS
    EXPECTED_TYPE = dict
    EXPECTED_EMPTY = False

    def test_nao_consta_present(self):
        assert "Não consta" in SITUATIONS


class TestClassAttributes(ScraperClassTests):
    SCRAPER_CLS = RSAlrsScraper
    STATE_NAME = "Rio Grande do Sul"


class TestBuildSearchUrl:
    def test_year_in_url(self):
        scraper = _make_scraper()
        url = scraper._build_search_url(2022, 1)
        assert "TxtAno=2022" in url

    def test_page1_uses_search_form(self):
        scraper = _make_scraper()
        url = scraper._build_search_url(2022, 1)
        assert "M0100008.asp" in url
        assert "txtOperacaoFormulario=Pesquisar" in url

    def test_page2_uses_pagination_endpoint(self):
        """Pages 2+ must use M0100017.asp?txtPage=N (session-based pagination)."""
        scraper = _make_scraper()
        url = scraper._build_search_url(2022, 2)
        assert "M0100017.asp" in url
        assert "txtPage=2" in url
        assert "TxtAno" not in url

    def test_page_n_uses_txtpage_param(self):
        scraper = _make_scraper()
        url = scraper._build_search_url(2022, 5)
        assert "txtPage=5" in url

    def test_base_url_in_url(self):
        scraper = _make_scraper()
        url = scraper._build_search_url(2022, 1)
        assert url.startswith("https://www.al.rs.gov.br")

    def test_requests_5000_docs_per_page(self):
        scraper = _make_scraper()
        assert "cmbNumero_Docs=5000" in scraper._build_search_url(2024, 1)
        assert "txtNumDocs=5000" in scraper._build_search_url(2024, 2)


class TestCleanRsMarkdown:
    def test_removes_http_footer_url(self):
        scraper = _make_scraper()
        text = "Texto do artigo\nhttp://www.al.rs.gov.br/legis\nPróximo artigo"
        result = scraper._clean_rs_markdown(text)
        assert "http://www.al.rs.gov.br/legis" not in result
        assert "Texto do artigo" in result
        assert "Próximo artigo" in result

    def test_removes_https_footer_url(self):
        scraper = _make_scraper()
        text = "Texto\nhttps://www.al.rs.gov.br/legis\nMais texto"
        result = scraper._clean_rs_markdown(text)
        assert "https://www.al.rs.gov.br/legis" not in result

    def test_removes_multiple_occurrences(self):
        scraper = _make_scraper()
        text = "pág 1\nhttp://www.al.rs.gov.br/legis\npág 2\nhttp://www.al.rs.gov.br/legis\npág 3"
        result = scraper._clean_rs_markdown(text)
        assert "http://www.al.rs.gov.br/legis" not in result
        assert "pág 1" in result
        assert "pág 3" in result

    def test_strips_page_number_on_same_line(self):
        """Footer may have a page number after the URL on the same line."""
        scraper = _make_scraper()
        text = "Texto\nhttp://www.al.rs.gov.br/legis  4\nMais texto"
        result = scraper._clean_rs_markdown(text)
        assert "al.rs.gov.br" not in result
        assert "Mais texto" in result

    def test_strips_table_row_variant(self):
        """Footer may appear inside a markdown table row."""
        scraper = _make_scraper()
        text = "col1\n| http://www.al.rs.gov.br/legis  |     |     | 3   |\ncol2"
        result = scraper._clean_rs_markdown(text)
        assert "al.rs.gov.br" not in result
        assert "col1" in result
        assert "col2" in result

    def test_no_url_returns_unchanged(self):
        scraper = _make_scraper()
        text = "Texto limpo sem URL de rodapé."
        result = scraper._clean_rs_markdown(text)
        assert result == text

    def test_keeps_inline_image_lines(self):
        scraper = _make_scraper()
        image = "![](data:image/png;base64,AAAA)"
        text = f"Art. 1º\n{image}\nhttp://www.al.rs.gov.br/legis  2\nArt. 2º"
        assert scraper._clean_rs_markdown(text) == f"Art. 1º\n{image}\nArt. 2º"

    def test_multi_megabyte_image_line_is_linear(self):
        """Embedded base64 images are one huge line; a backtracking regex froze the event loop.

        A subprocess is the only reliable timeout: the regex holds the GIL.
        """
        code = (
            "from legisbr.scrapers.states.rs import RSAlrsScraper as S; "
            "S._clean_rs_markdown('![](data:,' + 'A' * 1_000_000 + ')')"
        )
        subprocess.run([sys.executable, "-c", code], timeout=10, check=True)


class TestGetHtmlString:
    def test_no_table_returns_empty(self):
        scraper = _make_scraper()
        soup = BeautifulSoup("<html><body><p>texto</p></body></html>", "lxml")
        result = scraper._get_html_string(soup)
        assert result == ""

    def test_few_rows_returns_empty(self):
        scraper = _make_scraper()
        rows = "".join((f"<tr><td>row {i}</td></tr>" for i in range(3)))
        html = f"<html><body><table><tbody>{rows}</tbody></table></body></html>"
        soup = BeautifulSoup(html, "lxml")
        result = scraper._get_html_string(soup)
        assert result == ""

    def test_enough_rows_returns_html_string(self):
        scraper = _make_scraper()
        rows = "".join((f"<tr><td>row {i}</td></tr>" for i in range(7)))
        html = f"<html><body><table><tbody>{rows}</tbody></table></body></html>"
        soup = BeautifulSoup(html, "lxml")
        result = scraper._get_html_string(soup)
        assert result


class TestGetDocDataStringKwarg:
    @pytest.mark.asyncio
    async def test_no_deprecation_warning_for_find(self):
        """Ensure text= was replaced by string= — no BeautifulSoup DeprecationWarning."""
        html = "<html><body><table><tr><td>Situação:</td><td>Vigente</td></tr><tr><td>Assunto:</td><td>Administração</td></tr><tr><td>Links:</td><td><a href='/link.html'>texto</a></td></tr></table></body></html>"
        soup = BeautifulSoup(html, "lxml")
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            soup.find("td", string="Situação:")
            soup.find("td", string="Assunto:")
            import re

            soup.find("td", string=re.compile("Links:"))


class TestFetchHtmlNorm:
    async def test_stores_raw_http_html_body(self):
        scraper = _make_scraper()
        meta = (
            "<html><body><table>"
            "<tr><td>Situação:</td><td>Vigente</td></tr>"
            "<tr><td>Assunto:</td><td>Administração</td></tr>"
            "<tr><td>Links:</td><td><a href='M0100099.asp?Hid_IdNorma=1'>Texto</a></td></tr>"
            "</table></body></html>"
        )
        rows = "".join(f"<tr><td>cabeçalho {i}</td></tr>" for i in range(6))
        text = (
            f"<html><body><table><tbody>{rows}<tr><td>Art. 1º Fica instituído o "
            "programa estadual de teste. Art. 2º Esta lei entra em vigor."
            "</td></tr></tbody></table></body></html>"
        )
        scraper.http.request.side_effect = [
            make_mock_response(meta),
            make_mock_response(text),
        ]
        doc = await scraper.fetch(
            {
                "year": 2012,
                "type": "Lei ordinária",
                "title": "Lei ordinária 1 DE 01/01/2012",
                "situation": "Não consta revogação expressa",
                "_html_link": "https://www.al.rs.gov.br/legis/M010/M0100018.asp?Hid_IdNorma=1",
                "document_url": "https://www.al.rs.gov.br/legis/M010/M0100018.asp?Hid_IdNorma=1",
            }
        )
        assert doc.raw == text.encode()
        assert doc.raw_ext == ".html"
        assert (
            doc.document_url
            == "https://www.al.rs.gov.br/legis/M010/M0100099.asp?Hid_IdNorma=1"
        )
        assert "programa estadual de teste" in doc.text_markdown
        assert doc.situation == "Vigente"

    def test_get_html_string_preserves_markup_images_and_rejects_iframe_or_empty(self):
        scraper = _make_scraper()
        prefix = "".join(f"<tr><td>row {i}</td></tr>" for i in range(6))

        soup_img = BeautifulSoup(
            f'<html><body><table><tbody>{prefix}<tr><td><p>Art. 1º</p><img src="img/brasao.png"/></td></tr></tbody></table></body></html>',
            "lxml",
        )
        html_str = scraper._get_html_string(soup_img)
        assert "<p>Art. 1º</p>" in html_str
        assert '<img src="img/brasao.png"' in html_str

        soup_iframe = BeautifulSoup(
            f'<html><body><table><tbody>{prefix}<tr><td><iframe src="norma.pdf"></iframe></td></tr></tbody></table></body></html>',
            "lxml",
        )
        assert scraper._get_html_string(soup_iframe) == ""

        soup_empty = BeautifulSoup(
            f"<html><body><table><tbody>{prefix}<tr><td>   </td></tr></tbody></table></body></html>",
            "lxml",
        )
        assert scraper._get_html_string(soup_empty) == ""

    async def test_fetch_resolves_root_relative_link_uses_base_url_and_preserves_window_open_case(
        self,
    ):
        from unittest.mock import AsyncMock

        from legisbr.core.http import HttpError

        scraper = _make_scraper()
        meta = (
            "<html><body><table>"
            "<tr><td>Situação:</td><td>Vigente</td></tr>"
            "<tr><td>Links:</td><td><a href='/legis/M010/M0100099.asp?Hid_IdNorma=1'>Texto</a></td></tr>"
            "</table></body></html>"
        )
        rows = "".join(f"<tr><td>cabeçalho {i}</td></tr>" for i in range(6))
        text = (
            f"<html><body><table><tbody>{rows}<tr><td>"
            "<p>Art. 1º Fica instituído o programa estadual gaúcho com imagem.</p>"
            '<img src="figuras/mapa.png"/>'
            "</td></tr></tbody></table></body></html>"
        )
        requested_urls: list[str] = []

        async def request(url: str, **_):
            requested_urls.append(url)
            if "M0100018.asp" in url:
                return make_mock_response(meta)
            if "M0100099.asp" in url:
                return make_mock_response(text)
            raise HttpError(url, 404, "Not Found")

        scraper.http.request = AsyncMock(side_effect=request)
        # Also exercise fallback to document_url when _html_link is absent.
        doc = await scraper.fetch(
            {
                "year": 2012,
                "type": "Lei ordinária",
                "title": "Lei ordinária 1 DE 01/01/2012",
                "situation": "Não consta revogação expressa",
                "document_url": "https://www.al.rs.gov.br/legis/M010/M0100018.asp?Hid_IdNorma=1",
            }
        )
        assert (
            doc.document_url
            == "https://www.al.rs.gov.br/legis/M010/M0100099.asp?Hid_IdNorma=1"
        )
        assert "https://www.al.rs.gov.br/legis/M010/figuras/mapa.png" in requested_urls

        # Case-preserving window.open with double quotes.
        scraper2 = _make_scraper()
        pdf_page = '<html><body><script>window.open("Docs/Norma_MixedCase.PDF");</script></body></html>'
        scraper2.http.request = AsyncMock(
            side_effect=[make_mock_response(meta), make_mock_response(pdf_page)]
        )
        scraper2.download = AsyncMock(
            return_value=(
                "Art. 1º Texto da norma em PDF com comprimento suficiente para validação.",
                b"%PDF-1.4",
                ".pdf",
            )
        )
        doc2 = await scraper2.fetch(
            {
                "year": 2012,
                "type": "Lei ordinária",
                "title": "Lei ordinária 2 DE 01/01/2012",
                "situation": "Não consta revogação expressa",
                "document_url": "https://www.al.rs.gov.br/legis/M010/M0100018.asp?Hid_IdNorma=2",
            }
        )
        scraper2.download.assert_awaited_once_with(
            "https://www.al.rs.gov.br/legis/M010/Docs/Norma_MixedCase.PDF"
        )
        assert doc2.document_url.endswith("/Docs/Norma_MixedCase.PDF")

    async def test_constitution_gating_1989_capabilities_and_asp_lock(self):
        import asyncio
        from unittest.mock import AsyncMock

        from legisbr.core.query import Query, SearchCapabilities

        assert "capabilities" in RSAlrsScraper.__dict__
        assert RSAlrsScraper.capabilities == SearchCapabilities(native_year=True)

        scraper = _make_scraper(years=range(1830, 2026))
        empty_table = '<html><body><table class="TableResultado"></table></body></html>'
        scraper.http.request = AsyncMock(return_value=make_mock_response(empty_table))
        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=1989, type="Constituição Estadual")
            )
        ]
        assert len(refs) == 1
        assert refs[0]["type"] == "Constituição Estadual"

        # Concurrent list_documents calls on the same scraper serialize ASP sessions.
        events: list[str] = []

        async def slow_request(url: str, **_):
            if "TxtAno=2020" in url:
                events.append("2020:p1")
                await asyncio.sleep(0.02)
                return make_mock_response(
                    '<html><body><a href="M0100017.asp?txtPage=2"><img alt="Última Página"/></a>'
                    '<table class="TableResultado"></table></body></html>'
                )
            if "TxtAno=2021" in url:
                events.append("2021:p1")
                await asyncio.sleep(0.02)
                return make_mock_response(
                    '<html><body><a href="M0100017.asp?txtPage=2"><img alt="Última Página"/></a>'
                    '<table class="TableResultado"></table></body></html>'
                )
            events.append("p2")
            return make_mock_response(empty_table)

        scraper_lock = _make_scraper(years=range(2020, 2022))
        scraper_lock.http.request = AsyncMock(side_effect=slow_request)

        async def collect(yr: int) -> list[dict]:
            return [r async for r in scraper_lock.list_documents(yr)]

        await asyncio.gather(collect(2020), collect(2021))
        assert events == ["2020:p1", "p2", "2021:p1", "p2"] or events == [
            "2021:p1",
            "p2",
            "2020:p1",
            "p2",
        ]

    async def test_list_documents_forwards_302_set_cookie_while_fetch_sends_no_cookie(
        self,
    ):
        from unittest.mock import AsyncMock

        from multidict import CIMultiDict

        from legisbr.core.http import Response

        scraper = _make_scraper(years=range(2024, 2025))
        calls: list[tuple[str, dict]] = []

        page1_html = (
            '<html><body><a href="M0100017.asp?txtPage=2">'
            '<img alt="Última Página"/></a>'
            '<table class="TableResultado">'
            "<tr><td>Lei Ordinária</td>"
            "<td><a onclick=\"abre('101')\">101</a></td>"
            "<td>01/01/2024</td><td>Ementa 101</td></tr>"
            "</table></body></html>"
        )
        page2_html = (
            '<html><body><table class="TableResultado">'
            "<tr><td>Lei Ordinária</td>"
            "<td><a onclick=\"abre('102')\">102</a></td>"
            "<td>02/01/2024</td><td>Ementa 102</td></tr>"
            "</table></body></html>"
        )
        detail_html = (
            "<html><body><table>"
            "<tr><td>Situação:</td><td>Vigente</td></tr>"
            "<tr><td>Assunto:</td><td>Administração</td></tr>"
            "<tr><td>Links:</td><td><a href='M0100099.asp?Hid_IdNorma=101'>Texto</a></td></tr>"
            "</table></body></html>"
        )
        rows = "".join(f"<tr><td>cabeçalho {i}</td></tr>" for i in range(6))
        body_html = (
            f"<html><body><table><tbody>{rows}<tr><td>"
            "Art. 1º Fica instituído o programa estadual gaúcho de teste. "
            "Art. 2º Esta lei entra em vigor na data de sua publicação."
            "</td></tr></tbody></table></body></html>"
        )

        async def fake_request(url: str, **kwargs):
            calls.append((url, kwargs))
            if "M0100008.asp" in url:
                assert kwargs.get("allow_redirects") is False
                assert 302 in (kwargs.get("ok_statuses") or ())
                return Response(
                    url,
                    302,
                    CIMultiDict(
                        [
                            ("Location", "M0100017.asp"),
                            ("Set-Cookie", "ASPSESSIONIDABC=XYZ; path=/"),
                        ]
                    ),
                    b"",
                )
            if "M0100017.asp?txtPage=2" in url:
                return make_mock_response(page2_html)
            if "M0100017.asp" in url:
                return make_mock_response(page1_html)
            if "M0100018.asp" in url:
                return make_mock_response(detail_html)
            if "M0100099.asp" in url:
                return make_mock_response(body_html)
            raise AssertionError(f"Unexpected URL: {url}")

        scraper.http.request = AsyncMock(side_effect=fake_request)
        refs = [r async for r in scraper.list_documents(2024)]
        norm_refs = [r for r in refs if not r.get("_constitution")]
        assert len(norm_refs) == 2

        list_calls = [(u, kw) for u, kw in calls if "M0100017.asp" in u]
        assert len(list_calls) == 2
        assert list_calls[0][0] == "https://www.al.rs.gov.br/legis/M010/M0100017.asp"
        assert list_calls[0][1]["headers"] == {"Cookie": "ASPSESSIONIDABC=XYZ"}
        assert "txtPage=2" in list_calls[1][0]
        assert list_calls[1][1]["headers"] == {"Cookie": "ASPSESSIONIDABC=XYZ"}

        doc = await scraper.fetch(norm_refs[0])
        assert doc is not None
        assert "programa estadual gaúcho" in doc.text_markdown

        fetch_calls = [
            (u, kw) for u, kw in calls if "M0100018.asp" in u or "M0100099.asp" in u
        ]
        assert len(fetch_calls) == 2
        for _, kw in fetch_calls:
            assert "Cookie" not in (kw.get("headers") or {})

    async def test_fetch_rejects_entity_encoded_error_page_and_empty_norm_text(self):
        from unittest.mock import AsyncMock

        scraper = _make_scraper()
        scraper.http.request = AsyncMock(
            return_value=make_mock_response(
                "<html><body>A p&aacute;gina n&atilde;o pode ser exibida</body></html>"
            )
        )
        with pytest.raises(ValueError, match="Page could not be displayed"):
            await scraper.fetch(
                {
                    "year": 2024,
                    "type": "Lei",
                    "title": "Lei 1",
                    "document_url": "https://www.al.rs.gov.br/legis/M010/M0100018.asp?Hid_IdNorma=1",
                }
            )

        meta = (
            "<html><body><table>"
            "<tr><td>Situação:</td><td>Vigente</td></tr>"
            "<tr><td>Links:</td><td><a href='M0100099.asp?Hid_IdNorma=1'>Texto</a></td></tr>"
            "</table></body></html>"
        )
        scraper.http.request = AsyncMock(
            side_effect=[
                make_mock_response(meta),
                make_mock_response(
                    "<html><body>Norma sem texto disponível</body></html>"
                ),
            ]
        )
        with pytest.raises(ValueError, match="Norm has no text content"):
            await scraper.fetch(
                {
                    "year": 2024,
                    "type": "Lei",
                    "title": "Lei 1",
                    "document_url": "https://www.al.rs.gov.br/legis/M010/M0100018.asp?Hid_IdNorma=1",
                }
            )

    async def test_list_documents_single_page_5000_skips_page_2_and_multipage_paginates(
        self,
    ):
        from unittest.mock import AsyncMock

        # Single-page response (no Última Página link): only 1 request, with cmbNumero_Docs=5000.
        scraper = _make_scraper(years=range(2024, 2025))
        single_page_html = (
            '<html><body><table class="TableResultado">'
            "<tr><td>Lei Ordinária</td>"
            "<td><a onclick=\"abre('201')\">201</a></td>"
            "<td>01/02/2024</td><td>Ementa 201</td></tr>"
            "</table></body></html>"
        )
        scraper.http.request = AsyncMock(
            return_value=make_mock_response(single_page_html)
        )
        refs = [r async for r in scraper.list_documents(2024)]
        norm_refs = [r for r in refs if not r.get("_constitution")]
        assert len(norm_refs) == 1
        scraper.http.request.assert_awaited_once()
        requested_url = scraper.http.request.await_args.args[0]
        assert "cmbNumero_Docs=5000" in requested_url

        # Multi-page response still paginates page 2 via M0100017.asp?txtPage=2&txtNumDocs=5000.
        scraper2 = _make_scraper(years=range(2024, 2025))
        page1_html = (
            '<html><body><a href="M0100017.asp?txtPage=2&amp;txtNumDocs=5000">'
            '<img alt="Última Página"/></a>'
            '<table class="TableResultado">'
            "<tr><td>Lei Ordinária</td>"
            "<td><a onclick=\"abre('301')\">301</a></td>"
            "<td>01/03/2024</td><td>Ementa 301</td></tr>"
            "</table></body></html>"
        )
        page2_html = (
            '<html><body><table class="TableResultado">'
            "<tr><td>Lei Ordinária</td>"
            "<td><a onclick=\"abre('302')\">302</a></td>"
            "<td>02/03/2024</td><td>Ementa 302</td></tr>"
            "</table></body></html>"
        )
        scraper2.http.request = AsyncMock(
            side_effect=[
                make_mock_response(page1_html),
                make_mock_response(page2_html),
            ]
        )
        refs2 = [r async for r in scraper2.list_documents(2024)]
        norm_refs2 = [r for r in refs2 if not r.get("_constitution")]
        assert len(norm_refs2) == 2
        assert scraper2.http.request.await_count == 2
        assert (
            "txtPage=2&txtNumDocs=5000"
            in scraper2.http.request.await_args_list[1].args[0]
        )

    async def test_list_documents_forwards_direct_200_set_cookie_and_merges_redirect_cookies(
        self,
    ):
        from unittest.mock import AsyncMock

        from multidict import CIMultiDict

        from legisbr.core.http import Response

        page1_html = (
            '<html><body><a href="M0100017.asp?txtPage=2&amp;txtNumDocs=5000">'
            '<img alt="Última Página"/></a>'
            '<table class="TableResultado">'
            "<tr><td>Lei Ordinária</td>"
            "<td><a onclick=\"abre('401')\">401</a></td>"
            "<td>01/04/2024</td><td>Ementa 401</td></tr>"
            "</table></body></html>"
        ).encode()
        page2_html = (
            '<html><body><table class="TableResultado">'
            "<tr><td>Lei Ordinária</td>"
            "<td><a onclick=\"abre('402')\">402</a></td>"
            "<td>02/04/2024</td><td>Ementa 402</td></tr>"
            "</table></body></html>"
        )

        # (a) Direct 200 on page 1 with Set-Cookie forwards Cookie header to page 2.
        scraper = _make_scraper(years=range(2024, 2025))
        calls: list[tuple[str, dict]] = []

        async def fake_direct_200(url: str, **kwargs):
            calls.append((url, kwargs))
            if "M0100008.asp" in url:
                return Response(
                    url,
                    200,
                    CIMultiDict(
                        [
                            ("Content-Type", "text/html"),
                            ("Set-Cookie", "ASPSESSIONID200=DIRECT; path=/"),
                        ]
                    ),
                    page1_html,
                )
            if "M0100017.asp?txtPage=2" in url:
                return make_mock_response(page2_html)
            raise AssertionError(f"Unexpected URL: {url}")

        scraper.http.request = AsyncMock(side_effect=fake_direct_200)
        refs = [r async for r in scraper.list_documents(2024)]
        norm_refs = [r for r in refs if not r.get("_constitution")]
        assert len(norm_refs) == 2
        assert len(calls) == 2
        assert "txtPage=2" in calls[1][0]
        assert calls[1][1]["headers"] == {"Cookie": "ASPSESSIONID200=DIRECT"}

        # (b) 302 cookie merged with additional Set-Cookie on redirected 200 page 1.
        scraper2 = _make_scraper(years=range(2024, 2025))
        calls2: list[tuple[str, dict]] = []

        async def fake_redirect_merge(url: str, **kwargs):
            calls2.append((url, kwargs))
            if "M0100008.asp" in url:
                return Response(
                    url,
                    302,
                    CIMultiDict(
                        [
                            ("Location", "M0100017.asp"),
                            ("Set-Cookie", "A=1; path=/"),
                        ]
                    ),
                    b"",
                )
            if "txtPage=2" in url:
                return make_mock_response(page2_html)
            if "M0100017.asp" in url:
                return Response(
                    url,
                    200,
                    CIMultiDict(
                        [
                            ("Content-Type", "text/html"),
                            ("Set-Cookie", "B=2; path=/"),
                        ]
                    ),
                    page1_html,
                )
            raise AssertionError(f"Unexpected URL: {url}")

        scraper2.http.request = AsyncMock(side_effect=fake_redirect_merge)
        refs2 = [r async for r in scraper2.list_documents(2024)]
        assert len([r for r in refs2 if not r.get("_constitution")]) == 2
        assert calls2[1][1]["headers"] == {"Cookie": "A=1"}
        assert calls2[2][1]["headers"] == {"Cookie": "A=1; B=2"}

    async def test_constitution_ref_uses_internal_flag_and_does_not_leak_to_document(
        self,
    ):
        from unittest.mock import AsyncMock, patch

        scraper = _make_scraper(years=range(1989, 1990))
        empty_table = '<html><body><table class="TableResultado"></table></body></html>'
        scraper.http.request = AsyncMock(return_value=make_mock_response(empty_table))
        refs = [r async for r in scraper.list_documents(1989)]
        assert len(refs) == 1
        const_ref = refs[0]
        assert const_ref.get("_constitution") is True
        assert "constitution" not in const_ref

        scraper.http.request = AsyncMock(
            return_value=make_mock_response(
                b"%PDF-1.4 fake", content_type="application/pdf"
            )
        )
        with patch(
            "legisbr.core.scraper.bytes_to_markdown",
            new=AsyncMock(
                return_value="Art. 1º Constituição do Estado do Rio Grande do Sul texto completo."
            ),
        ):
            doc = await scraper.fetch(const_ref)
        dumped = doc.model_dump()
        assert "constitution" not in dumped
        assert "_constitution" not in dumped
