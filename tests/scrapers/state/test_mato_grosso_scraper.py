"Parser and metadata regression tests for mato_grosso_scraper."

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from bs4 import BeautifulSoup
from conftest import make_mock_response, make_scraper
from parser_assertions import (
    ScraperClassTests,
    SituationsConstantTests,
    TypesConstantTests,
)

from legisbr.scrapers.states.mt import HISTORIC_TYPES, SITUATIONS, TYPES, MTAlmtScraper


def _make_scraper(**kwargs) -> MTAlmtScraper:
    """Instantiate MTAlmtScraper with injected dependencies."""
    import re

    return make_scraper(
        MTAlmtScraper,
        max_year_historic=1978,
        token="test_token",
        regex_total_items=re.compile("Total de registros:\\s+([\\d.]+)"),
        **kwargs,
    )


def _make_docs_html(count: int = 3, is_historic: bool = False) -> str:
    """Build a search-results HTML fragment with `count` norm items."""
    prefix = (
        ""
        if is_historic
        else '\n        <div class="col-12"><h5>Form</h5><div class="text-muted">dummy</div></div>\n        <div class="col-12"><h5>Filter</h5><div class="text-muted">dummy</div></div>'
    )
    items = prefix
    for i in range(1, count + 1):
        items += f'\n        <div class="col-12">\n            <h5>Lei Ordinária - {i:04d}/2020</h5>\n            <div class="text-muted">Ementa da lei {i}</div>\n            <a href="/norma-juridica/{i}/download">PDF</a>\n            <a href="/norma-juridica/{i}">Ver norm</a>\n        </div>'
    items += '<div class="col-12"><nav>pagination</nav></div>'
    return f"<html><body><p>Total de registros: {count}</p>{items}</body></html>"


def _make_total_html(total: int = 5) -> str:
    return f"<html><body><p>Total de registros: {total}</p></body></html>"


class TestTypesConstant(TypesConstantTests):
    TYPES = TYPES
    EXPECTED_COUNT = 7
    REQUIRED_KEYS = {"Constituição Estadual", "Lei Ordinária"}
    REQUIRE_INT_VALUES = True


class TestHistoricTypesConstant:
    def test_has_8_types(self):
        assert len(HISTORIC_TYPES) == 8

    def test_ids_are_strings(self):
        for name, type_id in HISTORIC_TYPES.items():
            assert isinstance(type_id, str), f"{name} id not str"

    def test_lei_ordinaria_present(self):
        assert "Lei Ordinária" in HISTORIC_TYPES
        assert HISTORIC_TYPES["Lei Ordinária"] == "lei-ordinaria"


class TestSituationsConstant(SituationsConstantTests):
    SITUATIONS = SITUATIONS
    EXPECTED_TYPE = dict
    EXPECTED_EMPTY = True


class TestClassAttributes(ScraperClassTests):
    SCRAPER_CLS = MTAlmtScraper
    STATE_NAME = "Mato Grosso"

    def test_situations_empty_by_default(self):
        scraper = _make_scraper()
        assert scraper.situations == {}

    def test_uses_string_not_text_for_beautifulsoup(self):
        """Verify that `text=` (deprecated) is not used; `string=` is used instead."""
        import ast
        import inspect

        source = inspect.getsource(MTAlmtScraper)
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for keyword in node.keywords:
                    if keyword.arg == "text":
                        if (
                            isinstance(node.func, ast.Attribute)
                            and node.func.attr == "find"
                        ):
                            pytest.fail(
                                f"Deprecated `text=` keyword found in soup.find() at line {node.lineno}. Use `string=` instead."
                            )


class TestBuildSearchUrl:
    def test_regular_contains_ano_param(self):
        scraper = _make_scraper()
        url = scraper._build_search_url("", 2020, 1, is_historic=False)
        assert (
            "ano%5D=2020" in url
            or "ano]=2020" in url
            or "ano%5D%5D=2020" in url
            or ("2020" in url)
        )

    def test_historic_contains_tipo_param(self):
        scraper = _make_scraper()
        url = scraper._build_search_url("lei-ordinaria", 1970, 1, is_historic=True)
        assert "lei-ordinaria" in url
        assert "pesquisa-historica" in url

    def test_regular_url_uses_norma_juridica(self):
        scraper = _make_scraper()
        url = scraper._build_search_url("", 2020, 1, is_historic=False)
        assert "norma-juridica" in url
        assert "pesquisa-historica" not in url

    def test_empty_type_accepted_for_regular(self):
        scraper = _make_scraper()
        url = scraper._build_search_url("", 2020, 1, is_historic=False)
        assert "norma-juridica" in url

    def test_empty_type_accepted_for_historic(self):
        scraper = _make_scraper()
        url = scraper._build_search_url("", 1970, 1, is_historic=True)
        assert "pesquisa-historica" in url

    def test_no_shared_state_mutation(self):
        scraper = _make_scraper()
        url1 = scraper._build_search_url("", 2020, 1, is_historic=False)
        url2 = scraper._build_search_url("", 2019, 2, is_historic=False)
        assert "2020" in url1
        assert "2019" in url2


class TestGetTotalNorms:
    def test_empty_soup_returns_zero(self):
        scraper = _make_scraper()
        assert scraper._get_total_norms(None) == 0

    def test_extracts_total_from_html(self):
        scraper = _make_scraper()
        html = _make_total_html(42)
        soup = BeautifulSoup(html, "lxml")
        assert scraper._get_total_norms(soup) == 42

    def test_handles_dotted_thousands(self):
        scraper = _make_scraper()
        html = "<html><body><p>Total de registros: 1.234</p></body></html>"
        soup = BeautifulSoup(html, "lxml")
        assert scraper._get_total_norms(soup) == 1234

    def test_returns_zero_when_not_found(self):
        scraper = _make_scraper()
        html = "<html><body><p>No matching norms</p></body></html>"
        soup = BeautifulSoup(html, "lxml")
        assert scraper._get_total_norms(soup) == 0


class TestExtractDocsFromSoup:
    def test_extracts_type_from_title(self):
        scraper = _make_scraper()
        html = _make_docs_html(2, is_historic=False)
        soup = BeautifulSoup(html, "lxml")
        docs = scraper._extract_docs_from_soup(soup, is_historic=False)
        assert len(docs) == 2
        for doc in docs:
            assert doc["type"] == "Lei Ordinária"

    def test_type_empty_when_no_dash_in_title(self):
        scraper = _make_scraper()
        html = '<html><body>\n            <div class="col-12"><h5>dummy form</h5><div class="text-muted">x</div></div>\n            <div class="col-12"><h5>dummy filter</h5><div class="text-muted">x</div></div>\n            <div class="col-12">\n                <h5>SemTipoAqui</h5>\n                <div class="text-muted">Ementa</div>\n                <a href="/download/1">PDF</a>\n                <a href="/norma/1">Ver</a>\n            </div>\n            <div class="col-12"><nav>pag</nav></div>\n        </body></html>'
        soup = BeautifulSoup(html, "lxml")
        docs = scraper._extract_docs_from_soup(soup, is_historic=False)
        assert len(docs) == 1
        assert docs[0]["type"] == ""

    def test_known_prefix_without_dash_is_inferred(self):
        scraper = _make_scraper()
        html = '<html><body>\n            <div class="col-12"><h5>dummy form</h5><div class="text-muted">x</div></div>\n            <div class="col-12"><h5>dummy filter</h5><div class="text-muted">x</div></div>\n            <div class="col-12">\n                <h5>Lei Ordinária 123/2020</h5>\n                <div class="text-muted">Ementa</div>\n                <a href="/download/1">PDF</a>\n                <a href="/norma/1">Ver</a>\n            </div>\n            <div class="col-12"><nav>pag</nav></div>\n        </body></html>'
        soup = BeautifulSoup(html, "lxml")
        docs = scraper._extract_docs_from_soup(soup, is_historic=False)
        assert len(docs) == 1
        assert docs[0]["type"] == "Lei Ordinária"

    def test_skips_items_with_fewer_than_2_links(self):
        scraper = _make_scraper()
        html = '<html><body>\n            <div class="col-12"><h5>Form</h5><div class="text-muted">x</div></div>\n            <div class="col-12"><h5>Filter</h5><div class="text-muted">x</div></div>\n            <div class="col-12">\n                <h5>Lei Ordinária - 0001/2020</h5>\n                <div class="text-muted">Ementa</div>\n                <a href="/only-link">Link</a>\n            </div>\n            <div class="col-12"><nav>pag</nav></div>\n        </body></html>'
        soup = BeautifulSoup(html, "lxml")
        docs = scraper._extract_docs_from_soup(soup, is_historic=False)
        assert docs == []

    def test_historic_does_not_skip_first_two(self):
        scraper = _make_scraper()
        html = '<html><body>\n            <div class="col-12">\n                <h5>Lei Ordinária - 0001/1970</h5>\n                <div class="text-muted">Ementa 1</div>\n                <a href="/download/1">PDF</a>\n                <a href="/norma/1">Ver</a>\n            </div>\n            <div class="col-12">\n                <h5>Lei Ordinária - 0002/1970</h5>\n                <div class="text-muted">Ementa 2</div>\n                <a href="/download/2">PDF</a>\n                <a href="/norma/2">Ver</a>\n            </div>\n            <div class="col-12"><nav>pag</nav></div>\n        </body></html>'
        soup = BeautifulSoup(html, "lxml")
        docs = scraper._extract_docs_from_soup(soup, is_historic=True)
        assert len(docs) == 2

    def test_result_contains_required_keys(self):
        scraper = _make_scraper()
        html = _make_docs_html(1, is_historic=False)
        soup = BeautifulSoup(html, "lxml")
        docs = scraper._extract_docs_from_soup(soup, is_historic=False)
        assert len(docs) == 1
        for key in ("title", "type", "summary", "norm_link", "document_url"):
            assert key in docs[0], f"Missing key: {key}"

    def test_document_url_is_absolute(self):
        scraper = _make_scraper()
        html = _make_docs_html(1, is_historic=False)
        soup = BeautifulSoup(html, "lxml")
        docs = scraper._extract_docs_from_soup(soup, is_historic=False)
        assert docs[0]["document_url"].startswith("https://www.al.mt.gov.br")

    def test_document_url_is_norm_page_not_pdf(self):
        """document_url must point to the canonical norm page (links[-1]), not the PDF link."""
        scraper = _make_scraper()
        html = _make_docs_html(1, is_historic=False)
        soup = BeautifulSoup(html, "lxml")
        docs = scraper._extract_docs_from_soup(soup, is_historic=False)
        assert len(docs) == 1
        assert "/download" not in docs[0]["document_url"]
        assert docs[0]["document_url"] == "https://www.al.mt.gov.br/norma-juridica/1"


def _make_doc_info():
    return {
        "title": "Lei 001/2020",
        "year": 2020,
        "type": "Lei Ordinária",
        "situation": "Não consta",
        "document_url": "https://www.al.mt.gov.br/norma-juridica/urn:lex:br;mato.grosso:estadual:lei.ordinaria:2020-12-30;11281",
        "norm_link": "/norma-juridica/urn:lex:br;mato.grosso:estadual:lei.ordinaria:2020-12-30;11281",
        "summary": "Ementa",
    }


def _make_ficha_soup() -> BeautifulSoup:
    return BeautifulSoup(
        "<html><body><ul><li><strong>Situação:</strong> Vigente</li><li><strong>Publicação:</strong> 01/01/2020</li><li><strong>Data da promulgação:</strong> 30/12/2020</li></ul></body></html>",
        "lxml",
    )


def _make_compilado_soup(with_frame: bool = True) -> BeautifulSoup:
    frame = (
        '<turbo-frame id="compilado"><p>Artigo 1. O governador decreta.</p></turbo-frame>'
        if with_frame
        else "<div>No frame here</div>"
    )
    return BeautifulSoup(f"<html><body>{frame}</body></html>", "lxml")


class TestExtractDocsFromSoupNoneGuards:
    def test_skips_item_missing_h5(self):
        scraper = _make_scraper()
        html = '<html><body>\n            <div class="col-12"><h5>Form</h5><div class="text-muted">x</div></div>\n            <div class="col-12"><h5>Filter</h5><div class="text-muted">x</div></div>\n            <div class="col-12">\n                <div class="text-muted">No h5 here</div>\n                <a href="/a">A</a><a href="/b">B</a>\n            </div>\n            <div class="col-12"><nav>pag</nav></div>\n        </body></html>'
        soup = BeautifulSoup(html, "lxml")
        docs = scraper._extract_docs_from_soup(soup, is_historic=False)
        assert docs == []

    def test_skips_item_missing_text_muted(self):
        scraper = _make_scraper()
        html = '<html><body>\n            <div class="col-12"><h5>Form</h5><div class="text-muted">x</div></div>\n            <div class="col-12"><h5>Filter</h5><div class="text-muted">x</div></div>\n            <div class="col-12">\n                <h5>Lei Ordinária - 001/2020</h5>\n                <a href="/a">A</a><a href="/b">B</a>\n            </div>\n            <div class="col-12"><nav>pag</nav></div>\n        </body></html>'
        soup = BeautifulSoup(html, "lxml")
        docs = scraper._extract_docs_from_soup(soup, is_historic=False)
        assert docs == []

    def test_valid_item_still_extracted_alongside_malformed(self):
        """A valid item is still returned when a preceding item is malformed."""
        scraper = _make_scraper()
        html = '<html><body>\n            <div class="col-12"><h5>Form</h5><div class="text-muted">x</div></div>\n            <div class="col-12"><h5>Filter</h5><div class="text-muted">x</div></div>\n            <div class="col-12">\n                <div class="text-muted">No h5 — will be skipped</div>\n                <a href="/bad-a">A</a><a href="/bad-b">B</a>\n            </div>\n            <div class="col-12">\n                <h5>Lei Ordinária - 001/2020</h5>\n                <div class="text-muted">Good ementa</div>\n                <a href="/download/1">PDF</a>\n                <a href="/norma/1">Ver</a>\n            </div>\n            <div class="col-12"><nav>pag</nav></div>\n        </body></html>'
        soup = BeautifulSoup(html, "lxml")
        docs = scraper._extract_docs_from_soup(soup, is_historic=False)
        assert len(docs) == 1
        assert docs[0]["type"] == "Lei Ordinária"


# Trimmed from a live compilado page: site header row, then <hr>, then the norm.
_COMPILADO_HTML = """<html><body><turbo-frame id="norma-juridica-compilado-2018-05-30">
<div class="row">
<div class="col-12 col-md-6"><i class="bi bi-clock-fill"></i>
<span class="ms-1">Horário de compilação: 03/07/2026 12:48</span></div>
<div class="col-12 col-md-6"><nav><ul class="nav"><li><a class="btn" href="/gerar-pdf">PDF</a></li></ul></nav></div>
</div>
<hr class="mt-1"/>
<div class="back-container-dispositivo" id="dispositivo-1"><div class="back-container-versao"><p>
<span class="texto">RESOLUÇÃO Nº 5.473, DE 2018 - DOEAL/MT DE 19.06.18.</span></p></div></div>
<div class="back-container-dispositivo" id="dispositivo-2"><p><b>Art.</b> 1º Fica concedido o Título de Cidadã Mato-grossense à Senhora Gessi Carmen Rostirolla.</p></div>
</turbo-frame></body></html>"""


class TestFetch:
    async def test_builds_document_from_compilado_and_strips_site_header(self):
        scraper = _make_scraper()
        compilado = _COMPILADO_HTML.encode()
        ficha = "<html><body><ul><li><strong>Situação:</strong> Vigente</li></ul></body></html>"

        async def request(url, **_):
            body = compilado if "/compilado?" in url else ficha
            return make_mock_response(body)

        scraper.http.request = AsyncMock(side_effect=request)
        norm = (
            "/norma-juridica/urn:lex:br;mato.grosso:estadual:resolucao:2018-05-30;5473"
        )
        doc = await scraper.fetch(
            {
                "year": 2018,
                "type": "Resolução",
                "title": "Resolução - 5473/2018",
                "summary": "",
                "situation": "Não consta revogação expressa",
                "norm_link": norm,
                "document_url": f"https://www.al.mt.gov.br{norm}",
            }
        )
        assert doc.text_markdown.lstrip().startswith("RESOLUÇÃO Nº 5.473")
        assert "Horário de compilação" not in doc.text_markdown
        assert "---" not in doc.text_markdown
        assert doc.situation == "Vigente"
        assert doc.raw == compilado and doc.raw_ext == ".html"
        assert scraper.http.request.await_count == 2

    async def test_strips_misspelled_spam_rodape_duplicate_ementa_and_normalizes_extra(
        self,
    ):
        scraper = _make_scraper()
        compilado = (
            '<html><body><turbo-frame id="norma">'
            '<div class="back-container-dispositivo"><p>RESOLUÇÃO Nº 5.458, DE 2018.</p></div>'
            '<div class="back-container-dispositivo"><p>Concede o Título de Cidadão Mato-grossense.</p></div>'
            '<div class="back-container-dispositivo"><p>Art. 1º Fica concedido o Título de Cidadão Mato-grossense ao cidadão homenageado.</p></div>'
            "<p>Este texto não substitui o publicado no Diário Oficial.</p>"
            '<spam id="rodape-norma-juridica">Este texto não substitui o publicado no Diário Oficial.</spam>'
            "</turbo-frame></body></html>"
        ).encode()
        ficha = (
            "<html><body><ul>"
            "<li><strong>Autor:</strong>\n    Deputado\n    Fulano  </li>"
            "<li><strong>Publicação:</strong>\n   Promulgação de lei:\n   DOEAL/MT\n   de 04/06/2018</li>"
            "<li><strong>Assunto:</strong>\n   Homenagem\n   Cívica</li>"
            "<li><strong>Tags:</strong>\n   Título,\n   Cidadão</li>"
            "<li><strong>Situação:</strong> Vigente</li>"
            "</ul></body></html>"
        )

        async def request(url, **_):
            body = compilado if "/compilado?" in url else ficha
            return make_mock_response(body)

        scraper.http.request = AsyncMock(side_effect=request)
        norm = (
            "/norma-juridica/urn:lex:br;mato.grosso:estadual:resolucao:2018-05-30;5458"
        )
        doc = await scraper.fetch(
            {
                "year": 2018,
                "type": "Resolução",
                "title": "Resolução - 5458/2018",
                "summary": "Concede o Título de Cidadão Mato-grossense.",
                "situation": "Não consta revogação expressa",
                "norm_link": norm,
                "document_url": f"https://www.al.mt.gov.br{norm}",
            }
        )
        assert "não substitui" not in doc.text_markdown
        assert "Concede o Título de Cidadão Mato-grossense." not in doc.text_markdown
        assert "Art. 1º Fica concedido" in doc.text_markdown
        assert doc.author == "Deputado Fulano"
        assert doc.publication == "Promulgação de lei: DOEAL/MT de 04/06/2018"
        assert doc.subject == "Homenagem Cívica"
        assert doc.tags == "Título, Cidadão"

    async def test_fetch_guards_missing_li_uses_compilado_base_url_and_document_url_fallback(
        self,
    ):
        from legisbr.core.http import HttpError

        scraper = _make_scraper()
        compilado = (
            '<html><body><turbo-frame id="norma">'
            "<p>RESOLUÇÃO Nº 5.458, DE 2018.</p>"
            "<p>Art. 1º Fica concedido o Título de Cidadão Mato-grossense com imagem anexa.</p>"
            '<p><img src="img/brasao.png"/></p>'
            "</turbo-frame></body></html>"
        ).encode()
        # Labels outside <li> must not crash with AttributeError.
        ficha = (
            "<html><body><div>"
            "<strong>Autor:</strong> Orfanato"
            "<strong>Publicação:</strong> DOE"
            "<strong>Data da promulgação:</strong> 01/01/2018"
            "<strong>Assunto:</strong> Geral"
            "<strong>Tags:</strong> Tag1"
            "<strong>Situação:</strong> Vigente"
            "</div></body></html>"
        )
        requested_urls: list[str] = []

        async def request(url: str, **_):
            requested_urls.append(url)
            if "/compilado?" in url:
                return make_mock_response(compilado)
            if "/ficha-tecnica?" in url:
                return make_mock_response(ficha)
            raise HttpError(url, 404, "Not Found")

        scraper.http.request = AsyncMock(side_effect=request)
        norm = (
            "/norma-juridica/urn:lex:br;mato.grosso:estadual:resolucao:2018-05-30;5458"
        )
        # No norm_link key -> fallback to document_url.
        doc = await scraper.fetch(
            {
                "year": 2018,
                "type": "Resolução",
                "title": "Resolução - 5458/2018",
                "summary": "",
                "situation": "Não consta revogação expressa",
                "document_url": f"https://www.al.mt.gov.br{norm}",
            }
        )
        assert doc.author == ""
        assert doc.situation == "Não consta revogação expressa"
        assert f"https://www.al.mt.gov.br{norm}/img/brasao.png" in requested_urls

    async def test_token_fetched_once_per_form_and_explicit_capabilities(self):
        from legisbr.core.query import SearchCapabilities

        assert "capabilities" in MTAlmtScraper.__dict__
        assert MTAlmtScraper.capabilities == SearchCapabilities(native_year=True)

        scraper = _make_scraper()
        scraper.token = None
        empty_results = "<html><body><p>Total de registros: 0</p></body></html>"
        token_requests: list[str] = []
        all_requests: list[str] = []

        async def request(url: str, **_):
            all_requests.append(url)
            if "?" not in url:
                token_requests.append(url)
                return make_mock_response("<html><body><form></form></body></html>")
            return make_mock_response(empty_results)

        scraper.http.request = AsyncMock(side_effect=request)
        assert [r async for r in scraper.list_documents(2020)] == []
        assert len(all_requests) == 1
        assert [r async for r in scraper.list_documents(2021)] == []
        assert len(all_requests) == 2
        assert [r async for r in scraper.list_documents(1975)] == []
        assert [r async for r in scraper.list_documents(1976)] == []
        assert token_requests == [
            "https://www.al.mt.gov.br/norma-juridica/pesquisa-historica",
        ]
        assert len(all_requests) == 5

    async def test_fetch_cancels_sibling_and_unwraps_exception_on_endpoint_error(self):
        import asyncio

        from legisbr.core.http import HttpError

        # 1. ficha failure immediately cancels in-flight compilado request and raises unwrapped HttpError.
        scraper = _make_scraper()
        compilado_started = asyncio.Event()
        compilado_cancelled = False

        async def request_ficha_fails(url: str, **_):
            nonlocal compilado_cancelled
            if "/compilado?" in url:
                compilado_started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    compilado_cancelled = True
                    raise
            await asyncio.wait_for(compilado_started.wait(), timeout=2.0)
            raise HttpError(url, 500, "ficha unavailable")

        scraper.http.request = AsyncMock(side_effect=request_ficha_fails)
        with pytest.raises(HttpError) as exc_info:
            await scraper.fetch(_make_doc_info())
        assert type(exc_info.value) is HttpError
        assert exc_info.value.status == 500
        assert compilado_cancelled is True

        # 2. compilado failure immediately cancels in-flight ficha request and preserves __cause__.
        scraper2 = _make_scraper()
        ficha_started = asyncio.Event()
        ficha_cancelled = False
        root_cause = TimeoutError("read timed out")

        async def request_compilado_fails(url: str, **_):
            nonlocal ficha_cancelled
            if "/ficha-tecnica?" in url:
                ficha_started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    ficha_cancelled = True
                    raise
            await asyncio.wait_for(ficha_started.wait(), timeout=2.0)
            raise HttpError(url, 504, "gateway timeout") from root_cause

        scraper2.http.request = AsyncMock(side_effect=request_compilado_fails)
        with pytest.raises(HttpError) as exc_info2:
            await scraper2.fetch(_make_doc_info())
        assert type(exc_info2.value) is HttpError
        assert exc_info2.value.status == 504
        assert exc_info2.value.__cause__ is root_cause
        assert ficha_cancelled is True
