"""Tests for PernambucoAlepeScraper."""

from __future__ import annotations

import ast
import inspect
from unittest.mock import AsyncMock

import pytest
from bs4 import BeautifulSoup
from conftest import make_mock_response, make_scraper
from parser_assertions import ScraperClassTests, TypesConstantTests

from legisbr.core.http import HttpError
from legisbr.scrapers.states.pe import TYPES, PernambucoAlepeScraper


def _make_scraper(**kwargs) -> PernambucoAlepeScraper:
    """Instantiate PernambucoAlepeScraper with injected dependencies."""
    _search_url = "https://legis.alepe.pe.gov.br/Paginas/pesquisaAvancada.aspx"
    return make_scraper(
        PernambucoAlepeScraper,
        search_url=_search_url,
        _known_types=tuple(sorted(TYPES.keys(), key=len, reverse=True)),
        params={
            "__EVENTTARGET": "",
            "__EVENTARGUMENT": "",
            "__VIEWSTATE": "",
            "__VIEWSTATEGENERATOR": "",
            "__EVENTVALIDATION": "",
            "ctl00$hfUrl": _search_url,
            "ctl00$tbxLogin": "",
            "ctl00$tbxSenha": "",
            "ctl00$conteudo$tbxNumero": "",
            "ctl00$conteudo$tbxAno": "",
            "ctl00$conteudo$tbxTextoPesquisa": "",
            "ctl00$conteudo$tbxTextoPesquisaNeg": "",
            "ctl00$conteudo$cbxlPesquisa$cbxlPesquisa_0": "CONTTXTORIGINAL",
            "ctl00$conteudo$cbxlPesquisa$cbxlPesquisa_1": "EMENTA",
            "ctl00$conteudo$cbxlPesquisa$cbxlPesquisa_2": "APELIDO",
            "ctl00$conteudo$cbxlPesquisa$cbxlPesquisa_3": "NOME",
            "ctl00$conteudo$tbxThesaurus": "",
            "ctl00$conteudo$rbOpThesaurus": "Todos",
            "ctl00$conteudo$tbxAssuntoGeral": "",
            "ctl00$conteudo$rbOpAssuntoGeral": "Todos",
            "ctl00$conteudo$tbxDataInicialNorma": "",
            "ctl00$conteudo$tbxDataFinalNorma": "",
            "ctl00$conteudo$ddlPublicacao": "",
            "ctl00$conteudo$tbxDataInicialPublicacao": "",
            "ctl00$conteudo$tbxDataFinalPublicacao": "",
            "ctl00$conteudo$tbxIniciativa": "",
            "ctl00$conteudo$tbxNumeroProjeto": "",
            "ctl00$conteudo$tbxAnoProjeto": "",
            "ctl00$conteudo$btnPesquisar": "Pesquisar",
            "ctl00$tbxNomeErro": "",
            "ctl00$tbxEmailErro": "",
            "ctl00$tbxMensagemErro": "",
            "ctl00$tbxLoginMob": "",
            "ctl00$tbxSenhaMob": "",
        },
        **kwargs,
    )


def _make_initial_search_html() -> str:
    return '\n    <html><body>\n      <form>\n        <input name="__VIEWSTATE" value="state-1" />\n        <input name="__VIEWSTATEGENERATOR" value="gen-1" />\n        <input name="__EVENTVALIDATION" value="ev-1" />\n      </form>\n    </body></html>\n    '


def _make_results_row(
    *,
    doc_id: int,
    title: str,
    summary: str,
    publication: str = "Publicada no DOE 01/01/2025",
    include_updated: bool = True,
    include_original: bool = True,
) -> str:
    links = []
    if include_original:
        links.append(
            f'<li><a href="texto.aspx?id={doc_id}&tipo=TEXTOORIGINAL"><div></div></a></li>'
        )
    if include_updated:
        links.append(
            f'<li><a href="texto.aspx?id={doc_id}&tipo=TEXTOATUALIZADO"><div></div></a></li>'
        )
    return f"""\n    <tr>\n      <td class="td-nome-norma col-md-4">\n        <span class="nome-norma">\n          <a href="texto.aspx?id={doc_id}&tipo=">{title}</a>\n        </span>\n        <span class="publicacao">{publication}</span>\n      </td>\n      <td class="textos col-md-2" id="textos">\n        <ul class="txt-desktop">\n          {"".join(links)}\n        </ul>\n      </td>\n      <td class="ementa-norma col-md-6">\n        <div class="fLeft">{summary}</div>\n        <a class="btn btn-info btn-xs fRight" href="dadosReferenciais.aspx?id={doc_id}">Dados Referenciais</a>\n      </td>\n    </tr>\n    """


def _make_results_page(rows: list[str], pager: str = "") -> BeautifulSoup:
    html = f"""\n    <html><body>\n      <div id="divResultado">\n        <table><tbody>{"".join(rows)}</tbody></table>\n      </div>\n      {pager}\n      <input name="__VIEWSTATE" value="state-next" />\n      <input name="__VIEWSTATEGENERATOR" value="gen-next" />\n      <input name="__EVENTVALIDATION" value="ev-next" />\n    </body></html>\n    """
    return BeautifulSoup(html, "lxml")


def _make_pager(
    *items: tuple[str, str, bool],
    include_prox: bool = False,
    include_ult: bool = False,
    include_ant: bool = False,
    include_prim: bool = False,
) -> str:
    parts = []
    if include_prim:
        parts.append('<a id="lbtnPrim">«</a>')
    if include_ant:
        parts.append('<a id="lbtnAnt">‹</a>')
    for slot_id, label, active in items:
        class_attr = ' class="active"' if active else ""
        parts.append(f'<a id="{slot_id}"{class_attr}>{label}</a>')
    if include_prox:
        parts.append('<a id="lbtnProx">›</a>')
    if include_ult:
        parts.append('<a id="lbtnUlt">»</a>')
    return "<div class='pager'>" + "".join(parts) + "</div>"


def _make_doc_html(revogada: bool = False) -> bytes:
    revogada_div = '<div id="divRevogada">Revogada</div>' if revogada else ""
    html = f'\n    <html><body>\n      {revogada_div}\n      <div class="WordSection1">\n        <p><b>LEI ORDINARIA N.o 1/2020</b></p>\n        <p>Dispõe sobre matéria importante.</p>\n        <p>Este texto não substitui o publicado no Diário Oficial.</p>\n        <p><a href="/?lei">Lei relacionada</a></p>\n        <p><img src="foo.jpg" /></p>\n      </div>\n    </body></html>\n    '
    return html.encode("utf-8")


def _make_reference_html(revogada: bool = False) -> BeautifulSoup:
    revogada_div = '<div id="divRevogada">Revogada</div>' if revogada else ""
    html = f"\n    <html><body>\n      {revogada_div}\n      <table>\n        <tr><th>Data</th><td>22/12/2020</td></tr>\n        <tr><th>Ementa</th><td>Resumo de referência.</td></tr>\n        <tr><th>Iniciativa</th><td>Poder Executivo</td></tr>\n        <tr><th>Publicação</th><td>Publicação feita no DOE.</td></tr>\n        <tr><th>Assunto Geral</th><td>MEIO AMBIENTE.</td></tr>\n        <tr><th>Atualizações</th><td>Não consta atualização.</td></tr>\n        <tr><th>Indexação</th><td>INDICE 1.</td></tr>\n      </table>\n    </body></html>\n    "
    return BeautifulSoup(html, "lxml")


class TestTypesConstant(TypesConstantTests):
    TYPES = TYPES
    EXPECTED_COUNT = 15
    REQUIRED_KEYS = {"Resolução Conjunta"}
    REQUIRE_INT_VALUES = True


class TestClassAttributes(ScraperClassTests):
    SCRAPER_CLS = PernambucoAlepeScraper
    STATE_NAME = "Pernambuco"

    def test_uses_string_not_text_in_bs4_calls(self):
        import legisbr.scrapers.states.pe as mod

        source = inspect.getsource(mod)
        tree = ast.parse(source)

        class Visitor(ast.NodeVisitor):
            found_text_kw = False

            def visit_Call(self, node):
                for kw in node.keywords:
                    if kw.arg == "text":
                        self.found_text_kw = True
                self.generic_visit(node)

        visitor = Visitor()
        visitor.visit(tree)
        assert not visitor.found_text_kw


class TestSearchHelpers:
    def test_build_search_payload_is_year_only(self):
        scraper = _make_scraper()
        payload = scraper._build_search_payload(2025, {"__VIEWSTATE": "abc"})
        assert payload["ctl00$conteudo$tbxAno"] == "2025"
        assert payload["__VIEWSTATE"] == "abc"
        assert not any(("cblTipoNorma" in key for key in payload))

    def test_extract_norm_type_matches_known_prefixes(self):
        scraper = _make_scraper()
        assert scraper._extract_norm_type("Lei Ordinária n° 17.139") == "Lei Ordinária"
        assert (
            scraper._extract_norm_type("Constituição Estadual de 1989")
            == "Constituição Estadual"
        )

    def test_extract_documents_prefers_texto_atualizado(self):
        scraper = _make_scraper()
        row = _make_results_row(
            doc_id=1,
            title="Lei Ordinária n° 17.139",
            summary="Resumo 1",
            include_updated=True,
            include_original=True,
        )
        soup = _make_results_page([row])
        docs = scraper._extract_documents(soup, year=2025)
        assert len(docs) == 1
        assert docs[0]["type"] == "Lei Ordinária"
        assert docs[0]["document_url"].endswith("tipo=TEXTOATUALIZADO")
        assert docs[0]["_candidate_document_urls"][0].endswith("TEXTOATUALIZADO")
        assert docs[0]["_candidate_document_urls"][1].endswith("TEXTOORIGINAL")
        assert docs[0]["additional_data_url"].endswith("dadosReferenciais.aspx?id=1")

    def test_parse_pager_slots_reads_moving_window(self):
        scraper = _make_scraper()
        soup = _make_results_page(
            [],
            pager=_make_pager(
                ("lbtn1", "6", True), ("lbtn2", "7", False), ("lbtn3", "8", False)
            ),
        )
        slots = scraper._parse_pager_slots(soup)
        assert [(slot.slot_id, slot.page_number, slot.is_active) for slot in slots] == [
            ("lbtn1", 6, True),
            ("lbtn2", 7, False),
            ("lbtn3", 8, False),
        ]


async def test_fetch_stores_selected_text_page_as_html():
    scraper = _make_scraper()
    body = _make_doc_html().replace(
        b"<p>Disp", "<p>Art. 1º Texto da lei pernambucana. ".encode() * 5 + b"<p>Disp"
    )
    text_url = "https://legis.alepe.pe.gov.br/texto.aspx?id=1&tipo=TEXTOATUALIZADO"
    ref_url = "https://legis.alepe.pe.gov.br/dadosReferenciais.aspx?id=1"
    pages = {
        text_url: make_mock_response(body),
        ref_url: make_mock_response(str(_make_reference_html())),
    }

    async def request(url, **_):
        if url not in pages:  # inlined images
            raise HttpError(url, 404, "Not Found")
        return pages[url]

    scraper.http.request = AsyncMock(side_effect=request)
    doc = await scraper.fetch(
        {
            "year": 2020,
            "type": "Lei Ordinária",
            "title": "Lei Ordinária nº 1",
            "summary": "",
            "situation": "Não consta revogação expressa",
            "document_url": text_url,
            "additional_data_url": ref_url,
            "_candidate_document_urls": [text_url],
        }
    )
    assert "Texto da lei pernambucana" in doc.text_markdown
    assert doc.text_version == "TEXTOATUALIZADO" and doc.subject == "MEIO AMBIENTE."
    assert doc.raw == body and doc.raw_ext == ".html"


async def test_fetch_combines_all_word_sections_without_truncating_annexes():
    scraper = _make_scraper()
    body = (
        '<html><body><div id="divTexto">'
        "<title>Ignored</title><style>p { color: red; }</style>"
        '<div class="WordSection1"><p>Art. 1º Caput da lei principal com texto suficiente para validação.</p></div>'
        '<div class="WordSection2"><p>ANEXO I - Tabela de valores do IPVA.</p></div>'
        '<div class="WordSection3"><p>ANEXO II - Metas fiscais complementares.</p></div>'
        "</div></body></html>"
    ).encode("utf-8")
    text_url = "https://legis.alepe.pe.gov.br/texto.aspx?id=541&tipo=TEXTOATUALIZADO"
    scraper.http.request = AsyncMock(return_value=make_mock_response(body))
    doc = await scraper.fetch(
        {
            "year": 2012,
            "type": "Decreto do Executivo",
            "title": "Decreto nº 38.979",
            "summary": "",
            "situation": "Não consta revogação expressa",
            "document_url": text_url,
            "additional_data_url": "",
            "_candidate_document_urls": [text_url],
        }
    )
    assert "Art. 1º Caput da lei principal" in doc.text_markdown
    assert "ANEXO I - Tabela de valores do IPVA." in doc.text_markdown
    assert "ANEXO II - Metas fiscais complementares." in doc.text_markdown
    assert "color: red" not in doc.text_markdown


def test_preclean_document_bytes_strips_viewstate_mso_comments_and_styles():
    raw = (
        b"<!DOCTYPE html>"
        b"<!--[if lt IE 7]> <html class='ie6'> <![endif]-->"
        b"<!--[if gt IE 8]><!--><html lang='pt-br'><!--<![endif]-->"
        b"<body>"
        b'<input type="hidden" name="__VIEWSTATE" value="' + b"A" * 5000 + b'" />'
        b'<div id="divRevogada">Revogada</div>'
        b'<div id="divTexto"><html><head>'
        b"<style>span.msoDel { text-decoration: line-through; }</style>"
        b"<!--[if gte mso 9]><xml><w:WordDocument/></xml><![endif]-->"
        b"</head><body>"
        b"<div class=WordSection1>"
        b"<p style='font-size:12pt'>Art. 1\xc2\xba Vigente.</p>"
        b"<p style='text-decoration:line-through'>Art. 2\xc2\xba Revogado.</p>"
        b"</div></body></html></div></body></html>"
    )
    cleaned, has_revogada = PernambucoAlepeScraper._preclean_document_bytes(raw)
    assert has_revogada is True
    assert b"__VIEWSTATE" not in cleaned
    assert b"AAAAA" not in cleaned
    assert b"msoDel" not in cleaned
    assert b"WordDocument" not in cleaned
    assert b"font-size:12pt" not in cleaned
    assert b"line-through" in cleaned
    assert b"Art. 1\xc2\xba Vigente." in cleaned


async def test_fetch_giant_word_html_fast_path_and_lxml_disclaimer_fallback():
    scraper = _make_scraper()
    # Build a synthetic multi-row Word table exceeding _GIANT_HTML_BYTES (150 KB).
    row = (
        "<tr style='height:8pt'>"
        "<td width=48 nowrap valign=bottom style='border:solid 1pt'>"
        "<p class=MsoNormal align=right><span style='font-size:6pt'>1.520,04</span></p>"
        "</td>"
        "<td width=48 colspan=2 valign=bottom style='border:solid 1pt'>"
        "<p class=MsoNormal align=right><span style='font-size:6pt'>2.000,00</span></p>"
        "</td></tr>"
    )
    rows_html = row * 1200  # > 180 KB even after stripping inline styles
    body = (
        '<html><body><input type="hidden" name="__VIEWSTATE" value="'
        + ("B" * 200_000)
        + '" /><div id="divRevogada">Revogada</div><div id="divTexto"><html><head>'
        "<style>p { color: red; }</style></head><body>"
        "<div class=WordSection1>"
        "<p><b>DECRETO Nº 38.979/2012</b></p>"
        "<p>Art. 1º Estabelece tabela de valores do IPVA.</p>"
        "<table>" + rows_html + "</table>"
        "</div></body></html></div></body></html>"
    ).encode("utf-8")

    text_url = "https://legis.alepe.pe.gov.br/texto.aspx?id=999&tipo=TEXTOATUALIZADO"
    scraper.http.request = AsyncMock(return_value=make_mock_response(body))
    doc = await scraper.fetch(
        {
            "year": 2012,
            "type": "Decreto do Executivo",
            "title": "Decreto nº 38.979",
            "summary": "",
            "situation": "Não consta revogação expressa",
            "document_url": text_url,
            "additional_data_url": "",
            "_candidate_document_urls": [text_url],
        }
    )
    assert doc.situation == "Revogada"
    assert doc.raw == body
    assert "DECRETO Nº 38.979/2012" in doc.text_markdown
    assert "1.520,04" in doc.text_markdown
    assert "2.000,00" in doc.text_markdown
    assert "color: red" not in doc.text_markdown

    # Also exercise the giant lxml.html fallback path (when a disclaimer is present).
    body_with_disclaimer = body.replace(
        b"</table>",
        b"</table><p>Este texto n\xc3\xa3o substitui o publicado no DOE.</p>"
        b'<p><a href="/lei">Art. 2\xc2\xba Disposi\xc3\xa7\xc3\xa3o final.</a></p>',
    )
    scraper.http.request = AsyncMock(
        return_value=make_mock_response(body_with_disclaimer)
    )
    doc2 = await scraper.fetch(
        {
            "year": 2012,
            "type": "Decreto do Executivo",
            "title": "Decreto nº 38.979",
            "summary": "",
            "situation": "Não consta revogação expressa",
            "document_url": text_url,
            "additional_data_url": "",
            "_candidate_document_urls": [text_url],
        }
    )
    assert "não substitui" not in doc2.text_markdown
    assert "Art. 2º Disposição final." in doc2.text_markdown


async def test_giant_word_html_preserves_tail_text_after_empty_bookmarks_and_split_disclaimers():
    scraper = _make_scraper()
    row = "<tr><td><p>1.520,04</p></td><td><p>2.000,00</p></td></tr>"
    rows_html = row * 3500  # > 180 KB
    body = (
        '<html><body><div id="divTexto"><html><body>'
        "<div class=WordSection1>"
        '<p><a name="_Toc12345"></a>Art. 1º Texto legal preservado após marcador vazio.</p>'
        '<p><span class="a">Este texto</span> <span class="b">não substitui o publicado no DOE.</span></p>'
        "Art. 2º Texto preservado após disclaimer inline."
        "<table>" + rows_html + "</table>"
        "</div></body></html></div></body></html>"
    ).encode("utf-8")
    text_url = (
        "https://legis.alepe.pe.gov.br/Paginas/texto.aspx?id=777&tipo=TEXTOATUALIZADO"
    )
    scraper.http.request = AsyncMock(return_value=make_mock_response(body))
    doc = await scraper.fetch(
        {
            "year": 2020,
            "type": "Lei Ordinária",
            "title": "Lei Ordinária nº 777",
            "summary": "",
            "situation": "Não consta revogação expressa",
            "document_url": text_url,
            "additional_data_url": "",
            "_candidate_document_urls": [text_url],
        }
    )
    assert "Art. 1º Texto legal preservado após marcador vazio." in doc.text_markdown
    assert "Art. 2º Texto preservado após disclaimer inline." in doc.text_markdown
    assert "não substitui" not in doc.text_markdown


def test_giant_word_html_div_texto_without_wordsection_preserves_tail_after_unwanted_tag():
    chunk = (
        b'<div id="divTexto"><p><title>Ignorado</title>'
        b"Art. 1\xc2\xba Texto legal preservado ap\xc3\xb3s tag removida."
        b"</p></div>"
    )
    full_html, _ = PernambucoAlepeScraper._extract_giant_word_html(chunk, "utf-8")
    assert full_html is not None
    assert "Art. 1º Texto legal preservado após tag removida." in full_html
    assert "Ignorado" not in full_html


async def test_giant_word_html_fast_path_does_not_leak_outer_aspnet_chrome():
    scraper = _make_scraper()
    row = "<tr><td>1.520,04</td><td>2.000,00</td></tr>"
    rows_html = row * 4000  # > 160 KB
    # Case 1: no divTexto wrapper -> outer <body> has login/footer chrome.
    no_div_texto = (
        "<html><body>"
        '<div id="login">ASPNET_LOGIN_CHROME</div>'
        "<div class=WordSection1>"
        "<p>Art. 1º Conteúdo da norma estadual pernambucana.</p>"
        "<table>" + rows_html + "</table>"
        "</div>"
        '<div id="footer">OUTER_ASPNET_FOOTER</div>'
        "</body></html>"
    ).encode("utf-8")
    # Case 2: divTexto has embedded <body>...</body> WITHOUT inner </html> before outer footer.
    no_inner_html_end = (
        '<html><body><div id="divTexto"><html><body>'
        "<div class=WordSection1>"
        "<p>Art. 1º Conteúdo da norma estadual pernambucana.</p>"
        "<table>" + rows_html + "</table>"
        "</div></body></div>"
        '<div id="footer">OUTER_ASPNET_FOOTER</div>'
        "</body></html>"
    ).encode("utf-8")
    text_url = (
        "https://legis.alepe.pe.gov.br/Paginas/texto.aspx?id=888&tipo=TEXTOATUALIZADO"
    )
    for payload in (no_div_texto, no_inner_html_end):
        scraper.http.request = AsyncMock(return_value=make_mock_response(payload))
        doc = await scraper.fetch(
            {
                "year": 2020,
                "type": "Lei Ordinária",
                "title": "Lei Ordinária nº 888",
                "summary": "",
                "situation": "Não consta revogação expressa",
                "document_url": text_url,
                "additional_data_url": "",
                "_candidate_document_urls": [text_url],
            }
        )
        assert "Art. 1º Conteúdo da norma estadual pernambucana." in doc.text_markdown
        assert "ASPNET_LOGIN_CHROME" not in doc.text_markdown
        assert "OUTER_ASPNET_FOOTER" not in doc.text_markdown


async def test_fetch_resolves_relative_images_against_candidate_url():
    scraper = _make_scraper()
    text_url = (
        "https://legis.alepe.pe.gov.br/Paginas/texto.aspx?id=10&tipo=TEXTOATUALIZADO"
    )
    body = (
        '<html><body><div class="WordSection1">'
        "<p>Art. 1º Fica aprovada a tabela anexa com imagem ilustrativa oficial.</p>"
        '<p><img src="imagens/brasao.png" /></p>'
        "</div></body></html>"
    ).encode("utf-8")
    requested_urls: list[str] = []

    async def request(url: str, **_):
        requested_urls.append(url)
        if url == text_url:
            return make_mock_response(body)
        raise HttpError(url, 404, "Not Found")

    scraper.http.request = AsyncMock(side_effect=request)
    await scraper.fetch(
        {
            "year": 2020,
            "type": "Lei Ordinária",
            "title": "Lei Ordinária nº 10",
            "summary": "",
            "situation": "Não consta revogação expressa",
            "document_url": text_url,
            "additional_data_url": "",
            "_candidate_document_urls": [text_url],
        }
    )
    assert "https://legis.alepe.pe.gov.br/Paginas/imagens/brasao.png" in requested_urls


def test_declares_explicit_capabilities():
    from legisbr.core.query import SearchCapabilities

    assert "capabilities" in PernambucoAlepeScraper.__dict__
    assert PernambucoAlepeScraper.capabilities == SearchCapabilities(
        native_year=True, native_type=True
    )


async def test_fetch_runs_primary_and_reference_concurrently_with_240s_timeout():
    import asyncio

    scraper = _make_scraper()
    body = _make_doc_html().replace(
        b"<p>Disp", "<p>Art. 1º Texto da lei pernambucana. ".encode() * 5 + b"<p>Disp"
    )
    text_url = "https://legis.alepe.pe.gov.br/texto.aspx?id=2&tipo=TEXTOATUALIZADO"
    ref_url = "https://legis.alepe.pe.gov.br/dadosReferenciais.aspx?id=2"
    in_flight: set[str] = set()
    both_started = asyncio.Event()
    timeouts: dict[str, int | float | None] = {}

    async def request(url: str, **kwargs):
        if url not in (text_url, ref_url):
            raise HttpError(url, 404, "Not Found")
        timeouts[url] = kwargs.get("timeout")
        in_flight.add(url)
        if in_flight == {text_url, ref_url}:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=2.0)
        if url == text_url:
            return make_mock_response(body)
        return make_mock_response(str(_make_reference_html()))

    scraper.http.request = AsyncMock(side_effect=request)
    doc = await scraper.fetch(
        {
            "year": 2020,
            "type": "Lei Ordinária",
            "title": "Lei Ordinária nº 2",
            "summary": "",
            "situation": "Não consta revogação expressa",
            "document_url": text_url,
            "additional_data_url": ref_url,
            "_candidate_document_urls": [text_url],
        }
    )
    assert timeouts[text_url] == 240
    assert doc.text_version == "TEXTOATUALIZADO"
    assert doc.subject == "MEIO AMBIENTE."
    assert doc.date == "22/12/2020"


async def test_fetch_falls_back_to_second_candidate_and_reuses_prefetched_reference():
    import asyncio

    import pytest

    scraper = _make_scraper()
    body = _make_doc_html().replace(
        b"<p>Disp", "<p>Art. 1º Texto original de fallback. ".encode() * 5 + b"<p>Disp"
    )
    primary_url = "https://legis.alepe.pe.gov.br/texto.aspx?id=3&tipo=TEXTOATUALIZADO"
    fallback_url = "https://legis.alepe.pe.gov.br/texto.aspx?id=3&tipo=TEXTOORIGINAL"
    ref_url = "https://legis.alepe.pe.gov.br/dadosReferenciais.aspx?id=3"
    in_flight: set[str] = set()
    both_started = asyncio.Event()
    ref_calls = 0

    async def request(url: str, **kwargs):
        nonlocal ref_calls
        if url == primary_url:
            assert kwargs.get("timeout") == 240
            in_flight.add(url)
            if in_flight == {primary_url, ref_url}:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=2.0)
            return make_mock_response(b"Not found", status=404)
        if url == ref_url:
            ref_calls += 1
            in_flight.add(url)
            if in_flight == {primary_url, ref_url}:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=2.0)
            return make_mock_response(str(_make_reference_html(revogada=True)))
        if url == fallback_url:
            assert kwargs.get("timeout") == 240
            return make_mock_response(body)
        raise HttpError(url, 404, "Not Found")

    scraper.http.request = AsyncMock(side_effect=request)
    doc = await scraper.fetch(
        {
            "year": 2020,
            "type": "Lei Ordinária",
            "title": "Lei Ordinária nº 3",
            "summary": "",
            "situation": "Não consta revogação expressa",
            "document_url": primary_url,
            "additional_data_url": ref_url,
            "_candidate_document_urls": [primary_url, fallback_url],
        }
    )
    assert ref_calls == 1
    assert doc.document_url == fallback_url
    assert doc.text_version == "TEXTOORIGINAL"
    assert doc.situation == "Revogada"
    assert doc.initiative == "Poder Executivo"

    # If all candidates fail with 404, preserve ValueError even if reference fetch raised.
    async def all_fail(url: str, **kwargs):
        if url == ref_url:
            raise HttpError(url, 500, "Server Error")
        return make_mock_response(b"Not found", status=404)

    scraper.http.request = AsyncMock(side_effect=all_fail)
    with pytest.raises(ValueError, match="No document at"):
        await scraper.fetch(
            {
                "year": 2020,
                "type": "Lei Ordinária",
                "title": "Lei Ordinária nº 3",
                "document_url": primary_url,
                "additional_data_url": ref_url,
                "_candidate_document_urls": [primary_url, fallback_url],
            }
        )


def _make_window_page(
    page_num: int,
    window_start: int,
    total_pages: int,
    *,
    viewstate: str,
    bidirectional: bool = False,
) -> str:
    window_end = min(window_start + 4, total_pages)
    slots = [
        (f"lbtn{idx + 1}", str(p), p == page_num)
        for idx, p in enumerate(range(window_start, window_end + 1))
    ]
    has_next = window_end < total_pages
    has_prev = bidirectional and window_start > 1
    pager = _make_pager(
        *slots,
        include_prox=has_next,
        include_ult=bidirectional and has_next,
        include_ant=has_prev,
        include_prim=has_prev,
    )
    row = _make_results_row(
        doc_id=page_num,
        title=f"Lei Ordinária nº {page_num}",
        summary=f"Ementa página {page_num}",
    )
    return f"""
    <html><body>
      <div id="divResultado"><table><tbody>{row}</tbody></table></div>
      {pager}
      <input name="__VIEWSTATE" value="{viewstate}" />
      <input name="__VIEWSTATEGENERATOR" value="gen-1" />
      <input name="__EVENTVALIDATION" value="ev-1" />
    </body></html>
    """


async def test_list_documents_fetches_5_page_windows_in_parallel():
    import asyncio

    scraper = _make_scraper()
    active_postbacks = 0
    max_active_postbacks = 0

    async def fake_request(url: str, method: str = "GET", **kwargs):
        nonlocal active_postbacks, max_active_postbacks
        if method == "GET":
            return make_mock_response(_make_initial_search_html())
        data = kwargs["data"]
        target = data.get("__EVENTTARGET", "")
        if not target:
            return make_mock_response(_make_window_page(1, 1, 10, viewstate="vs-win-1"))
        active_postbacks += 1
        max_active_postbacks = max(max_active_postbacks, active_postbacks)
        try:
            await asyncio.sleep(0.02)
            vs = data["__VIEWSTATE"]
            window_start = 1 if vs == "vs-win-1" else 6
            slot = target.rsplit("$", 1)[-1]
            if slot == "lbtnProx":
                return make_mock_response(
                    _make_window_page(6, 6, 10, viewstate="vs-win-2")
                )
            offset = int(slot.removeprefix("lbtn")) - 1
            page_num = window_start + offset
            return make_mock_response(
                _make_window_page(page_num, window_start, 10, viewstate=vs)
            )
        finally:
            active_postbacks -= 1

    scraper.http.request = AsyncMock(side_effect=fake_request)
    refs = [ref async for ref in scraper.list_documents(2024)]

    assert [ref["title"] for ref in refs] == [
        f"Lei Ordinária nº {p}" for p in range(1, 11)
    ]
    assert max_active_postbacks == 5


@pytest.mark.parametrize("final_entry_page", [14, 16])
async def test_list_documents_deduplicates_overlapping_final_window_11_15_to_14_18(
    final_entry_page: int,
):
    scraper = _make_scraper()
    posted_targets: list[tuple[str, str]] = []

    async def fake_request(url: str, method: str = "GET", **kwargs):
        if method == "GET":
            return make_mock_response(_make_initial_search_html())
        data = kwargs["data"]
        target = data.get("__EVENTTARGET", "")
        if not target:
            return make_mock_response(_make_window_page(1, 1, 18, viewstate="vs-1"))
        vs = data["__VIEWSTATE"]
        slot = target.rsplit("$", 1)[-1]
        posted_targets.append((vs, slot))
        starts = {"vs-1": 1, "vs-6": 6, "vs-11": 11, "vs-14": 14}
        if slot == "lbtnProx":
            next_window = {
                "vs-1": (6, 6, "vs-6"),
                "vs-6": (11, 11, "vs-11"),
                "vs-11": (final_entry_page, 14, "vs-14"),
            }
            entry, start, next_vs = next_window[vs]
            return make_mock_response(
                _make_window_page(entry, start, 18, viewstate=next_vs)
            )
        start = starts[vs]
        page_num = start + int(slot.removeprefix("lbtn")) - 1
        return make_mock_response(_make_window_page(page_num, start, 18, viewstate=vs))

    scraper.http.request = AsyncMock(side_effect=fake_request)
    refs = [ref async for ref in scraper.list_documents(2024)]

    titles = [ref["title"] for ref in refs]
    assert titles == [f"Lei Ordinária nº {p}" for p in range(1, 19)]
    assert len(titles) == len(set(titles)) == 18
    # In the overlapping final window [14..18], pages 14 (lbtn1) and 15 (lbtn2)
    # must NEVER be re-requested.
    final_slots = [slot for vs, slot in posted_targets if vs == "vs-14"]
    assert "lbtn1" not in final_slots
    assert "lbtn2" not in final_slots
    expected_final = (
        ["lbtn3", "lbtn4", "lbtn5"] if final_entry_page == 14 else ["lbtn4", "lbtn5"]
    )
    assert final_slots == expected_final


@pytest.mark.parametrize("total_pages", [6, 7, 10, 12, 15, 16, 18, 25])
async def test_list_documents_bidirectional_converges_without_misses_or_duplicates(
    total_pages: int,
):
    import asyncio

    scraper = _make_scraper()
    active_postbacks = 0
    max_active_postbacks = 0
    posted_slots: list[str] = []

    async def fake_request(url: str, method: str = "GET", **kwargs):
        nonlocal active_postbacks, max_active_postbacks
        if method == "GET":
            return make_mock_response(_make_initial_search_html())
        data = kwargs["data"]
        target = data.get("__EVENTTARGET", "")
        if not target:
            return make_mock_response(
                _make_window_page(
                    1, 1, total_pages, viewstate="win-1", bidirectional=True
                )
            )
        slot = target.rsplit("$", 1)[-1]
        posted_slots.append(slot)
        active_postbacks += 1
        max_active_postbacks = max(max_active_postbacks, active_postbacks)
        try:
            await asyncio.sleep(0.01)
            win_start = int(data["__VIEWSTATE"].removeprefix("win-"))
            if slot == "lbtnProx":
                next_start = min(win_start + 5, max(1, total_pages - 4))
                entry_page = min(win_start + 5, total_pages)
                return make_mock_response(
                    _make_window_page(
                        entry_page,
                        next_start,
                        total_pages,
                        viewstate=f"win-{next_start}",
                        bidirectional=True,
                    )
                )
            if slot == "lbtnUlt":
                last_start = max(1, total_pages - 4)
                return make_mock_response(
                    _make_window_page(
                        total_pages,
                        last_start,
                        total_pages,
                        viewstate=f"win-{last_start}",
                        bidirectional=True,
                    )
                )
            if slot == "lbtnAnt":
                prev_end = max(1, win_start - 1)
                prev_start = max(1, prev_end - 4)
                return make_mock_response(
                    _make_window_page(
                        prev_end,
                        prev_start,
                        total_pages,
                        viewstate=f"win-{prev_start}",
                        bidirectional=True,
                    )
                )
            offset = int(slot.removeprefix("lbtn")) - 1
            page_num = win_start + offset
            return make_mock_response(
                _make_window_page(
                    page_num,
                    win_start,
                    total_pages,
                    viewstate=f"win-{win_start}",
                    bidirectional=True,
                )
            )
        finally:
            active_postbacks -= 1

    scraper.http.request = AsyncMock(side_effect=fake_request)
    refs = [ref async for ref in scraper.list_documents(2012)]
    titles = [ref["title"] for ref in refs]
    expected = {f"Lei Ordinária nº {p}" for p in range(1, total_pages + 1)}
    assert len(titles) == total_pages
    assert set(titles) == expected
    assert "lbtnUlt" in posted_slots
    assert max_active_postbacks >= 6
    if total_pages >= 21:
        assert "lbtnAnt" in posted_slots
    if total_pages == 18:
        # Wave 2 gap is [11..13] (3 pages <= 5), so only lbtnProx advances (0 redundant lbtnAnt).
        assert "lbtnAnt" not in posted_slots


@pytest.mark.parametrize("total_pages", [1, 3, 5])
async def test_list_documents_small_year_under_6_pages_stays_single_window(
    total_pages: int,
):
    scraper = _make_scraper()
    posted_slots: list[str] = []

    async def fake_request(url: str, method: str = "GET", **kwargs):
        if method == "GET":
            return make_mock_response(_make_initial_search_html())
        data = kwargs["data"]
        target = data.get("__EVENTTARGET", "")
        if not target:
            return make_mock_response(
                _make_window_page(
                    1, 1, total_pages, viewstate="win-1", bidirectional=True
                )
            )
        slot = target.rsplit("$", 1)[-1]
        posted_slots.append(slot)
        page_num = int(slot.removeprefix("lbtn"))
        return make_mock_response(
            _make_window_page(
                page_num, 1, total_pages, viewstate="win-1", bidirectional=True
            )
        )

    scraper.http.request = AsyncMock(side_effect=fake_request)
    refs = [ref async for ref in scraper.list_documents(1970)]
    assert [ref["title"] for ref in refs] == [
        f"Lei Ordinária nº {p}" for p in range(1, total_pages + 1)
    ]
    assert "lbtnProx" not in posted_slots
    assert "lbtnUlt" not in posted_slots
    assert "lbtnAnt" not in posted_slots


async def test_list_documents_backward_stagnation_raises_value_error():
    scraper = _make_scraper()

    async def fake_request(url: str, method: str = "GET", **kwargs):
        if method == "GET":
            return make_mock_response(_make_initial_search_html())
        data = kwargs["data"]
        target = data.get("__EVENTTARGET", "")
        if not target:
            return make_mock_response(
                _make_window_page(1, 1, 25, viewstate="win-1", bidirectional=True)
            )
        slot = target.rsplit("$", 1)[-1]
        win_start = int(data["__VIEWSTATE"].removeprefix("win-"))
        if slot == "lbtnProx":
            return make_mock_response(
                _make_window_page(
                    win_start + 5,
                    win_start + 5,
                    25,
                    viewstate=f"win-{win_start + 5}",
                    bidirectional=True,
                )
            )
        if slot == "lbtnUlt":
            return make_mock_response(
                _make_window_page(25, 21, 25, viewstate="win-21", bidirectional=True)
            )
        if slot == "lbtnAnt":
            # Stalled backward pager repeats the exact same window [21..25].
            return make_mock_response(
                _make_window_page(25, 21, 25, viewstate="win-21", bidirectional=True)
            )
        page_num = win_start + int(slot.removeprefix("lbtn")) - 1
        return make_mock_response(
            _make_window_page(
                page_num,
                win_start,
                25,
                viewstate=f"win-{win_start}",
                bidirectional=True,
            )
        )

    scraper.http.request = AsyncMock(side_effect=fake_request)
    with pytest.raises(ValueError, match="did not advance"):
        _ = [ref async for ref in scraper.list_documents(2012)]


async def test_search_refs_uses_stateless_lista_aspx_fast_path_and_fallbacks():
    import pytest

    from legisbr.core.query import Query, UnsupportedQueryError

    scraper = _make_scraper(years=range(1835, 2026))
    lista_html = (
        "<html><body>"
        '<table class="table table-hover table-responsive"><tbody>'
        + _make_results_row(
            doc_id=81678,
            title="Lei Complementar nº 555",
            summary="Altera a Lei Complementar nº 20.",
        )
        + _make_results_row(
            doc_id=81474,
            title="Lei Complementar nº 554",
            summary="Dispõe sobre estrutura administrativa.",
        )
        + "</tbody></table></body></html>"
    )
    scraper.http.request = AsyncMock(return_value=make_mock_response(lista_html))

    refs = [
        ref
        async for ref in scraper.search_refs(
            Query(years=2024, type="Lei Complementar"), strict_native=True
        )
    ]
    assert [r["title"] for r in refs] == [
        "Lei Complementar nº 555",
        "Lei Complementar nº 554",
    ]
    scraper.http.request.assert_awaited_once_with(
        "https://legis.alepe.pe.gov.br/lista.aspx?tiponorma=2&ano=2024", timeout=60
    )

    # Alias "Decreto" maps to tiponorma=6 and keeps "Decreto do Executivo" rows.
    decreto_html = (
        "<html><body><table class='table'><tbody>"
        + _make_results_row(
            doc_id=501,
            title="Decreto do Executivo nº 56.001",
            summary="Regulamenta programa estadual.",
        )
        + "</tbody></table></body></html>"
    )
    scraper.http.request = AsyncMock(return_value=make_mock_response(decreto_html))
    decs = [
        ref
        async for ref in scraper.search_refs(
            Query(years=2024, type="Decreto"), strict_native=True
        )
    ]
    assert len(decs) == 1
    assert decs[0]["type"] == "Decreto do Executivo"
    assert (
        scraper.http.request.await_args.args[0]
        == "https://legis.alepe.pe.gov.br/lista.aspx?tiponorma=6&ano=2024"
    )

    # Non-strict number filter still uses lista.aspx fast path and post-filters cleanly.
    scraper.http.request = AsyncMock(return_value=make_mock_response(lista_html))
    filtered = [
        ref
        async for ref in scraper.search_refs(
            Query(years=2024, type="Lei Complementar", number="555"),
            strict_native=False,
        )
    ]
    assert [r["title"] for r in filtered] == ["Lei Complementar nº 555"]

    # strict_native rejects unsupported number filter.
    with pytest.raises(UnsupportedQueryError):
        [
            ref
            async for ref in scraper.search_refs(
                Query(years=2024, number="555"), strict_native=True
            )
        ]

    # Years before 1965 fall back to pesquisaAvancada.aspx.
    old_page = _make_results_page(
        [
            _make_results_row(
                doc_id=10,
                title="Lei Ordinária nº 100",
                summary="Lei antiga.",
            )
        ]
    )
    scraper.http.request = AsyncMock(
        side_effect=[
            make_mock_response(_make_initial_search_html()),
            make_mock_response(str(old_page)),
        ]
    )
    old_refs = [
        ref
        async for ref in scraper.search_refs(
            Query(years=1960, type="Lei Ordinária"), strict_native=True
        )
    ]
    assert [r["title"] for r in old_refs] == ["Lei Ordinária nº 100"]
    assert all(
        "pesquisaAvancada.aspx" in c.args[0]
        for c in scraper.http.request.await_args_list
    )

    # Unmapped type ("Lei Delegada") falls back to pesquisaAvancada.aspx.
    unmapped_page = _make_results_page(
        [
            _make_results_row(
                doc_id=11,
                title="Lei Delegada nº 5",
                summary="Lei delegada.",
            )
        ]
    )
    scraper.http.request = AsyncMock(
        side_effect=[
            make_mock_response(_make_initial_search_html()),
            make_mock_response(str(unmapped_page)),
        ]
    )
    delegated = [
        ref
        async for ref in scraper.search_refs(
            Query(years=2024, type="Lei Delegada"), strict_native=True
        )
    ]
    assert [r["title"] for r in delegated] == ["Lei Delegada nº 5"]
    assert all(
        "pesquisaAvancada.aspx" in c.args[0]
        for c in scraper.http.request.await_args_list
    )


async def test_iter_year_refs_narrows_via_lista_aspx_and_rejects_malformed_pages():
    from legisbr.core.query import Query

    scraper = _make_scraper(years=range(1835, 2026))
    lista_html = (
        "<html><body><table class='table'><tbody>"
        + _make_results_row(
            doc_id=900,
            title="Lei Complementar nº 600",
            summary="Norma filtrada.",
        )
        + "</tbody></table></body></html>"
    )
    scraper.http.request = AsyncMock(return_value=make_mock_response(lista_html))
    refs = [r async for r in scraper._iter_year_refs(2024, ["Lei Complementar"])]
    assert [r["title"] for r in refs] == ["Lei Complementar nº 600"]
    scraper.http.request.assert_awaited_once_with(
        "https://legis.alepe.pe.gov.br/lista.aspx?tiponorma=2&ano=2024", timeout=60
    )

    # Malformed HTTP 200 page in list_documents raises ValueError visibly
    scraper_bad = _make_scraper()
    scraper_bad.http.request = AsyncMock(
        side_effect=[
            make_mock_response(_make_initial_search_html()),
            make_mock_response("<html><body><h1>Erro interno</h1></body></html>"),
        ]
    )
    with pytest.raises(ValueError, match="Malformed Pernambuco listing page"):
        _ = [r async for r in scraper_bad.list_documents(2024)]

    # Malformed HTTP 200 page in search_refs reports ValueError via on_error
    scraper_bad_search = _make_scraper()
    scraper_bad_search.http.request = AsyncMock(
        return_value=make_mock_response("<html><body><h1>Manutenção</h1></body></html>")
    )
    errors: list[Exception] = []
    search_res = [
        r
        async for r in scraper_bad_search.search_refs(
            Query(years=2024, type="Lei Complementar"),
            strict_native=True,
            on_error=lambda _ref, exc: errors.append(exc),
        )
    ]
    assert search_res == []
    assert len(errors) == 1
    assert isinstance(errors[0], ValueError)

    # Valid empty page ("Nenhuma norma encontrada") returns clean [] with zero errors
    scraper_empty = _make_scraper()
    scraper_empty.http.request = AsyncMock(
        return_value=make_mock_response(
            "<html><body><p>Nenhuma norma encontrada para os filtros informados.</p></body></html>"
        )
    )
    errors.clear()
    empty_res = [
        r
        async for r in scraper_empty.search_refs(
            Query(years=2024, type="Lei Complementar"),
            strict_native=True,
            on_error=lambda _ref, exc: errors.append(exc),
        )
    ]
    assert empty_res == []
    assert errors == []


async def test_fetch_passes_default_max_image_bytes():
    from legisbr.core.images import DEFAULT_MAX_IMAGE_BYTES

    scraper = _make_scraper()
    body = _make_doc_html().replace(
        b"<p>Disp", "<p>Art. 1º Texto da lei pernambucana. ".encode() * 5 + b"<p>Disp"
    )
    text_url = "https://legis.alepe.pe.gov.br/texto.aspx?id=1&tipo=TEXTOATUALIZADO"
    img_calls: list[dict] = []

    async def fake_request(url: str, **kwargs):
        if url.endswith("foo.jpg"):
            img_calls.append(kwargs)
            return make_mock_response(b"", status=404)
        return make_mock_response(body)

    scraper.http.request = AsyncMock(side_effect=fake_request)
    await scraper.fetch(
        {
            "year": 2020,
            "type": "Lei Ordinária",
            "title": "Lei Ordinária nº 1",
            "document_url": text_url,
            "situation": "Não consta revogação expressa",
        }
    )
    assert len(img_calls) == 1
    assert img_calls[0].get("max_bytes") == DEFAULT_MAX_IMAGE_BYTES
