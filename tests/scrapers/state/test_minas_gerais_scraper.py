"""Tests for MGAlmgScraper."""

from __future__ import annotations

from unittest.mock import AsyncMock

from bs4 import BeautifulSoup
from conftest import make_mock_response, make_scraper
from parser_assertions import (
    ScraperClassTests,
    SituationsConstantTests,
    TypesConstantTests,
)

from legisbr.core.scraper import DEFAULT_VALID_SITUATION
from legisbr.scrapers.states.mg import SITUATIONS, TYPES, MGAlmgScraper


def _make_scraper(**kwargs) -> MGAlmgScraper:
    """Instantiate MGAlmgScraper with injected dependencies."""
    return make_scraper(MGAlmgScraper, **kwargs)


def _make_listing_soup(
    rows: list[tuple[str, str, str]],
    count_text: str | None = None,
    page_numbers: list[int] | None = None,
) -> BeautifulSoup:
    articles = ""
    for href, title, summary in rows:
        articles += f'\n        <article class="col-12 p-4">\n            <div class="h4"><a href="{href}">{title}</a></div>\n            {summary}<br/>\n        </article>\n        '
    count_html = (
        f'<div class="col-12 text-end small lh-1 my-2">{count_text}</div>'
        if count_text is not None
        else ""
    )
    pagination_html = ""
    if page_numbers:
        links = "".join(
            (f'<a href="?pagina={page}">{page}</a>' for page in page_numbers)
        )
        pagination_html = f'<ul class="pagination">{links}</ul>'
    return BeautifulSoup(
        f"<html><body>{count_html}{articles}{pagination_html}</body></html>", "lxml"
    )


def _make_detail_soup(
    *,
    text_links: list[tuple[str, str]] | None = None,
    origin_text: str | None = "Executivo",
    hidden_origins: list[str] | None = None,
    situation: str | None = None,
    publication: str = "Publicação - Minas Gerais Diário do Executivo - 31/12/2022 Pág. 2 Col. 2",
    tags: str | None = None,
    subject: str | None = None,
) -> BeautifulSoup:
    text_links = text_links or [
        ("Texto original", "/legislacao-mineira/texto/DEC/1/2022/")
    ]
    if hidden_origins:
        origin_block = (
            '<div class="pb-5"><span class="text-gray-550 d-block">Origem</span>'
            + "".join((f'<h2 class="d-none">{item}</h2>' for item in hidden_origins))
            + "</div>"
        )
    else:
        origin_block = f"""<div class="pb-5"><span class="text-gray-550 d-block">Origem</span>{origin_text or ""}</div>"""
    accordion_parts = []
    if situation is not None:
        accordion_parts.append(
            f'<span class="text-gray-550 d-block">Situação</span>{situation}'
        )
        accordion_parts.append("<hr/>")
    accordion_parts.append(
        f'<span class="text-gray-550 d-block">Fonte</span><div class="p-0">{publication}</div>'
    )
    if tags is not None:
        accordion_parts.append("<hr/>")
        accordion_parts.append(
            f'<span class="text-gray-550 d-block">Resumo</span>{tags}'
        )
    if subject is not None:
        accordion_parts.append("<hr/>")
        accordion_parts.append(
            f'<span class="text-gray-550 d-block">Assunto Geral</span>{subject}'
        )
    links_html = "".join(
        (f'<div><a href="{href}">{label}</a></div>' for label, href in text_links)
    )
    html = f"<html><body>{origin_block}<div class='accordion-body'>{''.join(accordion_parts)}</div>{links_html}</body></html>"
    return BeautifulSoup(html, "lxml")


def _make_text_soup(
    text: str = "Texto da lei. " * 30, mediaserver_url: str | None = None
) -> BeautifulSoup:
    inner = f"<p>{text}</p>"
    if mediaserver_url:
        inner = f'<p>OBSERVAÇÃO: A imagem da lei está disponível em:</p><a href="{mediaserver_url}">{mediaserver_url}</a>'
    return BeautifulSoup(
        f'<html><body><span class="js_interpretarLinks textNorma">{inner}</span></body></html>',
        "lxml",
    )


class TestTypesConstant(TypesConstantTests):
    TYPES = TYPES
    EXPECTED_COUNT = 15
    REQUIRED_KEYS = {"Constituição Estadual", "Lei"}
    REQUIRE_INT_VALUES = True

    def test_expected_new_types_present(self):
        assert "Ato das Disposições Constitucionais Transitórias" in TYPES
        assert "Instrução Normativa" in TYPES

    def test_expected_core_types_present(self):
        for norm_type in [
            "Constituição Estadual",
            "Decreto",
            "Emenda Constitucional",
            "Lei",
            "Lei Complementar",
        ]:
            assert norm_type in TYPES


class TestSituationsConstant(SituationsConstantTests):
    SITUATIONS = SITUATIONS
    EXPECTED_TYPE = dict
    EXPECTED_EMPTY = False

    def test_contains_expected_canonical_situations(self):
        assert DEFAULT_VALID_SITUATION in SITUATIONS
        assert "Revogada" in SITUATIONS
        assert "Declarada inconstitucional" in SITUATIONS
        assert "Tornada sem efeito" in SITUATIONS


class TestClassAttributes(ScraperClassTests):
    SCRAPER_CLS = MGAlmgScraper
    STATE_NAME = "Minas Gerais"

    def test_situations_available_in_instance(self):
        scraper = _make_scraper()
        assert scraper.situations == SITUATIONS


class TestBuildSearchUrl:
    def test_url_contains_ano(self):
        scraper = _make_scraper()
        url = scraper._build_search_url(2022, 1)
        assert "ano=2022" in url

    def test_url_contains_pagina(self):
        scraper = _make_scraper()
        url = scraper._build_search_url(2022, 3)
        assert "pagina=3" in url

    def test_url_starts_with_base_url(self):
        scraper = _make_scraper()
        assert scraper._build_search_url(2022, 1).startswith(scraper.base_url)

    def test_url_has_legislacao_mineira(self):
        scraper = _make_scraper()
        assert "legislacao-mineira" in scraper._build_search_url(2022, 1)

    def test_url_does_not_filter_by_type_or_situation(self):
        scraper = _make_scraper()
        url = scraper._build_search_url(2022, 1)
        assert "grupo=" not in url
        assert "sit=" not in url


class TestNormalizeType:
    def test_decreto_com_numeracao_especial_maps_to_decreto(self):
        scraper = _make_scraper()
        assert (
            scraper._normalize_type(
                "Decreto com Numeração Especial nº 864, de 30/12/2022"
            )
            == "Decreto"
        )

    def test_decreto_sem_numero_maps_to_decreto(self):
        scraper = _make_scraper()
        assert (
            scraper._normalize_type("Decreto sem Número nº 2.213, de 13/10/1831")
            == "Decreto"
        )

    def test_emenda_maps_to_canonical_label(self):
        scraper = _make_scraper()
        assert (
            scraper._normalize_type("Emenda à Constituição nº 111, de 29/06/2022")
            == "Emenda Constitucional"
        )

    def test_url_code_fallback_maps_idg_to_instrucao_normativa(self):
        scraper = _make_scraper()
        assert (
            scraper._normalize_type(
                "Norma desconhecida", "/legislacao-mineira/IDG/1/2016/"
            )
            == "Instrução Normativa"
        )

    def test_url_code_takes_precedence_over_title_prefix(self):
        scraper = _make_scraper()
        assert (
            scraper._normalize_type(
                "Norma desconhecida", "/legislacao-mineira/LCP/1/2016/"
            )
            == "Lei Complementar"
        )

    def test_unknown_prefix_falls_back_to_title_prefix(self):
        scraper = _make_scraper()
        assert (
            scraper._normalize_type("Norma Especial nº 1, de 2024") == "Norma Especial"
        )


class TestExtractTotalPages:
    def test_plural_count_uses_page_size_10(self):
        scraper = _make_scraper()
        soup = _make_listing_soup([], count_text="25 artigos encontrados")
        assert scraper._extract_total_pages(soup) == 3

    def test_singular_count_returns_one_page(self):
        scraper = _make_scraper()
        soup = _make_listing_soup(
            [("/lei/1", "Lei nº 1", "Resumo")], count_text="1 artigo encontrado"
        )
        assert scraper._extract_total_pages(soup) == 1

    def test_pagination_fallback_uses_largest_page_number(self):
        scraper = _make_scraper()
        soup = _make_listing_soup(
            [("/lei/1", "Lei nº 1", "Resumo")],
            count_text=None,
            page_numbers=[1, 2, 3, 4],
        )
        assert scraper._extract_total_pages(soup) == 4

    def test_empty_page_returns_zero(self):
        scraper = _make_scraper()
        soup = BeautifulSoup("<html><body></body></html>", "lxml")
        assert scraper._extract_total_pages(soup) == 0


async def test_fetch_reads_text_page_over_http():
    scraper = _make_scraper()
    detail = str(
        _make_detail_soup(
            text_links=[("Texto atualizado", "/legislacao-mineira/texto/LEI/1/2012/")]
        )
    )
    text_body = str(_make_text_soup("Art. 1º Texto da lei mineira. " * 20)).encode()
    text_url = "https://www.almg.gov.br/legislacao-mineira/texto/LEI/1/2012/"
    pages = {
        "https://www.almg.gov.br/legislacao-mineira/LEI/1/2012": make_mock_response(
            detail
        ),
        text_url: make_mock_response(text_body),
    }
    scraper.http.request = AsyncMock(side_effect=lambda url, **_: pages[url])
    doc = await scraper.fetch(
        {
            "year": 2012,
            "type": "Lei",
            "title": "Lei nº 1, de 01/01/2012",
            "summary": "",
            "situation": DEFAULT_VALID_SITUATION,
            "document_url": "https://www.almg.gov.br/legislacao-mineira/LEI/1/2012",
            "_html_link": "/legislacao-mineira/LEI/1/2012",
        }
    )
    assert doc.document_url == text_url and "Texto da lei mineira" in doc.text_markdown
    assert doc.raw == text_body and doc.raw_ext == ".html"


async def test_source_line_breaks_do_not_glue_words():
    """ALMG's page script collapses whitespace in textNorma; raw HTTP HTML must match."""
    scraper = _make_scraper()
    # Rowspan tables become list items, where a newline between <p>s glued words.
    row = (
        "<table><tr valign=top>\n   <td rowspan=2><p>AF/2º\n   NÍVEL/</p>\n   <p>SÃO</p></td>\n"
        "   <td><p>3.\n   São Sebastião do</p>\n   <p>Paraíso</p>\n   </td>\n</tr>"
        "<tr><td>x</td></tr></table>"
    )
    span = BeautifulSoup(
        f'<span class="textNorma"><p>{"Art. 1º Texto da lei mineira. " * 20}</p>{row}</span>',
        "lxml",
    ).find("span")
    doc = await scraper._convert_mg_content(
        span,
        "https://www.almg.gov.br/legislacao-mineira/texto/DEC/45993/2012/original",
        b"raw",
        "Decreto nº 45.993",
        {"title": "Decreto nº 45.993", "type": "Decreto", "situation": "Vigente"},
        2012,
    )
    assert "São Sebastião do Paraíso" in doc.text_markdown
    assert "doParaíso" not in doc.text_markdown


async def test_strips_update_footer_variants_dividers_and_annex_observation_sibling():
    scraper = _make_scraper()
    for divider, footer in [
        ("=================================", "Data da última atualização: 29/5/2020."),
        (
            "---------------------------------------------",
            "Data da ultima atualização: 09/4/2013.",
        ),
        (
            "___________________________________",
            "Data da última atualização: 1º/2/2024.",
        ),
    ]:
        span = BeautifulSoup(
            f'<span class="textNorma">'
            f"<p>{'Art. 1º Texto da lei mineira. ' * 10}</p>"
            f"<p>A imagem dos Anexos deste Decreto está disponível em:</p>"
            f'<p><a href="https://mediaserver.almg.gov.br/acervo/1.pdf">https://mediaserver.almg.gov.br/acervo/1.pdf</a>.</p>'
            f"<p>{divider}</p>"
            f"<p>{footer}</p>"
            f"</span>",
            "lxml",
        ).find("span")
        doc = await scraper._convert_mg_content(
            span,
            "https://www.almg.gov.br/legislacao-mineira/texto/DEC/46083/2012/original",
            b"raw",
            "Decreto nº 46.083",
            {"title": "Decreto nº 46.083", "type": "Decreto", "situation": "Vigente"},
            2012,
        )
        assert "atualização" not in doc.text_markdown.lower()
        assert "===" not in doc.text_markdown
        assert "---" not in doc.text_markdown
        assert "___" not in doc.text_markdown
        assert "disponível em" not in doc.text_markdown
        assert not doc.text_markdown.rstrip().endswith("\n.")


def test_normalizes_efeitos_cessados_situation():
    scraper = _make_scraper()
    assert scraper._normalize_situation_value("EFEITOS CESSADOS") == "Efeitos cessados"
    soup = _make_detail_soup(situation="EFEITOS CESSADOS")
    assert scraper._infer_situation("Decreto nº 1/2012", soup) == "Efeitos cessados"


async def test_almg_link_followed_by_compartilhar_preserves_intervening_articles():
    scraper = _make_scraper()
    span = BeautifulSoup(
        '<span class="textNorma">'
        "<p>Art. 1º Consulte https://www.almg.gov.br/consulte/legislacao/lei-123 para referência.</p>"
        "<p>Art. 2º Este artigo intermediário deve ser preservado integralmente na norma estadual.</p>"
        "<p>Art. 3º O órgão deverá Compartilhar os dados públicos com os municípios.</p>"
        "<p>(https://www.almg.gov.br/share?utm_source=WhatsApp&amp;utm_medium=BtnCompartilhar)</p>"
        "</span>",
        "lxml",
    ).find("span")
    doc = await scraper._convert_mg_content(
        span,
        "https://www.almg.gov.br/legislacao-mineira/texto/LEI/123/2024/original",
        b"raw",
        "Lei nº 123",
        {"title": "Lei nº 123", "type": "Lei", "situation": DEFAULT_VALID_SITUATION},
        2024,
    )
    assert "Art. 1º" in doc.text_markdown
    assert "https://www.almg.gov.br/consulte/legislacao/lei-123" in doc.text_markdown
    assert "Art. 2º Este artigo intermediário deve ser preservado" in doc.text_markdown
    assert "Art. 3º O órgão deverá Compartilhar" in doc.text_markdown
    assert "BtnCompartilhar" not in doc.text_markdown


class TestMGRegressions:
    async def test_convert_mg_content_passes_document_page_url_as_base_url(self):
        scraper = _make_scraper()
        captured: list[str | None] = []
        orig_md = scraper.markdown

        async def spy_md(*, html: str, base_url: str | None = None) -> str:
            captured.append(base_url)
            return await orig_md(html=html, base_url=base_url)

        scraper.markdown = spy_md  # type: ignore[method-assign]
        text_url = (
            "https://www.almg.gov.br/legislacao-mineira/texto/LEI/123/2024/original"
        )
        span = BeautifulSoup(
            f'<span class="textNorma"><p>{"Art. 1º Texto da lei mineira. " * 10}</p></span>',
            "lxml",
        ).find("span")
        await scraper._convert_mg_content(
            span,
            text_url,
            b"raw",
            "Lei nº 123",
            {
                "title": "Lei nº 123",
                "type": "Lei",
                "situation": DEFAULT_VALID_SITUATION,
            },
            2024,
        )
        assert captured == [text_url]

    async def test_fetch_raises_when_text_norma_missing_even_without_error_and_supports_document_url_fallback(
        self,
    ):
        import pytest

        scraper = _make_scraper()
        detail = str(
            _make_detail_soup(
                text_links=[("Texto original", "/legislacao-mineira/texto/LEI/1/2024/")]
            )
        )
        scraper.http.request = AsyncMock(return_value=make_mock_response(detail))
        scraper._resolve_mg_text_page = AsyncMock(return_value=("", None, None, ""))
        with pytest.raises(ValueError, match="Failed to fetch document text page"):
            await scraper.fetch(
                {
                    "year": 2024,
                    "type": "Lei",
                    "title": "Lei nº 1",
                    "document_url": "https://www.almg.gov.br/legislacao-mineira/LEI/1/2024/",
                }
            )
        scraper.http.request.assert_awaited_once_with(
            "https://www.almg.gov.br/legislacao-mineira/LEI/1/2024/"
        )

    async def test_search_refs_supports_lei_constitucional_decreto_codes_and_number_normalization(
        self,
    ):
        from urllib.parse import parse_qs, urlsplit

        from legisbr.core.query import Query

        scraper = _make_scraper()
        lc_html = """
        <html><body>
          <p>1 artigo encontrado</p>
          <article>
            <a href="/legislacao-mineira/LCO/1/1947/">Lei Constitucional nº 1, de 1947 (Revogada)</a>
            Dispõe sobre matéria constitucional.
          </article>
        </body></html>
        """
        scraper.http.request = AsyncMock(return_value=make_mock_response(lc_html))
        refs = [
            r
            async for r in scraper.search_refs(
                Query(years=1947, type="Lei Constitucional"), strict_native=True
            )
        ]
        assert len(refs) == 1
        assert refs[0]["type"] == "Lei Constitucional"
        assert refs[0]["situation"] == "Revogada"

        # Decreto must cover DEC, DNE, DSN and normalize dotted number
        dne_html = """
        <html><body>
          <p>1 artigo encontrado</p>
          <article>
            <a href="/legislacao-mineira/DNE/1234/2022/">Decreto com Numeração Especial nº 1.234, de 30/12/2022</a>
            Ementa DNE.
          </article>
        </body></html>
        """
        empty_html = "<html><body><p>0 artigos encontrados</p></body></html>"

        async def fake_dec_req(url: str, **_kw):
            qs = parse_qs(urlsplit(url).query, keep_blank_values=True)
            assert qs["num"] == ["1234"]
            if qs.get("tipo") == ["DNE"]:
                return make_mock_response(dne_html)
            return make_mock_response(empty_html)

        scraper.http.request = AsyncMock(side_effect=fake_dec_req)
        dec_refs = [
            r
            async for r in scraper.search_refs(
                Query(years=2022, type="Decreto", number="1.234"), strict_native=True
            )
        ]
        assert len(dec_refs) == 1
        assert dec_refs[0]["type"] == "Decreto"

    async def test_list_documents_infers_title_situation_and_infer_year_prefers_url(
        self,
    ):
        scraper = _make_scraper()
        csv_body = (
            '"Tipo","Numero","Ano","Complemento","DataAtualizacao","DataLegislacao",'
            '"Ementa","Resumo","Origem","Fonte","Observacao","AssuntoGeral",'
            '"LinkTextoOriginal","LinkTextoAtualizado","Situacao","NormaBasica","Indexacao"\n'
            '"LEI","2024","1998","","01/01/1999","10/03/1998","Ementa.","Resumo lei.",'
            '"EXECUTIVO","Minas Gerais - 11/03/1998","","Geral",'
            '"https://dadosabertos.almg.gov.br/ws/legislacao/normas/LEI/2024/1998/original",'
            '"","REVOGADA","","Indexacao lei"\n'
        )
        scraper.http.request = AsyncMock(
            return_value=make_mock_response(csv_body, content_type="text/csv")
        )
        refs = [r async for r in scraper.list_documents(1998)]
        assert len(refs) == 1
        assert refs[0]["situation"] == "Revogada"
        assert refs[0]["title"].endswith("(Revogada)")

        assert (
            scraper._infer_title_situation("Lei nº 2.024, de 1998 (Revogada)")
            == "Revogada"
        )
        assert (
            scraper._infer_year(
                {
                    "title": "Lei nº 2024, altera Lei de 2025",
                    "_html_link": "/legislacao-mineira/LEI/2024/1998/",
                }
            )
            == 1998
        )

    def test_slice_main_html_handles_case_attrs_and_fallback(self):
        from legisbr.scrapers.states.mg import _slice_main_html

        wrapped = (
            "<html><head><style>.textNorma{}</style></head><body><header>nav</header>"
            '<MAIN id="conteudo"><p>inside</p></MAIN ><footer>foot</footer></body></html>'
        )
        assert _slice_main_html(wrapped) == '<MAIN id="conteudo"><p>inside</p></MAIN >'
        no_main = "<html><body><p>no main tag</p></body></html>"
        assert _slice_main_html(no_main) == no_main
        unclosed = "<html><body><main><p>unclosed</p></body></html>"
        assert _slice_main_html(unclosed) == unclosed

    async def test_fetch_slices_main_and_indexes_labels_in_single_pass(
        self, monkeypatch
    ):
        import legisbr.scrapers.states.mg as mg_mod

        scraper = _make_scraper()
        detail_inner = str(
            _make_detail_soup(
                text_links=[
                    ("Texto atualizado", "/legislacao-mineira/texto/LEI/7/2024/")
                ],
                origin_text="Legislativo",
                situation="Revogada",
                publication="Minas Gerais - 02/01/2024",
                tags="Meio Ambiente",
                subject="Licenciamento",
            ).body
        )
        detail_html = (
            "<html><body>"
            "<header><span>Fonte</span>Wrong header<a href='/wrong'>Texto atualizado</a></header>"
            f"<main>{detail_inner}</main>"
            "<footer><span>Origem</span>Wrong footer</footer>"
            "</body></html>"
        )
        text_inner = str(_make_text_soup("Art. 1º Texto dentro do main. " * 20).body)
        text_html = (
            "<html><head><style>.textNorma { color: red; }</style></head><body>"
            "<nav>giant nav chrome</nav>"
            f"<main>{text_inner}</main>"
            "<footer>footer chrome</footer>"
            "</body></html>"
        )
        detail_url = "https://www.almg.gov.br/legislacao-mineira/LEI/7/2024/"
        text_url = "https://www.almg.gov.br/legislacao-mineira/texto/LEI/7/2024/"
        pages = {
            detail_url: make_mock_response(detail_html),
            text_url: make_mock_response(text_html),
        }
        scraper.http.request = AsyncMock(side_effect=lambda url, **_: pages[url])

        bs_calls: list[str] = []
        orig_bs = mg_mod.BeautifulSoup

        def tracking_bs(markup, *args, **kwargs):
            bs_calls.append(str(markup))
            return orig_bs(markup, *args, **kwargs)

        monkeypatch.setattr(mg_mod, "BeautifulSoup", tracking_bs)
        doc = await scraper.fetch(
            {
                "year": 2024,
                "type": "Lei",
                "title": "Lei nº 7, de 02/01/2024",
                "summary": "",
                "situation": DEFAULT_VALID_SITUATION,
                "document_url": detail_url,
                "_html_link": "/legislacao-mineira/LEI/7/2024/",
            }
        )
        # Only 2 BeautifulSoup parses total (detail <main> + text <main>); zero 3rd parse!
        assert len(bs_calls) == 2
        assert "giant nav chrome" not in bs_calls[1]
        assert "Wrong header" not in bs_calls[0]
        assert doc.origin == "Legislativo"
        assert doc.situation == "Revogada"
        assert doc.publication == "Minas Gerais - 02/01/2024"
        assert doc.tags == "Meio Ambiente"
        assert doc.subject == "Licenciamento"
        assert "Texto dentro do main." in doc.text_markdown

    def test_prepare_text_norma_detaches_span_so_direct_mediaserver_anchor_keeps_text(
        self,
    ):
        scraper = _make_scraper()
        soup = BeautifulSoup(
            '<html><body><div class="outer"><span class="textNorma">'
            "<p>Art. 1º Texto da lei mineira preservado.</p>"
            '<a href="https://mediaserver.almg.gov.br/acervo/1.pdf">PDF</a>'
            "</span></div></body></html>",
            "lxml",
        )
        span = soup.find("span", class_="textNorma")
        html_string, plain_text, pdf_links = scraper._prepare_text_norma_html(
            span, "https://www.almg.gov.br/legislacao-mineira/texto/LEI/1/2024/"
        )
        assert pdf_links == ["https://mediaserver.almg.gov.br/acervo/1.pdf"]
        assert "Art. 1º Texto da lei mineira preservado." in plain_text
        assert "Art. 1º Texto da lei mineira preservado." in html_string
        assert "mediaserver" not in html_string


_CSV_HEADER = (
    '"Tipo","Numero","Ano","Complemento","DataAtualizacao","DataLegislacao",'
    '"Ementa","Resumo","Origem","Fonte","Observacao","AssuntoGeral",'
    '"LinkTextoOriginal","LinkTextoAtualizado","Situacao","NormaBasica","Indexacao"'
)


def _csv_row(**fields: str) -> str:
    cols = [
        "Tipo",
        "Numero",
        "Ano",
        "Complemento",
        "DataAtualizacao",
        "DataLegislacao",
        "Ementa",
        "Resumo",
        "Origem",
        "Fonte",
        "Observacao",
        "AssuntoGeral",
        "LinkTextoOriginal",
        "LinkTextoAtualizado",
        "Situacao",
        "NormaBasica",
        "Indexacao",
    ]
    values = [fields.get(col, "").replace('"', '""') for col in cols]
    return ",".join(f'"{v}"' for v in values)


class TestMGCsvListingAndDirectFetch:
    async def test_csv_listing_maps_all_extra_type_codes_situations_metadata_and_urls(
        self,
    ):
        scraper = _make_scraper()
        rows = [
            _csv_row(
                Tipo="LEI",
                Numero="24678",
                Ano="2024",
                Complemento="A",
                DataLegislacao="15/01/2024",
                Ementa="Dispõe sobre meio ambiente.",
                Resumo="Meio ambiente, proteção",
                Origem="EXECUTIVO",
                Fonte='Publicação - <a href="https://diario.mg.gov.br/1">Minas Gerais Diário do Executivo</a> - 16/01/2024',
                AssuntoGeral="Meio Ambiente",
                LinkTextoOriginal="https://dadosabertos.almg.gov.br/ws/orig",
                LinkTextoAtualizado="https://dadosabertos.almg.gov.br/ws/atual",
                Situacao="VIGENTE",
                Indexacao="MEIO AMBIENTE. LICENCIAMENTO.",
            ),
            _csv_row(
                Tipo="DCE",
                Numero="2800",
                Ano="2024",
                DataLegislacao="05/02/2024",
                Ementa="Deliberação da Mesa.",
                Origem="LEGISLATIVO",
                Fonte="Diário do Legislativo",
                LinkTextoOriginal="https://dadosabertos.almg.gov.br/ws/orig-dce",
                Situacao="EFEITOS CESSADOS",
            ),
            _csv_row(
                Tipo="PTC",
                Numero="10",
                Ano="2024",
                DataLegislacao="10/03/2024",
                Ementa="Portaria conjunta.",
                Origem="TRIBUNAL DE CONTAS",
                LinkTextoOriginal="https://dadosabertos.almg.gov.br/ws/orig-ptc",
                Situacao="REVOGADA",
            ),
            _csv_row(
                Tipo="DNP",
                Numero="5",
                Ano="2024",
                DataLegislacao="12/03/2024",
                Ementa="Decisão normativa.",
                LinkTextoOriginal="https://dadosabertos.almg.gov.br/ws/orig-dnp",
                Situacao="DECLARADA INCONSTITUCIONAL",
            ),
            _csv_row(
                Tipo="PSN",
                Numero="2",
                Ano="2024",
                DataLegislacao="13/03/2024",
                Ementa="Portaria sem número.",
                LinkTextoOriginal="https://dadosabertos.almg.gov.br/ws/orig-psn",
                Situacao="TORNADA SEM EFEITO",
            ),
            _csv_row(
                Tipo="DCJ",
                Numero="9",
                Ano="2024",
                DataLegislacao="14/03/2024",
                Ementa="Decisão judicial.",
                LinkTextoAtualizado="https://dadosabertos.almg.gov.br/ws/atual-dcj",
                Situacao="VIGENTE",
            ),
            _csv_row(
                Tipo="CON",
                Numero="1989",
                Ano="1989",
                DataLegislacao="21/09/1989",
                Ementa="Constituição do Estado.",
                LinkTextoAtualizado="https://dadosabertos.almg.gov.br/ws/atual-con",
                Situacao="VIGENTE",
            ),
            _csv_row(
                Tipo="ADT",
                Numero="1989",
                Ano="1989",
                DataLegislacao="21/09/1989",
                Ementa="ADCT.",
                LinkTextoOriginal="https://dadosabertos.almg.gov.br/ws/orig-adt",
                Situacao="VIGENTE",
            ),
            # Both links empty -> must be skipped!
            _csv_row(
                Tipo="DEC",
                Numero="999",
                Ano="2024",
                DataLegislacao="20/03/2024",
                Ementa="Norma sem texto.",
                LinkTextoOriginal="",
                LinkTextoAtualizado="",
                Situacao="VIGENTE",
            ),
        ]
        csv_text = "\ufeff" + "\n".join([_CSV_HEADER, *rows]) + "\n"
        scraper.http.request = AsyncMock(
            return_value=make_mock_response(csv_text, content_type="text/csv")
        )

        refs = [r async for r in scraper.list_documents(2024)]
        scraper.http.request.assert_awaited_once_with(
            "https://dadosabertos.almg.gov.br/arquivo/legislacao-mineira/download?ano=2024",
            ok_statuses=(404,),
        )
        # 8 valid rows; row with both LinkTextoOriginal & LinkTextoAtualizado empty skipped.
        assert len(refs) == 8

        # Row 0: Complemento AFTER Ano, atualizado variant, HTML stripped from Fonte, metadata populated
        r0 = refs[0]
        assert r0["type"] == "Lei"
        assert (
            r0["document_url"]
            == "https://www.almg.gov.br/legislacao-mineira/texto/LEI/24678/2024/A/atualizado"
        )
        assert r0["title"] == "Lei nº 24.678-A, de 15/01/2024"
        assert r0["situation"] == DEFAULT_VALID_SITUATION
        assert r0["summary"] == "Dispõe sobre meio ambiente."
        assert r0["tags"] == "Meio ambiente, proteção"
        assert r0["indexation"] == "MEIO AMBIENTE. LICENCIAMENTO."
        assert r0["subject"] == "Meio Ambiente"
        assert r0["origin"] == "Executivo"
        assert (
            r0["publication"]
            == "Publicação - Minas Gerais Diário do Executivo - 16/01/2024"
        )
        assert "<a" not in r0["publication"]
        assert r0["date"] == "15/01/2024"
        assert r0["_from_csv"] is True

        # Check all 5 extra type codes + CON + ADT + all 5 Situacao mappings
        assert [r["type"] for r in refs[1:]] == [
            "Deliberação",
            "Portaria",
            "Decisão",
            "Portaria",
            "Decisão",
            "Constituição Estadual",
            "Ato das Disposições Constitucionais Transitórias",
        ]
        assert [r["situation"] for r in refs[1:6]] == [
            "Efeitos cessados",
            "Revogada",
            "Declarada inconstitucional",
            "Tornada sem efeito",
            DEFAULT_VALID_SITUATION,
        ]
        assert (
            refs[1]["title"] == "Deliberação nº 2.800, de 05/02/2024 (Efeitos cessados)"
        )
        assert (
            refs[1]["document_url"]
            == "https://www.almg.gov.br/legislacao-mineira/texto/DCE/2800/2024/original"
        )
        assert refs[2]["origin"] == "Tribunal de Contas"
        assert (
            refs[5]["document_url"]
            == "https://www.almg.gov.br/legislacao-mineira/texto/DCJ/9/2024/atualizado"
        )

    async def test_fetch_from_csv_ref_uses_single_http_request(self):
        scraper = _make_scraper()
        text_url = (
            "https://www.almg.gov.br/legislacao-mineira/texto/LEI/24678/2024/atualizado"
        )
        text_body = str(
            _make_text_soup("Art. 1º Texto direto do CSV ALMG. " * 20)
        ).encode()
        scraper.http.request = AsyncMock(return_value=make_mock_response(text_body))

        doc = await scraper.fetch(
            {
                "year": 2024,
                "type": "Lei",
                "title": "Lei nº 24.678, de 15/01/2024",
                "summary": "Ementa CSV.",
                "situation": DEFAULT_VALID_SITUATION,
                "origin": "Executivo",
                "publication": "Minas Gerais - 16/01/2024",
                "tags": "Meio Ambiente",
                "subject": "Licenciamento",
                "indexation": "MEIO AMBIENTE.",
                "date": "15/01/2024",
                "document_url": text_url,
                "_direct_text_url": text_url,
                "_from_csv": True,
            }
        )
        # Exactly 1 HTTP request (no detail page fetch!).
        scraper.http.request.assert_awaited_once_with(text_url, ok_statuses=(404,))
        assert doc is not None
        assert doc.document_url == text_url
        assert "Texto direto do CSV ALMG" in doc.text_markdown
        assert doc.origin == "Executivo"
        assert doc.publication == "Minas Gerais - 16/01/2024"
        assert doc.tags == "Meio Ambiente"
        assert doc.subject == "Licenciamento"
        assert doc.indexation == "MEIO AMBIENTE."
        assert doc.date == "15/01/2024"
        assert "_from_csv" not in doc.model_dump()
        assert "_direct_text_url" not in doc.model_dump()

    async def test_csv_malformed_response_raises_value_error(self):
        import pytest

        scraper = _make_scraper()
        scraper.http.request = AsyncMock(
            return_value=make_mock_response("<html><body>Erro 500</body></html>")
        )
        with pytest.raises(ValueError, match="Malformed ALMG CSV"):
            [r async for r in scraper.list_documents(2024)]

    async def test_fetch_direct_text_url_without_private_keys(self):
        """Round-tripped CSV refs (without _from_csv/_direct_text_url) fetch text directly in 1 request."""
        scraper = _make_scraper()
        text_url = (
            "https://www.almg.gov.br/legislacao-mineira/texto/LEI/24678/2024/atualizado"
        )
        text_body = str(
            _make_text_soup("Art. 1º Texto direto sem chaves privadas. " * 20)
        ).encode()
        scraper.http.request = AsyncMock(return_value=make_mock_response(text_body))

        doc = await scraper.fetch(
            {
                "year": 2024,
                "type": "Lei",
                "title": "Lei nº 24.678, de 15/01/2024 (Revogada)",
                "summary": "Ementa round-trip.",
                "document_url": text_url,
            }
        )
        scraper.http.request.assert_awaited_once_with(text_url, ok_statuses=(404,))
        assert doc is not None
        assert doc.document_url == text_url
        assert doc.situation == "Revogada"
        assert "Texto direto sem chaves privadas" in doc.text_markdown

    async def test_list_documents_falls_back_to_html_on_csv_error_404_and_empty(
        self, caplog
    ):
        import logging

        from legisbr.core.http import HttpError

        html_page1 = str(
            _make_listing_soup(
                [
                    (
                        "/legislacao-mineira/LEI/101/2024/",
                        "Lei nº 101, de 10/01/2024",
                        "Ementa página 1.",
                    )
                ],
                count_text="11 artigos encontrados",
            )
        )
        html_page2 = str(
            _make_listing_soup(
                [
                    (
                        "/legislacao-mineira/LEI/102/2024/",
                        "Lei nº 102, de 11/01/2024 (Revogada)",
                        "Ementa página 2.",
                    )
                ],
                count_text="11 artigos encontrados",
            )
        )

        def _make_html_router(csv_behavior):
            async def route(url: str, **_kwargs):
                if "dadosabertos.almg.gov.br" in url:
                    return csv_behavior(url)
                if "pagina=2" in url:
                    return make_mock_response(html_page2)
                return make_mock_response(html_page1)

            return route

        def _raise_503(url: str):
            raise HttpError(url, 503, "Service Unavailable")

        def _raise_404(url: str):
            raise HttpError(url, 404, "Not Found")

        scenarios = [
            ("http_503", _raise_503),
            ("http_404_exc", _raise_404),
            ("status_404", lambda _u: make_mock_response("", status=404)),
            ("empty_body", lambda _u: make_mock_response("", content_type="text/csv")),
            (
                "header_only_zero_rows",
                lambda _u: make_mock_response(
                    _CSV_HEADER + "\n", content_type="text/csv"
                ),
            ),
            (
                "malformed_csv_with_healthy_html",
                lambda _u: make_mock_response("<html><body>Erro CSV</body></html>"),
            ),
        ]

        for label, behavior in scenarios:
            caplog.clear()
            scraper = _make_scraper()
            scraper.http.request = AsyncMock(side_effect=_make_html_router(behavior))
            with caplog.at_level(logging.WARNING, logger="legisbr.scrapers.states.mg"):
                refs = [r async for r in scraper.list_documents(2024)]
            assert [r["document_url"] for r in refs] == [
                "https://www.almg.gov.br/legislacao-mineira/LEI/101/2024/",
                "https://www.almg.gov.br/legislacao-mineira/LEI/102/2024/",
            ], label
            assert refs[1]["situation"] == "Revogada", label
            assert any(
                "falling back to HTML listing" in rec.message for rec in caplog.records
            ), label

    async def test_fetch_csv_falls_back_from_404_atualizado_to_original(self):
        scraper = _make_scraper()
        atualizado_url = (
            "https://www.almg.gov.br/legislacao-mineira/texto/LEI/24678/2024/atualizado"
        )
        original_url = (
            "https://www.almg.gov.br/legislacao-mineira/texto/LEI/24678/2024/original"
        )
        text_body = str(
            _make_text_soup("Art. 1º Texto original recuperado após 404. " * 15)
        ).encode()

        async def route(url: str, **kwargs):
            assert kwargs.get("ok_statuses") == (404,)
            if url == atualizado_url:
                return make_mock_response("Not Found", status=404)
            assert url == original_url
            return make_mock_response(text_body)

        scraper.http.request = AsyncMock(side_effect=route)
        doc = await scraper.fetch(
            {
                "year": 2024,
                "type": "Lei",
                "title": "Lei nº 24.678, de 15/01/2024",
                "summary": "Ementa.",
                "situation": DEFAULT_VALID_SITUATION,
                "document_url": atualizado_url,
                "_from_csv": True,
                "_direct_text_url": atualizado_url,
                "_fallback_text_url": original_url,
            }
        )
        assert doc is not None
        assert doc.document_url == original_url
        assert "Texto original recuperado" in doc.text_markdown
        assert scraper.http.request.await_count == 2

    async def test_csv_404_with_valid_empty_html_returns_empty_and_malformed_raises(
        self,
    ):
        import pytest

        from legisbr.core.query import Query

        # 1) CSV 404 + valid empty HTML ("0 artigos encontrados") -> clean []
        scraper = _make_scraper()

        async def route_empty(url: str, **kwargs):
            if "dadosabertos.almg.gov.br" in url:
                assert kwargs.get("ok_statuses") == (404,)
                return make_mock_response("", status=404)
            return make_mock_response(
                "<html><body><p>0 artigos encontrados</p></body></html>"
            )

        scraper.http.request = AsyncMock(side_effect=route_empty)
        assert [r async for r in scraper.list_documents(1831)] == []

        # 2) CSV 404 + malformed HTML error page -> raises ValueError visibly
        scraper_bad = _make_scraper()

        async def route_malformed(url: str, **_kwargs):
            if "dadosabertos.almg.gov.br" in url:
                return make_mock_response("", status=404)
            return make_mock_response(
                "<html><body><h1>Serviço indisponível</h1></body></html>"
            )

        scraper_bad.http.request = AsyncMock(side_effect=route_malformed)
        with pytest.raises(ValueError, match="Malformed ALMG listing page"):
            _ = [r async for r in scraper_bad.list_documents(2024)]

        # 3) search_refs on malformed HTML reports ValueError via on_error
        scraper_search = _make_scraper()
        scraper_search.http.request = AsyncMock(
            return_value=make_mock_response(
                "<html><body><h1>Manutenção</h1></body></html>"
            )
        )
        errors: list[Exception] = []
        refs = [
            r
            async for r in scraper_search.search_refs(
                Query(years=2024, number="1"),
                strict_native=True,
                on_error=lambda _ref, exc: errors.append(exc),
            )
        ]
        assert refs == []
        assert len(errors) == 1
        assert isinstance(errors[0], ValueError)

    async def test_list_documents_html_fallback_closes_paginate_tasks_on_early_break(
        self,
    ):
        import asyncio

        scraper = _make_scraper(workers=2)
        gate = asyncio.Event()
        page1_html = str(
            _make_listing_soup(
                [
                    (
                        "/legislacao-mineira/LEI/101/2024/",
                        "Lei nº 101, de 10/01/2024",
                        "Ementa 101.",
                    )
                ],
                count_text="100 artigos encontrados",
            )
        )
        html_calls = 0

        async def route(url: str, **_kwargs):
            nonlocal html_calls
            if "dadosabertos.almg.gov.br" in url:
                return make_mock_response("", status=404)
            html_calls += 1
            if html_calls == 1:
                return make_mock_response(page1_html)
            await gate.wait()
            return make_mock_response(page1_html)

        scraper.http.request = AsyncMock(side_effect=route)
        baseline = len(asyncio.all_tasks())
        gen = scraper.list_documents(2024)
        first = await anext(gen)
        assert first["title"] == "Lei nº 101, de 10/01/2024"
        await gen.aclose()
        await asyncio.sleep(0)
        assert len(asyncio.all_tasks()) == baseline
        gate.set()
