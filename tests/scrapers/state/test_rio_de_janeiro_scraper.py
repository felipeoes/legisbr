"Parser and metadata regression tests for rio_de_janeiro_scraper."

from __future__ import annotations

from bs4 import BeautifulSoup
from conftest import make_mock_response, make_scraper
from parser_assertions import (
    ScraperClassTests,
    SituationsConstantTests,
    TypesConstantTests,
)

from legisbr.scrapers.states.rj import SITUATIONS, TYPES, RJAlerjScraper


def _make_scraper(**kwargs) -> RJAlerjScraper:
    """Instantiate RJAlerjScraper with injected dependencies."""
    return make_scraper(
        RJAlerjScraper,
        lotus_base_url="https://www3.alerj.rj.gov.br/lotus_notes/default.asp",
        params={"OpenForm": "", "Start": 1, "Count": 500},
        **kwargs,
    )


class TestTypesConstant(TypesConstantTests):
    TYPES = TYPES
    EXPECTED_COUNT = 6
    REQUIRED_KEYS = {
        "Constituição Estadual",
        "Decreto Legislativo",
        "Emenda Constitucional",
        "Lei Complementar",
        "Lei Ordinária",
        "Resolução",
    }
    REQUIRE_INT_VALUES = False

    def test_keys_are_canonical_names_not_view_codes(self):
        assert set(TYPES) == self.REQUIRED_KEYS

    def test_dict_types_have_view_name(self):
        for key, val in TYPES.items():
            if key != "Constituição Estadual":
                assert "view_name" in val
                assert "ano_view" in val
                assert "int_view_unid" in val
                assert "page_id" in val

    def test_page_ids_are_integers(self):
        for key, val in TYPES.items():
            if key != "Constituição Estadual":
                assert isinstance(val["page_id"], int)


class TestSituationsConstant(SituationsConstantTests):
    SITUATIONS = SITUATIONS
    EXPECTED_TYPE = dict
    EXPECTED_EMPTY = True


class TestClassAttributes(ScraperClassTests):
    SCRAPER_CLS = RJAlerjScraper
    STATE_NAME = "Rio de Janeiro"

    def test_parallel_types_and_native_year_capabilities(self):
        from legisbr.core.query import SearchCapabilities
        from legisbr.core.scraper import BaseScraper

        assert RJAlerjScraper.parallel_types is True
        assert RJAlerjScraper.yearless is False
        assert RJAlerjScraper.list_documents is BaseScraper.list_documents
        assert RJAlerjScraper.capabilities == SearchCapabilities(
            native_year=True, native_type=True
        )


class TestExtractDocNumberAndYear:
    def test_standard_title(self):
        number, year = RJAlerjScraper._extract_doc_number_and_year("Decreto 123/2020")
        assert number == "123"
        assert year == "2020"

    def test_title_with_dotted_number(self):
        number, year = RJAlerjScraper._extract_doc_number_and_year("Lei 1.234/2019")
        assert number == "1.234"
        assert year == "2019"

    def test_fallback_to_date(self):
        number, year = RJAlerjScraper._extract_doc_number_and_year(
            "Decreto sem número", "2021"
        )
        assert number == ""
        assert year == "2021"

    def test_no_year_no_date(self):
        number, year = RJAlerjScraper._extract_doc_number_and_year("Sem info")
        assert number == ""
        assert year == ""


class TestNormalizeRjText:
    def test_removes_accents(self):
        result = RJAlerjScraper._normalize_rj_text("Constituição")
        assert result == "constituicao"

    def test_lowercase(self):
        result = RJAlerjScraper._normalize_rj_text("DECRETO")
        assert result == "decreto"

    def test_removes_punctuation(self):
        result = RJAlerjScraper._normalize_rj_text("Art. 1º —")
        assert "." not in result
        assert "º" not in result

    def test_empty_string(self):
        assert RJAlerjScraper._normalize_rj_text("") == ""


class TestCleanExtractedMarkdown:
    def test_strips_leading_label(self):
        md = "Lei Ordinária\n\nArt. 1º texto aqui"
        result = RJAlerjScraper._clean_extracted_markdown(md)
        assert not result.startswith("Lei Ordinária")
        assert "Art. 1º texto aqui" in result

    def test_strips_leading_whitespace_lines(self):
        md = "\n\n\nConteúdo da norma"
        result = RJAlerjScraper._clean_extracted_markdown(md)
        assert result == "Conteúdo da norma"

    def test_strips_texto_da_prefix(self):
        md = "Texto da Lei\n\nArt. 1º conteúdo"
        result = RJAlerjScraper._clean_extracted_markdown(md)
        assert not result.startswith("Texto da")

    def test_preserves_content_unchanged(self):
        md = "Art. 1º Esta lei dispõe sobre algo."
        result = RJAlerjScraper._clean_extracted_markdown(md)
        assert result == md


class TestGetDocsHtmlLinks:
    def _make_soup(self, rows_html: str) -> BeautifulSoup:
        return BeautifulSoup(f"<table>{rows_html}</table>", "lxml")

    def _make_row(
        self, number: str, year: int, author: str = "Gov", summary: str = "Sumário"
    ) -> str:
        return f'<tr><td><a data-role="/contlei.nsf/doc?Open" href="#">{number}</a></td><td>{year}</td><td>{author}</td><td>{summary}</td></tr>'

    def test_matching_year_returns_doc(self):
        scraper = _make_scraper()
        row = self._make_row("42", 2023)
        soup = self._make_soup(row)
        docs, years = scraper._get_docs_html_links("Decreto", 50, soup, 2023)
        assert len(docs) == 1
        assert docs[0]["title"] == "Decreto 42/2023"
        assert 2023 in years

    def test_different_year_excluded_from_docs_but_in_years(self):
        scraper = _make_scraper()
        row = self._make_row("10", 2021)
        soup = self._make_soup(row)
        docs, years = scraper._get_docs_html_links("Decreto", 50, soup, 2023)
        assert len(docs) == 0
        assert 2021 in years

    def test_row_without_link_skipped(self):
        scraper = _make_scraper()
        soup = self._make_soup(
            "<tr><td>No link</td><td>2023</td><td>A</td><td>B</td></tr>"
        )
        docs, years = scraper._get_docs_html_links("Decreto", 50, soup, 2023)
        assert len(docs) == 0

    def test_row_with_invalid_year_skipped(self):
        scraper = _make_scraper()
        soup = self._make_soup(
            '<tr><td><a href="#">42</a></td><td>not-a-year</td><td>A</td><td>B</td></tr>'
        )
        docs, years = scraper._get_docs_html_links("Decreto", 50, soup, 2023)
        assert len(docs) == 0
        assert years == []


class TestCleanConstitutionSectionSoup:
    def test_removes_text_titulo_string_kwarg(self):
        """Ensure deprecated text= kwarg was replaced by string= for BeautifulSoup.find_all."""
        scraper = _make_scraper()
        html = (
            "<html><body><p>Texto do Título</p><p>Conteúdo importante</p></body></html>"
        )
        soup = BeautifulSoup(html, "lxml")
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            scraper._clean_constitution_section_soup(soup)
        texts = [tag.get_text() for tag in soup.find_all("p")]
        assert "Texto do Título" not in texts

    def test_removes_alert_warning_divs(self):
        scraper = _make_scraper()
        html = '<html><body><div class="alert alert-warning">Warning!</div><p>Conteúdo</p></body></html>'
        soup = BeautifulSoup(html, "lxml")
        scraper._clean_constitution_section_soup(soup)
        assert soup.find("div", class_="alert alert-warning") is None

    def test_removes_barra_botoes_div(self):
        scraper = _make_scraper()
        html = (
            '<html><body><div id="barraBotoes">Botões</div><p>Texto</p></body></html>'
        )
        soup = BeautifulSoup(html, "lxml")
        scraper._clean_constitution_section_soup(soup)
        assert soup.find("div", id="barraBotoes") is None


def _make_ano_index_html(ano_view: str, categories: list[tuple[str, str]]) -> str:
    """Build a Domino ``*AnoInt`` collapsed category table with nested category rows."""
    rows = []
    for label, pos in categories:
        rows.append(
            '<tr><td colspan="5"><table><tr>'
            f'<td><a data-role="/contlei.nsf/{ano_view}?OpenForm&amp;Start=1&amp;Count=1000&amp;Expand={pos}" href="#">'
            f'<img alt="Show details for {label}"/></a></td>'
            f"<td><b><font>{label}</font></b></td>"
            "</tr></table></td><td></td></tr>"
        )
    return f'<html><body><div id="divConteudo"><table>{"".join(rows)}</table></div></body></html>'


def _make_ano_expanded_html(
    ano_view: str,
    ano_view_unid: str,
    rows: list[tuple[str, str, str, str, str]],
    *,
    next_category: tuple[str, str] | None = None,
) -> str:
    """Build a Domino ``*AnoInt`` expanded category HTML table.

    Each item in ``rows`` is ``(unid, number, date_str, author, summary)``.
    """
    html_rows = []
    for unid, number, date_str, author, summary in rows:
        html_rows.append(
            "<tr><td></td>"
            f'<td><a data-role="/contlei.nsf/{ano_view_unid}/{unid}?OpenDocument" href="#">{number}</a></td>'
            f"<td>{date_str}</td><td>{author}</td><td>{summary}</td><td></td></tr>"
        )
    if next_category is not None:
        next_label, next_pos = next_category
        html_rows.append(
            '<tr><td colspan="5"><table><tr>'
            f'<td><a data-role="/contlei.nsf/{ano_view}?OpenForm&amp;Start=1&amp;Count=1000&amp;Expand={next_pos}" href="#"></a></td>'
            f"<td><b>{next_label}</b></td>"
            "</tr></table></td><td></td></tr>"
        )
    return f'<html><body><div id="divConteudo"><table>{"".join(html_rows)}</table></div></body></html>'


class TestListType:
    async def test_title_type_and_canonical_int_document_url(self):
        import base64
        import urllib.parse

        scraper = _make_scraper()
        spec = TYPES["Lei Ordinária"]
        idx_html = _make_ano_index_html("LeiOrdAnoInt", [("2023", "4")])
        exp_html = _make_ano_expanded_html(
            "LeiOrdAnoInt",
            "b24a2da5a077847c032564f4005d4bf2",
            [
                (
                    "0123456789abcdef0123456789abcdef",
                    "42",
                    "10/05/2023",
                    "Gov",
                    "Dispõe sobre algo.",
                )
            ],
            next_category=("2022", "5"),
        )
        scraper.http.request.side_effect = [
            make_mock_response(idx_html),
            make_mock_response(exp_html),
        ]
        refs = [ref async for ref in scraper.list_type(2023, "Lei Ordinária", spec)]
        assert [(r["title"], r["type"], r["year"], r["date"]) for r in refs] == [
            ("Lei Ordinária 42/2023", "Lei Ordinária", 2023, "2023")
        ]
        expected_url = (
            f"http://alerjln1.alerj.rj.gov.br/contlei.nsf/{spec['int_view_unid']}/"
            "0123456789abcdef0123456789abcdef"
        )
        assert refs[0]["document_url"] == expected_url
        parsed_qs = urllib.parse.parse_qs(
            urllib.parse.urlsplit(refs[0]["_html_link"]).query
        )
        decoded_role = base64.b64decode(parsed_qs["url"][0]).decode("utf-8")
        assert (
            decoded_role
            == f"/contlei.nsf/{spec['int_view_unid']}/0123456789abcdef0123456789abcdef?OpenDocument"
        )

    async def test_category_header_year_overrides_domino_typo_dates_and_recovers_short_and_pre1970_years(
        self,
    ):
        scraper = _make_scraper()
        spec = TYPES["Lei Ordinária"]
        idx_html = _make_ano_index_html(
            "LeiOrdAnoInt",
            [("2012", "15"), ("2007", "20"), ("1968", "53"), ("7", "54")],
        )
        exp_2012 = _make_ano_expanded_html(
            "LeiOrdAnoInt",
            "b24a2da5a077847c032564f4005d4bf2",
            [
                (
                    "0748d40387023e0f83257af60057a107",
                    "6372",
                    "14/01/2013",
                    "Poder Executivo",
                    "Ementa 6372",
                ),
                (
                    "640a9262d54f92f78325798200711fb0",
                    "6145",
                    "05/01/2011",
                    "Miguel Jeovani",
                    "Ementa 6145",
                ),
            ],
            next_category=("2011", "16"),
        )
        exp_2007_a = _make_ano_expanded_html(
            "LeiOrdAnoInt",
            "b24a2da5a077847c032564f4005d4bf2",
            [
                (
                    "aaaa0000000000000000000000002007",
                    "5100",
                    "15/08/2007",
                    "Gov",
                    "Ementa 5100",
                )
            ],
            next_category=("2006", "21"),
        )
        exp_2007_b = _make_ano_expanded_html(
            "LeiOrdAnoInt",
            "b24a2da5a077847c032564f4005d4bf2",
            [
                (
                    "bbbb0000000000000000000000005005",
                    "5005",
                    "22/03/2007",
                    "Poder Judiciário",
                    "Ementa 5005",
                )
            ],
        )
        exp_2007_b_empty = _make_ano_expanded_html(
            "LeiOrdAnoInt",
            "b24a2da5a077847c032564f4005d4bf2",
            [],
        )
        exp_1968 = _make_ano_expanded_html(
            "LeiOrdAnoInt",
            "b24a2da5a077847c032564f4005d4bf2",
            [
                (
                    "13a0b59db883f53f83256ce8004ce737",
                    "1630",
                    "26/06/1968",
                    "",
                    "Lei antiga",
                )
            ],
            next_category=("7", "54"),
        )
        scraper.http.request.side_effect = [
            make_mock_response(idx_html),
            make_mock_response(exp_2012),
            make_mock_response(exp_2007_a),
            make_mock_response(exp_2007_b),
            make_mock_response(exp_2007_b_empty),
            make_mock_response(exp_1968),
        ]

        refs_2012 = [r async for r in scraper.list_type(2012, "Lei Ordinária", spec)]
        assert [(r["title"], r["year"], r["date"]) for r in refs_2012] == [
            ("Lei Ordinária 6372/2012", 2012, "2012"),
            ("Lei Ordinária 6145/2012", 2012, "2012"),
        ]

        # Year 2007 merges both category "2007" (pos 20) and typo category "7" (pos 54), reusing cached index!
        refs_2007 = [r async for r in scraper.list_type(2007, "Lei Ordinária", spec)]
        assert [(r["title"], r["year"]) for r in refs_2007] == [
            ("Lei Ordinária 5100/2007", 2007),
            ("Lei Ordinária 5005/2007", 2007),
        ]

        # Pre-1970 category "1968" works natively.
        refs_1968 = [r async for r in scraper.list_type(1968, "Lei Ordinária", spec)]
        assert [(r["title"], r["year"]) for r in refs_1968] == [
            ("Lei Ordinária 1630/1968", 1968)
        ]

        # Missing year (0 entries in *AnoInt) makes zero additional HTTP requests.
        refs_1970 = [r async for r in scraper.list_type(1970, "Lei Ordinária", spec)]
        assert refs_1970 == []
        # 1 index + 1 (2012) + 1 (2007 pos 20) + 2 (2007 trailing pos 54 + empty end) + 1 (1968)
        assert scraper.http.request.await_count == 6

    async def test_two_digit_emenda_category_95_maps_to_1995(self):
        scraper = _make_scraper()
        spec = TYPES["Emenda Constitucional"]
        idx_html = _make_ano_index_html("EmendaAnoInt", [("95", "29"), ("1991", "30")])
        exp_1995 = _make_ano_expanded_html(
            "EmendaAnoInt",
            "76a8aa46cc9c8b6f03256500004a1ca3",
            [("90483e91e0544068032566f00079e64e", "1", "05/01/95", "", "Emenda 1/95")],
            next_category=("1991", "30"),
        )
        scraper.http.request.side_effect = [
            make_mock_response(idx_html),
            make_mock_response(exp_1995),
        ]
        refs = [r async for r in scraper.list_type(1995, "Emenda Constitucional", spec)]
        assert [(r["title"], r["year"], r["date"]) for r in refs] == [
            ("Emenda Constitucional 1/1995", 1995, "1995")
        ]
        assert refs[0]["document_url"].endswith(
            f"/{spec['int_view_unid']}/90483e91e0544068032566f00079e64e"
        )

    async def test_parse_category_year_maps_00_to_2000_and_rejects_single_zero(self):
        assert RJAlerjScraper._parse_category_year("00") == 2000
        assert RJAlerjScraper._parse_category_year("07") == 2007
        assert RJAlerjScraper._parse_category_year("49") == 2049
        assert RJAlerjScraper._parse_category_year("50") == 1950
        assert RJAlerjScraper._parse_category_year("95") == 1995
        assert RJAlerjScraper._parse_category_year("7") == 2007
        assert RJAlerjScraper._parse_category_year("0") is None
        assert RJAlerjScraper._parse_category_year("0000") is None
        assert RJAlerjScraper._parse_category_year("1968") == 1968

        scraper = _make_scraper()
        spec = TYPES["Emenda Constitucional"]
        idx_html = _make_ano_index_html("EmendaAnoInt", [("00", "24"), ("1999", "25")])
        exp_2000 = _make_ano_expanded_html(
            "EmendaAnoInt",
            "76a8aa46cc9c8b6f03256500004a1ca3",
            [
                (
                    "11112222333344445555666677778888",
                    "15",
                    "01/06/00",
                    "",
                    "Emenda 15/00",
                )
            ],
            next_category=("1999", "25"),
        )
        scraper.http.request.side_effect = [
            make_mock_response(idx_html),
            make_mock_response(exp_2000),
        ]
        refs = [r async for r in scraper.list_type(2000, "Emenda Constitucional", spec)]
        assert [(r["title"], r["year"], r["date"]) for r in refs] == [
            ("Emenda Constitucional 15/2000", 2000, "2000")
        ]

    async def test_multipage_category_continues_when_raw_doc_rows_below_count(self):
        """Domino header rows can reduce raw_doc_rows below Count without hitting next category; must not truncate."""
        import base64
        import urllib.parse

        spec = TYPES["Lei Ordinária"]
        idx_html = _make_ano_index_html("LeiOrdAnoInt", [("2023", "4")])
        # Count is 10, but page 1 only has 2 doc rows (simulating header rows consuming Count slots)
        # and hit_next_category is False -> must keep paging to page 2!
        page1 = _make_ano_expanded_html(
            "LeiOrdAnoInt",
            "b24a2da5a077847c032564f4005d4bf2",
            [
                (
                    "unid0000000000000000000000000101",
                    "101",
                    "10/05/2023",
                    "Gov",
                    "Doc 101",
                ),
                (
                    "unid0000000000000000000000000102",
                    "102",
                    "11/05/2023",
                    "Gov",
                    "Doc 102",
                ),
            ],
        )
        page2 = _make_ano_expanded_html(
            "LeiOrdAnoInt",
            "b24a2da5a077847c032564f4005d4bf2",
            [
                (
                    "unid0000000000000000000000000103",
                    "103",
                    "12/05/2023",
                    "Gov",
                    "Doc 103",
                ),
            ],
            next_category=("2022", "5"),
        )
        scraper = _make_scraper()
        scraper.params = {"OpenForm": "", "Start": 1, "Count": 10}
        scraper.http.request.side_effect = [
            make_mock_response(idx_html),
            make_mock_response(page1),
            make_mock_response(page2),
        ]

        refs = [ref async for ref in scraper.list_type(2023, "Lei Ordinária", spec)]
        assert [r["title"] for r in refs] == [
            "Lei Ordinária 101/2023",
            "Lei Ordinária 102/2023",
            "Lei Ordinária 103/2023",
        ]
        assert scraper.http.request.await_count == 3
        # Verify page 2 requested Start=4.3 (1 + raw_doc_rows=2)
        second_page_url = scraper.http.request.await_args_list[2].args[0]
        decoded = base64.b64decode(
            urllib.parse.parse_qs(urllib.parse.urlsplit(second_page_url).query)["url"][
                0
            ]
        ).decode("utf-8")
        assert "Start=4.3&" in decoded


class TestFetch:
    async def test_fetches_over_http_and_stores_html_body(self):
        scraper = _make_scraper()
        body = (
            '<html><body><div class="pagina_central"><div id="divConteudo">'
            "<p>LEI Nº 42, DE 1º DE JANEIRO DE 2023</p>"
            "<p>Art. 1º Fica instituído o programa estadual de teste no Rio de Janeiro.</p>"
            "</div></div></body></html>"
        )
        scraper.http.request.side_effect = [make_mock_response(body)]
        doc = await scraper.fetch(
            {
                "year": 2023,
                "type": "Lei Ordinária",
                "title": "Lei Ordinária 42/2023",
                "date": "2023",
                "summary": "Dispõe sobre algo.",
                "situation": "Não consta revogação expressa",
                "_html_link": "https://www3.alerj.rj.gov.br/lotus_notes/default.asp?id=53&url=x",
                "document_url": "http://alerjln1.alerj.rj.gov.br/contlei.nsf/abc/def",
            }
        )
        assert doc.raw == body.encode()
        assert doc.raw_ext == ".html"
        assert "programa estadual de teste" in doc.text_markdown
        assert doc.document_url == "http://alerjln1.alerj.rj.gov.br/contlei.nsf/abc/def"

    async def test_domino_icons_are_dropped_without_fetching(self):
        """alerjln1 (the Domino host of spacer/twistie icons) refuses connections; fetching stalls on retries."""
        scraper = _make_scraper()
        body = (
            '<html><body><div class="pagina_central"><div id="divConteudo">'
            "<p>LEI Nº 42, DE 1º DE JANEIRO DE 2023</p>"
            '<p><img src="http://alerjln1.alerj.rj.gov.br/icons/collapse.gif" alt="Hide details for Texto da Lei">'
            '<img width="1" height="1" src="http://alerjln1.alerj.rj.gov.br/icons/ecblank.gif">'
            "Art. 1º Fica instituído o programa estadual de teste no Rio de Janeiro.</p>"
            "</div></div></body></html>"
        )
        scraper.http.request.side_effect = [make_mock_response(body)]
        doc = await scraper.fetch(
            {
                "year": 2023,
                "type": "Lei Ordinária",
                "title": "Lei Ordinária 42/2023",
                "date": "2023",
                "situation": "Não consta revogação expressa",
                "_html_link": "https://www3.alerj.rj.gov.br/lotus_notes/default.asp?id=53&url=x",
                "document_url": "http://alerjln1.alerj.rj.gov.br/contlei.nsf/abc/def",
            }
        )
        assert scraper.http.request.call_count == 1
        assert "Hide details" not in doc.text_markdown

    async def test_collects_spilled_content_outside_pagina_central_before_footer(self):
        scraper = _make_scraper()
        body = (
            '<html><body><div class="interna"><div class="controle">'
            '<div class="conteudo_total"><div class="pagina_central">'
            '<div id="divConteudo">'
            "<p>LEI Nº 6370, DE 20 DE DEZEMBRO DE 2012</p>"
            "<p>Art. 1º Primeira parte da lei estadual.</p>"
            "</div></div>"
            "<p>Art. 2º Parte que vazou para conteudo_total.</p></div>"
            "<p>TABELA 17 - Parte que vazou para controle.</p></div>"
            "<p>Art. 3º Parte final que vazou para interna.</p></div>"
            '<a name="_Section2"></a><b>Ficha Técnica</b>'
            "<table><tr><td>Projeto de Lei nº</td><td>1852/2012</td></tr>"
            "<tr><td>Autoria</td><td>PODER EXECUTIVO</td></tr>"
            "<tr><td>Data de publicação</td><td>21/12/2012</td></tr></table>"
            '<div class="inferior interna">TOPO PALÁCIO TIRADENTES</div>'
            "</body></html>"
        )
        scraper.http.request.side_effect = [make_mock_response(body)]
        doc = await scraper.fetch(
            {
                "year": 2012,
                "type": "Lei Ordinária",
                "title": "Lei Ordinária 6370/2012",
                "date": "2012",
                "summary": "",
                "situation": "Não consta revogação expressa",
                "_html_link": "https://www3.alerj.rj.gov.br/lotus_notes/default.asp?id=53&url=x",
                "document_url": "http://alerjln1.alerj.rj.gov.br/contlei.nsf/abc/def",
            }
        )
        assert "Art. 1º Primeira parte" in doc.text_markdown
        assert "Art. 2º Parte que vazou" in doc.text_markdown
        assert "TABELA 17" in doc.text_markdown
        assert "Art. 3º Parte final" in doc.text_markdown
        assert "Ficha Técnica" not in doc.text_markdown
        assert "TOPO PALÁCIO TIRADENTES" not in doc.text_markdown

    async def test_strips_header_footer_metadata_ementa_with_art_and_detects_status(
        self,
    ):
        scraper = _make_scraper()
        body = (
            '<html><body><div class="pagina_central"><div id="divConteudo">'
            "<table><tr><td>Lei nº</td><td>6332 / 2012</td><td>Data da Lei</td><td>11/10/2012</td></tr></table>"
            "<p>LEI Nº 6332, DE 11 DE OUTUBRO DE 2012</p>"
            "<table><tr><td>ACRESCENTA §7º AO ART. 128 DA LEI ESTADUAL E DÁ OUTRAS PROVIDÊNCIAS.</td></tr></table>"
            "<p>Art. 1º Fica acrescido o parágrafo sétimo ao artigo cento e vinte e oito da lei estadual.</p>"
            "<table><tr><td>Projeto de Lei nº</td><td>3230/2010</td></tr>"
            "<tr><td>Autoria</td><td>DEPUTADO TESTE</td></tr>"
            "<tr><td>Data de publicação</td><td>15/10/2012</td></tr></table>"
            "<table><tr><td>Situação</td><td>Declarado Inconstitucional</td></tr></table>"
            "</div></div></body></html>"
        )
        scraper.http.request.side_effect = [make_mock_response(body)]
        doc = await scraper.fetch(
            {
                "year": 2012,
                "type": "Lei Ordinária",
                "title": "Lei Ordinária 6332/2012",
                "date": "2012",
                "summary": "ACRESCENTA §7º AO ART. 128 DA LEI ESTADUAL E DÁ OUTRAS PROVIDÊNCIAS.",
                "situation": "Não consta revogação expressa",
                "_html_link": "https://www3.alerj.rj.gov.br/lotus_notes/default.asp?id=53&url=x",
                "document_url": "http://alerjln1.alerj.rj.gov.br/contlei.nsf/abc/6332",
            }
        )
        assert doc.situation == "Declarada inconstitucional"
        assert "Data da Lei" not in doc.text_markdown
        assert "ACRESCENTA §7º AO ART. 128" not in doc.text_markdown
        assert "Projeto de Lei" not in doc.text_markdown
        assert "Declarado Inconstitucional" not in doc.text_markdown
        assert "Art. 1º Fica acrescido" in doc.text_markdown

    def test_detect_situation_from_tipo_de_revogacao_and_situacao_tables(self):
        scraper = _make_scraper()
        s_rev = BeautifulSoup(
            "<table><tr><td>Tipo de Revogação:</td><td>Expressa</td></tr></table>",
            "lxml",
        )
        assert scraper._detect_situation(s_rev) == "Revogada"
        s_tac = BeautifulSoup(
            "<table><tr><td>Situação</td><td>Revogação Tácita</td></tr></table>",
            "lxml",
        )
        assert scraper._detect_situation(s_tac) == "Revogada"
        s_vig = BeautifulSoup(
            "<table><tr><td>Tipo de Revogação:</td><td>Em Vigor</td></tr></table>",
            "lxml",
        )
        assert scraper._detect_situation(s_vig) == "Não consta revogação expressa"

    async def test_top_of_page_metadata_table_does_not_wipe_norm_and_trailing_text_removed(
        self,
    ):
        scraper = _make_scraper()
        body = (
            '<html><body><div class="pagina_central"><div id="divConteudo">'
            "<table><tr><td>Autoria</td><td>DEPUTADO FULANO</td></tr></table>"
            "<table><tr><td>Situação</td><td>Em Vigor</td></tr></table>"
            "<p>LEI Nº 9999, DE 10 DE MAIO DE 2024</p>"
            "<p>Art. 1º Fica instituído o programa estadual de proteção à biodiversidade no RJ.</p>"
            "<p>Art. 2º Esta Lei entra em vigor na data de sua publicação.</p>"
            "<b>Ficha Técnica</b>"
            "Texto solto de rodapé que não está dentro de tag alguma."
            "<br>Mais texto solto após quebra de linha."
            "</div></div></body></html>"
        )
        scraper.http.request.side_effect = [make_mock_response(body)]
        doc = await scraper.fetch(
            {
                "year": 2024,
                "type": "Lei Ordinária",
                "title": "Lei Ordinária 9999/2024",
                "date": "2024",
                "summary": "",
                "situation": "Não consta revogação expressa",
                "_html_link": "https://www3.alerj.rj.gov.br/lotus_notes/default.asp?id=53&url=x",
                "document_url": "http://alerjln1.alerj.rj.gov.br/contlei.nsf/abc/9999",
            }
        )
        assert "Art. 1º Fica instituído o programa estadual" in doc.text_markdown
        assert "Art. 2º Esta Lei entra em vigor" in doc.text_markdown
        assert "Ficha Técnica" not in doc.text_markdown
        assert "Texto solto de rodapé" not in doc.text_markdown
        assert "Mais texto solto" not in doc.text_markdown

    def test_constitution_preserves_substantive_images_and_drops_icons(self):
        scraper = _make_scraper()
        html = (
            '<html><body><div id="divConteudo">'
            '<img src="http://alerjln1.alerj.rj.gov.br/icons/collapse.gif"/>'
            '<img src="/images/brasao_rj.png" alt="Brasão"/>'
            "<p>Art. 1º Constituição do Estado do Rio de Janeiro.</p>"
            "</div></body></html>"
        )
        soup = BeautifulSoup(html, "lxml")
        scraper._clean_constitution_section_soup(soup)
        imgs = soup.find_all("img")
        assert len(imgs) == 1
        assert imgs[0]["src"] == "/images/brasao_rj.png"

    def test_clean_norm_content_root_does_not_decompose_content_root(self):
        scraper = _make_scraper()
        soup = BeautifulSoup(
            '<div id="divConteudo">Por nº<p>Art. 1º Norma preservada.</p></div>',
            "lxml",
        )
        root = soup.find("div", id="divConteudo")
        scraper._clean_norm_content_root(root)
        assert not root.decomposed
        assert "Art. 1º Norma preservada." in root.get_text()

    async def test_fetch_strips_private_keys_and_resolves_images_against_doc_html_link(
        self,
    ):
        from unittest.mock import AsyncMock

        from legisbr.core.http import HttpError

        scraper = _make_scraper()
        doc_html_link = (
            "https://www3.alerj.rj.gov.br/lotus_notes/default.asp?id=53&url=x"
        )
        body = (
            '<html><body><div class="pagina_central"><div id="divConteudo">'
            "<p>LEI Nº 42, DE 1º DE JANEIRO DE 2023</p>"
            '<p><img src="imagens/brasao.png"/>'
            "Art. 1º Fica instituído o programa estadual de teste no Rio de Janeiro.</p>"
            "</div></div></body></html>"
        )
        requested_urls: list[str] = []

        async def request(url: str, **_):
            requested_urls.append(url)
            if url == doc_html_link:
                return make_mock_response(body)
            raise HttpError(url, 404, "Not Found")

        scraper.http.request = AsyncMock(side_effect=request)
        doc = await scraper.fetch(
            {
                "year": 2023,
                "type": "Lei Ordinária",
                "title": "Lei Ordinária 42/2023",
                "date": "2023",
                "summary": "",
                "situation": "Não consta revogação expressa",
                "_html_link": doc_html_link,
                "document_url": "http://alerjln1.alerj.rj.gov.br/contlei.nsf/abc/def",
            }
        )
        assert "_html_link" not in doc.model_dump()
        assert (
            "https://www3.alerj.rj.gov.br/lotus_notes/imagens/brasao.png"
            in requested_urls
        )

    async def test_list_type_pagination_cycle_guard_malformed_and_https(self):
        import pytest

        spec = TYPES["Lei Ordinária"]
        idx_html = _make_ano_index_html("LeiOrdAnoInt", [("2023", "4")])
        page1 = _make_ano_expanded_html(
            "LeiOrdAnoInt",
            "b24a2da5a077847c032564f4005d4bf2",
            [
                (
                    "unid0000000000000000000000000001",
                    "42",
                    "10/05/2023",
                    "Gov",
                    "Doc 1",
                ),
                (
                    "unid0000000000000000000000000002",
                    "43",
                    "11/05/2023",
                    "Gov",
                    "Doc 2",
                ),
            ],
        )
        page2 = _make_ano_expanded_html(
            "LeiOrdAnoInt",
            "b24a2da5a077847c032564f4005d4bf2",
            [
                (
                    "unid0000000000000000000000000003",
                    "44",
                    "12/05/2023",
                    "Gov",
                    "Doc 3",
                ),
            ],
            next_category=("2022", "5"),
        )
        scraper = _make_scraper()
        scraper.params = {"OpenForm": "", "Start": 1, "Count": 2}
        scraper.http.request.side_effect = [
            make_mock_response(idx_html),
            make_mock_response(page1),
            make_mock_response(page2),
        ]
        refs = [ref async for ref in scraper.list_type(2023, "Lei Ordinária", spec)]
        assert [r["title"] for r in refs] == [
            "Lei Ordinária 42/2023",
            "Lei Ordinária 43/2023",
            "Lei Ordinária 44/2023",
        ]

        # Cycle guard stops if server repeats the exact same UNIDs.
        scraper_cycle = _make_scraper()
        scraper_cycle.params = {"OpenForm": "", "Start": 1, "Count": 2}
        scraper_cycle.http.request.side_effect = [
            make_mock_response(idx_html),
            make_mock_response(page1),
            make_mock_response(page1),
        ]
        cycled = [
            ref async for ref in scraper_cycle.list_type(2023, "Lei Ordinária", spec)
        ]
        assert len(cycled) == 2
        assert scraper_cycle.http.request.await_count == 3

        # Malformed index page (no table / 0 categories) raises ValueError.
        scraper_bad = _make_scraper()
        scraper_bad.http.request.side_effect = [
            make_mock_response("<html><body><p>Erro</p></body></html>")
        ]
        with pytest.raises(ValueError, match="Malformed RJ listing"):
            [ref async for ref in scraper_bad.list_type(2023, "Lei Ordinária", spec)]

        # Constitution only yielded for 1989 (or None) and uses HTTPS.
        const_2024 = [
            ref
            async for ref in scraper.list_type(
                2024, "Constituição Estadual", TYPES["Constituição Estadual"]
            )
        ]
        assert const_2024 == []
        const_refs = [
            ref
            async for ref in scraper.list_type(
                1989, "Constituição Estadual", TYPES["Constituição Estadual"]
            )
        ]
        assert len(const_refs) == 1
        assert const_refs[0]["year"] == 1989
        assert const_refs[0]["document_url"].startswith("https://www3.alerj.rj.gov.br/")
        assert scraper._build_constitution_section_url("/constest.nsf/x").startswith(
            "https://www3.alerj.rj.gov.br/"
        )

    async def test_search_refs_uses_native_anoint_lookup_with_strict_native(self):
        from legisbr.core.query import Query

        spec = TYPES["Lei Ordinária"]
        idx_html = _make_ano_index_html(
            "LeiOrdAnoInt", [("2025", "1"), ("2024", "2"), ("2012", "15")]
        )
        exp_2012 = _make_ano_expanded_html(
            "LeiOrdAnoInt",
            "b24a2da5a077847c032564f4005d4bf2",
            [
                (
                    "aaaa1111bbbb2222cccc3333dddd4444",
                    "6376",
                    "28/12/2012",
                    "Gov",
                    "Ementa 6376",
                ),
            ],
            next_category=("2011", "16"),
        )
        full_scraper = _make_scraper(years=range(1891, 2027))
        await full_scraper.setup()
        full_scraper.http.request.side_effect = [
            make_mock_response(idx_html),
            make_mock_response(exp_2012),
            AssertionError("Only 1 index + 1 expand request should be made"),
        ]
        found = [
            ref
            async for ref in full_scraper.search_refs(
                Query(years=2012, type="Lei Ordinária"), strict_native=True
            )
        ]
        assert len(found) == 1
        assert found[0]["title"] == "Lei Ordinária 6376/2012"
        assert found[0]["year"] == 2012
        assert found[0]["document_url"].endswith(
            f"/{spec['int_view_unid']}/aaaa1111bbbb2222cccc3333dddd4444"
        )
        assert full_scraper.http.request.await_count == 2
