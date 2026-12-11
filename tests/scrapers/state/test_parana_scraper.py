"Parser and metadata regression tests for parana_scraper."

from __future__ import annotations

import asyncio
import base64
from unittest.mock import AsyncMock

import pytest
from bs4 import BeautifulSoup
from conftest import make_mock_json_response, make_mock_response, make_scraper
from parser_assertions import (
    ScraperClassTests,
    SituationsConstantTests,
    TypesConstantTests,
)

from legisbr.core.http import HttpError
from legisbr.core.query import Query, SearchCapabilities
from legisbr.core.scraper import DEFAULT_INVALID_SITUATION, DEFAULT_VALID_SITUATION
from legisbr.scrapers.states.pr import SITUATIONS, TYPES, ParanaCVScraper


def _make_scraper(**kwargs) -> ParanaCVScraper:
    """Instantiate ParanaCVScraper with injected dependencies."""
    return make_scraper(ParanaCVScraper, **kwargs)


def _make_results_html(codes: list[int], total: int | None = None) -> str:
    """The unpaginated year listing (``listarAtosAno.do?action=listarAtos``)."""
    rows = "".join(
        f"""<tr class="list_cor_sim">
          <td><a href="JavaScript:exibir('/legislacao/listarAtosAno.do?action=exibir&amp;codAto={code}&amp;indice=1&amp;totalRegistros={len(codes)}');"><img src="/legislacao/images/icon_exibir.png"/></a></td>
          <td><div id="{code}_epigrafeAto">Lei {code} - 01 de janeiro de 2020</div></td>
          <td><div id="{code}_descricaoItemAto">Dispõe sobre assunto {code}.</div></td>
          <td><div id="{code}_dataPublicacao">01/01/2020</div></td>
        </tr>"""
        for code in codes
    )
    total = len(codes) if total is None else total
    return f"""<html><body><div><i>{len(codes)} registro(s) listado(s)</i></div>
        <table id="barra_paginacao"><tr><td>P&aacute;gina 1 de 1 : (Total de {total} registros)</td></tr></table>
        <table id="list_tabela">{rows}</table></body></html>"""


def _make_doc_html(revogado: bool = False) -> str:
    revogado_text = "Revogado pelo Decreto 999/2010" if revogado else ""
    return f'<html><body>\n        <form name="pesquisarAtoForm">\n          <div>\n            <p>LEI ESTADUAL N.º 1/2020</p>\n            <p>Dispõe sobre assunto importante.</p>\n            {revogado_text}\n          </div>\n        </form>\n    </body></html>'


class TestTypesConstant(TypesConstantTests):
    TYPES = TYPES
    EXPECTED_COUNT = 9
    REQUIRED_KEYS = {
        "Lei",
        "Lei Complementar",
        "Emenda Constitucional",
        "Decreto",
        "Decreto Legislativo",
        "Resolução da Assembleia",
    }
    REQUIRE_INT_VALUES = False

    def test_casa_civil_type_ids_preserved(self):
        assert TYPES["Lei"] == 1
        assert TYPES["Lei Complementar"] == 3
        assert TYPES["Constituição Estadual"] == 10
        assert TYPES["Decreto"] == 11
        assert TYPES["Emenda Constitucional"] == 9
        assert TYPES["Resolução"] == 13
        assert TYPES["Portaria"] == 14

    def test_capabilities_declare_full_native_search(self):
        assert ParanaCVScraper.capabilities == SearchCapabilities(
            native_year=True,
            native_type=True,
            native_number=True,
            native_text=True,
            direct_id=True,
        )


class TestSituationsConstant(SituationsConstantTests):
    SITUATIONS = SITUATIONS
    EXPECTED_TYPE = dict
    EXPECTED_EMPTY = True


class TestClassAttributes(ScraperClassTests):
    SCRAPER_CLS = ParanaCVScraper
    STATE_NAME = "Paraná"


class TestParseResultsTable:
    def test_happy_path_returns_docs(self):
        soup = BeautifulSoup(_make_results_html([101, 102]), "lxml")
        docs = ParanaCVScraper._parse_results_table(soup)
        assert docs[0] == {
            "id": "101",
            "title": "Lei 101 - 01 de janeiro de 2020",
            "summary": "Dispõe sobre assunto 101.",
            "date": "01/01/2020",
        }
        assert len(docs) == 2

    def test_missing_table_returns_empty(self):
        soup = BeautifulSoup("<html><body><p>Nothing</p></body></html>", "lxml")
        docs = ParanaCVScraper._parse_results_table(soup)
        assert docs == []

    def test_skips_rows_without_link(self):
        html = '<html><body>\n            <table id="list_tabela"><tbody>\n              <tr class="list_cor_sim">\n                <td>No link here</td>\n                <td>Title</td><td>Summary</td><td>01/01/2020</td>\n              </tr>\n            </tbody></table>\n        </body></html>'
        soup = BeautifulSoup(html, "lxml")
        docs = ParanaCVScraper._parse_results_table(soup)
        assert docs == []

    def test_skips_rows_with_fewer_than_4_tds(self):
        html = '<html><body>\n            <table id="list_tabela"><tbody>\n              <tr class="list_cor_sim">\n                <td><a href="JavaScript:exibir(\'/legislacao/listarAtosAno.do?action=exibir&amp;codAto=99\');">X</a></td>\n                <td>Title</td>\n              </tr>\n            </tbody></table>\n        </body></html>'
        soup = BeautifulSoup(html, "lxml")
        docs = ParanaCVScraper._parse_results_table(soup)
        assert docs == []


class TestInferSituation:
    def test_revogado_pelo_returns_invalid(self):
        html = (
            "<html><body><p>Situação: Revogado pelo Decreto 999/2010.</p></body></html>"
        )
        soup = BeautifulSoup(html, "lxml")
        assert ParanaCVScraper._infer_situation(soup) == DEFAULT_INVALID_SITUATION

    def test_revogada_pela_returns_invalid(self):
        html = "<html><body><p>Situação: Revogada pela Lei 888/2008.</p></body></html>"
        soup = BeautifulSoup(html, "lxml")
        assert ParanaCVScraper._infer_situation(soup) == DEFAULT_INVALID_SITUATION

    def test_no_revogado_returns_valid(self):
        html = "<html><body><p>Dispõe sobre normas administrativas.</p></body></html>"
        soup = BeautifulSoup(html, "lxml")
        assert ParanaCVScraper._infer_situation(soup) == DEFAULT_VALID_SITUATION

    def test_revogado_por_returns_invalid(self):
        html = (
            "<html><body><p>Situação: Revogado por norma posterior.</p></body></html>"
        )
        soup = BeautifulSoup(html, "lxml")
        assert ParanaCVScraper._infer_situation(soup) == DEFAULT_INVALID_SITUATION

    def test_header_level_revocation_below_publicado_returns_invalid(self):
        html = """
        <html><body><form name="pesquisarAtoForm">
          <h3>Decreto 12131 - 03 de Dezembro de 2025</h3>
          <br/>Publicado no <a href="#">Diário Oficial nº. 12041</a> de 3 de Dezembro de 2025<br/><br/>
          <p><b class="labelAto"></b>
            <a href="pesquisarAto.do?action=exibir&amp;codAto=412339"> (Revogado pelo Decreto 15914 de 25/11/2026)</a>
          </p>
          <p><b class="labelAto"><strike>Súmula:</strike></b><strike><a>Resumo.</a></strike></p>
        </form></body></html>
        """
        soup = BeautifulSoup(html, "lxml")
        assert ParanaCVScraper._infer_situation(soup) == DEFAULT_INVALID_SITUATION

    def test_partial_in_body_revocation_and_amended_sumula_stay_valid(self):
        html = """
        <html><body><form name="pesquisarAtoForm">
          <h3>Lei 22.916 - 12 de dezembro de 2025</h3>
          <p><b class="labelAto"><strike>Súmula:</strike></b><strike><a>Ementa antiga.</a></strike></p>
          <p><b class="labelAto"></b><a>Ementa nova.</a><a href="#"> (Redação dada pela Lei 23202)</a></p>
          <p><b class="labelAto"><strike>Art. 1º</strike></b><strike><a>Texto.</a></strike>
            <a href="#"> (Revogado pela Lei 23291 de 24/06/2026)</a>
          </p>
        </form></body></html>
        """
        soup = BeautifulSoup(html, "lxml")
        assert ParanaCVScraper._infer_situation(soup) == DEFAULT_VALID_SITUATION


class TestFetch:
    REF = {
        "id": "101",
        "title": "Lei 1 - 01 de janeiro de 2020",
        "year": 2020,
        "type": "Lei",
        "situation": DEFAULT_VALID_SITUATION,
        "document_url": "https://www.legislacao.pr.gov.br/legislacao/pesquisarAto.do?action=exibir&codAto=101",
    }

    async def test_fetches_over_http_and_stores_html_body(self):
        """Chromium hangs on a never-finishing sub-resource; the HTML itself is complete."""
        scraper = _make_scraper()
        body = _make_doc_html()
        scraper.http.request.side_effect = [make_mock_response(body)]
        doc = await scraper.fetch(dict(self.REF))
        assert doc.raw == body.encode()
        assert doc.raw_ext == ".html"
        assert "Dispõe sobre assunto importante" in doc.text_markdown
        assert doc.situation == DEFAULT_VALID_SITUATION

    async def test_revoked_situation(self):
        scraper = _make_scraper()
        html = _make_doc_html().replace(
            "<div>", "<div><p>Situação: Revogado pelo Decreto 999/2010</p>", 1
        )
        scraper.http.request.side_effect = [make_mock_response(html)]
        doc = await scraper.fetch(dict(self.REF))
        assert doc.situation == DEFAULT_INVALID_SITUATION

    async def test_missing_form_raises(self):
        scraper = _make_scraper()
        scraper.http.request.side_effect = [make_mock_response("<html></html>")]
        with pytest.raises(ValueError, match="pesquisarAtoForm"):
            await scraper.fetch(dict(self.REF))

    async def test_fetch_strips_disclaimer_hr_and_tabbed_anexos_chrome(self):
        scraper = _make_scraper()
        html = (
            '<html><body><form name="pesquisarAtoForm">'
            "<h3>Lei 22.966 - 18 de dezembro de 2025</h3>"
            '<p><b class="labelAto">Súmula:</b> <a>Extingue serviços distritais estaduais.</a></p>'
            '<p><b class="labelAto">Art. 1º</b> <a>Ficam extintos os serviços previstos nesta lei estadual.</a></p>'
            "<hr/>"
            '<p style="color:red; font-style:italic">Este texto não substitui o publicado no Diário Oficial do Estado</p>'
            "\n\t\t\n\t\t   \n\t\t\tANEXOS:\n"
            '<table id="list_tabela"><tr><td>Anexo Único</td></tr></table>'
            '<div align="center"><input type="button" value="Voltar"/></div>'
            "</form></body></html>"
        )
        scraper.http.request.side_effect = [make_mock_response(html)]
        doc = await scraper.fetch(dict(self.REF))
        assert "Este texto não substitui" not in doc.text_markdown
        assert "ANEXOS:" not in doc.text_markdown
        assert "Anexo Único" not in doc.text_markdown
        assert "Art. 1º" in doc.text_markdown

    @staticmethod
    def _make_xml_error_html(title: str) -> str:
        return (
            "<html><body>"
            '<script type="text/javascript">'
            "globalMsgError += '<td class=\"msg_erro\">Erro ao recuperar a última versão do Ato (XML).</td>';"
            "globalMsgError += '<br>java.lang.NullPointerException';"
            "</script>"
            '<form name="pesquisarAtoForm">'
            f"<h3>{title}</h3><br/><br/><br/><p>&nbsp;</p><hr/>"
            '<p style="color:red; font-style:italic"></p>'
            '<div align="center"><input type="button" value="Voltar"/></div>'
            "</form></body></html>"
        )

    @pytest.mark.parametrize(
        ("cod", "title"),
        [
            # Short title (<50 chars stub) that previously failed valid_markdown
            ("92332", "Resolução SEAP 5750 - 6 de Julho de 2012"),
            # Longer title (50 chars stub) that previously passed valid_markdown silently truncated
            ("94787", "Resolução SEAP 6054 - 24 de Julho de 2012"),
        ],
    )
    async def test_fetch_retries_tipo_visualizacao_original_on_xml_msg_erro(
        self, cod: str, title: str
    ):
        scraper = _make_scraper()
        broken_html = self._make_xml_error_html(title)
        original_html = (
            '<html><body><form name="pesquisarAtoForm">'
            f"<h3>{title}</h3>"
            "<p>Publicado no Diário Oficial nº. 8754 de 13 de Julho de 2012</p>"
            '<p><b class="labelAto">Súmula:</b> Retificar a Resolução nº 3761 de 20 de janeiro de 2012.</p>'
            "<p>O Secretário de Estado da Administração e da Previdência RESOLVE retificar o ato oficial.</p>"
            "<hr/>"
            '<p style="color:red; font-style:italic">Este texto não substitui o publicado no Diário Oficial do Estado</p>'
            "</form></body></html>"
        )
        canonical_url = f"https://www.legislacao.pr.gov.br/legislacao/pesquisarAto.do?action=exibir&codAto={cod}"
        original_url = f"{canonical_url}&tipoVisualizacao=original"
        calls: list[str] = []

        async def route(url: str, **_kwargs):
            calls.append(url)
            if url == canonical_url:
                return make_mock_response(broken_html)
            assert url == original_url
            return make_mock_response(original_html)

        scraper.http.request = AsyncMock(side_effect=route)
        ref = {
            **self.REF,
            "id": cod,
            "title": title,
            "type": "Resolução",
            "year": 2012,
            "document_url": canonical_url,
        }
        doc = await scraper.fetch(ref)
        assert calls == [canonical_url, original_url]
        assert doc.document_url == canonical_url
        assert doc.raw == original_html.encode()
        assert doc.raw_ext == ".html"
        assert "Retificar a Resolução" in doc.text_markdown
        assert "Este texto não substitui" not in doc.text_markdown

    async def test_fetch_raises_when_original_view_also_returns_msg_erro(self):
        scraper = _make_scraper()
        # Even when the broken stub exceeds 50 chars, persistent msg_erro must fail visibly.
        broken_html = self._make_xml_error_html(
            "Resolução SEAP 6054 - 24 de Julho de 2012"
        )
        scraper.http.request = AsyncMock(
            side_effect=[
                make_mock_response(broken_html),
                make_mock_response(broken_html),
            ]
        )
        with pytest.raises(ValueError, match="Erro ao recuperar a última versão"):
            await scraper.fetch(dict(self.REF))
        assert scraper.http.request.await_count == 2

    async def test_fetch_raises_immediately_on_site_msg_aviso_without_retrying(self):
        scraper = _make_scraper()
        scraper.http.request = AsyncMock(side_effect=[make_mock_response(_SITE_ERROR)])
        with pytest.raises(ValueError, match="temporariamente indisponível"):
            await scraper.fetch(dict(self.REF))
        assert scraper.http.request.await_count == 1

    async def test_fetch_rejects_genuinely_empty_form_without_msg_erro(self):
        scraper = _make_scraper()
        short_html = (
            '<html><body><form name="pesquisarAtoForm">'
            "<h3>Resolução 1 - 2012</h3>"
            "</form></body></html>"
        )
        scraper.http.request = AsyncMock(side_effect=[make_mock_response(short_html)])
        with pytest.raises(ValueError, match="Invalid markdown"):
            await scraper.fetch(dict(self.REF))
        assert scraper.http.request.await_count == 1

    async def test_fetch_by_id_recovers_via_tipo_visualizacao_original(self):
        scraper = _make_scraper()
        title = "Resolução SEAP 5750 - 6 de Julho de 2012"
        broken_html = self._make_xml_error_html(title)
        original_html = (
            '<html><body><form name="pesquisarAtoForm">'
            f"<h3>{title}</h3>"
            "<p>Publicado no Diário Oficial nº. 8754 de 13 de Julho de 2012</p>"
            '<p><b class="labelAto">Súmula:</b> Retificar a Resolução nº 3761 de 20 de janeiro de 2012.</p>'
            "<p>O Secretário de Estado da Administração e da Previdência RESOLVE retificar o ato.</p>"
            "</form></body></html>"
        )
        canonical_url = "https://www.legislacao.pr.gov.br/legislacao/pesquisarAto.do?action=exibir&codAto=92332"
        original_url = f"{canonical_url}&tipoVisualizacao=original"

        async def route(url: str, **_kwargs):
            if url == canonical_url:
                return make_mock_response(broken_html)
            assert url == original_url
            return make_mock_response(original_html)

        scraper.http.request = AsyncMock(side_effect=route)
        doc = await scraper.fetch_by_id("92332")
        assert doc.document_url == canonical_url
        assert doc.title == title
        assert doc.year == 2012
        assert doc.type == "Resolução"
        assert "Retificar a Resolução" in doc.text_markdown


# Trimmed from live responses: an empty year, and the site's error page, which also
# shows "Nenhum registro encontrado".
_NO_RECORDS = """<script>var auxiliar = document.getElementById(globalAjaxDivName);</script>
<br><div width="100%" align="center"><i>Nenhum registro encontrado.</i></div>"""
_SITE_ERROR = """<script>globalAjaxMsgError += '<td class="msg_aviso">gov.pr.celepar.framework.exception.ApplicationException: Sistema temporariamente indisponível. Aguarde alguns instantes e tente novamente.</td>';</script>
<br><div width="100%" align="center"><i>Nenhum registro encontrado.</i></div>"""


class TestListType:
    async def test_lists_every_act_of_the_year_in_one_request(self):
        scraper = _make_scraper()
        scraper.http.request.side_effect = [
            make_mock_response(_make_results_html([101, 102]))
        ]
        refs = [ref async for ref in scraper.list_type(2020, "Resolução", 13)]
        assert [ref["id"] for ref in refs] == ["101", "102"]
        assert refs[0]["document_url"] == (
            "https://www.legislacao.pr.gov.br/legislacao/pesquisarAto.do?action=exibir&codAto=101"
        )
        assert (refs[0]["year"], refs[0]["type"]) == (2020, "Resolução")
        call = scraper.http.request.await_args
        assert "action=listarAtos&anoAto=2020&isPaginado=false" in call.args[0]
        # Every agency at once: resoluções and portarias come from ~200 of them.
        assert call.kwargs["data"]["codTipoAto"] == "13"
        assert call.kwargs["data"]["codOrgaoUnidade"] == ""
        # The site needs ~2 minutes to list a year of resoluções.
        assert call.kwargs["timeout"] >= 300
        # 13 MB in one response is too much for a proxy; listings use the direct IP.
        assert call.kwargs["use_proxy"] is False

    async def test_repeated_rows_are_listed_once(self):
        """The site repeats a few rows and counts them (2025 Decretos: 3,860 rows, 3,858 acts)."""
        scraper = _make_scraper()
        scraper.http.request.side_effect = [
            make_mock_response(_make_results_html([101, 102, 101]))
        ]
        refs = [ref async for ref in scraper.list_type(2025, "Decreto", 11)]
        assert [ref["id"] for ref in refs] == ["101", "102"]

    async def test_fewer_rows_than_the_total_fail_visibly(self):
        scraper = _make_scraper()
        scraper.http.request.side_effect = [
            make_mock_response(_make_results_html([101, 102], total=3))
        ]
        with pytest.raises(ValueError, match="listed 2 of 3"):
            [ref async for ref in scraper.list_type(2025, "Lei", 1)]

    async def test_no_results_page_yields_nothing(self):
        scraper = _make_scraper()
        scraper.http.request.side_effect = [make_mock_response(_NO_RECORDS)]
        refs = [
            ref async for ref in scraper.list_type(2025, "Constituição Estadual", 10)
        ]
        assert refs == []

    async def test_site_error_is_not_an_empty_year(self):
        scraper = _make_scraper()
        scraper.http.request.side_effect = [make_mock_response(_SITE_ERROR)]
        with pytest.raises(ValueError, match="temporariamente indisponível"):
            [ref async for ref in scraper.list_type(2025, "Lei", 1)]

    async def test_unrecognized_page_raises(self):
        scraper = _make_scraper()
        scraper.http.request.side_effect = [make_mock_response("<html></html>")]
        with pytest.raises(ValueError, match="Unrecognized Paraná listing"):
            [ref async for ref in scraper.list_type(2025, "Lei", 1)]


class TestSearchRefsPagination:
    @staticmethod
    def _make_paginated_search_html(
        codes: list[int], *, page: int, total_pages: int, total_records: int
    ) -> str:
        rows = "".join(
            f"""<tr class="list_cor_sim">
              <td><a href="JavaScript:exibir('/legislacao/pesquisarAto.do?action=exibir&amp;codAto={code}');">Ver</a></td>
              <td>Lei {code} - 01 de janeiro de 2024</td>
              <td>Dispõe sobre assunto {code}.</td>
              <td>01/01/2024</td>
            </tr>"""
            for code in codes
        )
        return (
            f"<html><body>"
            f'<table id="barra_paginacao"><tr><td>Página {page} de {total_pages} : (Total de {total_records} registros)</td></tr></table>'
            f'<table id="list_tabela">{rows}</table>'
            f"</body></html>"
        )

    async def test_search_refs_paginates_across_multiple_pages_and_deduplicates(self):
        scraper = _make_scraper()
        cc_pages = iter(
            [
                make_mock_response(
                    self._make_paginated_search_html(
                        [101, 102], page=1, total_pages=3, total_records=5
                    )
                ),
                make_mock_response(
                    self._make_paginated_search_html(
                        [102, 103], page=2, total_pages=3, total_records=5
                    )
                ),
                make_mock_response(
                    self._make_paginated_search_html(
                        [104, 105], page=3, total_pages=3, total_records=5
                    )
                ),
            ]
        )

        async def route(url: str, **kwargs):
            if "assembleia.pr.leg.br" in url:
                return make_mock_json_response({"sucesso": True, "lista": []})
            return next(cc_pages)

        scraper.http.request = AsyncMock(side_effect=route)
        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2024, type="Lei"), strict_native=True
            )
        ]
        assert [ref["id"] for ref in refs] == ["101", "102", "103", "104", "105"]
        cc_calls = [
            c
            for c in scraper.http.request.await_args_list
            if "legislacao.pr.gov.br" in c.args[0]
        ]
        assert len(cc_calls) == 3
        assert "pesquisarAto.do?action=listar&opt=t&site=1" in cc_calls[0].args[0]
        assert "action=pesquisar" not in cc_calls[0].args[0]
        assert "indice=" not in cc_calls[0].args[0]
        assert "indice=2&totalRegistros=5" in cc_calls[1].args[0]
        assert cc_calls[1].kwargs["data"]["paginaAtual"] == "2"
        assert "indice=3&totalRegistros=5" in cc_calls[2].args[0]
        assert cc_calls[2].kwargs["data"]["paginaAtual"] == "3"

    async def test_search_refs_stops_early_on_limit(self):
        scraper = _make_scraper()

        async def route(url: str, **kwargs):
            if "assembleia.pr.leg.br" in url:
                return make_mock_json_response({"sucesso": True, "lista": []})
            return make_mock_response(
                self._make_paginated_search_html(
                    [101, 102], page=1, total_pages=3, total_records=5
                )
            )

        scraper.http.request = AsyncMock(side_effect=route)
        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2024, type="Lei", limit=2), strict_native=True
            )
        ]
        assert [ref["id"] for ref in refs] == ["101", "102"]
        cc_calls = [
            c
            for c in scraper.http.request.await_args_list
            if "legislacao.pr.gov.br" in c.args[0]
        ]
        assert len(cc_calls) == 1

    async def test_search_refs_normalizes_number_and_validates_empty_page(self):
        scraper = _make_scraper()

        async def route_empty(url: str, **kwargs):
            if "assembleia.pr.leg.br" in url:
                return make_mock_json_response({"sucesso": True, "lista": []})
            return make_mock_response(_NO_RECORDS)

        scraper.http.request = AsyncMock(side_effect=route_empty)
        errors: list[Exception] = []
        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2024, number="22.916"),
                strict_native=True,
                on_error=lambda _ref, exc: errors.append(exc),
            )
        ]
        assert refs == []
        assert errors == []
        cc_call = next(
            c
            for c in scraper.http.request.await_args_list
            if "legislacao.pr.gov.br" in c.args[0]
        )
        assert "action=listar&opt=t&site=1" in cc_call.args[0]
        assert cc_call.kwargs["data"]["nroInicialAto"] == "22916"
        assert cc_call.kwargs["data"]["nroFinalAto"] == "22916"
        assert cc_call.kwargs["data"]["pesquisou"] == "true"

        # Unrecognized 0-row page without "Nenhum registro encontrado" reports an error.
        scraper2 = _make_scraper()

        async def route_bad(url: str, **kwargs):
            if "assembleia.pr.leg.br" in url:
                return make_mock_json_response({"sucesso": True, "lista": []})
            return make_mock_response("<html><body><p>Manutenção</p></body></html>")

        scraper2.http.request = AsyncMock(side_effect=route_bad)
        errors2: list[Exception] = []
        refs2 = [
            ref
            async for ref in scraper2.search_refs(
                Query(years=2024, number="1"),
                strict_native=True,
                on_error=lambda _ref, exc: errors2.append(exc),
            )
        ]
        assert refs2 == []
        assert len(errors2) == 1
        assert isinstance(errors2[0], ValueError)

    async def test_search_refs_merges_alep_and_casa_civil_for_text_and_number(self):
        scraper = _make_scraper()
        cc_html = self._make_paginated_search_html(
            [22285], page=1, total_pages=1, total_records=1
        )
        alep_items = [
            {
                "codigo": 63009,
                "numero": 22285,
                "ano": 2024,
                "codigoTipoNormaLegal": 1,
                "ementa": "Dispõe sobre assunto 22285.",
                "data": "2024-01-01",
            },
            {
                "codigo": 63010,
                "numero": 99999,
                "ano": 2024,
                "codigoTipoNormaLegal": 1,
                "ementa": "Dispõe sobre assunto 99999.",
                "data": "2024-02-01",
            },
        ]

        async def route(url: str, **kwargs):
            if "assembleia.pr.leg.br" in url:
                assert url.startswith("http://")
                assert kwargs["json"]["ementa"] == "assunto"
                assert kwargs["json"]["codigoTipoNormaLegal"] == 1
                assert kwargs["use_proxy"] is False
                return make_mock_json_response({"sucesso": True, "lista": alep_items})
            assert "pesquisarAto.do?action=listar&opt=t&site=1" in url
            assert kwargs["data"]["tiposAto"] == "1"
            assert kwargs["data"]["tiposAtoStr"] == "1"
            assert kwargs["data"]["anoInicialAto"] == "2024"
            assert kwargs["data"]["anoFinalAto"] == "2024"
            assert kwargs["data"]["texto"] == "assunto"
            assert kwargs["data"]["optTexto"] == "1"
            assert kwargs["data"]["pesquisou"] == "true"
            return make_mock_response(cc_html)

        scraper.http.request = AsyncMock(side_effect=route)
        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2024, type="Lei", text="assunto"), strict_native=True
            )
        ]
        # 22285 merged (CC canonical URL + _alep_codigo=63009), 99999 added from ALEP \ CC
        assert len(refs) == 2
        assert refs[0]["id"] == "22285"
        assert refs[0]["_alep_codigo"] == "63009"
        assert "legislacao.pr.gov.br" in refs[0]["document_url"]
        assert refs[1]["_alep_codigo"] == "63010"
        assert (
            refs[1]["document_url"]
            == "http://webservices.assembleia.pr.leg.br/api/public/norma-legal/63010"
        )

    async def test_search_refs_type_and_number_uses_fast_opt_r_and_alep(self):
        scraper = _make_scraper()
        cc_html = self._make_paginated_search_html(
            [21900], page=1, total_pages=1, total_records=1
        )

        async def route(url: str, **kwargs):
            if "assembleia.pr.leg.br" in url:
                assert kwargs["json"]["numero"] == 21900
                return make_mock_json_response(
                    {
                        "sucesso": True,
                        "lista": [
                            {
                                "codigo": 61000,
                                "numero": 21900,
                                "ano": 2024,
                                "codigoTipoNormaLegal": 1,
                                "ementa": "Dispõe sobre assunto 21900.",
                            }
                        ],
                    }
                )
            assert "pesquisarAto.do?action=listar&opt=r&site=1" in url
            assert kwargs["data"]["tipoAto"] == "1"
            assert kwargs["data"]["nroAto"] == "21900"
            assert kwargs["data"]["anoAto"] == "2024"
            return make_mock_response(cc_html)

        scraper.http.request = AsyncMock(side_effect=route)
        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2024, type="Lei", number="21.900"), strict_native=True
            )
        ]
        assert len(refs) == 1
        assert refs[0]["id"] == "21900"
        assert refs[0]["_alep_codigo"] == "61000"

    async def test_search_refs_alep_only_type_skips_casa_civil(self):
        scraper = _make_scraper()
        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response(
                {
                    "sucesso": True,
                    "lista": [
                        {
                            "codigo": 7001,
                            "numero": 12,
                            "ano": 2024,
                            "codigoTipoNormaLegal": 4,
                            "ementa": "Aprova convênio estadual.",
                        }
                    ],
                }
            )
        )
        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2024, type="Decreto Legislativo"), strict_native=True
            )
        ]
        assert len(refs) == 1
        assert refs[0]["type"] == "Decreto Legislativo"
        assert refs[0]["_alep_codigo"] == "7001"
        assert scraper.http.request.await_count == 1
        call = scraper.http.request.await_args
        assert call.args[0].startswith("http://webservices.assembleia.pr.leg.br")
        assert call.kwargs["json"]["codigoTipoNormaLegal"] == 4

    async def test_fetch_extracts_cod_ato_from_document_url_or_raises(self):
        scraper = _make_scraper()
        body = _make_doc_html()
        scraper.http.request.side_effect = [make_mock_response(body)]
        ref_no_id = {k: v for k, v in TestFetch.REF.items() if k != "id"}
        doc = await scraper.fetch(ref_no_id)
        assert "codAto=101" in scraper.http.request.await_args.args[0]
        assert "Dispõe sobre assunto importante" in doc.text_markdown

        ref_bad = {
            **ref_no_id,
            "document_url": "https://www.legislacao.pr.gov.br/legislacao/pesquisarAto.do",
        }
        with pytest.raises(ValueError, match="codAto"):
            await scraper.fetch(ref_bad)


class TestAlepHybrid:
    async def test_setup_configures_per_host_rps_for_alep_and_dioe(self):
        scraper = _make_scraper()
        await scraper.setup()
        assert (
            scraper.http._host_limiters[
                "webservices.assembleia.pr.leg.br"
            ].requests_per_second
            == 15.0
        )
        assert (
            scraper.http._host_limiters["api.dioe.pr.gov.br"].requests_per_second
            == 15.0
        )

    async def test_list_type_merges_cc_and_alep_deduping_duplicates_and_adding_alep_only(
        self,
    ):
        scraper = _make_scraper()
        cc_html = _make_results_html([22633, 22285])
        alep_payload = {
            "sucesso": True,
            "lista": [
                # Duplicate ALEP entries for 22285: highest codigo (63099) must win.
                {
                    "codigo": 63001,
                    "numero": 22285,
                    "ano": 2025,
                    "ementa": "Versão antiga",
                },
                {
                    "codigo": 63099,
                    "numero": 22285,
                    "ano": 2025,
                    "ementa": "Versão mais recente",
                },
                # Extra ALEP-only norm (ALEP \ CC)
                {
                    "codigo": 63500,
                    "numero": 54,
                    "ano": 2025,
                    "ementa": "Lei extra presente apenas na ALEP.",
                    "dataPublicacao": "2025-03-10",
                },
            ],
        }

        async def route(url: str, **kwargs):
            if "legislacao.pr.gov.br" in url:
                return make_mock_response(cc_html)
            assert (
                url
                == "http://webservices.assembleia.pr.leg.br/api/public/norma-legal/filtrar"
            )
            assert kwargs["json"] == {
                "ano": 2025,
                "codigoTipoNormaLegal": 1,
                "numeroMaximoRegistro": 5000,
            }
            assert kwargs["use_proxy"] is False
            return make_mock_json_response(alep_payload)

        scraper.http.request = AsyncMock(side_effect=route)
        refs = [ref async for ref in scraper.list_type(2025, "Lei", 1)]
        assert len(refs) == 3

        # CC \ ALEP (22633): no _alep_codigo -> falls back to Casa Civil
        ref_cc_only = refs[0]
        assert ref_cc_only["id"] == "22633"
        assert "_alep_codigo" not in ref_cc_only
        assert "codAto=22633" in ref_cc_only["document_url"]

        # CC ∩ ALEP (22285): keeps CC canonical URL/title AND attaches highest _alep_codigo
        ref_matched = refs[1]
        assert ref_matched["id"] == "22285"
        assert ref_matched["_alep_codigo"] == "63099"
        assert "codAto=22285" in ref_matched["document_url"]
        assert ref_matched["title"] == "Lei 22285 - 01 de janeiro de 2020"

        # ALEP \ CC (54): canonical ALEP URL + _alep_codigo
        ref_alep_only = refs[2]
        assert ref_alep_only["_alep_codigo"] == "63500"
        assert (
            ref_alep_only["document_url"]
            == "http://webservices.assembleia.pr.leg.br/api/public/norma-legal/63500"
        )
        assert ref_alep_only["type"] == "Lei"
        assert ref_alep_only["year"] == 2025

    async def test_list_type_alep_failure_falls_back_cleanly_to_casa_civil(self):
        scraper = _make_scraper()

        async def route(url: str, **kwargs):
            if "legislacao.pr.gov.br" in url:
                return make_mock_response(_make_results_html([101, 102]))
            raise HttpError(url, 503, "ALEP unavailable")

        scraper.http.request = AsyncMock(side_effect=route)
        refs = [ref async for ref in scraper.list_type(2025, "Lei Complementar", 3)]
        assert [ref["id"] for ref in refs] == ["101", "102"]
        assert all("_alep_codigo" not in ref for ref in refs)

    async def test_list_type_alep_only_types_query_alep_and_fail_visibly(self):
        scraper = _make_scraper()
        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response(
                {
                    "sucesso": True,
                    "lista": [
                        {
                            "codigo": 8001,
                            "numero": 7,
                            "ano": 2025,
                            "ementa": "Resolução da Mesa Executiva.",
                        }
                    ],
                }
            )
        )
        refs = [
            ref
            async for ref in scraper.list_type(
                2025, "Resolução da Assembleia", TYPES["Resolução da Assembleia"]
            )
        ]
        assert len(refs) == 1
        assert refs[0]["_alep_codigo"] == "8001"
        assert refs[0]["type"] == "Resolução da Assembleia"
        assert (
            scraper.http.request.await_args.kwargs["json"]["codigoTipoNormaLegal"] == 3
        )

        # ALEP-only type must raise when ALEP fails (no Casa Civil fallback exists)
        scraper.http.request = AsyncMock(side_effect=HttpError("alep", 503, "down"))
        with pytest.raises(HttpError):
            _ = [
                ref
                async for ref in scraper.list_type(
                    2025, "Decreto Legislativo", TYPES["Decreto Legislativo"]
                )
            ]

    async def test_fetch_alep_imprimir_and_movimentacao_and_cc_fallback(self):
        from test_pdf_pipeline import _make_digital_pdf

        pdf_bytes = _make_digital_pdf(
            "LEI ESTADUAL N. 22.285/2025 Art. 1 Dispoe sobre o quadro de servidores do Poder Legislativo estadual. "
            * 5
        )
        pdf_b64 = base64.b64encode(pdf_bytes).decode()

        # 1. Direct imprimir/{codigo} when nomeArquivo is set
        scraper = _make_scraper()

        async def route_direct(url: str, **kwargs):
            assert url.startswith("http://webservices.assembleia.pr.leg.br")
            assert kwargs["use_proxy"] is False
            if url.endswith("/norma-legal/63009"):
                return make_mock_json_response(
                    {
                        "sucesso": True,
                        "valor": {"codigo": 63009, "nomeArquivo": "22285.pdf"},
                    }
                )
            assert url.endswith("/norma-legal/imprimir/63009")
            return make_mock_json_response({"sucesso": True, "arquivo": pdf_b64})

        scraper.http.request = AsyncMock(side_effect=route_direct)
        doc = await scraper.fetch({**TestFetch.REF, "_alep_codigo": "63009"})
        assert doc.raw == pdf_bytes
        assert doc.raw_ext == ".pdf"
        assert doc.document_url == TestFetch.REF["document_url"]
        assert "22.285" in doc.text_markdown
        assert "_alep_codigo" not in doc.model_dump()

        # 2. Movimentacao fallback when nomeArquivo/nomeArquivoAtual are None
        scraper2 = _make_scraper()

        async def route_mov(url: str, **kwargs):
            if url.endswith("/norma-legal/63009"):
                return make_mock_json_response(
                    {
                        "sucesso": True,
                        "valor": {
                            "codigo": 63009,
                            "nomeArquivo": None,
                            "nomeArquivoAtual": None,
                            "movimentacoes": [
                                {
                                    "codigo": 40001,
                                    "data": "2025-01-01",
                                    "nomeArquivo": None,
                                },
                                {
                                    "codigo": 40002,
                                    "data": "2025-02-01",
                                    "nomeArquivo": "old.pdf",
                                },
                                {
                                    "codigo": 46532,
                                    "data": "2025-02-11",
                                    "nomeArquivo": "22285.pdf",
                                },
                            ],
                        },
                    }
                )
            assert url.endswith("/norma-legal/imprimir-movimentacao/46532")
            return make_mock_json_response({"sucesso": True, "arquivo": pdf_b64})

        scraper2.http.request = AsyncMock(side_effect=route_mov)
        doc2 = await scraper2.fetch({**TestFetch.REF, "_alep_codigo": "63009"})
        assert doc2.raw == pdf_bytes
        assert doc2.raw_ext == ".pdf"

        # 3. ALEP has no PDF -> falls back seamlessly to Casa Civil HTML
        scraper3 = _make_scraper()

        async def route_fallback(url: str, **kwargs):
            if "assembleia.pr.leg.br" in url:
                return make_mock_json_response(
                    {"sucesso": True, "valor": {"codigo": 63009, "movimentacoes": []}}
                )
            return make_mock_response(_make_doc_html())

        scraper3.http.request = AsyncMock(side_effect=route_fallback)
        doc3 = await scraper3.fetch({**TestFetch.REF, "_alep_codigo": "63009"})
        assert doc3.raw_ext == ".html"
        assert "Dispõe sobre assunto importante" in doc3.text_markdown

        # 4. Pure ALEP-only ref without codAto raises visibly when ALEP has no PDF
        scraper4 = _make_scraper()
        scraper4.http.request = AsyncMock(
            return_value=make_mock_json_response(
                {"sucesso": True, "valor": {"codigo": 63500, "movimentacoes": []}}
            )
        )
        alep_only_ref = {
            "id": "alep:63500",
            "title": "Lei nº 54 de 2025",
            "year": 2025,
            "type": "Lei",
            "situation": DEFAULT_VALID_SITUATION,
            "document_url": "http://webservices.assembleia.pr.leg.br/api/public/norma-legal/63500",
            "_alep_codigo": "63500",
        }
        with pytest.raises(ValueError, match="no downloadable"):
            await scraper4.fetch(alep_only_ref)

        # 5. Plain ALEP URL without _alep_codigo still fetches via ALEP
        scraper5 = _make_scraper()
        scraper5.http.request = AsyncMock(side_effect=route_direct)
        plain_alep_ref = {
            "id": "alep:63009",
            "title": "Lei nº 22285 de 2025",
            "year": 2025,
            "type": "Lei",
            "situation": DEFAULT_VALID_SITUATION,
            "document_url": "http://webservices.assembleia.pr.leg.br/api/public/norma-legal/63009",
        }
        doc5 = await scraper5.fetch(plain_alep_ref)
        assert doc5.raw == pdf_bytes
        assert doc5.raw_ext == ".pdf"

    async def test_fetch_alep_handles_non_pdf_docx_and_html_attachments(self):
        import io
        import zipfile

        # 1. Valid DOCX payload returned by ALEP imprimir/{codigo}
        paragraph = (
            "LEI ESTADUAL N. 22.300/2025 Art. 1 Dispoe sobre normas estaduais "
            "de organizacao administrativa do Estado do Parana em formato Word."
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(
                "[Content_Types].xml",
                '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                '<Default Extension="xml" ContentType="application/xml"/>'
                '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                "</Types>",
            )
            zf.writestr(
                "_rels/.rels",
                '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
                "</Relationships>",
            )
            zf.writestr(
                "word/document.xml",
                f'<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                f"<w:body><w:p><w:r><w:t>{paragraph}</w:t></w:r></w:p></w:body></w:document>",
            )
        docx_bytes = buf.getvalue()
        docx_b64 = base64.b64encode(docx_bytes).decode()

        scraper_docx = _make_scraper()

        async def route_docx(url: str, **kwargs):
            if url.endswith("/norma-legal/63100"):
                return make_mock_json_response(
                    {
                        "sucesso": True,
                        "valor": {"codigo": 63100, "nomeArquivo": "22300.docx"},
                    }
                )
            assert url.endswith("/norma-legal/imprimir/63100")
            return make_mock_json_response({"sucesso": True, "arquivo": docx_b64})

        scraper_docx.http.request = AsyncMock(side_effect=route_docx)
        doc_docx = await scraper_docx.fetch({**TestFetch.REF, "_alep_codigo": "63100"})
        assert doc_docx.raw == docx_bytes
        assert doc_docx.raw_ext == ".docx"
        assert "22.300/2025" in doc_docx.text_markdown
        assert "formato Word" in doc_docx.text_markdown

        # 2. Valid HTML payload returned by ALEP imprimir/{codigo}
        html_bytes = (
            "<!DOCTYPE html><html><body><h1>LEI Nº 22.301/2025</h1>"
            "<p>Art. 1º Dispõe sobre a transparência legislativa no Estado do Paraná em formato HTML.</p>"
            "</body></html>"
        ).encode("utf-8")
        html_b64 = base64.b64encode(html_bytes).decode()

        scraper_html = _make_scraper()

        async def route_html(url: str, **kwargs):
            if url.endswith("/norma-legal/63101"):
                return make_mock_json_response(
                    {
                        "sucesso": True,
                        "valor": {"codigo": 63101, "nomeArquivo": "22301.html"},
                    }
                )
            assert url.endswith("/norma-legal/imprimir/63101")
            return make_mock_json_response({"sucesso": True, "arquivo": html_b64})

        scraper_html.http.request = AsyncMock(side_effect=route_html)
        doc_html = await scraper_html.fetch({**TestFetch.REF, "_alep_codigo": "63101"})
        assert doc_html.raw == html_bytes
        assert doc_html.raw_ext == ".html"
        assert "22.301/2025" in doc_html.text_markdown
        assert "formato HTML" in doc_html.text_markdown


class TestDioeHybridAndConcurrency:
    @staticmethod
    def _make_decreto_cc_html(items: list[tuple[int, str, str]]) -> str:
        rows = "".join(
            f"""<tr class="list_cor_sim">
              <td><a href="JavaScript:exibir('/legislacao/listarAtosAno.do?action=exibir&amp;codAto={cod}');"><img/></a></td>
              <td><div>{title}</div></td>
              <td><div>Súmula {cod}.</div></td>
              <td><div>{pub_date}</div></td>
            </tr>"""
            for cod, title, pub_date in items
        )
        return (
            f'<html><body><table id="barra_paginacao"><tr><td>Página 1 de 1 : '
            f"(Total de {len(items)} registros)</td></tr></table>"
            f'<table id="list_tabela">{rows}</table></body></html>'
        )

    @staticmethod
    def _make_dioe_materia(
        titulo: str,
        protocolo: int,
        *,
        cat_id: int = 100,
        cat_nome: str = "Resolução-EX",
        cat_completo: str = "SEED;RESOLUÇÃO-EX",
        cliente_fantasia: str = "SEED",
        cliente_nome: str = "",
    ) -> dict:
        return {
            "Categoria": {
                "id": cat_id,
                "nome": cat_nome,
                "nome_completo": cat_completo,
            },
            "Cliente": {
                "nome_fantasia": cliente_fantasia,
                "nome": cliente_nome or cliente_fantasia,
            },
            "Materia": {
                "titulo": titulo,
                "protocolo": protocolo,
            },
        }

    async def test_list_type_decreto_2023_plus_attaches_dioe_ids_and_skips_pre_2023(
        self,
    ):
        scraper = _make_scraper()
        cc_html = self._make_decreto_cc_html(
            [
                (501, "Decreto 8488 - 10 de janeiro de 2023", "10/01/2023"),
                (502, "Decreto 8499 - 10 de janeiro de 2023", "10/01/2023"),
                (503, "Decreto 8500 - 12 de janeiro de 2023", "12/01/2023"),
            ]
        )

        async def route(url: str, **kwargs):
            if "legislacao.pr.gov.br" in url:
                return make_mock_response(cc_html)
            assert url.startswith("https://api.dioe.pr.gov.br/transparencia/v1")
            assert kwargs["use_proxy"] is False
            if "edicoes?data=2023-01-10" in url:
                return make_mock_json_response([{"id": 15494, "data": "2023-01-10"}])
            if "edicoes?data=2023-01-12" in url:
                # Sunday returns JSON null
                return make_mock_json_response(None)
            if url.endswith("/edicoes/15494/materias"):
                return make_mock_json_response(
                    [
                        self._make_dioe_materia(
                            "Decreto nº 8488",
                            24972025,
                            cat_id=18555,
                            cat_nome="Atos do Chefe do Poder Executivo",
                            cat_completo="Atos do Chefe do Poder Executivo",
                            cliente_fantasia="CASACIVIL",
                        ),
                        self._make_dioe_materia(
                            "Retificação do Decreto nº 8499",
                            24979999,
                            cat_id=18555,
                            cat_nome="Atos do Chefe do Poder Executivo",
                            cat_completo="Atos do Chefe do Poder Executivo",
                            cliente_fantasia="CASACIVIL",
                        ),
                    ]
                )
            raise AssertionError(f"Unexpected URL: {url}")

        scraper.http.request = AsyncMock(side_effect=route)
        refs = [ref async for ref in scraper.list_type(2023, "Decreto", 11)]
        assert len(refs) == 3
        assert refs[0]["_dioe_eid"] == "15494"
        assert refs[0]["_dioe_proto"] == "24972025"
        # Retificação must NOT attach to Decreto 8499; Sunday date has no edition
        assert "_dioe_eid" not in refs[1]
        assert "_dioe_eid" not in refs[2]

        # Pre-2023 Decretos must NOT query DIOE at all
        scraper_old = _make_scraper()
        scraper_old.http.request = AsyncMock(return_value=make_mock_response(cc_html))
        old_refs = [ref async for ref in scraper_old.list_type(2022, "Decreto", 11)]
        assert len(old_refs) == 3
        assert scraper_old.http.request.await_count == 1

    async def test_dioe_strict_matching_resolucao_and_portaria_edge_cases(self):
        """Strict (date, kind, agency, num) matcher handles sub-series, conjunta, dot-year, UEPG, aliases, and suffix agencies."""
        scraper = _make_scraper()
        res_cc_html = self._make_decreto_cc_html(
            [
                (601, "Resolução SETI 077.2025 - 25 de Abril de 2025", "25/04/2025"),
                (
                    602,
                    "Resolução Conjunta SEAP/SEAB/IDR nº 679/2025 - 25 de Abril de 2025",
                    "25/04/2025",
                ),
                (603, "Resolução PRESP 2 - 25 de Abril de 2025", "25/04/2025"),
                (604, "Resolução SEI 34 - 25 de Abril de 2025", "25/04/2025"),
                (
                    605,
                    "Resolução SEED 99 (Não publicado) - 25 de Abril de 2025",
                    "25/04/2025",
                ),
                (
                    606,
                    "Resolução SEED 88 Republicada - 25 de Abril de 2025",
                    "25/04/2025",
                ),
            ]
        )
        port_cc_html = self._make_decreto_cc_html(
            [
                (701, "Portaria DTE/SEFA 12/2025 - 25 de Abril de 2025", "25/04/2025"),
                (
                    702,
                    "Portaria Nº 45/2025-CRH/DAF/AGEPAR - 25 de Abril de 2025",
                    "25/04/2025",
                ),
                (703, "Portaria UEPG 2025.815 - 25 de Abril de 2025", "25/04/2025"),
                (
                    704,
                    "Portaria DEPEN 55/2025 - 25 de Abril de 2025",
                    "25/04/2025",
                ),
                (
                    705,
                    "Portaria DETRAN/PR 376/2025 - 25 de Abril de 2025",
                    "25/04/2025",
                ),
                # Cross-date must NEVER match for Portaria (no by_num fallback)
                (
                    706,
                    "Portaria DETRAN/PR 376/2025 - 26 de Abril de 2025",
                    "26/04/2025",
                ),
            ]
        )
        materias_2025_04_25 = [
            self._make_dioe_materia(
                "Resolução n.º 077.2025",
                10001,
                cat_nome="Resolução-EX",
                cat_completo="SETI;RESOLUÇÃO-EX",
                cliente_fantasia="SETI",
            ),
            self._make_dioe_materia(
                "Resolução Conjunta n.º 679/2025 SEAP/SEAB/IDR",
                10002,
                cat_nome="Resolução-EX",
                cat_completo="SEAP;RESOLUÇÃO-EX",
                cliente_fantasia="SEAP",
            ),
            # Non-conjunta SEAP 679 on same day must be cleanly narrowed away by conjunta flag
            self._make_dioe_materia(
                "Resolução n.º 679/2025 SEAP",
                10099,
                cat_nome="Resolução-EX",
                cat_completo="SEAP;RESOLUÇÃO-EX",
                cliente_fantasia="SEAP",
            ),
            self._make_dioe_materia(
                "02. Resolução 02.2025 - Substituição de férias",
                10003,
                cat_nome="Resolução-EX",
                cat_completo="PARANÁ ESPORTE;RESOLUÇÃO-EX",
                cliente_fantasia="PARANÁ ESPORTE",
            ),
            self._make_dioe_materia(
                "resolução 34.2025",
                10004,
                cat_nome="Resolução-EX",
                cat_completo="SEIA;RESOLUÇÃO-EX",
                cliente_fantasia="SEIA",
            ),
            self._make_dioe_materia(
                "Resolução nº 99/2025",
                10005,
                cat_nome="Resolução-EX",
                cat_completo="SEED;RESOLUÇÃO-EX",
                cliente_fantasia="SEED",
            ),
            self._make_dioe_materia(
                "Resolução nº 88/2025",
                10006,
                cat_nome="Resolução-EX",
                cat_completo="SEED;RESOLUÇÃO-EX",
                cliente_fantasia="SEED",
            ),
            self._make_dioe_materia(
                "Portaria DTE nº 12/2025",
                20001,
                cat_nome="Portaria-EX",
                cat_completo="SEFA;PORTARIA-EX",
                cliente_fantasia="SEFA",
            ),
            # Different SEFA sub-series on same day must NOT collide with DTE/SEFA
            self._make_dioe_materia(
                "Portaria DOE nº 12/2025",
                20099,
                cat_nome="Portaria-EX",
                cat_completo="SEFA;PORTARIA-EX",
                cliente_fantasia="SEFA",
            ),
            self._make_dioe_materia(
                "PORTARIA Nº 45/2025",
                20002,
                cat_nome="Portaria-EX",
                cat_completo="AGEPAR;PORTARIA-EX",
                cliente_fantasia="AGEPAR",
            ),
            self._make_dioe_materia(
                "PORTARIA R Nº 2025.815",
                20003,
                cat_nome="Portaria-EX",
                cat_completo="SETI;UEPG;PORTARIA-EX",
                cliente_fantasia="SETI",
            ),
            self._make_dioe_materia(
                "Portaria nº 55/2025",
                20004,
                cat_nome="Portaria-EX",
                cat_completo="SESP;DEPEN;PORTARIA-EX",
                cliente_fantasia="SESP",
            ),
            self._make_dioe_materia(
                "PORTARIA Nº 376/2025-DP",
                20005,
                cat_nome="Portaria-EX",
                cat_completo="DETRAN;PORTARIA-EX",
                cliente_fantasia="DETRAN",
            ),
        ]

        async def route(url: str, **kwargs):
            if "legislacao.pr.gov.br" in url:
                cod_tipo = kwargs["data"]["codTipoAto"]
                return make_mock_response(
                    res_cc_html if cod_tipo == "13" else port_cc_html
                )
            if "edicoes?data=2025-04-25" in url:
                return make_mock_json_response([{"id": 250425}])
            if "edicoes?data=2025-04-26" in url:
                return make_mock_json_response([])
            if url.endswith("/edicoes/250425/materias"):
                return make_mock_json_response(materias_2025_04_25)
            raise AssertionError(f"Unexpected URL: {url}")

        scraper.http.request = AsyncMock(side_effect=route)

        res_refs = {
            ref["id"]: ref
            async for ref in scraper.list_type(2025, "Resolução", TYPES["Resolução"])
        }
        assert res_refs["601"]["_dioe_proto"] == "10001"
        assert res_refs["602"]["_dioe_proto"] == "10002"
        assert res_refs["603"]["_dioe_proto"] == "10003"
        assert res_refs["604"]["_dioe_proto"] == "10004"
        # Não publicado and Republicada must fall back to Casa Civil
        assert "_dioe_eid" not in res_refs["605"]
        assert "_dioe_eid" not in res_refs["606"]

        port_refs = {
            ref["id"]: ref
            async for ref in scraper.list_type(2025, "Portaria", TYPES["Portaria"])
        }
        assert port_refs["701"]["_dioe_proto"] == "20001"
        assert port_refs["702"]["_dioe_proto"] == "20002"
        assert port_refs["703"]["_dioe_proto"] == "20003"
        assert port_refs["704"]["_dioe_proto"] == "20004"
        assert port_refs["705"]["_dioe_proto"] == "20005"
        # Cross-date Portaria 376 must NOT match 2025-04-25's entry
        assert "_dioe_eid" not in port_refs["706"]

    async def test_dioe_rejects_wrong_agency_and_internal_cc_collisions(self):
        """Wrong-agency DIOE entries and internal CC same-key collisions both fall back to Casa Civil."""
        scraper = _make_scraper()
        cc_html = self._make_decreto_cc_html(
            [
                # Wrong-agency collision: CC has SEED 100, DIOE only has SEFA 100
                (801, "Portaria SEED 100/2025 - 10 de janeiro de 2025", "10/01/2025"),
                # Internal CC same-key collision: two SEED 200 rows on the same date
                (802, "Portaria SEED 200/2025 - 10 de janeiro de 2025", "10/01/2025"),
                (
                    803,
                    "Portaria SEED 200/2025 (Complementar) - 10 de janeiro de 2025",
                    "10/01/2025",
                ),
                # DIOE-side duplicate collision: two identical SEED 300 entries in DIOE
                (804, "Portaria SEED 300/2025 - 10 de janeiro de 2025", "10/01/2025"),
                # Non-act DIOE entry (Despacho / META4) must be ignored
                (805, "Portaria SEFA 400/2025 - 10 de janeiro de 2025", "10/01/2025"),
                (806, "Portaria SEAP 500/2025 - 10 de janeiro de 2025", "10/01/2025"),
            ]
        )
        materias = [
            self._make_dioe_materia(
                "Portaria nº 100/2025",
                30001,
                cat_nome="Portaria-EX",
                cat_completo="SEFA;PORTARIA-EX",
                cliente_fantasia="SEFA",
            ),
            self._make_dioe_materia(
                "Portaria nº 200/2025",
                30002,
                cat_nome="Portaria-EX",
                cat_completo="SEED;PORTARIA-EX",
                cliente_fantasia="SEED",
            ),
            self._make_dioe_materia(
                "Portaria nº 300/2025",
                30003,
                cat_nome="Portaria-EX",
                cat_completo="SEED;PORTARIA-EX",
                cliente_fantasia="SEED",
            ),
            self._make_dioe_materia(
                "Portaria nº 300/2025 - Versão B",
                30004,
                cat_nome="Portaria-EX",
                cat_completo="SEED;PORTARIA-EX",
                cliente_fantasia="SEED",
            ),
            self._make_dioe_materia(
                "DESPACHO Nº 400/2025",
                30005,
                cat_nome="Portaria-EX",
                cat_completo="SEFA;PORTARIA-EX",
                cliente_fantasia="SEFA",
            ),
            self._make_dioe_materia(
                "Portaria nº 500/2025 META4",
                30006,
                cat_nome="Portaria-EX",
                cat_completo="SEAP;PORTARIA-EX",
                cliente_fantasia="SEAP",
            ),
        ]

        async def route(url: str, **kwargs):
            if "legislacao.pr.gov.br" in url:
                return make_mock_response(cc_html)
            if "edicoes?data=2025-01-10" in url:
                return make_mock_json_response([{"id": 15494}])
            if url.endswith("/edicoes/15494/materias"):
                return make_mock_json_response(materias)
            raise AssertionError(f"Unexpected URL: {url}")

        scraper.http.request = AsyncMock(side_effect=route)
        refs = [
            ref async for ref in scraper.list_type(2025, "Portaria", TYPES["Portaria"])
        ]
        assert len(refs) == 6
        assert all("_dioe_eid" not in ref for ref in refs)

    async def test_dioe_rejects_multi_act_bundles(self):
        """Multi-act DIOE bundles must never attach to single Casa Civil rows."""
        scraper = _make_scraper()
        cc_html = self._make_decreto_cc_html(
            [
                (901, "Resolução SEED 2859/2025 - 10 de janeiro de 2025", "10/01/2025"),
                (902, "Resolução SEED 274/2025 - 10 de janeiro de 2025", "10/01/2025"),
                (
                    903,
                    "Resolução SEAP 10675/2025 - 10 de janeiro de 2025",
                    "10/01/2025",
                ),
                (904, "Resolução SEED 10/2025 - 10 de janeiro de 2025", "10/01/2025"),
            ]
        )
        materias = [
            self._make_dioe_materia(
                "Res_2859_2860_2861_2025",
                40001,
                cat_nome="Resolução-EX",
                cat_completo="SEED;RESOLUÇÃO-EX",
                cliente_fantasia="SEED",
            ),
            self._make_dioe_materia(
                "PORTARIAS 274 A 402",
                40002,
                cat_nome="Resolução-EX",
                cat_completo="SEED;RESOLUÇÃO-EX",
                cliente_fantasia="SEED",
            ),
            self._make_dioe_materia(
                "Resoluções nºs 10675, 10676",
                40003,
                cat_nome="Resolução-EX",
                cat_completo="SEAP;RESOLUÇÃO-EX",
                cliente_fantasia="SEAP",
            ),
            self._make_dioe_materia(
                "Resolução 10 e 11/2025",
                40004,
                cat_nome="Resolução-EX",
                cat_completo="SEED;RESOLUÇÃO-EX",
                cliente_fantasia="SEED",
            ),
        ]

        async def route(url: str, **kwargs):
            if "legislacao.pr.gov.br" in url:
                return make_mock_response(cc_html)
            if "edicoes?data=2025-01-10" in url:
                return make_mock_json_response([{"id": 15494}])
            if url.endswith("/edicoes/15494/materias"):
                return make_mock_json_response(materias)
            raise AssertionError(f"Unexpected URL: {url}")

        scraper.http.request = AsyncMock(side_effect=route)
        refs = [
            ref
            async for ref in scraper.list_type(2025, "Resolução", TYPES["Resolução"])
        ]
        assert len(refs) == 4
        assert all("_dioe_eid" not in ref for ref in refs)

    async def test_dioe_shared_per_date_edition_cache_across_types_and_single_flight(
        self,
    ):
        """Decreto, Resolução, and Portaria share one unfiltered per-date edition fetch."""
        scraper = _make_scraper()
        cc_by_tipo = {
            "11": self._make_decreto_cc_html(
                [(1001, "Decreto 8488 - 10 de janeiro de 2025", "10/01/2025")]
            ),
            "13": self._make_decreto_cc_html(
                [
                    (
                        1002,
                        "Resolução SEED 152/2025 - 10 de janeiro de 2025",
                        "10/01/2025",
                    )
                ]
            ),
            "14": self._make_decreto_cc_html(
                [(1003, "Portaria DER 472/2025 - 10 de janeiro de 2025", "10/01/2025")]
            ),
        }
        shared_materias = [
            self._make_dioe_materia(
                "Decreto nº 8488",
                50001,
                cat_id=18555,
                cat_nome="Atos do Chefe do Poder Executivo",
                cat_completo="Atos do Chefe do Poder Executivo",
                cliente_fantasia="CASACIVIL",
            ),
            self._make_dioe_materia(
                "RESOLUÇÃO Nº 152/2025 - GS/SEED",
                50002,
                cat_nome="Resolução-EX",
                cat_completo="SEED;RESOLUÇÃO-EX",
                cliente_fantasia="SEED",
            ),
            self._make_dioe_materia(
                "PORTARIA Nº 472/2025-DER",
                50003,
                cat_nome="Portaria-EX",
                cat_completo="SEIL;DER;PORTARIA-EX",
                cliente_fantasia="SEIL",
            ),
        ]
        dioe_calls: list[str] = []

        async def route(url: str, **kwargs):
            if "legislacao.pr.gov.br" in url:
                return make_mock_response(cc_by_tipo[kwargs["data"]["codTipoAto"]])
            dioe_calls.append(url)
            if "edicoes?data=2025-01-10" in url:
                await asyncio.sleep(0.01)
                return make_mock_json_response([{"id": 15494}])
            if url.endswith("/edicoes/15494/materias"):
                return make_mock_json_response(shared_materias)
            raise AssertionError(f"Unexpected URL: {url}")

        scraper.http.request = AsyncMock(side_effect=route)

        dec_refs = [ref async for ref in scraper.list_type(2025, "Decreto", 11)]
        res_refs = [ref async for ref in scraper.list_type(2025, "Resolução", 13)]
        port_refs = [ref async for ref in scraper.list_type(2025, "Portaria", 14)]

        assert dec_refs[0]["_dioe_proto"] == "50001"
        assert res_refs[0]["_dioe_proto"] == "50002"
        assert port_refs[0]["_dioe_proto"] == "50003"
        # Exactly 1 editions call + 1 unfiltered materias call across all 3 types!
        assert dioe_calls == [
            "https://api.dioe.pr.gov.br/transparencia/v1/diarios/3/edicoes?data=2025-01-10",
            "https://api.dioe.pr.gov.br/transparencia/v1/diarios/3/edicoes/15494/materias",
        ]

        # Concurrent single-flight fetch for a new date also issues only 1 request pair
        scraper2 = _make_scraper()
        sf_calls: list[str] = []

        async def route_sf(url: str, **kwargs):
            sf_calls.append(url)
            await asyncio.sleep(0.01)
            if "edicoes?data=2025-02-03" in url:
                return make_mock_json_response([{"id": 15555}])
            if url.endswith("/edicoes/15555/materias"):
                return make_mock_json_response(shared_materias)
            raise AssertionError(f"Unexpected URL: {url}")

        scraper2.http.request = AsyncMock(side_effect=route_sf)
        r1, r2, r3 = await asyncio.gather(
            scraper2._get_dioe_date_entries("2025-02-03"),
            scraper2._get_dioe_date_entries("2025-02-03"),
            scraper2._get_dioe_date_entries("2025-02-03"),
        )
        assert r1 == r2 == r3
        assert len(r1) == 3
        assert len(sf_calls) == 2

    @pytest.mark.parametrize(
        ("label", "bad_texto"),
        [
            (
                "arquivo_nao_encontrado",
                "<p>Arquivo não encontrado no servidor DIOE.</p>" * 5,
            ),
            (
                "corrupted_utf8",
                "RESOLUÇÃO Nº 152/2025 - O Secretário de Estado da Educação, no uso de suas atribui\ufffdões legais, resolve instituir normas administrativas estaduais.",
            ),
            (
                "doubled_accent_rtf",
                "RESOLUÇÇÃÃO Nºº 152/2025 - O SECRETÁÁRIO DE ESTADO DA EDUCAÇÃO resolve dispor sobre o funcionamento administrativo dos órgãos estaduais.",
            ),
            (
                "rtf_snoovrlp",
                "snoovrlp1 RESOLUÇÃO Nº 152/2025 - O Secretário de Estado da Educação, no uso de suas atribuições legais, dispõe sobre normas estaduais.",
            ),
            (
                "rtf_pard",
                "\\pard\\plain RESOLUÇÃO Nº 152/2025 - O Secretário de Estado da Educação, no uso de suas atribuições legais, dispõe sobre normas estaduais.",
            ),
            ("too_short", "Curto demais."),
        ],
    )
    async def test_fetch_dioe_quality_gates_trigger_casa_civil_fallback(
        self, label: str, bad_texto: str
    ):
        scraper = _make_scraper()
        ref = {
            **TestFetch.REF,
            "type": "Resolução",
            "title": "Resolução SEED 152/2025 - 10 de janeiro de 2025",
            "_dioe_eid": "15494",
            "_dioe_proto": "24972025",
        }

        async def route_fallback(url: str, **kwargs):
            if "api.dioe.pr.gov.br" in url:
                return make_mock_json_response({"Texto": bad_texto})
            return make_mock_response(_make_doc_html())

        scraper.http.request = AsyncMock(side_effect=route_fallback)
        doc = await scraper.fetch(dict(ref))
        assert doc.raw_ext == ".html", label
        assert "Dispõe sobre assunto importante" in doc.text_markdown
        assert any(
            "legislacao.pr.gov.br" in c.args[0]
            for c in scraper.http.request.await_args_list
        )

    async def test_fetch_dioe_plain_text_reflow_preserves_legal_structure_and_txt_ext(
        self,
    ):
        scraper = _make_scraper()
        plain_texto = (
            "PORTARIA N.º 376/2025-DP\n"
            "Súmula: Dispõe sobre credenciamento de\n"
            "empresas estampadoras no Estado.\n"
            "O DIRETOR PRESIDENTE DO DETRAN/PR, no uso de suas atribuições legais, e;\n"
            "CONSIDERANDO o disposto no Art. 7º da Resolução n.º 969/2022-\n"
            "CONTRAN que regulamenta o credenciamento;\n"
            "RESOLVE:\n"
            "Art. 1º Credenciar a empresa autorizada para exercício das atividades\n"
            "previstas na legislação estadual vigente.\n"
            "Parágrafo único. A validade observará os seguintes critérios:\n"
            "I - regularidade fiscal junto ao Estado do Paraná;\n"
            "II - atendimento às normas técnicas aplicáveis:\n"
            "a) comprovação documental anual.\n"
            "Este texto não substitui o publicado no Diário Oficial do Estado\n"
            "Curitiba, 10 de janeiro de 2025.\n"
            "(assinado eletronicamente)\n"
            "Adriano Furtado\n"
            "Diretor Presidente do DETRAN-PR\n"
            "\x0c"
        )
        ref = {
            **TestFetch.REF,
            "type": "Portaria",
            "title": "Portaria DETRAN/PR 376/2025 - 10 de janeiro de 2025",
            "_dioe_eid": "15494",
            "_dioe_proto": "24972025",
        }
        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response({"Texto": plain_texto})
        )
        doc = await scraper.fetch(dict(ref))
        assert doc.raw_ext == ".txt"
        assert doc.raw == plain_texto.encode("utf-8")
        assert doc.document_url == ref["document_url"]
        assert "_dioe_eid" not in doc.model_dump()
        assert "_dioe_proto" not in doc.model_dump()
        assert "Este texto não substitui" not in doc.text_markdown

        # Must NOT collapse into 1 line; soft wraps joined while legal clauses stay separate
        paragraphs = doc.text_markdown.split("\n\n")
        assert len(paragraphs) >= 12
        assert paragraphs[0] == "PORTARIA N.º 376/2025-DP"
        assert (
            "Súmula: Dispõe sobre credenciamento de empresas estampadoras no Estado."
            in paragraphs
        )
        assert (
            "CONSIDERANDO o disposto no Art. 7º da Resolução n.º 969/2022-CONTRAN que regulamenta o credenciamento;"
            in paragraphs
        )
        assert "RESOLVE:" in paragraphs
        assert (
            "Art. 1º Credenciar a empresa autorizada para exercício das atividades previstas na legislação estadual vigente."
            in paragraphs
        )
        assert (
            "Parágrafo único. A validade observará os seguintes critérios:"
            in paragraphs
        )
        assert "I - regularidade fiscal junto ao Estado do Paraná;" in paragraphs
        assert "a) comprovação documental anual." in paragraphs
        assert "Curitiba, 10 de janeiro de 2025." in paragraphs
        assert "Adriano Furtado" in paragraphs

    async def test_fetch_dioe_html_success(self):
        scraper = _make_scraper()
        dioe_html = (
            "<!DOCTYPE html><html><head><style>body{color:#222;}</style></head>"
            "<body><h1>DECRETO Nº 8488</h1>"
            "<p>Art. 1º Fica regulamentada a atuação administrativa estadual no âmbito do Paraná.</p>"
            "</body></html>"
        )
        ref = {
            **TestFetch.REF,
            "type": "Decreto",
            "title": "Decreto 8488 - 10 de janeiro de 2025",
            "_dioe_eid": "15494",
            "_dioe_proto": "24972025",
        }
        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response({"Texto": dioe_html})
        )
        doc = await scraper.fetch(dict(ref))
        assert doc.raw_ext == ".html"
        assert doc.document_url == ref["document_url"]
        assert "DECRETO Nº 8488" in doc.text_markdown
        assert "color:#222" not in doc.text_markdown
        assert "_dioe_eid" not in doc.model_dump()
        assert "_dioe_proto" not in doc.model_dump()

    async def test_direct_casa_civil_concurrency_guarded_to_two_without_proxy(self):
        scraper = _make_scraper()
        in_flight = 0
        max_in_flight = 0

        async def slow_cc(url: str, **kwargs):
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await asyncio.sleep(0.02)
            in_flight -= 1
            return make_mock_response(_make_doc_html())

        scraper.http.request = AsyncMock(side_effect=slow_cc)
        await asyncio.gather(*(scraper.fetch(dict(TestFetch.REF)) for _ in range(6)))
        assert max_in_flight == 2

    async def test_fake_http_client_without_set_host_rps_or_use_proxy_works(self):
        class MinimalFakeHttp:
            def __init__(self) -> None:
                self.calls: list[tuple[str, dict]] = []

            async def request(self, url: str, method: str = "GET", **kwargs):
                assert "use_proxy" not in kwargs
                self.calls.append((url, kwargs))
                return make_mock_json_response({"sucesso": True, "lista": []})

            async def close(self) -> None:
                pass

        fake_http = MinimalFakeHttp()
        scraper = ParanaCVScraper(http=fake_http, years=range(2025, 2026))
        await scraper.setup()
        refs = [
            ref
            async for ref in scraper.list_type(
                2025, "Decreto Legislativo", TYPES["Decreto Legislativo"]
            )
        ]
        assert refs == []
        assert len(fake_http.calls) == 1

    async def test_dioe_decreto_filters_retificacao_multi_act_and_enforces_strict_uniqueness(
        self,
    ):
        """Decreto DIOE matching rejects retificação/multi-act entries, CC non-canonical markers, and any collision."""
        scraper = _make_scraper()
        cc_html = self._make_decreto_cc_html(
            [
                # 1. Clean 1-to-1 match on 2025-01-10 -> MUST attach
                (1101, "Decreto 9001 - 10 de janeiro de 2025", "10/01/2025"),
                # 2. DIOE has Decreto nº 9002 - Retificação -> rejected in _parse_dioe_entry
                (1102, "Decreto 9002 - 10 de janeiro de 2025", "10/01/2025"),
                # 3. DIOE has Decreto nº 9003 (Republicado) -> rejected
                (1103, "Decreto 9003 - 10 de janeiro de 2025", "10/01/2025"),
                # 4. DIOE has Decreto nº 9004 - Errata -> rejected
                (1104, "Decreto 9004 - 10 de janeiro de 2025", "10/01/2025"),
                # 5. DIOE has multi-act bundle "Decreto nº 9005 e 9006" -> rejected
                (1105, "Decreto 9005 - 10 de janeiro de 2025", "10/01/2025"),
                # 6. CC row with Republicado / Não publicado / Retificado / Errata markers -> fallback to CC
                (
                    1106,
                    "Decreto 9007 (Republicado) - 10 de janeiro de 2025",
                    "10/01/2025",
                ),
                (
                    1107,
                    "Decreto 9008 (Não publicado) - 10 de janeiro de 2025",
                    "10/01/2025",
                ),
                (
                    1108,
                    "Decreto 9009 (Retificado) - 10 de janeiro de 2025",
                    "10/01/2025",
                ),
                (1109, "Decreto 9010 (Errata) - 10 de janeiro de 2025", "10/01/2025"),
                # 7. DIOE same-date duplicate for Decreto 9011 -> fallback to CC (never blindly overwrite!)
                (1110, "Decreto 9011 - 10 de janeiro de 2025", "10/01/2025"),
                # 8. CC same-date duplicate for Decreto 9012 -> NEITHER attaches
                (1111, "Decreto 9012 - 10 de janeiro de 2025", "10/01/2025"),
                (
                    1112,
                    "Decreto 9012 (Complementar) - 10 de janeiro de 2025",
                    "10/01/2025",
                ),
                # 9. DIOE cross-date collision for Decreto 9013 (on 01-10 and 01-11); CC row on 01-12 -> num fallback rejected!
                (1113, "Decreto 9013 - 12 de janeiro de 2025", "12/01/2025"),
                # 10. CC cross-date collision for Decreto 9014 (01-11 and 01-12) with DIOE only on 01-10 -> neither attaches via num fallback!
                (1114, "Decreto 9014 - 11 de janeiro de 2025", "11/01/2025"),
                (1115, "Decreto 9014 - 12 de janeiro de 2025", "12/01/2025"),
                # 11. Unique cross-date fallback (CC on 01-12, single DIOE entry on 01-11) -> attaches!
                (1116, "Decreto 9015 - 12 de janeiro de 2025", "12/01/2025"),
            ]
        )

        def _dec_mat(titulo: str, proto: int) -> dict:
            return self._make_dioe_materia(
                titulo,
                proto,
                cat_id=18555,
                cat_nome="Atos do Chefe do Poder Executivo",
                cat_completo="Atos do Chefe do Poder Executivo",
                cliente_fantasia="CASACIVIL",
            )

        materias_10 = [
            _dec_mat("Decreto nº 9001", 60001),
            _dec_mat("Decreto nº 9002 - Retificação", 60002),
            _dec_mat("Decreto nº 9003 (Republicado)", 60003),
            _dec_mat("Decreto nº 9004 - Errata", 60004),
            _dec_mat("Decreto nº 9005 e 9006", 60005),
            _dec_mat("Decreto nº 9007", 60007),
            _dec_mat("Decreto nº 9008", 60008),
            _dec_mat("Decreto nº 9009", 60009),
            _dec_mat("Decreto nº 9010", 60010),
            # Same-date DIOE collision for 9011
            _dec_mat("Decreto nº 9011", 60011),
            _dec_mat("Decreto nº 9011", 60012),
            _dec_mat("Decreto nº 9012", 60013),
            _dec_mat("Decreto nº 9013", 60014),
            _dec_mat("Decreto nº 9014", 60015),
        ]
        materias_11 = [
            _dec_mat("Decreto nº 9013", 60114),
            _dec_mat("Decreto nº 9015", 60115),
        ]

        async def route(url: str, **kwargs):
            if "legislacao.pr.gov.br" in url:
                return make_mock_response(cc_html)
            if "edicoes?data=2025-01-10" in url:
                return make_mock_json_response([{"id": 15510}])
            if "edicoes?data=2025-01-11" in url:
                return make_mock_json_response([{"id": 15511}])
            if "edicoes?data=2025-01-12" in url:
                return make_mock_json_response([])
            if url.endswith("/edicoes/15510/materias"):
                return make_mock_json_response(materias_10)
            if url.endswith("/edicoes/15511/materias"):
                return make_mock_json_response(materias_11)
            raise AssertionError(f"Unexpected URL: {url}")

        scraper.http.request = AsyncMock(side_effect=route)
        refs = {
            ref["id"]: ref
            async for ref in scraper.list_type(2025, "Decreto", TYPES["Decreto"])
        }
        assert len(refs) == 16
        # Clean 1-to-1 same-date match and unique num-fallback match attach cleanly
        assert (refs["1101"]["_dioe_eid"], refs["1101"]["_dioe_proto"]) == (
            "15510",
            "60001",
        )
        assert (refs["1116"]["_dioe_eid"], refs["1116"]["_dioe_proto"]) == (
            "15511",
            "60115",
        )
        # Every retificação, republicação, errata, multi-act, CC marker, and collision falls back to Casa Civil
        for cod in (
            "1102",
            "1103",
            "1104",
            "1105",
            "1106",
            "1107",
            "1108",
            "1109",
            "1110",
            "1111",
            "1112",
            "1113",
            "1114",
            "1115",
        ):
            assert "_dioe_eid" not in refs[cod], f"codAto {cod} should not attach DIOE"
            assert "_dioe_proto" not in refs[cod], (
                f"codAto {cod} should not attach DIOE"
            )

    async def test_fetch_dioe_html_resolves_relative_images_against_dioe_url(self):
        scraper = _make_scraper()
        dioe_html = (
            "<!DOCTYPE html><html><body><h1>DECRETO Nº 8488</h1>"
            "<p>Art. 1º Fica regulamentada a atuação administrativa estadual no âmbito do Paraná com anexo ilustrativo.</p>"
            '<p><img src="/imagens/anexo.png" alt="Anexo"/></p>'
            "</body></html>"
        )
        ref = {
            **TestFetch.REF,
            "type": "Decreto",
            "title": "Decreto 8488 - 10 de janeiro de 2025",
            "_dioe_eid": "15494",
            "_dioe_proto": "24972025",
        }
        requested_urls: list[str] = []

        async def route(url: str, **_kwargs):
            requested_urls.append(url)
            if url.endswith("/materias/24972025"):
                return make_mock_json_response({"Texto": dioe_html})
            raise HttpError(url, 404, "Not Found")

        scraper.http.request = AsyncMock(side_effect=route)
        doc = await scraper.fetch(dict(ref))
        assert doc.document_url == ref["document_url"]
        assert "https://api.dioe.pr.gov.br/imagens/anexo.png" in requested_urls
        assert not any("legislacao.pr.gov.br" in u for u in requested_urls)

    async def test_search_refs_filtered_cc_hit_does_not_suppress_matching_alep_hit(
        self,
    ):
        scraper = _make_scraper()
        cc_html = TestSearchRefsPagination._make_paginated_search_html(
            [22285], page=1, total_pages=1, total_records=1
        )
        alep_items = [
            {
                "codigo": 63009,
                "numero": 22285,
                "ano": 2024,
                "codigoTipoNormaLegal": 1,
                "ementa": "Dispõe sobre biodiversidade estadual.",
                "data": "2024-01-01",
            }
        ]

        async def route(url: str, **_kwargs):
            if "assembleia.pr.leg.br" in url:
                return make_mock_json_response({"sucesso": True, "lista": alep_items})
            return make_mock_response(cc_html)

        scraper.http.request = AsyncMock(side_effect=route)
        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2024, type="Lei", text="biodiversidade"),
                strict_native=True,
            )
        ]
        assert len(refs) == 1
        assert refs[0]["_alep_codigo"] == "63009"
        assert "assembleia.pr.leg.br" in refs[0]["document_url"]
