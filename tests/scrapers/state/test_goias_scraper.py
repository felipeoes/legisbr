"Parser and metadata regression tests for goias_scraper."

from __future__ import annotations

import re
from unittest.mock import AsyncMock

import pytest
from bs4 import BeautifulSoup
from conftest import make_mock_json_response, make_scraper
from parser_assertions import (
    ScraperClassTests,
    SituationsConstantTests,
    TypesConstantTests,
)

from legisbr.scrapers.states.go import (
    _TYPE_ID_TO_SUFFIX,
    SITUATIONS,
    TYPES,
    LegislaGoias,
    remove_summary_from_markdown,
)


def _make_scraper(**kwargs) -> LegislaGoias:
    """Instantiate LegislaGoias with injected dependencies."""
    return make_scraper(LegislaGoias, **kwargs)


def _make_doc_detail(
    doc_id: int = 1,
    numero: str = "001",
    ano: int = 2020,
    tipo_nome: str = "Lei Ordinária",
    tipo_id: int = 2,
    conteudo: str = "",
    ementa: str = "Ementa da lei",
) -> dict:
    return {
        "id": doc_id,
        "numero": numero,
        "ano": ano,
        "data_legislacao": f"{ano}-01-01",
        "tipo_legislacao": {"nome": tipo_nome, "id": tipo_id},
        "ementa": ementa,
        "estado_legislacao": {"nome": "Vigente"},
        "conteudo": conteudo,
    }


def _make_search_result(
    doc_id: int = 1,
    numero: str = "001",
    ano: int = 2020,
    tipo_nome: str = "Lei Ordinária",
    tipo_id: int = 2,
) -> dict:
    """Make a search result item (as returned by the list API)."""
    return {
        "id": doc_id,
        "numero": numero,
        "ano": ano,
        "tipo_legislacao": {"nome": tipo_nome, "id": tipo_id},
        "estado_legislacao": {"nome": "Vigente"},
    }


class TestTypesConstant(TypesConstantTests):
    TYPES = TYPES
    EXPECTED_COUNT = 10
    REQUIRED_KEYS = {"Lei Ordinária", "Lei Complementar", "Constituição Estadual"}
    REQUIRE_INT_VALUES = False

    def test_each_type_has_id_and_url_suffix(self):
        for name, data in TYPES.items():
            assert "id" in data, f"{name} missing 'id'"
            assert "url_suffix" in data, f"{name} missing 'url_suffix'"

    def test_ids_are_integers(self):
        for name, data in TYPES.items():
            assert isinstance(data["id"], int), f"{name} id is not int"


class TestTypeIdToSuffix:
    def test_maps_all_type_ids(self):
        for name, data in TYPES.items():
            assert data["id"] in _TYPE_ID_TO_SUFFIX, f"{name} id not in mapping"

    def test_correct_suffix_for_lei_ordinaria(self):
        assert _TYPE_ID_TO_SUFFIX[2] == "lei"

    def test_correct_suffix_for_constituicao(self):
        assert _TYPE_ID_TO_SUFFIX[12] == "constituicao-estadual"


class TestSituationsConstant(SituationsConstantTests):
    SITUATIONS = SITUATIONS
    EXPECTED_TYPE = dict
    EXPECTED_EMPTY = True


class TestClassAttributes(ScraperClassTests):
    SCRAPER_CLS = LegislaGoias
    STATE_NAME = "Goias"

    def test_situations_empty_by_default(self):
        scraper = _make_scraper()
        assert scraper.situations == {}


class TestBuildSearchUrl:
    def test_contains_ano_param(self):
        scraper = _make_scraper()
        url = scraper._build_search_url(2020, 1)
        assert "ano=2020" in url

    def test_contains_page_param(self):
        scraper = _make_scraper()
        url = scraper._build_search_url(2020, 3)
        assert "page=3" in url

    def test_no_tipo_legislacao_by_default(self):
        scraper = _make_scraper()
        url = scraper._build_search_url(2020, 1)
        assert "tipo_legislacao" not in url

    def test_includes_tipo_legislacao_when_provided(self):
        scraper = _make_scraper()
        url = scraper._build_search_url(2020, 1, norm_type_id=2)
        assert "tipo_legislacao=2" in url

    def test_no_shared_state_mutation(self):
        scraper = _make_scraper()
        url1 = scraper._build_search_url(2020, 1, norm_type_id=2)
        url2 = scraper._build_search_url(2019, 2, norm_type_id=7)
        assert "tipo_legislacao=2" in url1
        assert "tipo_legislacao=7" in url2
        assert "ano=2020" in url1
        assert "ano=2019" in url2

    def test_base_url_included(self):
        scraper = _make_scraper()
        url = scraper._build_search_url(2020, 1)
        assert "legisla.casacivil.go.gov.br" in url

    def test_page_starts_at_1_by_default(self):
        scraper = _make_scraper()
        url = scraper._build_search_url(2020)
        assert "page=1" in url


class TestCleanMarkdown:
    def test_removes_javascript_print(self):
        scraper = _make_scraper()
        result = scraper._clean_markdown("text javascript:print() more")
        assert "javascript:print()" not in result

    def test_strips_whitespace(self):
        scraper = _make_scraper()
        result = scraper._clean_markdown("  hello  ")
        assert result == "hello"

    def test_passthrough_clean_text(self):
        scraper = _make_scraper()
        text = "# Lei\n\nConteúdo da lei."
        assert scraper._clean_markdown(text) == text


class TestRemoveSummaryFromMarkdown:
    def test_removes_matching_standalone_paragraph(self):
        summary = "Altera o Decreto nº 10.218 de 2023."
        md = f"# DECRETO\n\n{summary}\n\nO GOVERNADOR decreta:"
        result = remove_summary_from_markdown(md, summary)
        assert summary not in result
        assert "# DECRETO" in result
        assert "O GOVERNADOR decreta:" in result

    def test_noop_when_summary_embedded_in_article(self):
        summary = "Fica aberto crédito suplementar."
        md = "# Portaria\n\nO SECRETÁRIO resolve:\n\nArt. 1º Fica aberto crédito suplementar.\n\nArt. 2º Esta portaria entra em vigor nesta data."
        result = remove_summary_from_markdown(md, summary)
        assert result == md

    def test_noop_when_summary_empty(self):
        md = "# Lei\n\nConteúdo da lei."
        assert remove_summary_from_markdown(md, "") == md

    def test_noop_when_summary_not_found(self):
        md = "# Lei\n\nConteúdo completamente diferente."
        result = remove_summary_from_markdown(md, "Ementa que não existe no texto.")
        assert result == md

    def test_normalizes_extra_whitespace_in_summary(self):
        summary = "Dispõe sobre  a reorganização   administrativa."
        md = "# Lei\n\nDispõe sobre a reorganização administrativa.\n\nArt. 1º ..."
        result = remove_summary_from_markdown(md, summary)
        assert "Dispõe sobre a reorganização administrativa." not in result

    def test_strips_markdown_formatting_chars_from_paragraph(self):
        summary = "Dispõe sobre a reorganização administrativa."
        md = "# Lei\n\n**Dispõe sobre a reorganização administrativa.**\n\nArt. 1º ..."
        result = remove_summary_from_markdown(md, summary)
        assert "Dispõe sobre a reorganização administrativa." not in result

    def test_removes_only_first_occurrence_if_duplicate_paragraphs(self):
        summary = "Ementa da lei."
        md = f"# Lei\n\n{summary}\n\nConteúdo\n\n{summary}"
        result = remove_summary_from_markdown(md, summary)
        assert result.count(summary) == 0


class TestPrepareInlineHtml:
    def test_uses_the_document_with_text_when_two_are_concatenated(self):
        """Lei 17.604/2012: the API prepends an empty HTML shell to the real document."""
        scraper = _make_scraper()
        content = (
            "<!DOCTYPE html><html><head><title>Lei</title></head><body>\n</body></html>"
            "<html><head></head><body><p>Art. 1º Ficam reajustados os valores das"
            " pensões especiais.</p></body></html>"
        )
        clean_html, pdf_link, redirect = scraper._prepare_inline_html(content)
        assert "Ficam reajustados" in clean_html
        assert (pdf_link, redirect) == ("", False)

    @pytest.mark.asyncio
    async def test_unwraps_legacy_layout_table_while_preserving_annex_data_table(self):
        scraper = _make_scraper()
        html = """
        <html><body>
          <table border="0" width="100%">
            <tr><td><img src="../../assets/brasao_goias.gif"/><strong>GOVERNO DO ESTADO DE GOIÁS</strong></td></tr>
            <tr><td>Secretaria de Estado da Casa Civil</td></tr>
          </table>
          <table border="0" width="100%">
            <tbody><tr>
              <td width="6%">&nbsp;</td>
              <td width="94%">
                <p>Dispõe sobre cargos e vencimentos.</p>
                <p>Art. 1º Ficam criados os cargos do Anexo Único.</p>
                <p>Art. 2º Esta Lei entra em vigor na data de sua publicação.</p>
                <table border="1">
                  <tr><th>Cargo</th><th>Vagas</th></tr>
                  <tr><td>Analista</td><td>10</td></tr>
                  <tr><td>Técnico</td><td>20</td></tr>
                </table>
                <p><a href="/api/v1/arquivos/1"><img src="../../assets/winzip.jpg"/></a>
                <a href="/api/v1/arquivos/2">Download do Anexo</a></p>
              </td>
            </tr></tbody>
          </table>
        </body></html>
        """
        clean_html, _, _ = scraper._prepare_inline_html(html)
        soup = BeautifulSoup(clean_html, "lxml")
        tables = soup.find_all("table")
        assert len(tables) == 1
        assert "Analista" in tables[0].get_text()
        assert "winzip.jpg" not in clean_html
        assert "Download do Anexo" not in clean_html
        assert "brasao_goias.gif" not in clean_html

        md = scraper._clean_markdown(
            await scraper.markdown(
                html=clean_html,
                base_url="https://legisla.casacivil.go.gov.br/pesquisa_legislacao/1/lei-1",
            )
        )
        assert not md.lstrip().startswith("|")
        assert "Art. 1º" in md
        assert "Art. 2º" in md
        assert any("Art. 1º" in ln and "Art. 2º" not in ln for ln in md.splitlines())
        assert re.search(r"\|\s*Analista\s*\|\s*10\s*\|", md)

    def test_preserves_epigrafe_inside_header_table(self):
        """Lei 17.928/2012 (id=76): epígrafe sits inside the GOVERNO DO ESTADO DE GOIÁS table."""
        scraper = _make_scraper()
        html = """
        <html><body>
          <table border="0" width="100%"><tr><td>
            <p align="center">
              <img src="/assets/brasao_goias.gif"/>
              <strong>GOVERNO DO ESTADO DE GOIÁS</strong><br/>
              <strong>Secretaria de Estado da Casa Civil</strong><br/>
              <b>LEI Nº 17.928, DE 27 DE DEZEMBRO DE 2012.</b>
            </p>
          </td></tr></table>
          <table border="0" width="100%"><tr><td width="1%">&nbsp;</td><td width="99%">
            <p>Art. 1º Normas suplementares de licitações.</p>
          </td></tr></table>
        </body></html>
        """
        clean_html, _, _ = scraper._prepare_inline_html(html)
        assert "LEI Nº 17.928, DE 27 DE DEZEMBRO DE 2012." in clean_html
        assert "GOVERNO DO ESTADO DE GOIÁS" not in clean_html
        assert "Secretaria de Estado da Casa Civil" not in clean_html

    def test_build_doc_info_decodes_cp1252_c1_bytes_in_summary(self):
        scraper = _make_scraper()
        detail = _make_doc_detail(
            ementa="Disp\u00f5e sobre Goi\u00e1s Previd\u00eancia \x96 GOIASPREV e \x93normas\x94."
        )
        info = scraper._build_doc_info(
            {}, detail, norm_type="Lei Ordinária", situation="Vigente"
        )
        assert "\x96" not in info["summary"]
        assert "\x93" not in info["summary"]
        assert "\x94" not in info["summary"]
        assert "– GOIASPREV" in info["summary"]
        assert "“normas”" in info["summary"]

    @pytest.mark.asyncio
    async def test_fetch_passes_document_url_as_base_url_and_strips_summary(self):
        scraper = _make_scraper()
        detail = _make_doc_detail(
            doc_id=42,
            numero="17.928",
            ano=2012,
            ementa="Disp\u00f5e sobre licita\u00e7\u00f5es \x96 regras gerais.",
            conteudo=(
                '<table border="0"><tr><td>&nbsp;</td><td>'
                "<p>Dispõe sobre licita\xadções – regras gerais.</p>"
                "<p>Art. 1º Esta Lei estabelece normas suplementares de licitações e contratos "
                "no âmbito da administração pública estadual direta e indireta.</p>"
                "</td></tr></table>"
            ),
        )
        scraper.http.request = AsyncMock(return_value=make_mock_json_response(detail))
        captured_base_urls: list[str | None] = []
        orig_markdown = scraper.markdown

        async def spy_markdown(*, html: str, base_url: str | None = None) -> str:
            captured_base_urls.append(base_url)
            return await orig_markdown(html=html, base_url=base_url)

        scraper.markdown = spy_markdown  # type: ignore[method-assign]
        doc = await scraper.fetch(
            _make_search_result(doc_id=42, numero="17.928", ano=2012)
        )
        assert doc is not None
        assert captured_base_urls == [
            "https://legisla.casacivil.go.gov.br/pesquisa_legislacao/42/lei-17.928"
        ]
        assert "– regras gerais." in doc.summary
        assert "regras gerais" not in doc.text_markdown
        assert "Art. 1º" in doc.text_markdown


class TestGoiasRegressions:
    @pytest.mark.asyncio
    async def test_list_documents_handles_nulls_and_populates_summary_and_situation(
        self,
    ):
        from legisbr.core.scraper import DEFAULT_VALID_SITUATION

        scraper = _make_scraper()
        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response(
                {"total_resultados": 0, "resultados": None}
            )
        )
        assert [r async for r in scraper.list_documents(2020)] == []

        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response(
                {
                    "total_resultados": 2,
                    "resultados": [
                        {
                            "id": 10,
                            "numero": "10",
                            "ano": 2020,
                            "tipo_legislacao": None,
                            "ementa": "Dispõe sobre A.",
                            "estado_legislacao": {"nome": "Revogada"},
                        },
                        {
                            "id": 11,
                            "numero": "11",
                            "ano": 2020,
                            "tipo_legislacao": {"id": 2, "nome": "Lei Ordinária"},
                            "ementa": None,
                            "estado_legislacao": None,
                        },
                    ],
                }
            )
        )
        refs = [r async for r in scraper.list_documents(2020)]
        assert len(refs) == 2
        assert refs[0]["summary"] == "Dispõe sobre A."
        assert refs[0]["situation"] == "Revogada"
        assert refs[1]["summary"] == ""
        assert refs[1]["situation"] == DEFAULT_VALID_SITUATION

    @pytest.mark.asyncio
    async def test_fetch_defaults_missing_situation_and_process_pdf_link_raises_on_blank(
        self,
    ):
        from legisbr.core.scraper import DEFAULT_VALID_SITUATION

        scraper = _make_scraper()
        detail = _make_doc_detail(
            doc_id=55,
            conteudo="<p>Art. 1º Esta Lei estabelece normas gerais de administração pública estadual.</p>",
        )
        detail["estado_legislacao"] = None
        scraper.http.request = AsyncMock(return_value=make_mock_json_response(detail))
        search_row = _make_search_result(doc_id=55)
        search_row["estado_legislacao"] = None
        search_row["tipo_legislacao"] = None
        doc = await scraper.fetch(search_row)
        assert doc is not None
        assert doc.situation == DEFAULT_VALID_SITUATION

        with pytest.raises(ValueError, match="Missing PDF link"):
            await scraper._process_pdf_link("   ", 55, {"year": 2020, "title": "Lei 1"})

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "bad_payload",
        [
            {"erro": "rate limit"},
            {"resultados": None},
            {"resultados": "invalid"},
            ["not-a-dict"],
        ],
    )
    async def test_fetch_search_page_rejects_malformed_json(self, bad_payload):
        scraper = _make_scraper()
        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response(bad_payload)
        )
        with pytest.raises(ValueError, match="Malformed Goiás listing response"):
            await scraper._fetch_search_page(2020, 2)

    @pytest.mark.asyncio
    async def test_explicit_none_ano_and_numero_fall_back_cleanly(self):
        scraper = _make_scraper()
        detail = _make_doc_detail(doc_id=77, numero="001", ano=2020)
        detail["numero"] = None
        detail["ano"] = None
        detail["data_legislacao"] = None
        info = scraper._build_doc_info(
            {"id": 77, "numero": "999", "ano": 2021},
            detail,
            norm_type="Lei Ordinária",
            situation="Vigente",
        )
        assert info["norm_number"] == "999"
        assert info["year"] == 2021
        assert info["date"] == ""
        assert info["title"] == "Lei Ordinária 999 de 2021"
        assert "None" not in info["title"]

        # When both detail and search row have explicit None numero/ano, fall back to listing year and empty string.
        info_both_none = scraper._build_doc_info(
            {"id": 78, "numero": None, "ano": None, "year": 2022},
            {**detail, "id": 78},
            norm_type="Lei Ordinária",
            situation="Vigente",
        )
        assert info_both_none["norm_number"] == ""
        assert info_both_none["year"] == 2022
        assert "None" not in info_both_none["title"]

        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response(
                {
                    "total_resultados": 1,
                    "resultados": [
                        {
                            "id": 79,
                            "numero": None,
                            "ano": None,
                            "tipo_legislacao": {"id": 2, "nome": "Lei Ordinária"},
                            "ementa": "Ementa teste.",
                            "estado_legislacao": None,
                        }
                    ],
                }
            )
        )
        refs = [r async for r in scraper.list_documents(2023)]
        assert len(refs) == 1
        assert refs[0]["year"] == 2023
        assert "None" not in refs[0]["title"]
        assert "None" not in refs[0]["document_url"]
        assert refs[0]["title"] == "Lei Ordinária de 2023"
