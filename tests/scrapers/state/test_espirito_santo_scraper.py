"Parser and metadata regression tests for espirito_santo_scraper."

from __future__ import annotations

import re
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
from legisbr.scrapers.states.es import (
    _AUTH_FOOTER_RE,
    _DISCLAIMER_RE,
    INVALID_SITUATIONS,
    SITUATIONS,
    TYPES,
    VALID_SITUATIONS,
    ESAlesScraper,
    _clean_markdown,
    _strip_decorative_crest_images,
)

_DIGITAL_SIGNATURE_RE = _AUTH_FOOTER_RE
_AUTHENTICATION_WATERMARK_RE = re.compile(
    "P[ÁáAa]GINA\\s+\\d+\\s*/\\s*\\d+\\s+PARA\\s+VERIFICAR\\s+A\\s+AUTENTICIDADE\\s+DESTE\\s+DOCUMENTO.*?(?:https?://\\S+)",
    re.IGNORECASE | re.DOTALL,
)


def _make_scraper(**kwargs) -> ESAlesScraper:
    """Instantiate ESAlesScraper with injected dependencies."""
    return make_scraper(ESAlesScraper, **kwargs)


def _make_listing_html(items: int = 2, has_next: bool = True) -> bytes:
    """Build a minimal year-only listing page with `items` document rows."""
    item_html = ""
    for i in range(1, items + 1):
        item_html += f'\n        <div class="kt-widget5__item">\n          <a class="kt-widget5__title">Lei Ordinária\n{i:03d}/2010</a>\n          <a class="kt-widget5__desc">Ementa {i}</a>\n          <div class="kt-widget5__info">\n            <span class="kt-font-info">01/01/2010</span>\n            <span class="kt-font-info">Em Vigor</span>\n          </div>\n          <div class="kt-widget5__info">\n            <span class="kt-font-info">Governador</span>\n          </div>\n          <a class="btn btn-sm btn-label-info btn-pill d-block" href="/pdf/lei{i}.pdf">Texto</a>\n        </div>'
    vs = '<input type="hidden" id="__VIEWSTATE" name="__VIEWSTATE" value="vs_val" />'
    ev = '<input type="hidden" id="__EVENTVALIDATION" name="__EVENTVALIDATION" value="ev_val" />'
    if has_next:
        next_btn = '<a id="ContentPlaceHolder1_lbNext" href="#">Próxima</a>'
    else:
        next_btn = '<a id="ContentPlaceHolder1_lbNext" class="aspNetDisabled" href="#">Próxima</a>'
    return f'<html><body>\n        {vs}\n        {ev}\n        <div class="kt-portlet__body">\n            {item_html}\n        </div>\n        {next_btn}\n    </body></html>'.encode()


class TestTypesConstant(TypesConstantTests):
    TYPES = TYPES
    EXPECTED_COUNT = 15
    REQUIRED_KEYS = {
        "Lei Ordinária",
        "Lei Complementar",
        "Decreto Executivo",
        "Constituição Estadual",
        "Decreto-R",
        "Decreto-S",
    }
    REQUIRE_INT_VALUES = False

    def test_lei_ordinaria_id(self):
        assert TYPES["Lei Ordinária"] == 3

    def test_lei_complementar_id(self):
        assert TYPES["Lei Complementar"] == 4

    def test_capabilities_declare_full_native_search(self):
        assert ESAlesScraper.capabilities == SearchCapabilities(
            native_year=True,
            native_type=True,
            native_number=True,
            native_situation=True,
            native_text=True,
        )


class TestSituationsConstant(SituationsConstantTests):
    SITUATIONS = SITUATIONS
    EXPECTED_TYPE = dict
    EXPECTED_EMPTY = False

    def test_valid_situations_has_em_vigor(self):
        assert "Em Vigor" in VALID_SITUATIONS

    def test_invalid_situations_has_revogada(self):
        assert "Revogada" in INVALID_SITUATIONS

    def test_situations_merges_valid_and_invalid(self):
        assert "Em Vigor" in SITUATIONS
        assert "Revogada" in SITUATIONS

    def test_situations_count(self):
        assert len(SITUATIONS) == len(VALID_SITUATIONS) + len(INVALID_SITUATIONS)


class TestClassAttributes(ScraperClassTests):
    SCRAPER_CLS = ESAlesScraper
    STATE_NAME = "Espirito Santo"

    def test_situations_populated_in_instance(self):
        scraper = _make_scraper()
        assert scraper.situations == SITUATIONS


class TestFormatSearchUrl:
    def test_url_contains_year(self):
        scraper = _make_scraper()
        url = scraper._format_search_url(2010)
        assert "ano=2010" in url

    def test_url_starts_with_base_url(self):
        scraper = _make_scraper()
        url = scraper._format_search_url(2010)
        assert url.startswith(scraper.base_url)

    def test_url_contains_interno(self):
        scraper = _make_scraper()
        url = scraper._format_search_url(2010)
        assert "interno=1" in url

    def test_url_has_no_tipo_or_situacao(self):
        scraper = _make_scraper()
        url = scraper._format_search_url(2010)
        assert "tipo=" not in url
        assert "situacao=" not in url


class TestParseDocsFromSoup:
    def test_happy_path_returns_correct_fields(self):
        scraper = _make_scraper()
        soup = BeautifulSoup(_make_listing_html(2), "lxml")
        docs = scraper._parse_docs_from_soup(soup)
        assert len(docs) == 2
        assert "norm_type" in docs[0]
        assert "situation" in docs[0]
        assert "date" in docs[0]
        assert "authors" in docs[0]
        assert "title" in docs[0]
        assert "doc_link" in docs[0]

    def test_norm_type_extracted_from_title_first_line(self):
        scraper = _make_scraper()
        soup = BeautifulSoup(_make_listing_html(1), "lxml")
        docs = scraper._parse_docs_from_soup(soup)
        assert docs[0]["norm_type"] == "Lei Ordinária"

    def test_situation_extracted_from_second_info_span(self):
        scraper = _make_scraper()
        soup = BeautifulSoup(_make_listing_html(1), "lxml")
        docs = scraper._parse_docs_from_soup(soup)
        assert docs[0]["situation"] == "Em Vigor"

    def test_date_extracted_from_first_info_span(self):
        scraper = _make_scraper()
        soup = BeautifulSoup(_make_listing_html(1), "lxml")
        docs = scraper._parse_docs_from_soup(soup)
        assert docs[0]["date"] == "01/01/2010"

    def test_empty_container_returns_empty_list(self):
        scraper = _make_scraper()
        html = b"<html><body><div class='kt-portlet__body'></div></body></html>"
        soup = BeautifulSoup(html, "lxml")
        docs = scraper._parse_docs_from_soup(soup)
        assert docs == []

    def test_missing_container_returns_empty_list(self):
        scraper = _make_scraper()
        soup = BeautifulSoup(b"<html><body></body></html>", "lxml")
        docs = scraper._parse_docs_from_soup(soup)
        assert docs == []

    def test_diary_and_non_pdf_digital_links_are_skipped_while_listing(self):
        scraper = _make_scraper()
        html = (
            _make_listing_html(3)
            .replace(b"/pdf/lei1.pdf", b"/DiariosPDF/2010/diario.pdf")
            .replace(b"/pdf/lei2.pdf", b"/Processo2/Digital.aspx?arquivo=lei.doc")
        )
        docs = scraper._parse_docs_from_soup(BeautifulSoup(html, "lxml"))
        assert [doc["doc_link"] for doc in docs] == ["/pdf/lei3.pdf"]

    def test_process_link_is_skipped(self):
        scraper = _make_scraper()
        html = b'<html><body>\n            <div class="kt-portlet__body">\n              <div class="kt-widget5__item">\n                <a class="kt-widget5__title">Lei Ordinaria\n001/2010</a>\n                <a class="kt-widget5__desc">Ementa</a>\n                <div class="kt-widget5__info">\n                  <span class="kt-font-info">01/01/2010</span>\n                  <span class="kt-font-info">Em Vigor</span>\n                </div>\n                <div class="kt-widget5__info"><span class="kt-font-info">Gov</span></div>\n                <a class="btn btn-sm btn-label-info btn-pill d-block" href="/processo.aspx?id=1">Process</a>\n              </div>\n            </div>\n        </body></html>'
        soup = BeautifulSoup(html, "lxml")
        docs = scraper._parse_docs_from_soup(soup)
        assert docs == []

    def test_docx_link_is_skipped(self):
        scraper = _make_scraper()
        html = b'<html><body>\n            <div class="kt-portlet__body">\n              <div class="kt-widget5__item">\n                <a class="kt-widget5__title">Lei Ordinaria\n001/2010</a>\n                <a class="kt-widget5__desc">Ementa</a>\n                <div class="kt-widget5__info">\n                  <span class="kt-font-info">01/01/2010</span>\n                  <span class="kt-font-info">Em Vigor</span>\n                </div>\n                <div class="kt-widget5__info"><span class="kt-font-info">Gov</span></div>\n                <a class="btn btn-sm btn-label-info btn-pill d-block" href="/doc.docx">Doc</a>\n              </div>\n            </div>\n        </body></html>'
        soup = BeautifulSoup(html, "lxml")
        docs = scraper._parse_docs_from_soup(soup)
        assert docs == []

    def test_no_btn_link_is_skipped(self):
        scraper = _make_scraper()
        html = b'<html><body>\n            <div class="kt-portlet__body">\n              <div class="kt-widget5__item">\n                <a class="kt-widget5__title">Lei Ordinaria\n001/2010</a>\n                <a class="kt-widget5__desc">Ementa</a>\n                <div class="kt-widget5__info">\n                  <span class="kt-font-info">01/01/2010</span>\n                  <span class="kt-font-info">Em Vigor</span>\n                </div>\n                <div class="kt-widget5__info"><span class="kt-font-info">Gov</span></div>\n              </div>\n            </div>\n        </body></html>'
        soup = BeautifulSoup(html, "lxml")
        docs = scraper._parse_docs_from_soup(soup)
        assert docs == []


class TestHasNextPage:
    def test_returns_true_when_lbnext_active(self):
        scraper = _make_scraper()
        html = b'<html><body><a id="ContentPlaceHolder1_lbNext" href="#">Next</a></body></html>'
        soup = BeautifulSoup(html, "lxml")
        assert scraper._has_next_page(soup) is True

    def test_returns_false_when_lbnext_disabled(self):
        scraper = _make_scraper()
        html = b'<html><body><a id="ContentPlaceHolder1_lbNext" class="aspNetDisabled" href="#">Next</a></body></html>'
        soup = BeautifulSoup(html, "lxml")
        assert scraper._has_next_page(soup) is False

    def test_returns_false_when_lbnext_absent(self):
        scraper = _make_scraper()
        soup = BeautifulSoup(b"<html><body></body></html>", "lxml")
        assert scraper._has_next_page(soup) is False


class TestCleanMarkdown:
    _AUTH_FOOTER = "Autenticar documento em https://www3.al.es.gov.br/autenticidade\ncom o identificador 3400340032003000300034003A00540052004100, Documento assinado\ndigitalmente conforme MP n° 2.200-2/2001, que institui a Infra-estrutura de Chaves Públicas Brasileira\n- ICP-Brasil."

    def test_clean_text_unchanged(self):
        text = "# Lei\n\nTexto da lei normal.\n\nPalavras legais."
        assert _clean_markdown(text) == text.strip()

    def test_summary_stripped_when_at_start(self):
        summary = "NOMEAR JOAO SILVA PARA O CARGO"
        text = summary + "\n\nPalácioDomingos."
        result = _clean_markdown(text, summary)
        assert not result.upper().startswith(summary.upper())
        assert "Paláci" in result

    def test_summary_not_stripped_when_far_from_start(self):
        summary = "NOMEAR JOAO SILVA"
        text = "A" * 400 + summary + "\n\nTexto final."
        result = _clean_markdown(text, summary)
        assert summary in result

    def test_long_summary_excerpt_inside_body_is_not_stripped(self):
        summary = "NOMEAR, NA FORMA DO ARTIGO 12, INCISO II, DA LEI COMPLEMENTAR Nº 46, DE 31 DE JANEIRO DE 1994, CAROLINE QUEIROZ DOS SANTOS, PARA EXERCER O CARGO EM COMISSÃO DE TÉCNICO SÊNIOR DE GABINETE DE REPRESENTAÇÃO PARLAMENTAR - II, NO GABINETE DO(A) DEPUTADO(A) HUDSON LEAL, POR SOLICITAÇÃO DO(A) PRÓPRIO DEPUTADO(A)."
        result = _clean_markdown(self._PAGE1_CONTENT, summary)
        assert result == self._PAGE1_CONTENT

    def test_empty_summary_does_nothing(self):
        text = "# Lei\n\nTexto."
        assert _clean_markdown(text, "") == text.strip()

    _PAGE1_CONTENT = "ATO Nº\n\nA MESA DIRETORA DA ASSEMBLEIA LEGISLATIVA DO ESTADO DO ESPÍRITO SANTO,\nlegais, e considerando o previsto no Processo nº\nusando de suas atribuições\n000028031/2025, resolve:\n\nNOMEAR, na forma do artigo 12, inciso II, da Lei Complementar nº 46, de 31 de janeiro\nde 1994, CAROLINE QUEIROZ DOS SANTOS, para exercer o cargo em comissão de TÉCNICO\nSÊNIOR DE GABINETE DE REPRESENTAÇÃO PARLAMENTAR -\nII, no gabinete do(a)\nDeputado(a) HUDSON LEAL, por solicitação do(a) próprio Deputado(a).\n\nPalácio Domingos Martins,\n\nMARCELO SANTOS\nPresidente"
    _MANIFESTO_BLOCK = "MANIFESTO DE\nASSINATURAS\n\n\n\nAssinado digitalmente por:\nALEXANDRE MARCELO COUTINHO SANTOS\nCPF: ***.507.277-**\nCertificado emitido por AC SyngularID Multipla\nData: 09/12/2025 19:07:20 -03:00"

    def test_single_block_manifesto_stripped(self):
        """Content and signature manifesto in a single block."""
        raw = self._PAGE1_CONTENT + "\n\n\n" + self._MANIFESTO_BLOCK
        result = _clean_markdown(raw)
        assert result == self._PAGE1_CONTENT

    def test_manifesto_content_not_in_output(self):
        """MANIFESTO DE ASSINATURAS and digital signature must not appear."""
        raw = self._PAGE1_CONTENT + "\n\n\n" + self._MANIFESTO_BLOCK
        result = _clean_markdown(raw)
        assert "MANIFESTO" not in result
        assert "ASSINATURAS" not in result
        assert "Assinado digitalmente" not in result

    def test_multi_section_content_preserved(self):
        """Legal text that spans multiple sections must be fully preserved."""
        page2_text = "Art. 3º As disposições anteriores aplicam-se subsidiariamente.\n\nArt. 4º Esta Lei entra em vigor na data de sua publicação."
        raw = (
            self._PAGE1_CONTENT + "\n\n" + page2_text + "\n\n\n" + self._MANIFESTO_BLOCK
        )
        result = _clean_markdown(raw)
        assert self._PAGE1_CONTENT in result
        assert page2_text in result
        assert "MANIFESTO" not in result

    def test_auth_footer_removed_from_single_page(self):
        text = (
            "RESOLUÇÃO Nº 1\n\nArt. 1º Fica concedida a medalha.\n\nMARCELO SANTOS\nPresidente\n\n"
            + self._AUTH_FOOTER
        )
        result = _clean_markdown(text)
        assert (
            result
            == "RESOLUÇÃO Nº 1\n\nArt. 1º Fica concedida a medalha.\n\nMARCELO SANTOS\nPresidente"
        )

    def test_auth_footer_and_page_number_removed_from_single_page(self):
        text = "Art. 1º Texto principal.\n\n" + self._AUTH_FOOTER + "\n\nPágina 1"
        result = _clean_markdown(text)
        assert result == "Art. 1º Texto principal."
        assert "Página 1" not in result

    def test_auth_footer_split_across_lines_removed(self):
        raw = "Art. 1º Texto da primeira página.\n\nAutenticar documento em https://www3.al.es.gov.br/autenticidade\ncom o identificador 3400340032003000300034003A00540052004100, Documento assinado\ndigitalmente conforme MP n° 2.200-2/2001, que institui a Infra-estrutura de Chaves Públicas Brasileira\n- ICP-Brasil.\n\nArt. 2º Texto da segunda página."
        result = _clean_markdown(raw)
        assert (
            result
            == "Art. 1º Texto da primeira página.\n\nArt. 2º Texto da segunda página."
        )

    def test_multi_section_content_preserved_when_auth_footer_repeats(self):
        page2 = "Art. 2º Esta Resolução entra em vigor na data de sua publicação."
        raw = (
            self._PAGE1_CONTENT
            + "\n\n"
            + self._AUTH_FOOTER
            + "\n\n"
            + page2
            + "\n\n"
            + self._AUTH_FOOTER
            + "\n\nPágina 2"
        )
        result = _clean_markdown(raw)
        assert self._PAGE1_CONTENT in result
        assert page2 in result
        assert "Autenticar documento em" not in result
        assert "ICP-Brasil" not in result
        assert "Página 2" not in result

    def test_html_disclaimer_removed(self):
        text = "Lei nº 1\n\nArt. 1º Texto da lei.\n\nEste texto não substitui o publicado no D.P.L. de 11/09/2025."
        result = _clean_markdown(text)
        assert result == "Lei nº 1\n\nArt. 1º Texto da lei."

    def test_html_disclaimer_removed_with_line_breaks_and_do_variant(self):
        text = "Lei nº 2\n\nArt. 1º Texto da lei.\n\nEste texto não substitui\no publicado no D.O. de 30/12/2025."
        result = _clean_markdown(text)
        assert result == "Lei nº 2\n\nArt. 1º Texto da lei."

    def test_inline_pagina_reference_is_preserved(self):
        text = "Art. 1º Consulte a Página 12 do Anexo I para detalhes."
        assert _clean_markdown(text) == text

    def test_inline_disclaimer_like_phrase_is_preserved(self):
        text = "O parecer registra a frase Este texto não substitui o publicado no D.O. de 30/12/2025. apenas como exemplo."
        assert _clean_markdown(text) == text

    def test_autenticidade_reference_outside_footer_is_preserved(self):
        text = "Art. 1º O sistema de autenticidade deverá permanecer disponível durante o horário de expediente."
        assert _clean_markdown(text) == text

    def test_watermark_regex_preserves_short_lines_with_spaces(self):
        """Lines with spaces/punctuation are NOT matched by \\w{0,2}, so they survive."""
        text = "# Lei\n\n" + "\n ".join(
            [
                "de",
                "em",
                "a",
                "o",
                "e",
                "da",
                "do",
                "na",
                "no",
                "as",
                "os",
                "um",
                "ao",
                "se",
                "ou",
                "por",
            ]
        )
        result = _clean_markdown(text)
        assert "de" in result
        assert "em" in result

    def test_digital_signature_footer_removed(self):
        """Full digital-signature authentication footer must be stripped."""
        footer = "\n\nAutenticar documento em https://www3.al.es.gov.br/autenticidade\ncom o identificador 3B0C9DBA75CAA64874C318, Documento assinado\ndigitalmente conforme MP n° 2.200-2/2001, que institui a Infra-estrutura de Chaves Públicas Brasileira\n- ICP-Brasil."
        text = "# Lei\n\nTexto da lei." + footer
        result = _clean_markdown(text)
        assert "Autenticar documento" not in result
        assert "Texto da lei." in result

    def test_duplicated_digital_signature_removed(self):
        """Duplicated-line variant of the footer must also be stripped."""
        footer = "\n\nAutenticar documento em https://www3.al.es.gov.br/autenticidade\ncom o identificador ABC123, Documento assinado\ndigitalmente conforme MP n° 2.200-2/2001, que institui a Infra-estrutura de Chaves Públicas Brasileira\n- ICP-Brasil.\n\nAutenticar documento em https://www3.al.es.gov.br/autenticidade\ncom o identificador ABC123, Documento assinado\ndigitalmente conforme MP n° 2.200-2/2001, que institui a Infra-estrutura de Chaves Públicas Brasileira\n- ICP-Brasil."
        text = "Conteúdo da norma." + footer
        result = _clean_markdown(text)
        assert "Autenticar documento" not in result
        assert "Conteúdo da norma." in result

    def test_content_before_footer_preserved(self):
        """Legitimate text before the footer must be kept intact."""
        body = "Art. 1º - Fica criado o Fundo Estadual.\n\nArt. 2º - Esta lei entra em vigor."
        footer = "\n\nAutenticar documento em https://www3.al.es.gov.br/autenticidade\ncom o identificador 1A2B3C, Documento assinado\ndigitalmente conforme MP n° 2.200-2/2001, que institui a Infra-estrutura de Chaves Públicas Brasileira\n- ICP-Brasil."
        text = body + footer
        result = _clean_markdown(text)
        assert result == body

    def test_multipage_content_after_footer_preserved(self):
        """Footer on page 1 must not eat pages 2–3 in multi-page PDFs."""
        page1 = "# Page 1\n\nArt. 1º - Texto da primeira página."
        footer = "\n\nAutenticar documento em https://www3.al.es.gov.br/autenticidade\ncom o identificador 3B0C9DBA, Documento assinado\ndigitalmente conforme MP n° 2.200-2/2001, que institui a Infra-estrutura de Chaves Públicas Brasileira\n- ICP-Brasil."
        page2 = "\n\n# Page 2\n\nArt. 2º - Texto da segunda página."
        page3 = "\n\n# Page 3\n\nArt. 3º - Texto da terceira página."
        text = page1 + footer + page2 + page3
        result = _clean_markdown(text)
        assert "Autenticar documento" not in result
        assert "Page 1" in result
        assert "Page 2" in result
        assert "Page 3" in result
        assert "segunda página" in result
        assert "terceira página" in result

    def test_digital_signature_regex_matches_real_pattern(self):
        footer = "Autenticar documento em https://www3.al.es.gov.br/autenticidade\ncom o identificador 3B0C, Documento assinado\ndigitalmente conforme MP n° 2.200-2/2001, que institui a Infra-estrutura de Chaves Públicas Brasileira\n- ICP-Brasil."
        assert _DIGITAL_SIGNATURE_RE.search(footer) is not None

    def test_disclaimer_do_removed(self):
        """D.O. variant of the disclaimer is stripped, body preserved."""
        text = "# Lei\n\nTexto da lei.\n\nEste texto não substitui o publicado no D.O. de 26/11/2025."
        result = _clean_markdown(text)
        assert "Este texto" not in result
        assert "Texto da lei." in result

    def test_disclaimer_dpl_removed(self):
        """D.P.L. variant of the disclaimer is stripped."""
        text = "Art. 1º - Conteúdo.\n\nEste texto não substitui o publicado no D.P.L. de 05/03/2024."
        result = _clean_markdown(text)
        assert "Este texto" not in result
        assert "Conteúdo." in result

    def test_disclaimer_with_linebreaks_removed(self):
        """Line breaks in the middle of the phrase are still matched."""
        text = "Corpo.\n\nEste texto\nnão substitui o\npublicado no D.O. de 26/11/2025."
        result = _clean_markdown(text)
        assert "Este texto" not in result
        assert "Corpo." in result

    def test_disclaimer_preserves_content_after(self):
        """ANEXO content after a \\n\\n boundary is kept."""
        text = "Art. 1º - Texto.\n\nEste texto não substitui o publicado no D.P.L. de 01/06/2023.\n\nANEXO\n\nTabela de valores."
        result = _clean_markdown(text)
        assert "Este texto" not in result
        assert "ANEXO" in result
        assert "Tabela de valores." in result

    def test_disclaimer_regex_matches_single_digit_day(self):
        """Single-digit day like 9/12/2025 is matched."""
        text = "Este texto não substitui o publicado no D.O. de 9/12/2025."
        assert _DISCLAIMER_RE.search(text) is not None

    def test_authentication_watermark_removed(self):
        """The PÁGINA X / Y PARA VERIFICAR watermark must be stripped."""
        text = "# Lei Ordinária\n\nArt. 1º - Texto.\n\nPÁGINA 1 / 3 PARA VERIFICAR A AUTENTICIDADE DESTE DOCUMENTO, ACESSE O ENDEREÇO: https://www3.al.es.gov.br/autenticidade\n\nArt. 2º - Mais texto."
        result = _clean_markdown(text)
        assert "VERIFICAR A AUTENTICIDADE" not in result
        assert "Art. 1º" in result
        assert "Art. 2º" in result

    def test_authentication_watermark_regex_matches(self):
        assert _AUTHENTICATION_WATERMARK_RE.search(
            "PÁGINA 2 / 5 PARA VERIFICAR A AUTENTICIDADE DESTE DOCUMENTO, ACESSE O ENDEREÇO: https://example.gov.br/token123"
        )

    def test_authentication_watermark_regex_case_insensitive(self):
        assert _AUTHENTICATION_WATERMARK_RE.search(
            "pagina 1 / 2 para verificar a autenticidade deste documento, acesse o endereço: https://www3.al.es.gov.br/x"
        )

    def test_strip_summary_preserves_norm_title_before_summary(self):
        summary = "ALTERA O LIMITE ENTRE OS MUNICÍPIOS DE VITÓRIA E DE SERRA."
        text = (
            "LEI Nº 9.972, DE 27 DE DEZEMBRO DE 2012\n\n"
            "*Altera o limite entre os Municípios de Vitória e de Serra.*\n\n"
            "O GOVERNADOR DO ESTADO DO ESPÍRITO SANTO\n\n"
            "**Art. 1º** O limite fica alterado."
        )
        result = _clean_markdown(text, summary, doc_type="Lei Ordinária")
        assert "LEI Nº 9.972, DE 27 DE DEZEMBRO DE 2012" in result
        assert "Altera o limite" not in result
        assert not result.startswith("*")
        assert "**Art. 1º**" in result

    def test_strip_summary_never_strips_ato_administrativo_or_art1(self):
        summary = "ART. 1º SUSPENDER O EXPEDIENTE NA ASSEMBLEIA LEGISLATIVA."
        text = (
            "**ATO Nº 2549 DE 14 DE FEVEREIRO DE 2012.**\n\n"
            "**Art. 1º** Suspender o expediente na Assembleia Legislativa.\n\n"
            "**Art. 2º** Este ato entra em vigor na data de sua publicação."
        )
        result = _clean_markdown(text, summary, doc_type="Ato Administrativo")
        assert "ATO Nº 2549" in result
        assert "Art. 1º" in result
        assert "Art. 2º" in result

    @pytest.mark.parametrize(
        "disclaimer",
        [
            "~~Este texto não substitui\no original public~~ado no Diário Oficial do Estado de 06/12/2012.",
            "(Este texto não substitui o publicado no D.P.L de 20.12.2012)",
            "**(Este Ato não substitui o publicado no D.O.E. 17/05/2012)**",
            "Esta publicação não\nsubstitui a publicação do D.P.L de 26/10/2012.",
            "**Este texto não substitui o\npublicado no DIO de 09/03/2012.**",
            "Este texto não substitui o pu*b*licado no DIO de **16/10/2012.**",
        ],
    )
    def test_broadened_disclaimer_variants_stripped_completely(self, disclaimer):
        text = f"LEI Nº 1\n\nArt. 1º Conteúdo da norma estadual.\n\n{disclaimer}"
        result = _clean_markdown(text)
        assert result == "LEI Nº 1\n\nArt. 1º Conteúdo da norma estadual."


class TestFetchHtmlAndPdf:
    @pytest.mark.asyncio
    async def test_fetch_uppercase_pdf_uses_download_path(self):
        scraper = _make_scraper()
        scraper.download = AsyncMock(
            return_value=(
                "**ATO Nº 1/2012**\n\nArt. 1º Suspender expediente estadual no dia indicado.",
                b"%PDF-1.4",
                ".pdf",
            )
        )
        doc = await scraper.fetch(
            {
                "year": 2012,
                "title": "Ato Administrativo 1/2012",
                "norm_type": "Ato Administrativo",
                "situation": "Em Vigor",
                "summary": "ART. 1º SUSPENDER EXPEDIENTE ESTADUAL NO DIA INDICADO.",
                "doc_link": "/Arquivo/Documents/legislacao/image/AtMe1.PDF",
            }
        )
        assert doc is not None
        scraper.download.assert_awaited_once()
        assert doc.raw == b"%PDF-1.4"
        assert "Art. 1º" in doc.text_markdown

    @pytest.mark.asyncio
    async def test_fetch_html_preserves_raw_bytes_passes_base_url_strips_crest_and_keeps_annex(
        self,
    ):
        scraper = _make_scraper()
        raw_html = (
            b"<html><body>"
            b'<p><img src="brasao.png" width="82" height="99"/></p>'
            b"<p><b>LEI N\xc2\xba 9.972, DE 27 DE DEZEMBRO DE 2012</b></p>"
            b"<p><i>Altera o limite entre os Munic\xc3\xadpios de Vit\xc3\xb3ria e de Serra.</i></p>"
            b"<p>O GOVERNADOR DO ESTADO DO ESP\xc3\x8dRITO SANTO</p>"
            b"<p><b>Art. 1\xc2\xba</b> O limite entre os Munic\xc3\xadpios fica alterado conforme mapa abaixo.</p>"
            b'<p><img src="LEI99722012_arquivos/image002.jpg" width="719" height="496"/></p>'
            b"<p>Este texto n\xc3\xa3o substitui o publicado no DIO de 28/12/2012.</p>"
            b"</body></html>"
        )
        doc_url = "https://www3.al.es.gov.br/Arquivo/Documents/legislacao/html/LEI99722012.html"
        captured_base_urls: list[str | None] = []
        captured_html: list[str] = []
        orig_md = scraper.markdown

        async def spy_markdown(*, html: str, base_url: str | None = None) -> str:
            captured_base_urls.append(base_url)
            captured_html.append(html)
            return await orig_md(html=html, base_url=base_url)

        async def fake_request(url: str, **_kw):
            if url == doc_url:
                return make_mock_response(raw_html)
            # Fake JPEG bytes for the resolved annex image
            return make_mock_response(
                b"\xff\xd8\xff\xe0" + b"\x00" * 150, content_type="image/jpeg"
            )

        scraper.http.request = AsyncMock(side_effect=fake_request)
        scraper.markdown = spy_markdown  # type: ignore[method-assign]
        doc = await scraper.fetch(
            {
                "year": 2012,
                "title": "Lei Ordinária n° 9.972/2012",
                "norm_type": "Lei Ordinária",
                "situation": "Em Vigor",
                "summary": "ALTERA O LIMITE ENTRE OS MUNICÍPIOS DE VITÓRIA E DE SERRA.",
                "doc_link": "/Arquivo/Documents/legislacao/html/LEI99722012.html",
            }
        )
        assert doc is not None
        assert doc.raw == raw_html
        assert captured_base_urls == [doc_url]
        assert "brasao.png" not in captured_html[0]
        assert "LEI99722012_arquivos/image002.jpg" in captured_html[0]
        assert "LEI Nº 9.972, DE 27 DE DEZEMBRO DE 2012" in doc.text_markdown
        assert "Altera o limite entre" not in doc.text_markdown
        assert "não substitui" not in doc.text_markdown
        assert "data:image/jpeg;base64," in doc.text_markdown

    @pytest.mark.asyncio
    async def test_parse_docs_emits_type_and_handles_uppercase_docx_and_missing_href(
        self,
    ):
        scraper = _make_scraper()
        html = (
            b'<html><body><div class="kt-portlet__body">'
            b'<div class="kt-widget5__item">'
            b'<a class="kt-widget5__title">Lei Ordin\xc3\xa1ria\n001/2010</a>'
            b'<a class="btn btn-label-info" href="/doc.DOCX">DOCX</a>'
            b"</div>"
            b'<div class="kt-widget5__item">'
            b'<a class="kt-widget5__title">Lei Ordin\xc3\xa1ria\n002/2010</a>'
            b'<a class="btn btn-label-info">Sem href</a>'
            b"</div>"
            b'<div class="kt-widget5__item">'
            b'<a class="kt-widget5__title">Lei Ordin\xc3\xa1ria\n003/2010</a>'
            b'<a class="btn btn-label-info" href="/pdf/lei3.pdf">PDF</a>'
            b"</div>"
            b"</div></body></html>"
        )
        docs = scraper._parse_docs_from_soup(BeautifulSoup(html, "lxml"))
        assert len(docs) == 1
        assert docs[0]["type"] == "Lei Ordinária"
        assert docs[0]["norm_type"] == "Lei Ordinária"

    @pytest.mark.asyncio
    async def test_list_documents_raises_on_pagination_cycle_and_missing_state_value(
        self,
    ):
        scraper = _make_scraper()
        repeating = make_mock_response(_make_listing_html(2, has_next=True))

        async def route(url: str, **_kwargs):
            if "conteudo.seg.es.gov.br" in url:
                return make_mock_response("", status=404)
            return repeating

        scraper.http.request = AsyncMock(side_effect=route)
        with pytest.raises(ValueError, match="Pagination did not advance"):
            _ = [r async for r in scraper.list_documents(2010)]

        # Missing value attribute on __VIEWSTATE should return None rather than KeyError
        no_val = make_mock_response(
            '<html><body><input id="__VIEWSTATE" /><input id="__EVENTVALIDATION" /></body></html>'
        )
        scraper.http.request = AsyncMock(return_value=no_val)
        _, vs, ev = await scraper._fetch_state_page("https://example.org")
        assert vs is None and ev is None

    @pytest.mark.asyncio
    async def test_fetch_falls_back_to_document_url_and_reads_type(self):
        scraper = _make_scraper()
        url = "https://www3.al.es.gov.br/Arquivo/Documents/legislacao/html/lei1.html"
        scraper.http.request = AsyncMock(
            return_value=make_mock_response(
                "<p>Art. 1º Texto da norma estadual capixaba com conteúdo válido para conversão.</p>"
            )
        )
        doc = await scraper.fetch(
            {
                "year": 2024,
                "title": "Lei Ordinária 1/2024",
                "type": "Lei Ordinária",
                "situation": "Em Vigor",
                "summary": "",
                "document_url": url,
            }
        )
        assert doc is not None
        assert doc.type == "Lei Ordinária"
        assert doc.document_url == url

    def test_strip_decorative_crest_images_ignores_vml_comments_strips_spacers_keeps_annex(
        self,
    ):
        vml_comment = "<!--[if gte vml 1]>" + ("<v:shape/>" * 2500) + "<![endif]-->"
        body_text = "Art. 1º " + (
            "Disposição legal estadual com conteúdo relevante. " * 6
        )
        html = (
            "<html><body>"
            f"{vml_comment}"
            '<p><img src="LEI1_arquivos/image001.jpg" width="82" height="99"/></p>'
            f"<p>{body_text}</p>"
            '<p><img src="LEI1_arquivos/spacer1.gif" width="1" height="1"/></p>'
            '<p><img src="LEI1_arquivos/spacer3.gif" width="3" height="3"/></p>'
            '<p><img src="LEI1_arquivos/diagram.png" width="60" height="60"/></p>'
            '<p><img src="LEI1_arquivos/mapa.jpg" width="400" height="300"/></p>'
            "</body></html>"
        )
        soup = BeautifulSoup(html, "lxml")
        _strip_decorative_crest_images(soup)
        remaining_srcs = [img.get("src") for img in soup.find_all("img")]
        assert "LEI1_arquivos/image001.jpg" not in remaining_srcs
        assert "LEI1_arquivos/spacer1.gif" not in remaining_srcs
        assert "LEI1_arquivos/spacer3.gif" not in remaining_srcs
        assert "LEI1_arquivos/diagram.png" in remaining_srcs
        assert "LEI1_arquivos/mapa.jpg" in remaining_srcs


def _make_conslegis_item(
    num_year: str = "00005914/2025",
    tipo: str = "DECRETO-R",
    descricao: str = "Dispõe sobre organização administrativa estadual.",
    links: list[dict] | None = None,
    publicacao: str = "2025-01-06T00:00:00",
    autoria: str | None = "Governador do Estado",
) -> dict:
    if links is None:
        links = [
            {
                "texto": "Arquivo Original",
                "uriDestino": f"https://conteudo.seg.es.gov.br/APINormas/AtoNormativo/{num_year.split('/')[0]}",
            }
        ]
    return {
        "numeroAnoAtoNormativo": num_year,
        "tipoAtoNormativo": tipo,
        "autoriaAtoNormativo": autoria,
        "publicacao": publicacao,
        "descricao": descricao,
        "links": links,
    }


class TestConslegisHybrid:
    async def test_list_documents_merges_ales_and_conslegis_zero_loss_without_duplicates(
        self,
    ):
        scraper = _make_scraper()
        ales_html = (
            b"<html><body>"
            b'<input type="hidden" id="__VIEWSTATE" value="vs1" />'
            b'<input type="hidden" id="__EVENTVALIDATION" value="ev1" />'
            b'<div class="kt-portlet__body">'
            b'  <div class="kt-widget5__item">'
            b'    <a class="kt-widget5__title">Lei Ordin\xc3\xa1ria\n12.001/2025</a>'
            b'    <a class="kt-widget5__desc">Lei presente na ALES.</a>'
            b'    <div class="kt-widget5__info"><span class="kt-font-info">10/01/2025</span><span class="kt-font-info">Em Vigor</span></div>'
            b'    <a class="btn btn-label-info" href="/Arquivo/Documents/legislacao/html/LEI12001.html">Texto</a>'
            b"  </div>"
            b'  <div class="kt-widget5__item">'
            b'    <a class="kt-widget5__title">Ato Administrativo\n005/2025</a>'
            b'    <a class="kt-widget5__desc">Ato administrativo preservado.</a>'
            b'    <div class="kt-widget5__info"><span class="kt-font-info">12/01/2025</span><span class="kt-font-info">Em Vigor</span></div>'
            b'    <a class="btn btn-label-info" href="/Arquivo/Documents/legislacao/image/ato5.pdf">Texto</a>'
            b"  </div>"
            b"</div>"
            b'<a id="ContentPlaceHolder1_lbNext" class="aspNetDisabled" href="#">Pr\xc3\xb3xima</a>'
            b"</body></html>"
        )

        async def route(url: str, **kwargs):
            if "www3.al.es.gov.br" in url:
                return make_mock_response(ales_html)
            assert url == "https://conteudo.seg.es.gov.br/APINormas/Buscar"
            assert kwargs["ok_statuses"] == (400, 404)
            tipo = kwargs["json"]["tipoAtoNormativo"]
            if tipo == 1:
                return make_mock_json_response(
                    [
                        _make_conslegis_item(
                            "00005914/2025",
                            "DECRETO-R",
                            links=[
                                {
                                    "texto": "Arquivo Original",
                                    "uriDestino": "https://conteudo.seg.es.gov.br/APINormas/AtoNormativo/100",
                                },
                                {
                                    "texto": "Documento Revisado",
                                    "uriDestino": "https://conteudo.seg.es.gov.br/APINormas/AtoNormativo/101",
                                },
                            ],
                        )
                    ]
                )
            if tipo == 2:
                return make_mock_json_response(
                    [
                        _make_conslegis_item(
                            "00000166/2025",
                            "DECRETO-S",
                            descricao="Abre crédito suplementar. *Revogada pelo Decreto-S nº 200/2025.",
                        )
                    ]
                )
            if tipo == 3:
                return make_mock_json_response(
                    [
                        _make_conslegis_item(
                            "00001109/2025",
                            "LEI COMPLEMENTAR",
                            descricao="LC faltante na ALES.",
                        )
                    ]
                )
            if tipo == 4:
                return make_mock_response(
                    '"Não foi encontrado ato normativo."',
                    status=404,
                    content_type="application/json",
                )
            if tipo == 5:
                return make_mock_json_response(
                    [
                        # Duplicate of ALES Lei Ordinária 12.001/2025 -> must be skipped!
                        _make_conslegis_item("00012001/2025", "LEI ORDINÁRIA"),
                        # Missing from ALES -> must be yielded!
                        _make_conslegis_item("00012099/2025", "LEI ORDINÁRIA"),
                    ]
                )
            raise AssertionError(f"Unexpected Conslegis tipo: {tipo}")

        scraper.http.request = AsyncMock(side_effect=route)
        refs = [ref async for ref in scraper.list_documents(2025)]
        assert len(refs) == 6
        # Non-overlap Conslegis executive decrees (1, 2) yield BEFORE ALES so
        # conteudo.seg.es.gov.br downloads overlap with ALES PDFs.
        assert refs[0]["type"] == "Decreto-R"
        assert refs[1]["type"] == "Decreto-S"
        # ALES docs yield next
        assert refs[2]["type"] == "Lei Ordinária"
        assert "LEI12001.html" in refs[2]["document_url"]
        assert refs[3]["type"] == "Ato Administrativo"
        # Overlap Conslegis types (3, 4, 5) yield AFTER ALES with dedup intact
        assert refs[4]["type"] == "Lei Complementar"
        assert refs[5]["type"] == "Lei Ordinária"

        # Conslegis Decreto-R prefers Documento Revisado link
        dec_r = refs[0]
        assert dec_r["_conslegis"] is True
        assert dec_r["document_url"].endswith("/AtoNormativo/101")
        assert dec_r["situation"] == "Em Vigor"

        # Conslegis Decreto-S infers Revogada from *Revogada note
        dec_s = refs[1]
        assert dec_s["situation"] == DEFAULT_INVALID_SITUATION

        # Missing LC 1109/2025 added, duplicate LO 12001/2025 skipped, missing LO 12099/2025 added
        lc = refs[4]
        assert "1109" in lc["title"]
        lo_refs = [r for r in refs if r["type"] == "Lei Ordinária"]
        assert len(lo_refs) == 2
        assert any("12099" in r["title"] for r in lo_refs)

    async def test_conslegis_1000_cap_splits_into_monthly_publicacao_windows(self):
        scraper = _make_scraper()
        windows_seen: list[tuple[str, str]] = []

        async def route(url: str, **kwargs):
            payload = kwargs["json"]
            pub = payload.get("publicacao")
            if pub is None:
                return make_mock_response(
                    '"A consulta retornou mais de 1.000 registros."',
                    status=400,
                    content_type="application/json",
                )
            windows_seen.append((pub["dataInicioBusca"], pub["dataFimBusca"]))
            if pub["dataInicioBusca"] == "2024-01-01":
                return make_mock_json_response(
                    [_make_conslegis_item("00000001/2024", "DECRETO-S")]
                )
            if pub["dataInicioBusca"] == "2024-06-01":
                return make_mock_json_response(
                    [_make_conslegis_item("00000500/2024", "DECRETO-S")]
                )
            return make_mock_response(
                '"Não foi encontrado ato normativo."',
                status=404,
                content_type="application/json",
            )

        scraper.http.request = AsyncMock(side_effect=route)
        items = await scraper._fetch_conslegis_items(2, year=2024)
        assert len(items) == 2
        assert ("2024-01-01", "2024-01-31") in windows_seen
        assert ("2024-02-01", "2024-02-29") in windows_seen
        assert ("2024-12-01", "2024-12-31") in windows_seen

    async def test_iter_year_refs_narrows_by_types_natively_skipping_unselected(self):
        scraper = _make_scraper()
        ales_urls: list[str] = []
        conslegis_tipos: list[int] = []

        async def route(url: str, **kwargs):
            if "www3.al.es.gov.br" in url:
                ales_urls.append(url)
                return make_mock_response(_make_listing_html(1, has_next=False))
            conslegis_tipos.append(kwargs["json"]["tipoAtoNormativo"])
            if kwargs["json"]["tipoAtoNormativo"] == 1:
                return make_mock_json_response(
                    [_make_conslegis_item("00005914/2025", "DECRETO-R")]
                )
            if kwargs["json"]["tipoAtoNormativo"] == 5:
                return make_mock_json_response(
                    [
                        # Duplicate of ALES Lei Ordinária 001/2010 -> skipped!
                        _make_conslegis_item("00000001/2025", "LEI ORDINÁRIA"),
                        # Missing from ALES -> yielded after ALES!
                        _make_conslegis_item("00000099/2025", "LEI ORDINÁRIA"),
                    ]
                )
            return make_mock_response("", status=404)

        scraper.http.request = AsyncMock(side_effect=route)
        refs = [
            ref
            async for ref in scraper._iter_year_refs(
                2025, ["Lei Ordinária", "Decreto-R"]
            )
        ]
        assert len(refs) == 3
        # Non-overlap Decreto-R yields before ALES; overlap Conslegis yields after ALES with dedup.
        assert refs[0]["type"] == "Decreto-R"
        assert refs[1]["type"] == "Lei Ordinária"
        assert refs[1]["document_url"].endswith("/pdf/lei1.pdf")
        assert refs[2]["type"] == "Lei Ordinária"
        assert "99" in refs[2]["title"]
        # ALES was called ONLY with tipo=3 (never unfiltered or Ato Administrativo)
        assert ales_urls
        assert all("tipo=3" in u for u in ales_urls)
        # Conslegis was called ONLY for Decreto-R (1) first, then Lei Ordinária (5) after ALES
        assert conslegis_tipos == [1, 5]

        # Conslegis-only filter hits ZERO ALES URLs
        ales_urls.clear()
        conslegis_tipos.clear()
        refs2 = [ref async for ref in scraper._iter_year_refs(2025, ["Decreto-R"])]
        assert len(refs2) == 1
        assert ales_urls == []
        assert conslegis_tipos == [1]

    async def test_fetch_conslegis_pdf_via_fetch_pdf_and_cleans_markdown(self):
        from test_pdf_pipeline import _make_digital_pdf

        scraper = _make_scraper()
        pdf_bytes = _make_digital_pdf(
            "DECRETO-R N. 5914/2025 Art. 1 Dispoe sobre transferencia de funcao gratificada no Espirito Santo. "
            * 5
        )
        url = "https://conteudo.seg.es.gov.br/APINormas/AtoNormativo/11860376"
        scraper.http.request = AsyncMock(
            return_value=make_mock_response(pdf_bytes, content_type="application/pdf")
        )
        doc = await scraper.fetch(
            {
                "year": 2025,
                "title": "Decreto-R nº 5914/2025",
                "type": "Decreto-R",
                "situation": DEFAULT_VALID_SITUATION,
                "summary": "",
                "document_url": url,
                "_conslegis": True,
            }
        )
        assert doc is not None
        assert doc.raw == pdf_bytes
        assert doc.raw_ext == ".pdf"
        assert doc.document_url == url
        assert "5914" in doc.text_markdown
        assert "_conslegis" not in doc.model_dump()

        # Also works without _conslegis flag when conteudo.seg.es.gov.br is in document_url
        doc2 = await scraper.fetch(
            {
                "year": 2025,
                "title": "Decreto-R nº 5914/2025",
                "type": "Decreto-R",
                "situation": DEFAULT_VALID_SITUATION,
                "summary": "",
                "document_url": url,
            }
        )
        assert doc2 is not None and doc2.raw_ext == ".pdf"

    async def test_search_refs_uses_native_ales_params_and_conslegis_deduplicated(
        self,
    ):
        scraper = _make_scraper()
        ales_html = (
            b"<html><body>"
            b'<input type="hidden" id="__VIEWSTATE" value="vs1" />'
            b'<input type="hidden" id="__EVENTVALIDATION" value="ev1" />'
            b'<div class="kt-portlet__body">'
            b'  <div class="kt-widget5__item">'
            b'    <a class="kt-widget5__title">Lei Ordin\xc3\xa1ria\n12.000/2024</a>'
            b'    <a class="kt-widget5__desc">Disp\xc3\xb5e sobre educa\xc3\xa7\xc3\xa3o estadual.</a>'
            b'    <div class="kt-widget5__info"><span class="kt-font-info">05/03/2024</span><span class="kt-font-info">Em Vigor</span></div>'
            b'    <a class="btn btn-label-info" href="/Arquivo/Documents/legislacao/html/LEI12000.html">Texto</a>'
            b"  </div>"
            b"</div>"
            b'<a id="ContentPlaceHolder1_lbNext" class="aspNetDisabled" href="#">Pr\xc3\xb3xima</a>'
            b"</body></html>"
        )
        seen_ales_urls: list[str] = []
        seen_conslegis_payloads: list[dict] = []

        async def route(url: str, **kwargs):
            if "www3.al.es.gov.br" in url:
                seen_ales_urls.append(url)
                return make_mock_response(ales_html)
            seen_conslegis_payloads.append(kwargs["json"])
            return make_mock_json_response(
                [
                    # Duplicate of ALES 12.000/2024 -> deduped!
                    _make_conslegis_item(
                        "00012000/2024",
                        "LEI ORDINÁRIA",
                        descricao="Dispõe sobre educação estadual.",
                    ),
                ]
            )

        scraper.http.request = AsyncMock(side_effect=route)
        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(
                    years=2024,
                    type="Lei Ordinária",
                    number="12.000",
                    situation="Em Vigor",
                    text="educação",
                ),
                strict_native=True,
            )
        ]
        assert len(refs) == 1
        assert "LEI12000.html" in refs[0]["document_url"]
        assert len(seen_ales_urls) == 1
        u = seen_ales_urls[0]
        assert "ano=2024" in u
        assert "tipo=3" in u
        assert "numero=12000" in u
        assert "situacao=2" in u
        assert "termo=educa" in u
        assert "interno=1" in u
        assert seen_conslegis_payloads == [
            {
                "numeroAtoNormativo": 12000,
                "anoAtoNormativo": 2024,
                "tipoAtoNormativo": 5,
                "publicacao": None,
                "descricao": "educação",
            }
        ]

    async def test_search_refs_conslegis_only_type_and_error_reporting(self):
        scraper = _make_scraper()
        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response(
                [
                    _make_conslegis_item(
                        "00005914/2025",
                        "DECRETO-R",
                        descricao="Dispõe sobre função gratificada.",
                    )
                ]
            )
        )
        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2025, type="Decreto-R", number="5914"),
                strict_native=True,
            )
        ]
        assert len(refs) == 1
        assert refs[0]["type"] == "Decreto-R"
        assert refs[0]["_conslegis"] is True
        scraper.http.request.assert_awaited_once()

        # Errors are routed to on_error without raising out of search_refs
        scraper2 = _make_scraper()
        scraper2.http.request = AsyncMock(
            side_effect=HttpError(
                "https://conteudo.seg.es.gov.br/APINormas/Buscar", 503, "down"
            )
        )
        errors: list[Exception] = []
        refs2 = [
            ref
            async for ref in scraper2.search_refs(
                Query(years=2025, type="Decreto-R"),
                strict_native=True,
                on_error=lambda _r, exc: errors.append(exc),
            )
        ]
        assert refs2 == []
        assert len(errors) == 1
        assert isinstance(errors[0], HttpError)

    async def test_conslegis_non_cap_400_raises_and_run_isolates_type_errors(self):
        scraper = _make_scraper()
        scraper.http.request = AsyncMock(
            return_value=make_mock_response("Bad request payload", status=400)
        )
        with pytest.raises(ValueError, match="HTTP 400"):
            await scraper._fetch_conslegis_items(1, year=2025)

        # During run(), one failing Conslegis type records an error without blocking other types.
        from legisbr.core.store import Store

        scraper2 = _make_scraper(
            store=Store(":memory:", save_raw=False),
            years=range(2025, 2026),
            workers=1,
        )
        ales_empty = _make_listing_html(0, has_next=False)

        async def route(url: str, **kwargs):
            if "www3.al.es.gov.br" in url:
                return make_mock_response(ales_empty)
            tipo = kwargs["json"]["tipoAtoNormativo"]
            if tipo == 1:
                raise HttpError(url, 503, "Conslegis Decreto-R down")
            if tipo == 2:
                return make_mock_json_response(
                    [_make_conslegis_item("00000100/2025", "DECRETO-S")]
                )
            return make_mock_response("", status=404)

        scraper2.http.request = AsyncMock(side_effect=route)
        from test_pdf_pipeline import _make_digital_pdf

        pdf_bytes = _make_digital_pdf(
            "DECRETO-S N. 100/2025 Art. 1 Dispoe sobre credito suplementar no Espirito Santo. "
            * 5
        )
        scraper2.download = AsyncMock(
            return_value=(
                "DECRETO-S N. 100/2025 Art. 1 Dispoe sobre credito suplementar no Espirito Santo. "
                * 2,
                pdf_bytes,
                ".pdf",
            )
        )
        async with scraper2.store:
            result = await scraper2.run()
            assert result.docs == 1
            assert result.errors == 1

    async def test_lei_delegada_deduplicated_between_ales_and_conslegis(self):
        """ALES and Conslegis Lei Delegada acts deduplicate while keeping Conslegis-only extras."""
        assert "Year start (earliest on source): 1947" in (ESAlesScraper.__doc__ or "")
        scraper = _make_scraper()
        ales_html = (
            b"<html><body>"
            b'<input type="hidden" id="__VIEWSTATE" value="vs1" />'
            b'<input type="hidden" id="__EVENTVALIDATION" value="ev1" />'
            b'<div class="kt-portlet__body">'
            b'  <div class="kt-widget5__item">'
            b'    <a class="kt-widget5__title">Lei Delegada\n001/2015</a>'
            b'    <a class="kt-widget5__desc">Lei Delegada presente na ALES.</a>'
            b'    <div class="kt-widget5__info"><span class="kt-font-info">10/01/2015</span><span class="kt-font-info">Em Vigor</span></div>'
            b'    <a class="btn btn-label-info" href="/Arquivo/Documents/legislacao/html/LD001.html">Texto</a>'
            b"  </div>"
            b"</div>"
            b'<a id="ContentPlaceHolder1_lbNext" class="aspNetDisabled" href="#">Pr\xc3\xb3xima</a>'
            b"</body></html>"
        )

        async def route(url: str, **kwargs):
            if "www3.al.es.gov.br" in url:
                return make_mock_response(ales_html)
            if kwargs["json"]["tipoAtoNormativo"] == 4:
                return make_mock_json_response(
                    [
                        # Duplicate of ALES Lei Delegada 001/2015 -> must be skipped!
                        _make_conslegis_item(
                            "00000001/2015",
                            "LEI DELEGADA",
                            descricao="Lei Delegada presente na ALES.",
                        ),
                        # Missing from ALES -> must be yielded!
                        _make_conslegis_item(
                            "00000002/2015",
                            "LEI DELEGADA",
                            descricao="Lei Delegada apenas no Conslegis.",
                        ),
                    ]
                )
            return make_mock_response("", status=404)

        scraper.http.request = AsyncMock(side_effect=route)

        refs = [ref async for ref in scraper.list_documents(2015)]
        ld_refs = [r for r in refs if r["type"] == "Lei Delegada"]
        assert len(ld_refs) == 2
        assert "LD001.html" in ld_refs[0]["document_url"]
        assert ld_refs[1]["_conslegis"] is True
        assert "2/2015" in ld_refs[1]["title"]

        # Same deduplication holds under native search_refs()
        search_refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2015, type="Lei Delegada"), strict_native=True
            )
        ]
        assert len(search_refs) == 2
        assert "LD001.html" in search_refs[0]["document_url"]
        assert search_refs[1]["_conslegis"] is True
        assert "2/2015" in search_refs[1]["title"]

    async def test_search_refs_em_vigor_matches_valid_conslegis_norms(self):
        scraper = _make_scraper()
        scraper.http.request = AsyncMock(
            return_value=make_mock_json_response(
                [
                    _make_conslegis_item(
                        "00005914/2025",
                        "DECRETO-R",
                        descricao="Dispõe sobre organização administrativa.",
                    ),
                    _make_conslegis_item(
                        "00005915/2025",
                        "DECRETO-R",
                        descricao="Dispõe sobre norma anterior. *Revogada pelo Decreto 6000/2025.",
                    ),
                ]
            )
        )

        em_vigor = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2025, type="Decreto-R", situation="Em Vigor"),
                strict_native=True,
            )
        ]
        assert len(em_vigor) == 1
        assert "5914" in em_vigor[0]["title"]
        assert em_vigor[0]["situation"] == "Em Vigor"

        revogadas = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2025, type="Decreto-R", situation="Revogada"),
                strict_native=True,
            )
        ]
        assert len(revogadas) == 1
        assert "5915" in revogadas[0]["title"]
        assert revogadas[0]["situation"] == DEFAULT_INVALID_SITUATION

    async def test_iter_ales_pages_advances_across_consecutive_all_skipped_pages(self):
        scraper = _make_scraper()

        def _skipped_page(title: str, href: str, *, has_next: bool) -> bytes:
            nxt = (
                '<a id="ContentPlaceHolder1_lbNext" href="#">Próxima</a>'
                if has_next
                else '<a id="ContentPlaceHolder1_lbNext" class="aspNetDisabled" href="#">Próxima</a>'
            )
            return (
                "<html><body>"
                '<input id="__VIEWSTATE" value="vs"/>'
                '<input id="__EVENTVALIDATION" value="ev"/>'
                '<div class="kt-portlet__body"><div class="kt-widget5__item">'
                f'<a class="kt-widget5__title">{title}</a>'
                f'<a class="btn btn-label-info" href="{href}">Texto</a>'
                f"</div></div>{nxt}</body></html>"
            ).encode()

        final_valid_page = (
            b"<html><body>"
            b'<input id="__VIEWSTATE" value="vs"/>'
            b'<input id="__EVENTVALIDATION" value="ev"/>'
            b'<div class="kt-portlet__body"><div class="kt-widget5__item">'
            b'<a class="kt-widget5__title">Lei Ordin\xc3\xa1ria\r\n  n\xc2\xba 300/1970</a>'
            b'<a class="kt-widget5__desc">Disp\xc3\xb5e sobre assunto v\xc3\xa1lido.</a>'
            b'<div class="kt-widget5__info"><span class="kt-font-info">01/03/1970</span>'
            b'<span class="kt-font-info">Em Vigor</span></div>'
            b'<a class="btn btn-label-info" href="/Arquivo/Documents/legislacao/html/L300.html">Texto</a>'
            b"</div></div>"
            b'<a id="ContentPlaceHolder1_lbNext" class="aspNetDisabled" href="#">Pr\xc3\xb3xima</a>'
            b"</body></html>"
        )
        p1 = _skipped_page("Lei 100/1970", "/DiariosPDF/1970_01.pdf", has_next=True)
        p2 = _skipped_page("Lei 200/1970", "/DiariosPDF/1970_02.pdf", has_next=True)
        # First GET -> postback force_100 -> p1 (all skipped) -> p2 (all skipped) -> final valid page
        scraper.http.request = AsyncMock(
            side_effect=[
                make_mock_response(p1),
                make_mock_response(p1),
                make_mock_response(p2),
                make_mock_response(final_valid_page),
            ]
        )
        refs = [
            ref
            async for ref in scraper._iter_ales_pages(
                scraper._format_search_url(1970), fallback_year=1970, force_100=True
            )
        ]
        assert len(refs) == 1
        assert refs[0]["document_url"].endswith("/L300.html")

    async def test_search_refs_filtered_ales_hit_does_not_suppress_matching_conslegis_hit(
        self,
    ):
        scraper = _make_scraper()
        ales_html = (
            b"<html><body>"
            b'<input id="__VIEWSTATE" value="vs"/>'
            b'<input id="__EVENTVALIDATION" value="ev"/>'
            b'<div class="kt-portlet__body"><div class="kt-widget5__item">'
            b'<a class="kt-widget5__title">Lei Ordin\xc3\xa1ria\r\n  n\xc2\xba 100/2024</a>'
            b'<a class="kt-widget5__desc">Disp\xc3\xb5e sobre or\xc3\xa7amento.</a>'
            b'<div class="kt-widget5__info"><span class="kt-font-info">10/01/2024</span>'
            b'<span class="kt-font-info">Em Vigor</span></div>'
            b'<a class="btn btn-label-info" href="/Arquivo/Documents/legislacao/html/LO1002024.html">Texto</a>'
            b"</div></div>"
            b'<a id="ContentPlaceHolder1_lbNext" class="aspNetDisabled" href="#">Pr\xc3\xb3xima</a>'
            b"</body></html>"
        )
        conslegis_items = [
            _make_conslegis_item(
                "00000100/2024",
                "LEI ORDINARIA",
                descricao="Dispõe sobre orçamento e educação.",
            )
        ]

        async def route(url: str, **_kwargs):
            if "www3.al.es.gov.br" in url:
                return make_mock_response(ales_html)
            return make_mock_json_response(conslegis_items)

        scraper.http.request = AsyncMock(side_effect=route)
        hits = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2024, type="Lei Ordinária", text="educação"),
                strict_native=True,
            )
        ]
        assert len(hits) == 1
        assert hits[0]["_conslegis"] is True
        assert "100/2024" in hits[0]["title"]
