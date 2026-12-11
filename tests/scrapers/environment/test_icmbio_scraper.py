"Parser and metadata regression tests for icmbio_scraper."

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from conftest import make_mock_json_response, make_mock_response, make_scraper
from pdf_fixtures import make_digital_pdf

from legisbr.core.http import HttpError
from legisbr.scrapers.environment.icmbio import (
    COLUMNS,
    DATASET_ID,
    GOVBR_PORTARIAS_URL,
    MODEL_ID,
    PAGE_SIZE,
    QUERY_URL,
    REPORT_ID,
    VISUAL_ID,
    ICMBioScraper,
)


class TestICMBioBuildQueryPayload:
    def test_first_page_no_restart_tokens(self):
        payload = ICMBioScraper._build_query_payload()
        binding = payload["queries"][0]["Query"]["Commands"][0][
            "SemanticQueryDataShapeCommand"
        ]["Binding"]
        window = binding["DataReduction"]["Primary"]["Window"]
        assert "RestartTokens" not in window
        assert window["Count"] == PAGE_SIZE
        assert payload["modelId"] == MODEL_ID

    def test_first_page_application_context(self):
        payload = ICMBioScraper._build_query_payload()
        ctx = payload["queries"][0]["ApplicationContext"]
        assert ctx["DatasetId"] == DATASET_ID
        assert ctx["Sources"][0]["ReportId"] == REPORT_ID
        assert ctx["Sources"][0]["VisualId"] == VISUAL_ID

    def test_pagination_page_includes_restart_tokens(self):
        tokens = [["tok_a", "tok_b"]]
        payload = ICMBioScraper._build_query_payload(restart_tokens=tokens)
        binding = payload["queries"][0]["Query"]["Commands"][0][
            "SemanticQueryDataShapeCommand"
        ]["Binding"]
        window = binding["DataReduction"]["Primary"]["Window"]
        assert window["RestartTokens"] == tokens

    def test_select_has_all_columns(self):
        payload = ICMBioScraper._build_query_payload()
        select = payload["queries"][0]["Query"]["Commands"][0][
            "SemanticQueryDataShapeCommand"
        ]["Query"]["Select"]
        col_names = [item["Column"]["Property"] for item in select]
        assert col_names == COLUMNS

    def test_version_field(self):
        payload = ICMBioScraper._build_query_payload()
        assert payload["version"] == "1.0.0"


class TestICMBioParseDsrRows:
    def _make_ds(self, ph_rows, value_dicts=None):
        ds = {"PH": [{"DM0": ph_rows}]}
        if value_dicts is not None:
            ds["ValueDicts"] = value_dicts
        return ds

    def _schema_row(self, dn_map: dict) -> dict:
        """Build a schema row where dn_map maps column-index to DN value."""
        schema = []
        for i in range(len(COLUMNS)):
            if i in dn_map:
                schema.append({"DN": dn_map[i]})
            else:
                schema.append({})
        return {"S": schema}

    def test_single_row_no_repeat(self):
        ds = self._make_ds(
            [
                {
                    "C": [
                        "em vigência",
                        1609459200000,
                        "DOU 1",
                        "Summary",
                        "https://in.gov.br/doc",
                        "IN 1",
                        "Fauna",
                    ]
                }
            ]
        )
        rows = ICMBioScraper._parse_dsr_rows(ds)
        assert len(rows) == 1
        r = rows[0]
        assert r["condicao"] == "em vigência"
        assert r["instrumento"] == "DOU 1"
        assert r["ementa"] == "Summary"
        assert r["link_dou"] == "https://in.gov.br/doc"
        assert r["ato"] == "IN 1"
        assert r["assunto"] == "Fauna"

    def test_epoch_ms_converted_to_date_string(self):
        ds = self._make_ds([{"C": ["em vigência", 1609459200000, "", "", "", "", ""]}])
        rows = ICMBioScraper._parse_dsr_rows(ds)
        assert rows[0]["publicacao"] == "01/01/2021"

    def test_repeat_bitmask_carries_previous_value(self):
        ds = self._make_ds(
            [
                {
                    "C": [
                        "em vigência",
                        1609459200000,
                        "DOU",
                        "Ementa A",
                        "https://in.gov.br/a",
                        "IN 1",
                        "Fauna",
                    ]
                },
                {
                    "C": [
                        1617235200000,
                        "DOU2",
                        "Ementa B",
                        "https://in.gov.br/b",
                        "IN 2",
                        "Flora",
                    ],
                    "R": 1,
                },
            ]
        )
        rows = ICMBioScraper._parse_dsr_rows(ds)
        assert rows[1]["condicao"] == "em vigência"
        assert rows[1]["ato"] == "IN 2"

    def test_value_dict_resolution(self):
        schema_row = self._schema_row({0: "D0"})
        ds = self._make_ds(
            [
                schema_row,
                {
                    "C": [
                        1,
                        1609459200000,
                        "DOU",
                        "Ementa",
                        "https://in.gov.br/x",
                        "IN 5",
                        "Fauna",
                    ]
                },
            ],
            value_dicts={"D0": ["revogado", "em vigência"]},
        )
        rows = ICMBioScraper._parse_dsr_rows(ds)
        assert rows[1]["condicao"] == "em vigência"

    def test_value_dict_out_of_bounds_returns_empty(self):
        schema_row = self._schema_row({0: "D0"})
        ds = self._make_ds(
            [
                schema_row,
                {
                    "C": [
                        99,
                        1609459200000,
                        "DOU",
                        "Ementa",
                        "https://in.gov.br/x",
                        "IN 5",
                        "Fauna",
                    ]
                },
            ],
            value_dicts={"D0": ["revogado"]},
        )
        rows = ICMBioScraper._parse_dsr_rows(ds)
        assert rows[1]["condicao"] == ""

    def test_none_value_becomes_empty_string(self):
        ds = self._make_ds([{"C": ["status"]}])
        rows = ICMBioScraper._parse_dsr_rows(ds)
        assert rows[0]["publicacao"] == ""
        assert rows[0]["link_dou"] == ""

    def test_uses_page_local_value_dicts(self):
        schema_row = self._schema_row({0: "D0"})
        ds = self._make_ds(
            [
                schema_row,
                {"C": [0, 1609459200000, "", "", "https://in.gov.br/y", "IN 3", ""]},
            ],
            value_dicts={"D0": ["em vigência", "revogado"]},
        )
        rows = ICMBioScraper._parse_dsr_rows(ds)
        assert rows[1]["condicao"] == "em vigência"

    async def test_multipage_iter_documents_uses_per_page_value_dicts(self):
        """Page 2+ stateless PowerBI responses have fresh 0-based ValueDicts and must not resolve against page 1."""
        scraper = make_scraper(ICMBioScraper, years=range(2024, 2025))
        schema = [
            {"N": "G0", "DN": "D0"},
            {"N": "G1"},
            {"N": "G2", "DN": "D1"},
            {"N": "G3"},
            {"N": "G4"},
            {"N": "G5"},
            {"N": "G6", "DN": "D2"},
        ]
        page1 = {
            "results": [
                {
                    "result": {
                        "data": {
                            "dsr": {
                                "DS": [
                                    {
                                        "ValueDicts": {
                                            "D0": ["em vigência"],
                                            "D1": ["DOU Seção 1"],
                                            "D2": ["Tema A"],
                                        },
                                        "PH": [
                                            {
                                                "DM0": [
                                                    {
                                                        "S": schema,
                                                        "C": [
                                                            0,
                                                            1704067200000,
                                                            0,
                                                            "Ementa 1",
                                                            "https://www.in.gov.br/web/dou/-/p1",
                                                            "Portaria nº 1/2024",
                                                            0,
                                                        ],
                                                    }
                                                ]
                                            }
                                        ],
                                        "IC": False,
                                        "RT": [["tok1"]],
                                    }
                                ]
                            }
                        }
                    }
                }
            ]
        }
        page2 = {
            "results": [
                {
                    "result": {
                        "data": {
                            "dsr": {
                                "DS": [
                                    {
                                        "ValueDicts": {
                                            "D0": ["revogado"],
                                            "D1": ["DOU Extra"],
                                            "D2": ["Tema B"],
                                        },
                                        "PH": [
                                            {
                                                "DM0": [
                                                    {
                                                        "S": schema,
                                                        "C": [
                                                            0,
                                                            1704153600000,
                                                            0,
                                                            "Ementa 2",
                                                            "https://www.in.gov.br/web/dou/-/p2",
                                                            "Instrução Normativa nº 2/2024",
                                                            0,
                                                        ],
                                                    }
                                                ]
                                            }
                                        ],
                                        "IC": True,
                                    }
                                ]
                            }
                        }
                    }
                }
            ]
        }
        scraper.http.request = AsyncMock(
            side_effect=[make_mock_json_response(page1), make_mock_json_response(page2)]
        )
        scraper._get_govbr_archive = AsyncMock(return_value={})
        refs = [ref async for ref in scraper._iter_documents(range(2024, 2025))]
        assert len(refs) == 2
        assert refs[0]["situation"] == "em vigência"
        assert refs[0]["type"] == "Portaria"
        assert refs[0]["publication_info"] == "DOU Seção 1"
        assert refs[0]["subject"] == "Tema A"
        assert refs[1]["situation"] == "revogado"
        assert refs[1]["type"] == "Instrução Normativa"
        assert refs[1]["publication_info"] == "DOU Extra"
        assert refs[1]["subject"] == "Tema B"

    def test_null_bitmask_clears_previous_row_value(self):
        ds = self._make_ds(
            [
                {
                    "C": [
                        "em vigência",
                        1609459200000,
                        "DOU 1",
                        "Ementa 1",
                        "https://in.gov.br/1",
                        "IN 1",
                        "Fauna",
                    ]
                },
                {
                    # Ø=1<<3 clears ementa (col 3), R=1<<0 repeats condicao (col 0)
                    "C": [
                        1617235200000,
                        "DOU 2",
                        "https://in.gov.br/2",
                        "IN 2",
                        "Flora",
                    ],
                    "R": 1,
                    "Ø": 1 << 3,
                },
            ]
        )
        rows = ICMBioScraper._parse_dsr_rows(ds)
        assert rows[1]["condicao"] == "em vigência"
        assert rows[1]["ementa"] == ""
        assert rows[1]["link_dou"] == "https://in.gov.br/2"
        assert rows[1]["ato"] == "IN 2"
        assert rows[1]["assunto"] == "Flora"

    def test_value_dict_ignores_bool_and_negative_indices(self):
        schema_row = self._schema_row({0: "D0"})
        ds = self._make_ds(
            [
                schema_row,
                {"C": [-1, 1609459200000, "", "", "https://in.gov.br/a", "IN 1", ""]},
                {"C": [True, 1609459200000, "", "", "https://in.gov.br/b", "IN 2", ""]},
            ],
            value_dicts={"D0": ["revogado", "em vigência"]},
        )
        rows = ICMBioScraper._parse_dsr_rows(ds)
        assert rows[1]["condicao"] == ""
        assert rows[2]["condicao"] is True


class TestICMBioClassifyType:
    def test_instrucao_normativa_full_name(self):
        assert (
            ICMBioScraper._classify_type("Instrução Normativa Nº 1")
            == "Instrução Normativa"
        )

    def test_instrucao_normativa_in_numeric_prefix(self):
        assert ICMBioScraper._classify_type("IN 42, de 2024") == "Instrução Normativa"

    def test_in_without_digit_not_matched(self):
        assert (
            ICMBioScraper._classify_type("in texto sem número") != "Instrução Normativa"
        )

    def test_portaria(self):
        assert ICMBioScraper._classify_type("Portaria Nº 5") == "Portaria"

    def test_portaria_uppercase(self):
        assert ICMBioScraper._classify_type("PORTARIA Nº 10") == "Portaria"

    def test_outros_atos_resolucao(self):
        assert ICMBioScraper._classify_type("Resolução Nº 3") == "Outros Atos"

    def test_outros_atos_unknown(self):
        assert ICMBioScraper._classify_type("Deliberação 7") == "Outros Atos"

    def test_case_insensitive_instrucao(self):
        assert (
            ICMBioScraper._classify_type("INSTRUÇÃO NORMATIVA 2")
            == "Instrução Normativa"
        )

    def test_in_digit_zero(self):
        assert ICMBioScraper._classify_type("in 0, de 2020") == "Instrução Normativa"

    def test_in_icmbio_prefix_maps_to_instrucao_normativa(self):
        assert (
            ICMBioScraper._classify_type("IN ICMBio 5 de 19/05/2016")
            == "Instrução Normativa"
        )

    def test_in_conjunta_prefix_maps_to_instrucao_normativa(self):
        assert (
            ICMBioScraper._classify_type("IN Conjunta MMA/IBAMA/ICMBio 1 de 12/04/2021")
            == "Instrução Normativa"
        )


class TestICMBioRowToDoc:
    def _make_scraper(self):
        scraper = make_scraper(ICMBioScraper)
        return scraper

    def _valid_row(self, **overrides):
        row = {
            "condicao": "em vigência",
            "publicacao": "01/15/2022",
            "instrumento": "DOU 1",
            "ementa": "Summary text",
            "link_dou": "https://www.in.gov.br/web/dou/-/resolucao-1",
            "ato": "Instrução Normativa Nº 1",
            "assunto": "Fauna",
        }
        row.update(overrides)
        return row

    def test_valid_row_returns_doc(self):
        scraper = self._make_scraper()
        doc = scraper._row_to_doc(self._valid_row())
        assert doc is not None
        assert doc["year"] == 2022
        assert doc["title"] == "Instrução Normativa Nº 1"
        assert doc["situation"] == "em vigência"
        assert doc["type"] == "Instrução Normativa"
        assert doc["document_url"] == "https://www.in.gov.br/web/dou/-/resolucao-1"
        assert doc["summary"] == "Summary text"
        assert doc["subject"] == "Fauna"
        assert doc["publication_info"] == "DOU 1"

    def test_missing_link_dou_returns_none(self):
        scraper = self._make_scraper()
        doc = scraper._row_to_doc(self._valid_row(link_dou=""))
        assert doc is None

    def test_non_in_gov_br_url_returns_none(self):
        scraper = self._make_scraper()
        doc = scraper._row_to_doc(self._valid_row(link_dou="https://example.com/doc"))
        assert doc is None

    def test_multiple_urls_only_first_used(self):
        scraper = self._make_scraper()
        doc = scraper._row_to_doc(
            self._valid_row(
                link_dou="https://www.in.gov.br/first https://www.in.gov.br/second"
            )
        )
        assert doc is not None
        assert doc["document_url"] == "https://www.in.gov.br/first"

    def test_blank_condicao_normalized(self):
        scraper = self._make_scraper()
        doc = scraper._row_to_doc(self._valid_row(condicao=""))
        assert doc is not None
        assert doc["situation"] == "não consta"

    def test_blank_marker_condicao_normalized(self):
        scraper = self._make_scraper()
        for blank in ("(Blank)", "(Em branco)"):
            doc = scraper._row_to_doc(self._valid_row(condicao=blank))
            assert doc is not None
            assert doc["situation"] == "não consta", f"Failed for condicao={blank!r}"

    def test_invalid_date_returns_none(self):
        scraper = self._make_scraper()
        doc = scraper._row_to_doc(self._valid_row(publicacao="not-a-date"))
        assert doc is None

    def test_empty_date_returns_none(self):
        scraper = self._make_scraper()
        doc = scraper._row_to_doc(self._valid_row(publicacao=""))
        assert doc is None

    def test_situation_lowercased_and_stripped(self):
        scraper = self._make_scraper()
        doc = scraper._row_to_doc(self._valid_row(condicao="  Em Vigência  "))
        assert doc is not None
        assert doc["situation"] == "em vigência"

    def test_int_publicacao_does_not_crash(self):
        """Bug 4: if epoch-ms conversion fails, publicacao stays as int.
        _row_to_doc must return None instead of crashing or emitting a bogus year."""
        scraper = self._make_scraper()
        doc = scraper._row_to_doc(self._valid_row(publicacao=1609459200000))
        assert doc is None

    @pytest.mark.parametrize("bad_date", ["2022", "01/01/1800", "01/01/2200"])
    def test_rejects_dates_without_slash_or_out_of_range_year(self, bad_date):
        scraper = self._make_scraper()
        assert scraper._row_to_doc(self._valid_row(publicacao=bad_date)) is None

    @pytest.mark.parametrize(
        "bad_link", ["javascript:in.gov.br/x", "ftp://in.gov.br/doc", "in.gov.br/doc"]
    )
    def test_rejects_non_http_dou_links(self, bad_link):
        scraper = self._make_scraper()
        assert scraper._row_to_doc(self._valid_row(link_dou=bad_link)) is None


class TestICMBioFetchPage:
    def _make_scraper(self, response):
        scraper = make_scraper(ICMBioScraper)
        scraper.http.request = AsyncMock(return_value=response)
        return scraper

    def _mock_response(self, status=200, body=None):
        import json

        from legisbr.core.http import Response

        return Response("url", status, {}, json.dumps(body or {}).encode())

    @pytest.mark.asyncio
    async def test_http_failure_propagates(self):
        from legisbr.core.http import HttpError

        scraper = self._make_scraper(None)
        scraper.http.request.side_effect = HttpError("url", 503, "unavailable")
        with pytest.raises(HttpError):
            await scraper._fetch_page()

    @pytest.mark.asyncio
    async def test_ic_true_means_complete(self):
        body = {
            "results": [
                {
                    "result": {
                        "data": {"dsr": {"DS": [{"IC": True, "PH": [{"DM0": []}]}]}}
                    }
                }
            ]
        }
        scraper = self._make_scraper(self._mock_response(200, body))
        ds, tokens, complete = await scraper._fetch_page()
        assert ds is not None
        assert complete is True
        assert tokens is None

    @pytest.mark.asyncio
    async def test_ic_false_with_rt_returns_tokens(self):
        restart_tokens = [["token_x"]]
        body = {
            "results": [
                {
                    "result": {
                        "data": {
                            "dsr": {
                                "DS": [
                                    {
                                        "IC": False,
                                        "RT": restart_tokens,
                                        "PH": [{"DM0": []}],
                                    }
                                ]
                            }
                        }
                    }
                }
            ]
        }
        scraper = self._make_scraper(self._mock_response(200, body))
        ds, tokens, complete = await scraper._fetch_page()
        assert complete is False
        assert tokens == restart_tokens

    @pytest.mark.asyncio
    async def test_invalid_json_raises(self):
        from legisbr.core.http import Response

        scraper = self._make_scraper(
            Response("url", 200, {}, b"<html>Server error</html>")
        )
        with pytest.raises(ValueError):
            await scraper._fetch_page()

    @pytest.mark.asyncio
    async def test_invalid_response_structure_raises(self):
        scraper = self._make_scraper(
            self._mock_response(200, {"results": [{"result": {"data": None}}]})
        )
        with pytest.raises(TypeError):
            await scraper._fetch_page()

    @pytest.mark.asyncio
    async def test_missing_ic_defaults_to_complete(self):
        body = {
            "results": [{"result": {"data": {"dsr": {"DS": [{"PH": [{"DM0": []}]}]}}}}]
        }
        scraper = self._make_scraper(self._mock_response(200, body))
        ds, tokens, complete = await scraper._fetch_page()
        assert complete is True


def _ref(url: str) -> dict:
    return {
        "year": 2018,
        "title": "Portaria 1039 de 29/11/2018",
        "type": "Portaria",
        "situation": "em vigência",
        "document_url": url,
    }


_ARTICLE = (
    '<html><body><div class="texto-dou"><p class="identifica">PORTARIA Nº 1.039</p>'
    '<p class="ementa">Dispõe sobre algo.</p><p>Art. 1º Fica criado o conselho '
    "consultivo da unidade de conservação federal.</p></div></body></html>"
)


def _pdf() -> bytes:
    return make_digital_pdf(
        "Art. 1º Fica aprovado o plano de manejo da unidade de conservação. " * 20
    )


class TestICMBioFetch:
    async def test_dou_article_over_http_stores_html(self):
        scraper = make_scraper(ICMBioScraper)
        url = "https://www.in.gov.br/web/dou/-/portaria-n-1-039-de-29-de-novembro-de-2018-1"
        scraper.http.request.side_effect = [make_mock_response(_ARTICLE)]
        doc = await scraper.fetch(_ref(url))
        assert doc.raw == _ARTICLE.encode()
        assert doc.raw_ext == ".html"
        assert "conselho consultivo" in doc.text_markdown
        assert "PORTARIA Nº 1.039" not in doc.text_markdown

    async def test_legacy_asset_publisher_link_uses_article_slug(self):
        """Azion blocks /materia/-/asset_publisher/ with 403; the same slug works under /web/dou/-/."""
        scraper = make_scraper(ICMBioScraper)
        scraper.http.request.side_effect = [make_mock_response(_ARTICLE)]
        doc = await scraper.fetch(
            _ref(
                "https://www.in.gov.br/web/guest/materia/-/asset_publisher/Kujrw0TZC2Mb/content/id/47099695/do1-2018-10-25-portaria-conjunta-n-407-de-19-de-outubro-de-2018-47099425"
            )
        )
        expected = "https://www.in.gov.br/web/dou/-/portaria-conjunta-n-407-de-19-de-outubro-de-2018-47099425"
        assert scraper.http.request.call_args.args[0] == expected
        assert doc.document_url == expected

    async def test_old_page_viewer_follows_pdf_frame(self):
        scraper = make_scraper(ICMBioScraper)
        frameset = (
            '<html><frameset><frame name="controlador" src="../visualiza/nav.jsp"/>'
            '<frame name="visualizador" src="../../servlet/INPDFViewer?jornal=515&amp;'
            'pagina=228&amp;data=30/11/2018&amp;captchafield=firstAccess"/></frameset></html>'
        )
        pdf = _pdf()
        scraper.http.request.side_effect = [
            make_mock_response(frameset),
            make_mock_response(pdf, content_type="application/pdf"),
        ]
        doc = await scraper.fetch(
            _ref(
                "https://pesquisa.in.gov.br/imprensa/jsp/visualiza/index.jsp?data=30/11/2018&jornal=515&pagina=228"
            )
        )
        pdf_url = "https://pesquisa.in.gov.br/imprensa/servlet/INPDFViewer?jornal=515&pagina=228&data=30/11/2018&captchafield=firstAccess"
        assert scraper.http.request.call_args.args[0] == pdf_url
        assert doc.document_url == pdf_url
        assert (doc.raw, doc.raw_ext) == (pdf, ".pdf")
        assert "plano de manejo" in doc.text_markdown

    async def test_pdf_viewer_returning_html_raises(self):
        scraper = make_scraper(ICMBioScraper)
        scraper.http.request.side_effect = [
            make_mock_response(
                "<html><body>Digite o captcha para continuar o acesso ao documento solicitado.</body></html>"
            )
        ]
        with pytest.raises(ValueError, match="PDF"):
            await scraper.fetch(
                _ref(
                    "https://pesquisa.in.gov.br/imprensa/servlet/INPDFViewer?jornal=515&pagina=202&data=20/12/2018&captchafield=firstAccess"
                )
            )

    async def test_page_without_dou_text_raises(self):
        scraper = make_scraper(ICMBioScraper)
        scraper.http.request.side_effect = [
            make_mock_response("<html><body>Página</body></html>")
        ]
        with pytest.raises(ValueError, match="texto-dou"):
            await scraper.fetch(_ref("https://www.in.gov.br/web/dou/-/x-1"))

    def test_clean_dou_pdf_markdown_strips_headers_authenticity_and_icp_brasil(self):
        raw_md = (
            "### Seção 1\n\n"
            "**PORTARIA Nº 1.039, DE 29 DE NOVEMBRO DE 2018**\n\n"
            "Art. 7º Compete ao órgão:\n\n"
            "VIII - implementar planos de comunicação;\n\n"
            "Este documento pode ser verificado no endereço eletrônico\n\n"
            "228 http://www.in.gov.br/autenticidade.html, pelo código 05152018113000228\n\n"
            "ISSN 1677-7042\n\n"
            "Nº 230, sexta-feira, 30 de novembro de 2018\n\n"
            "IX - planejar e executar diagnósticos ambientais.\n\n"
            "202 Documento assinado digitalmente conforme MP nº 2.200-2 de 24/08/2001, "
            "que institui a Infraestrutura de Chaves Públicas Brasileira - ICP-Brasil.| 200.000 | 0 |\n"
            "|---|---|\n"
            "| 0 | 100 |"
        )
        cleaned = ICMBioScraper._clean_dou_pdf_markdown(raw_md)
        assert "Seção 1" not in cleaned
        assert "ISSN 1677-7042" not in cleaned
        assert "autenticidade.html" not in cleaned
        assert "ICP-Brasil" not in cleaned
        assert "MP nº 2.200-2" not in cleaned
        assert "PORTARIA Nº 1.039" in cleaned
        assert "VIII - implementar" in cleaned
        assert "IX - planejar" in cleaned
        assert "\n| 200.000 | 0 |" in cleaned


def _powerbi_body(rows: list[list[object]]) -> dict:
    return {
        "results": [
            {
                "result": {
                    "data": {
                        "dsr": {
                            "DS": [
                                {
                                    "IC": True,
                                    "PH": [{"DM0": [{"C": r} for r in rows]}],
                                }
                            ]
                        }
                    }
                }
            }
        ]
    }


def _epoch_ms(year: int, month: int = 12, day: int = 20) -> int:
    from datetime import datetime, timezone

    return int(datetime(year, month, day, tzinfo=timezone.utc).timestamp() * 1000)


class TestICMBioNormKeyExtraction:
    @pytest.mark.parametrize(
        ("text", "default_year", "is_filename", "expected"),
        [
            (
                "Portaria nº 1.148, de 19 de dezembro de 2018",
                None,
                False,
                ("portaria", "1148", 2018),
            ),
            (
                "Portaria ICMBio 1118 de 2018",
                2018,
                False,
                ("portaria", "1118", 2018),
            ),
            (
                "Portaria ICMBio nº1270, de 29 de dezembro de 2022 -",
                2022,
                False,
                ("portaria", "1270", 2022),
            ),
            (
                "portaria_1148_19_de_dezembro_2018",
                2018,
                True,
                ("portaria", "1148", 2018),
            ),
            (
                "portaria_nº_1163_27_dezembro_2018",
                2018,
                True,
                ("portaria", "1163", 2018),
            ),
            (
                "port_02",
                2011,
                True,
                ("portaria", "2", 2011),
            ),
            (
                "Resolução 489 de 26/10/2018",
                2018,
                False,
                ("resolucao", "489", 2018),
            ),
            (
                "Portaria Conjunta MMA/ICMBio/MTUR 407 de 2018",
                2018,
                False,
                ("portaria_conjunta", "407", 2018),
            ),
            (
                "Portaria MMA 256 de 2020",
                2020,
                False,
                ("portaria_externa", "256", 2020),
            ),
            (
                "IN ICMBio 7 de 26/12/2018",
                2018,
                False,
                ("instrucao_normativa", "7", 2018),
            ),
        ],
    )
    def test_extract_norm_key_variants(self, text, default_year, is_filename, expected):
        assert (
            ICMBioScraper._extract_norm_key(
                text, default_year=default_year, is_filename=is_filename
            )
            == expected
        )

    def test_resolucao_never_matches_portaria_key(self):
        res_key = ICMBioScraper._extract_norm_key(
            "Resolução 489 de 26/10/2018", default_year=2018
        )
        port_key = ICMBioScraper._extract_norm_key(
            "Portaria nº 489, de 16 de maio de 2018", default_year=2018
        )
        assert res_key == ("resolucao", "489", 2018)
        assert port_key == ("portaria", "489", 2018)
        assert res_key != port_key

    def test_date_day_is_never_mistaken_for_norm_number(self):
        assert (
            ICMBioScraper._extract_norm_key(
                "Portaria de 07 de Janeiro", default_year=2011
            )
            is None
        )
        assert (
            ICMBioScraper._extract_norm_key("Portaria 08 de Maio", default_year=2012)
            is None
        )

    def test_extract_dou_slug_key(self):
        assert ICMBioScraper._extract_dou_slug_key(
            "https://www.in.gov.br/web/dou/-/portaria-n-1-148-de-19-de-dezembro-de-2018-56412868",
            default_year=2018,
        ) == ("portaria", "1148", 2018)
        assert ICMBioScraper._extract_dou_slug_key(
            "https://www.in.gov.br/materia/-/asset_publisher/Kujrw0TZC2Mb/content/id/47542644/"
            "do1-2018-10-29-resolucao-n-489-de-26-de-outubro-de-2018-47542603",
            default_year=2018,
        ) == ("resolucao", "489", 2018)
        assert (
            ICMBioScraper._extract_dou_slug_key(
                "https://pesquisa.in.gov.br/imprensa/servlet/INPDFViewer?jornal=515",
                default_year=2018,
            )
            is None
        )


class TestICMBioGovBrArchive:
    async def test_filters_dead_legacy_portal_links_and_merges_split_anchors(self):
        scraper = make_scraper(ICMBioScraper, years=range(2018, 2019))
        page_url = GOVBR_PORTARIAS_URL.format(year=2018)
        html = """
        <html><body>
          <table>
            <tr>
              <td><a href="https://www.icmbio.gov.br/portal/images/stories/portaria_948_13_de_novembro_2018.pdf">948/2018</a></td>
              <td>Portaria de 13 de novembro</td>
              <td>Dead legacy link with www</td>
            </tr>
            <tr>
              <td><a href="http://icmbio.gov.br/portal/images/stories/portaria_947_13_de_novembro_2018.pdf">947/2018</a></td>
              <td>Portaria de 13 de novembro</td>
              <td>Dead legacy link without www</td>
            </tr>
            <tr>
              <td><a href="https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2018/portaria_1148_19_de_dezembro_2018.pdf">1148/2018</a></td>
              <td>Portaria de 19 de dezembro</td>
              <td>Aprova o Rol de Oportunidades de Visitação.</td>
            </tr>
            <tr>
              <td><a href="https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2018/portaria_489_de_16_de_maio_de_2018.pdf">489/2018</a></td>
              <td>Portaria de 16 de maio</td>
              <td>Aprova o Plano de Manejo da RPPN Bico do Javaés.</td>
            </tr>
          </table>
          <p>
            <a href="https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2018/portaria1257.pdf">Portaria</a>
            <a href="https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2018/portaria1257.pdf">Nº 1.257, de 27 de dezembro de 2018</a>
            - Institui política interna.
          </p>
          <a href="https://www.gov.br/icmbio/pt-br/not-a-pdf">Ignore non-PDF</a>
        </body></html>
        """
        scraper.http.request = AsyncMock(return_value=make_mock_response(html))

        archive = await scraper._get_govbr_archive(2018)
        # Cached on instance: second call does not trigger another HTTP request.
        archive_cached = await scraper._get_govbr_archive(2018)
        assert archive_cached is archive
        scraper.http.request.assert_awaited_once_with(page_url, timeout=60)

        assert ("portaria", "948", 2018) not in archive
        assert ("portaria", "947", 2018) not in archive
        assert set(archive.keys()) == {
            ("portaria", "1148", 2018),
            ("portaria", "489", 2018),
            ("portaria", "1257", 2018),
        }
        assert archive[("portaria", "1148", 2018)].url.endswith(
            "portaria_1148_19_de_dezembro_2018.pdf"
        )
        assert (
            archive[("portaria", "1148", 2018)].summary
            == "Aprova o Rol de Oportunidades de Visitação."
        )
        assert (
            archive[("portaria", "1257", 2018)].summary == "Institui política interna."
        )

    async def test_404_cached_gracefully_and_out_of_range_years_skip_http(self):
        scraper = make_scraper(ICMBioScraper, years=range(2024, 2027))
        scraper.http.request = AsyncMock(
            side_effect=HttpError(
                GOVBR_PORTARIAS_URL.format(year=2024), 404, "Not Found"
            )
        )
        assert await scraper._get_govbr_archive(2024) == {}
        assert await scraper._get_govbr_archive(2024) == {}
        assert scraper.http.request.await_count == 1
        # Years outside 2011..2024 never hit gov.br
        assert await scraper._get_govbr_archive(2025) == {}
        assert await scraper._get_govbr_archive(2010) == {}
        assert scraper.http.request.await_count == 1


class TestICMBioGovBrIntegrationPipeline:
    async def test_empty_link_recovery_fallback_attachment_and_zero_duplicate_supplement(
        self,
    ):
        scraper = make_scraper(ICMBioScraper, years=range(2018, 2019))
        govbr_2018_url = GOVBR_PORTARIAS_URL.format(year=2018)
        pdf_1161 = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2018/portaria_1161_26_de_dezembro_2018.pdf"
        pdf_1148 = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2018/portaria_1148_19_de_dezembro_2018.pdf"
        pdf_489 = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2018/portaria_489_de_16_de_maio_de_2018.pdf"
        pdf_1177 = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2018/portaria_1177_28dezembro2018.pdf"
        dead_948 = "https://www.icmbio.gov.br/portal/images/stories/portaria_948_13_de_novembro_2018.pdf"

        govbr_html = f"""
        <html><body><table>
          <tr><td><a href="{pdf_1177}">1177/2018</a></td><td>Portaria de 28 de dezembro</td><td>Altera Plano de Manejo.</td></tr>
          <tr><td><a href="{pdf_1161}">1161/2018</a></td><td>Portaria de 26 de dezembro</td><td>Interpretação Ambiental.</td></tr>
          <tr><td><a href="{pdf_1148}">1148/2018</a></td><td>Portaria de 19 de dezembro</td><td>Rol de Oportunidades.</td></tr>
          <tr><td><a href="{dead_948}">948/2018</a></td><td>Portaria de 13 de novembro</td><td>Dead legacy link.</td></tr>
          <tr><td><a href="{pdf_489}">489/2018</a></td><td>Portaria de 16 de maio</td><td>Plano de Manejo RPPN Bico do Javaés.</td></tr>
        </table></body></html>
        """
        pbi_rows = [
            # 1) Empty link_dou -> recovered from gov.br/icmbio
            [
                "em vigência",
                _epoch_ms(2018, 12, 28),
                "DOU 249",
                "Ementa PowerBI 1161",
                "",
                "Portaria ICMBio 1161 de 2018",
                "Uso Público",
            ],
            # 2) Valid link_dou with title typo 1118 -> DOU slug 1-148 matches pdf_1148!
            [
                "em vigência",
                _epoch_ms(2018, 12, 21),
                "DOU 245",
                "Ementa Rol de Oportunidades",
                "https://www.in.gov.br/web/dou/-/portaria-n-1-148-de-19-de-dezembro-de-2018-56412868",
                "Portaria ICMBio 1118 de 2018",
                "Visitação",
            ],
            # 3) Resolução 489/2018 with DOU link -> MUST NOT match Portaria 489/2018!
            [
                "em vigência",
                _epoch_ms(2018, 10, 29),
                "DOU 208",
                "Resolução sobre fauna",
                "https://www.in.gov.br/materia/-/asset_publisher/Kujrw0TZC2Mb/content/id/47542644/"
                "do1-2018-10-29-resolucao-n-489-de-26-de-outubro-de-2018-47542603",
                "Resolução 489 de 26/10/2018",
                "Fauna",
            ],
            # 4) Resolução 489/2018 with EMPTY link_dou -> MUST NOT recover from Portaria 489/2018!
            [
                "em vigência",
                _epoch_ms(2018, 10, 29),
                "DOU 208",
                "Resolução sem link",
                "",
                "Resolução 489 de 26/10/2018",
                "Fauna",
            ],
            # 5) Portaria 948/2018 with EMPTY link_dou -> dead legacy portal link ignored, stays dropped
            [
                "em vigência",
                _epoch_ms(2018, 11, 13),
                "DOU 218",
                "Ementa 948",
                "",
                "Portaria ICMBio 948 de 2018",
                "Gestão",
            ],
        ]

        async def fake_request(url, method="GET", **kwargs):
            if url == QUERY_URL:
                return make_mock_json_response(_powerbi_body(pbi_rows))
            if url == govbr_2018_url:
                return make_mock_response(govbr_html)
            raise HttpError(url, 404, "Not Found")

        scraper.http.request = AsyncMock(side_effect=fake_request)
        refs = [ref async for ref in scraper.list_documents(None)]

        # Expected 5 unique refs:
        # - Recovered PowerBI 1161 (gov.br PDF, preserving PowerBI metadata)
        # - PowerBI 1118/1148 (DOU URL + _govbr_pdf_url=pdf_1148)
        # - PowerBI Resolução 489/2018 (DOU URL, NO _govbr_pdf_url!)
        # - Supplemented gov.br-only Portaria 1177/2018
        # - Supplemented gov.br-only Portaria 489/2018 (NOT suppressed by Resolução 489!)
        assert len(refs) == 5

        by_url = {r["document_url"]: r for r in refs}
        assert len(by_url) == 5  # zero duplicate URLs

        # 1) Empty-link recovery kept PowerBI metadata
        rec_1161 = by_url[pdf_1161]
        assert rec_1161["title"] == "Portaria ICMBio 1161 de 2018"
        assert rec_1161["summary"] == "Ementa PowerBI 1161"
        assert rec_1161["subject"] == "Uso Público"
        assert rec_1161["situation"] == "em vigência"

        # 2) Slug-number fallback attached to DOU ref (1118 -> slug 1148)
        dou_1148 = by_url[
            "https://www.in.gov.br/web/dou/-/portaria-n-1-148-de-19-de-dezembro-de-2018-56412868"
        ]
        assert dou_1148["_govbr_pdf_url"] == pdf_1148
        # Zero duplicate: pdf_1148 is NOT also yielded as a separate supplement entry
        assert pdf_1148 not in by_url

        # 3) Resolução 489/2018 did NOT match Portaria 489/2018
        res_489 = by_url[
            "https://www.in.gov.br/materia/-/asset_publisher/Kujrw0TZC2Mb/content/id/47542644/"
            "do1-2018-10-29-resolucao-n-489-de-26-de-outubro-de-2018-47542603"
        ]
        assert "_govbr_pdf_url" not in res_489

        # 4) gov.br-only supplements include 1177/2018 AND Portaria 489/2018, never dead 948
        assert pdf_1177 in by_url
        assert by_url[pdf_1177]["type"] == "Portaria"
        assert by_url[pdf_1177]["summary"] == "Altera Plano de Manejo."
        assert pdf_489 in by_url
        assert by_url[pdf_489]["type"] == "Portaria"
        assert dead_948 not in by_url

    async def test_powerbi_works_identically_when_govbr_returns_404(self):
        scraper = make_scraper(ICMBioScraper, years=range(2018, 2019))
        pbi_rows = [
            [
                "em vigência",
                _epoch_ms(2018, 12, 27),
                "DOU 248",
                "Ementa 1162",
                "https://www.in.gov.br/web/dou/-/portaria-n-1-162-de-27-de-dezembro-de-2018-57217777",
                "Portaria 1162 de 27/12/2018",
                "Gestão",
            ]
        ]

        async def fake_request(url, method="GET", **kwargs):
            if url == QUERY_URL:
                return make_mock_json_response(_powerbi_body(pbi_rows))
            raise HttpError(url, 404, "Not Found")

        scraper.http.request = AsyncMock(side_effect=fake_request)
        refs = [ref async for ref in scraper.list_documents(None)]
        assert len(refs) == 1
        assert refs[0]["title"] == "Portaria 1162 de 27/12/2018"
        assert "_govbr_pdf_url" not in refs[0]

    async def test_pre_powerbi_year_supplements_all_govbr_portarias(self):
        scraper = make_scraper(ICMBioScraper, years=range(2011, 2012))
        govbr_2011_url = GOVBR_PORTARIAS_URL.format(year=2011)
        pdf_01 = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2011/26011000.pdf"
        pdf_02 = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2011/port_02.pdf"
        html_2011 = f"""
        <html><body><table>
          <tr><td><a href="{pdf_01}">Portaria de 07 de Janeiro</a></td><td>01/2011</td></tr>
          <tr><td><a href="{pdf_02}">Portaria de 12 de Janeiro</a></td><td>02/2011</td></tr>
        </table></body></html>
        """

        async def fake_request(url, method="GET", **kwargs):
            if url == QUERY_URL:
                return make_mock_json_response(_powerbi_body([]))
            if url == govbr_2011_url:
                return make_mock_response(html_2011)
            raise HttpError(url, 404, "Not Found")

        scraper.http.request = AsyncMock(side_effect=fake_request)
        refs = [ref async for ref in scraper.list_documents(None)]
        assert len(refs) == 2
        assert {r["document_url"] for r in refs} == {pdf_01, pdf_02}
        assert all(r["year"] == 2011 and r["type"] == "Portaria" for r in refs)
        # Titles include distinct numbers so two portarias on the same day never collide
        assert refs[0]["title"] != refs[1]["title"]

    async def test_fetch_falls_back_to_govbr_pdf_on_dou_404_and_az_botm(self):
        pdf = _pdf()
        dou_url = "https://www.in.gov.br/web/dou/-/portaria-n-1-148-de-19-de-dezembro-de-2018-56412868"
        fallback_url = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2018/portaria_1148_19_de_dezembro_2018.pdf"
        ref = {
            **_ref(dou_url),
            "title": "Portaria ICMBio 1118 de 2018",
            "_govbr_pdf_url": fallback_url,
        }

        # 1) DOU returns HTTP 404 -> falls back to _govbr_pdf_url via fetch_pdf
        scraper_404 = make_scraper(ICMBioScraper)
        scraper_404.http.request = AsyncMock(
            side_effect=[
                HttpError(dou_url, 404, "Not Found"),
                make_mock_response(pdf, content_type="application/pdf"),
            ]
        )
        doc_404 = await scraper_404.fetch(ref)
        assert doc_404.document_url == fallback_url
        assert (doc_404.raw, doc_404.raw_ext) == (pdf, ".pdf")
        assert "plano de manejo" in doc_404.text_markdown
        assert not any(k.startswith("_") for k in doc_404.model_dump())

        # 2) DOU returns Azion az_botm block HTML (missing div.texto-dou) -> falls back to _govbr_pdf_url
        scraper_bot = make_scraper(ICMBioScraper)
        scraper_bot.http.request = AsyncMock(
            side_effect=[
                make_mock_response(
                    "<html><body><div id='az_botm'>404</div></body></html>"
                ),
                make_mock_response(pdf, content_type="application/pdf"),
            ]
        )
        doc_bot = await scraper_bot.fetch(ref)
        assert doc_bot.document_url == fallback_url
        assert (doc_bot.raw, doc_bot.raw_ext) == (pdf, ".pdf")
        assert "plano de manejo" in doc_bot.text_markdown

        # 3) DOU succeeds -> fallback PDF is never fetched and _govbr_pdf_url is stripped
        scraper_ok = make_scraper(ICMBioScraper)
        scraper_ok.http.request = AsyncMock(side_effect=[make_mock_response(_ARTICLE)])
        doc_ok = await scraper_ok.fetch(ref)
        assert doc_ok.document_url == dou_url
        assert doc_ok.raw_ext == ".html"
        assert scraper_ok.http.request.await_count == 1
        assert not any(k.startswith("_") for k in doc_ok.model_dump())

    async def test_fetch_direct_govbr_pdf_ref(self):
        scraper = make_scraper(ICMBioScraper)
        pdf = _pdf()
        pdf_url = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2018/portaria_1161_26_de_dezembro_2018.pdf"
        scraper.http.request = AsyncMock(
            return_value=make_mock_response(pdf, content_type="application/pdf")
        )
        doc = await scraper.fetch(_ref(pdf_url))
        assert doc.document_url == pdf_url
        assert (doc.raw, doc.raw_ext) == (pdf, ".pdf")
        assert "plano de manejo" in doc.text_markdown

    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            (
                "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2012/Rebio_das_perobas-port.pdf",
                "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2012/rebio_das_perobas-port.pdf",
            ),
            (
                "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2012/flona_araripe-Apodi-port.pdf",
                "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2012/flona_araripe-apodi-port.pdf",
            ),
            (
                "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2012/rppn_Odir_zanellato-port.pdf",
                "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2012/rppn_odir_zanellato-port.pdf",
            ),
            (
                "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2018/Portaria_181_de_06_de_mar%C3%A7o_de_2018.pdf",
                "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2018/portaria_181_de_06_de_marco_de_2018.pdf",
            ),
            (
                "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2018/portaria_n%C2%BA_1163_27_dezembro_2018.pdf",
                "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2018/portaria_no_1163_27_dezembro_2018.pdf",
            ),
            (
                "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2015/portaria_17_de_09_de_março_de_2015.pdf",
                "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2015/portaria_17_de_09_de_marco_de_2015.pdf",
            ),
            (
                "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2012/portaria1252012.pdf",
                None,
            ),
            (
                "https://www.gov.br/mma/pt-br/Portaria_1.pdf",
                None,
            ),
            (
                "https://www.in.gov.br/icmbio/Portaria_1.pdf",
                None,
            ),
            (
                "https://www.gov.br/icmbio/pt-br/..%2Fsecret%2FPortaria.pdf",
                None,
            ),
        ],
    )
    def test_normalize_govbr_pdf_url(self, url, expected):
        assert ICMBioScraper._normalize_govbr_pdf_url(url) == expected

    async def test_fetch_govbr_pdf_retries_plone_normalized_url_on_404(self):
        pdf = _pdf()
        raw_url = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2012/Rebio_das_perobas-port.pdf"
        norm_url = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2012/rebio_das_perobas-port.pdf"
        scraper = make_scraper(ICMBioScraper)
        scraper.http.request = AsyncMock(
            side_effect=[
                HttpError(raw_url, 404, "Not Found"),
                make_mock_response(pdf, content_type="application/pdf"),
            ]
        )
        doc = await scraper.fetch(_ref(raw_url))
        assert doc.document_url == norm_url
        assert (doc.raw, doc.raw_ext) == (pdf, ".pdf")
        assert [c.args[0] for c in scraper.http.request.await_args_list] == [
            raw_url,
            norm_url,
        ]

    async def test_fetch_govbr_pdf_preserves_working_uppercase_and_skips_redundant_404_or_503(
        self,
    ):
        pdf = _pdf()
        # 1) Uppercase 2023 gov.br PDF that works raw does not trigger any fallback request.
        ok_upper = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2023/arquivos/PORTARIA_ICMBIO_N__1.293__DE_18_DE_ABRIL_DE_2023.pdf"
        scraper_ok = make_scraper(ICMBioScraper)
        scraper_ok.http.request = AsyncMock(
            return_value=make_mock_response(pdf, content_type="application/pdf")
        )
        doc_ok = await scraper_ok.fetch(_ref(ok_upper))
        assert doc_ok.document_url == ok_upper
        assert scraper_ok.http.request.await_count == 1

        # 2) Already-normalized 404 PDF fails immediately without a redundant retry.
        missing_lower = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2012/portaria1252012.pdf"
        scraper_404 = make_scraper(ICMBioScraper)
        scraper_404.http.request = AsyncMock(
            side_effect=HttpError(missing_lower, 404, "Not Found")
        )
        with pytest.raises(HttpError) as exc_404:
            await scraper_404.fetch(_ref(missing_lower))
        assert exc_404.value.status == 404
        assert scraper_404.http.request.await_count == 1

        # 3) Non-404 error (503) on mixed-case PDF does NOT trigger filename normalization.
        mixed_503 = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2012/Rebio_das_perobas-port.pdf"
        scraper_503 = make_scraper(ICMBioScraper)
        scraper_503.http.request = AsyncMock(
            side_effect=HttpError(mixed_503, 503, "Service Unavailable")
        )
        with pytest.raises(HttpError) as exc_503:
            await scraper_503.fetch(_ref(mixed_503))
        assert exc_503.value.status == 503
        assert scraper_503.http.request.await_count == 1

    async def test_fetch_dou_fallback_also_retries_plone_normalized_govbr_pdf_on_404(
        self,
    ):
        pdf = _pdf()
        dou_url = "https://www.in.gov.br/web/dou/-/portaria-n-1-163-de-27-de-dezembro-de-2018-1"
        raw_fallback = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2018/portaria_n%C2%BA_1163_27_dezembro_2018.pdf"
        norm_fallback = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2018/portaria_no_1163_27_dezembro_2018.pdf"
        ref = {**_ref(dou_url), "_govbr_pdf_url": raw_fallback}
        scraper = make_scraper(ICMBioScraper)
        scraper.http.request = AsyncMock(
            side_effect=[
                HttpError(dou_url, 404, "Not Found"),
                HttpError(raw_fallback, 404, "Not Found"),
                make_mock_response(pdf, content_type="application/pdf"),
            ]
        )
        doc = await scraper.fetch(ref)
        assert doc.document_url == norm_fallback
        assert (doc.raw, doc.raw_ext) == (pdf, ".pdf")
        assert [c.args[0] for c in scraper.http.request.await_args_list] == [
            dou_url,
            raw_fallback,
            norm_fallback,
        ]

    async def test_anexo_does_not_hijack_portaria_and_ghost_anchor_is_ignored(self):
        scraper = make_scraper(ICMBioScraper, years=range(2020, 2021))
        anexo_url = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2020/anexo_1_portaria_895_23set2020.pdf"
        main_url = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2020/portaria_895_23set2020.pdf"
        ghost_url = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2020/ghost.pdf"
        real_row_url = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2020/arie-port.pdf"
        html = f"""
        <html><body><table>
          <tr><td><a href="{anexo_url}">Anexo I</a></td><td>Portaria de 23 de setembro</td></tr>
          <tr><td><a href="{main_url}">895/2020</a></td><td>Portaria de 23 de setembro</td><td>Acordo de Gestão.</td></tr>
          <tr><td><a href="{real_row_url}">Portaria de 05 de Janeiro</a><a href="{ghost_url}"></a></td><td>03/2020</td></tr>
        </table></body></html>
        """
        scraper.http.request = AsyncMock(return_value=make_mock_response(html))
        archive = await scraper._get_govbr_archive(2020)
        assert archive[("portaria", "895", 2020)].url == main_url
        assert archive[("portaria", "3", 2020)].url == real_row_url

    async def test_portaria_conjunta_and_mma_do_not_match_icmbio_portaria(self):
        scraper = make_scraper(ICMBioScraper, years=range(2020, 2021))
        govbr_2020_url = GOVBR_PORTARIAS_URL.format(year=2020)
        pdf_256 = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2020/portaria_256_1abr2020.pdf"
        pdf_407 = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2020/portaria_407_10abr2020.pdf"
        html_2020 = f"""
        <html><body><table>
          <tr><td><a href="{pdf_256}">256/2020</a></td><td>Portaria de 1 de abril</td></tr>
          <tr><td><a href="{pdf_407}">407/2020</a></td><td>Portaria de 10 de abril</td></tr>
        </table></body></html>
        """
        pbi_rows = [
            # Portaria MMA whose DOU slug omits "MMA" -> MUST NOT attach ICMBio Portaria 256!
            [
                "em vigência",
                _epoch_ms(2020, 6, 10),
                "DOU 110",
                "Ementa MMA",
                "https://www.in.gov.br/en/web/dou/-/portaria-n-256-de-10-de-junho-de-2020-261279220",
                "Portaria MMA 256 de 2020",
                "Gestão",
            ],
            # Portaria Conjunta -> MUST NOT attach plain ICMBio Portaria 407!
            [
                "em vigência",
                _epoch_ms(2020, 10, 25),
                "DOU 205",
                "Ementa Conjunta",
                "https://www.in.gov.br/web/dou/-/portaria-conjunta-n-407-de-19-de-outubro-de-2020-47099425",
                "Portaria Conjunta MMA/ICMBio 407 de 2020",
                "Gestão",
            ],
        ]

        async def fake_request(url, method="GET", **kwargs):
            if url == QUERY_URL:
                return make_mock_json_response(_powerbi_body(pbi_rows))
            if url == govbr_2020_url:
                return make_mock_response(html_2020)
            raise HttpError(url, 404, "Not Found")

        scraper.http.request = AsyncMock(side_effect=fake_request)
        refs = [ref async for ref in scraper.list_documents(None)]
        by_url = {r["document_url"]: r for r in refs}
        assert (
            "_govbr_pdf_url"
            not in by_url[
                "https://www.in.gov.br/en/web/dou/-/portaria-n-256-de-10-de-junho-de-2020-261279220"
            ]
        )
        assert (
            "_govbr_pdf_url"
            not in by_url[
                "https://www.in.gov.br/web/dou/-/portaria-conjunta-n-407-de-19-de-outubro-de-2020-47099425"
            ]
        )
        # Both ICMBio Portarias 256 and 407 are still supplemented cleanly!
        assert pdf_256 in by_url
        assert pdf_407 in by_url

    async def test_cloned_year_pages_deduplicate_and_post_2024_skips_govbr(self):
        # Cloned portarias-2024 listing 2023 PDFs yields zero duplicates across 2023..2024
        scraper = make_scraper(ICMBioScraper, years=range(2023, 2025))
        pdf_231 = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2023/arquivos/Portaria_ICMBio_n__231__de_23_de_janeiro_de_2023.pdf"
        cloned_html = f'<html><body><p><a href="{pdf_231}">Portaria nº 231, de 23 de janeiro de 2023</a></p></body></html>'

        async def fake_request(url, method="GET", **kwargs):
            if url == QUERY_URL:
                return make_mock_json_response(_powerbi_body([]))
            return make_mock_response(cloned_html)

        scraper.http.request = AsyncMock(side_effect=fake_request)
        refs = [ref async for ref in scraper.list_documents(None)]
        assert len(refs) == 1
        assert refs[0]["year"] == 2023
        assert refs[0]["document_url"] == pdf_231

        # Requesting only 2025 makes zero gov.br HTTP requests
        scraper_2025 = make_scraper(ICMBioScraper, years=range(2025, 2026))
        pbi_2025 = [
            [
                "em vigência",
                _epoch_ms(2025, 5, 1),
                "DOU 80",
                "Ementa 2025",
                "https://www.in.gov.br/web/dou/-/portaria-n-10-de-1-de-maio-de-2025-12345",
                "Portaria ICMBio 10 de 2025",
                "Gestão",
            ]
        ]
        scraper_2025.http.request = AsyncMock(
            return_value=make_mock_json_response(_powerbi_body(pbi_2025))
        )
        refs_2025 = [ref async for ref in scraper_2025.list_documents(None)]
        assert len(refs_2025) == 1
        scraper_2025.http.request.assert_awaited_once()

    async def test_govbr_503_degrades_gracefully_caches_and_isolates_search_errors(
        self,
    ):
        from legisbr.core.query import Query
        from legisbr.core.store import Store

        govbr_2015_url = GOVBR_PORTARIAS_URL.format(year=2015)
        govbr_2016_url = GOVBR_PORTARIAS_URL.format(year=2016)
        pdf_2016 = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2016/portaria_55_10_maio_2016.pdf"
        html_2016 = f'<html><body><table><tr><td><a href="{pdf_2016}">55/2016</a></td><td>Portaria de 10 de maio</td><td>Suplemento 2016.</td></tr></table></body></html>'
        dou_2015_a = (
            "https://www.in.gov.br/web/dou/-/portaria-n-10-de-10-de-marco-de-2015-1"
        )
        dou_2015_b = (
            "https://www.in.gov.br/web/dou/-/portaria-n-11-de-11-de-marco-de-2015-2"
        )
        dou_2016 = (
            "https://www.in.gov.br/web/dou/-/portaria-n-20-de-20-de-abril-de-2016-3"
        )
        pbi_rows = [
            [
                "em vigência",
                _epoch_ms(2015, 3, 10),
                "DOU 46",
                "Ementa 2015 A",
                dou_2015_a,
                "Portaria ICMBio 10 de 2015",
                "Gestão",
            ],
            [
                "em vigência",
                _epoch_ms(2015, 3, 11),
                "DOU 47",
                "Ementa 2015 B",
                dou_2015_b,
                "Portaria ICMBio 11 de 2015",
                "Gestão",
            ],
            [
                "em vigência",
                _epoch_ms(2016, 4, 20),
                "DOU 75",
                "Ementa 2016",
                dou_2016,
                "Portaria ICMBio 20 de 2016",
                "Gestão",
            ],
        ]

        # 1) Normal listing: 503 on portarias-2015 is reported once per pass without
        #    permanently poisoning _govbr_archives, and all 2015/2016 PowerBI/DOU norms
        #    + 2016 gov.br supplement still yield.
        govbr_2015_hits = 0
        fail_2015 = True
        pdf_2015 = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2015/portaria_99_15_marco_2015.pdf"
        html_2015 = f'<html><body><table><tr><td><a href="{pdf_2015}">99/2015</a></td><td>Portaria de 15 de março</td><td>Suplemento 2015.</td></tr></table></body></html>'

        async def fake_request(url, method="GET", **kwargs):
            nonlocal govbr_2015_hits
            if url == QUERY_URL:
                return make_mock_json_response(_powerbi_body(pbi_rows))
            if url == govbr_2015_url:
                govbr_2015_hits += 1
                if fail_2015:
                    raise HttpError(url, 503, "Service Unavailable")
                return make_mock_response(html_2015)
            if url == govbr_2016_url:
                return make_mock_response(html_2016)
            raise HttpError(url, 404, "Not Found")

        store = Store(":memory:", save_raw=False)
        scraper = make_scraper(ICMBioScraper, store=store, years=range(2015, 2017))
        scraper.http.request = AsyncMock(side_effect=fake_request)
        async with store:
            refs = [ref async for ref in scraper.list_documents(None)]
            assert govbr_2015_hits == 1
            assert 2015 not in scraper._govbr_archives
            assert scraper._result.errors == 1
            assert {r["document_url"] for r in refs} == {
                dou_2015_a,
                dou_2015_b,
                dou_2016,
                pdf_2016,
            }
            cur = store.connection.execute("SELECT year, url FROM errors")
            assert [tuple(row) for row in cur.fetchall()] == [(2015, govbr_2015_url)]

            # Subsequent call recovers once the transient 503 clears.
            fail_2015 = False
            refs_retry = [ref async for ref in scraper.list_documents(None)]
            assert govbr_2015_hits == 2
            assert 2015 in scraper._govbr_archives
            assert pdf_2015 in {r["document_url"] for r in refs_retry}

            # HTTP 404 IS permanently cached as {} so absent years are not re-fetched.
            assert await scraper._get_govbr_archive(2014) == {}
            assert scraper._govbr_archives[2014] == {}

        # 2) search_refs(): 503 routes to on_error without polluting self.store!
        fail_2015 = True
        govbr_2015_hits = 0
        search_store = Store(":memory:", save_raw=False)
        search_scraper = make_scraper(
            ICMBioScraper, store=search_store, years=range(2015, 2017)
        )
        search_scraper.http.request = AsyncMock(side_effect=fake_request)
        search_errors: list[tuple[dict, Exception]] = []
        async with search_store:
            found = [
                ref
                async for ref in search_scraper.search_refs(
                    Query(years=range(2015, 2017)),
                    on_error=lambda r, exc: search_errors.append((r, exc)),
                )
            ]
            assert govbr_2015_hits == 1
            assert len(search_errors) == 1
            assert search_errors[0][0] == {"year": 2015, "document_url": govbr_2015_url}
            assert isinstance(search_errors[0][1], HttpError)
            assert {r["document_url"] for r in found} == {
                dou_2015_a,
                dou_2015_b,
                dou_2016,
                pdf_2016,
            }
            assert search_scraper._result.errors == 0
            assert (
                search_store.connection.execute(
                    "SELECT COUNT(*) FROM errors"
                ).fetchone()[0]
                == 0
            )

    async def test_search_refs_only_fetches_requested_govbr_archive_years(self):
        from legisbr.core.query import Query

        requested_urls: list[str] = []
        govbr_2020_url = GOVBR_PORTARIAS_URL.format(year=2020)
        pdf_2020 = "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/legislacao/portarias/portarias-2020/portaria_77_10_maio_2020.pdf"
        html_2020 = f'<html><body><table><tr><td><a href="{pdf_2020}">77/2020</a></td><td>Portaria de 10 de maio</td><td>Suplemento 2020.</td></tr></table></body></html>'
        dou_2024 = (
            "https://www.in.gov.br/web/dou/-/portaria-n-10-de-10-de-marco-de-2024-1"
        )
        dou_2020 = (
            "https://www.in.gov.br/web/dou/-/portaria-n-20-de-20-de-abril-de-2020-2"
        )
        pbi_rows = [
            [
                "em vigência",
                _epoch_ms(2024, 3, 10),
                "DOU 46",
                "Ementa 2024",
                dou_2024,
                "Portaria ICMBio 10 de 2024",
                "Gestão",
            ],
            [
                "em vigência",
                _epoch_ms(2020, 4, 20),
                "DOU 75",
                "Ementa 2020",
                dou_2020,
                "Portaria ICMBio 20 de 2020",
                "Gestão",
            ],
        ]

        async def fake_request(url, method="GET", **kwargs):
            requested_urls.append(url)
            if url == QUERY_URL:
                return make_mock_json_response(_powerbi_body(pbi_rows))
            if url == govbr_2020_url:
                return make_mock_response(html_2020)
            raise AssertionError(f"Unexpected gov.br fetch for unrelated year: {url}")

        scraper = make_scraper(ICMBioScraper, years=range(2011, 2026))
        scraper.http.request = AsyncMock(side_effect=fake_request)
        refs = [ref async for ref in scraper.search_refs(Query(years=2020))]
        assert {r["document_url"] for r in refs} == {dou_2020, pdf_2020}
        assert requested_urls == [QUERY_URL, govbr_2020_url]


INTEGRATION_YEAR = 2026
EXPECTED_MIN_DOCS_2026 = 30
