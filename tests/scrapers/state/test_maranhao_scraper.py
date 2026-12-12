"""Tests for MaranhaoAlemaScraper."""

from __future__ import annotations

from bs4 import BeautifulSoup
from conftest import make_scraper
from parser_assertions import TypesConstantTests

from legisbr.scrapers.states.ma import TYPES, JSFFormState, MaranhaoAlemaScraper


def _make_scraper(**kwargs) -> MaranhaoAlemaScraper:
    defaults = {"_rows_per_page": 10}
    return make_scraper(MaranhaoAlemaScraper, **{**defaults, **kwargs})


def _make_result_rows_html(
    *, count: int = 3, norm_label: str = "Lei Ordinária", start: int = 1
) -> str:
    rows = ""
    for idx in range(start, start + count):
        rows += f'\n        <tr class="ui-widget-content">\n            <td class="col-botao-acao-toogler"></td>\n            <td><label class="ui-outputlabel ui-widget">{11000 + idx}/2020</label></td>\n            <td><label class="ui-outputlabel ui-widget">{norm_label}</label></td>\n            <td><label class="ui-outputlabel ui-widget">PL {idx:03d}/2020</label></td>\n            <td><label class="ui-outputlabel ui-widget">{idx:02d}/01/2020</label></td>\n            <td><label class="ui-outputlabel ui-widget ementa">Ementa do doc {idx}</label></td>\n            <td><a href="/pdf/doc{idx}.pdf">PDF</a></td>\n        </tr>'
    return rows


def _make_search_page_html(
    *,
    total: int | None = None,
    rows_html: str = "",
    action: str = "/ged/busca.html?dswid=905",
    viewstate: str = "vs-1",
    clientwindow: str = "905",
    dispatcher: str = "dispatch-1",
) -> str:
    total_html = ""
    table_html = ""
    row_state_html = ""
    if total is not None:
        total_html = f'<div class="ui-datatable-header ui-widget-header ui-corner-top">Consulta de Documentos Eletrônicos - {total} registro(s) encontrado(s)</div>'
        table_html = f'<table id="table_resultados"><tbody>{rows_html}</tbody></table>'
        row_state_html = (
            '<input type="hidden" name="table_resultados_rowExpansionState" value="" />'
        )
    return f'\n    <html><body>\n        <form id="j_idt44" name="j_idt44" method="post" action="{action}">\n            <input type="hidden" name="j_idt44" value="j_idt44" />\n            <input type="hidden" name="j_idt46_dsprt" value="{dispatcher}" />\n            <input type="hidden" name="javax.faces.ViewState" value="{viewstate}" />\n            <input type="hidden" name="javax.faces.ClientWindow" value="{clientwindow}" />\n            {row_state_html}\n            <input id="in_tipo_doc_focus" name="in_tipo_doc_focus" type="text" value="" />\n            <select id="in_tipo_doc_input" name="in_tipo_doc_input">\n                <option value="1">Lei</option>\n                <option value="5">Emenda Constitucional</option>\n            </select>\n            <input id="in_nro_doc" name="in_nro_doc" type="text" value="" />\n            <input id="in_ano_doc" name="in_ano_doc" type="text" value="" />\n            <textarea id="ementa" name="ementa"></textarea>\n            <input id="in_nro_proj_lei" name="in_nro_proj_lei" type="text" value="" />\n            <input id="in_ano_proj_lei" name="in_ano_proj_lei" type="text" value="" />\n            <input id="in_ini_public_input" name="in_ini_public_input" type="text" value="" />\n            <input id="in_fim_public_input" name="in_fim_public_input" type="text" value="" />\n            <button id="j_idt72" name="j_idt72" type="submit"><span>Consultar</span></button>\n        </form>\n        {total_html}\n        {table_html}\n    </body></html>'


def _make_subtype_panel_html(field_name: str = "j_idt54") -> str:
    return f'\n    <div id="painel_tipo_doc">\n        <table id="{field_name}" role="presentation" class="ui-selectmanycheckbox ui-widget">\n            <tr>\n                <td>\n                    <input id="{field_name}:0" name="{field_name}" type="checkbox" value="2" checked="checked" />\n                    <label for="{field_name}:0">Lei Ordinária</label>\n                </td>\n            </tr>\n            <tr>\n                <td>\n                    <input id="{field_name}:1" name="{field_name}" type="checkbox" value="3" checked="checked" />\n                    <label for="{field_name}:1">Lei Complementar</label>\n                </td>\n            </tr>\n        </table>\n    </div>'


class TestTypesConstant(TypesConstantTests):
    TYPES = TYPES
    EXPECTED_COUNT = 6
    REQUIRED_KEYS = {"Constituição Estadual", "Lei"}
    REQUIRE_INT_VALUES = False

    def test_lei_is_dict_with_subtypes(self):
        assert isinstance(TYPES["Lei"], dict)
        assert TYPES["Lei"]["subtypes"] == {"Lei Ordinária": 2, "Lei Complementar": 3}


class TestFormParsing:
    def test_extract_form_state_reads_dynamic_fields(self):
        scraper = _make_scraper()
        soup = BeautifulSoup(_make_search_page_html(), "lxml")
        state = scraper._extract_form_state(soup)
        assert state is not None
        assert (
            state.action_url
            == "https://legislacao.al.ma.leg.br/ged/busca.html?dswid=905"
        )
        assert state.fields["j_idt44"] == "j_idt44"
        assert state.fields["j_idt46_dsprt"] == "dispatch-1"
        assert state.fields["javax.faces.ViewState"] == "vs-1"
        assert state.search_button_name == "j_idt72"

    def test_extract_subtypes_reads_field_name_and_values(self):
        scraper = _make_scraper()
        field_name, options = scraper._extract_subtypes(_make_subtype_panel_html())
        assert field_name == "j_idt54"
        assert options == {"Lei Ordinária": "2", "Lei Complementar": "3"}

    def test_build_search_payload_includes_dynamic_subtype_and_tokens(self):
        scraper = _make_scraper()
        state = JSFFormState(
            action_url="https://legislacao.al.ma.leg.br/ged/busca.html?dswid=905",
            fields={
                "j_idt44": "j_idt44",
                "j_idt46_dsprt": "dispatch-1",
                "javax.faces.ViewState": "vs-1",
                "javax.faces.ClientWindow": "905",
                "in_tipo_doc_focus": "",
                "in_nro_doc": "",
                "in_ano_doc": "",
                "ementa": "",
                "in_nro_proj_lei": "",
                "in_ano_proj_lei": "",
                "in_ini_public_input": "",
                "in_fim_public_input": "",
            },
            search_button_name="j_idt72",
        )
        payload = scraper._build_search_payload(
            state, 1, 2020, subtype_field_name="j_idt54", subtype_values=("3",)
        )
        assert ("j_idt54", "3") in payload
        assert ("in_ano_doc", "2020") in payload
        assert ("j_idt72", "") in payload
        assert ("javax.faces.ViewState", "vs-1") in payload


class TestGetDocsLinks:
    def test_parses_docs_from_results_html(self):
        scraper = _make_scraper()
        html = _make_result_rows_html(count=2, norm_label="Lei Complementar")
        docs = scraper._get_docs_links(html, "Lei")
        assert docs is not None
        assert len(docs) == 2
        assert docs[0]["title"] == "Lei Complementar - 11001/2020"
        assert docs[0]["project"] == "PL 001/2020"
        assert docs[0]["publication"] == "01/01/2020"
        assert docs[0]["summary"] == "Ementa do doc 1"
        assert docs[0]["_pdf_link"] == "https://legislacao.al.ma.leg.br/pdf/doc1.pdf"

    def test_empty_rows_return_empty_list(self):
        scraper = _make_scraper()
        docs = scraper._get_docs_links("<html><body></body></html>", "Lei")
        assert docs == []


async def test_constitution_pdf_link_is_resolved_while_listing():
    # Fetching the JSF constitution page during a search reset the shared
    # session and broke the concurrent Lei search, so listing resolves it first.
    from unittest.mock import AsyncMock

    from conftest import make_mock_response

    scraper = _make_scraper()
    page = '<object class="view-pdf-constituicao" data="/ged/cons.pdf"></object>'
    scraper.http.request = AsyncMock(return_value=make_mock_response(page))
    (ref,) = [
        ref
        async for ref in scraper.list_type(
            2024, "Constituição Estadual", TYPES["Constituição Estadual"]
        )
    ]
    assert ref["_pdf_link"] == "https://legislacao.al.ma.leg.br/ged/cons.pdf"
    scraper.fetch_pdf = AsyncMock(return_value="doc")
    scraper.http.request.reset_mock()
    assert await scraper.fetch(ref) == "doc"
    scraper.http.request.assert_not_called()


class TestMaranhaoRegressions:
    def test_extract_form_state_scopes_to_search_form(self):
        scraper = _make_scraper()
        html = (
            '<html><body><form action="/other"><input name="stray" value="x" /></form>'
            + _make_search_page_html().split("<html><body>", 1)[1]
        )
        state = scraper._extract_form_state(BeautifulSoup(html, "lxml"))
        assert state is not None
        assert "stray" not in state.fields

    def test_extract_form_state_picks_search_form_over_header_form_with_same_action(
        self,
    ):
        scraper = _make_scraper()
        header_form = (
            '<form id="j_idt27" name="j_idt27" method="post" action="/ged/busca.html?dswid=-1">'
            '<input type="hidden" name="j_idt27" value="j_idt27" />'
            '<input type="hidden" name="javax.faces.ViewState" value="vs-header" />'
            '<input type="hidden" name="javax.faces.ClientWindow" value="-1" />'
            "</form>"
        )
        search_body = _make_search_page_html(
            action="/ged/busca.html?dswid=-1",
            viewstate="vs-search",
            clientwindow="-1",
        ).split("<html><body>", 1)[1]
        html = f"<html><body>{header_form}{search_body}"
        state = scraper._extract_form_state(BeautifulSoup(html, "lxml"))
        assert state is not None
        assert state.fields["j_idt44"] == "j_idt44"
        assert "j_idt27" not in state.fields
        assert "in_tipo_doc_input" in state.fields
        assert "in_ano_doc" in state.fields
        assert state.fields["javax.faces.ViewState"] == "vs-search"
        assert state.search_button_name == "j_idt72"

    def test_get_total_docs_parses_dot_formatted_count(self):
        scraper = _make_scraper()
        soup = BeautifulSoup(
            "<div>Consulta - 1.234 registro(s) encontrado(s)</div>", "lxml"
        )
        assert scraper._get_total_docs(soup) == 1234

    async def test_search_refs_handles_lei_subtypes_and_lei_group(self):
        from unittest.mock import AsyncMock

        from conftest import make_mock_response

        from legisbr.core.query import Query

        scraper = _make_scraper()
        subtype_xml = (
            "<partial-response><changes>"
            f'<update id="painel_tipo_doc"><![CDATA[{_make_subtype_panel_html()}]]></update>'
            '<update id="javax.faces.ViewState"><![CDATA[vs-2]]></update>'
            "</changes></partial-response>"
        )

        async def fake_request(url: str, method: str = "GET", data=None, **_kw):
            if method == "GET":
                return make_mock_response(_make_search_page_html())
            pairs = dict(data or [])
            if pairs.get("javax.faces.partial.event") == "change":
                return make_mock_response(subtype_xml)
            subtype_val = pairs.get("j_idt54")
            label = "Lei Complementar" if subtype_val == "3" else "Lei Ordinária"
            return make_mock_response(
                _make_search_page_html(
                    total=1,
                    rows_html=_make_result_rows_html(count=1, norm_label=label),
                )
            )

        scraper.http.request = AsyncMock(side_effect=fake_request)

        ord_refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2020, type="Lei Ordinária"), strict_native=True
            )
        ]
        assert [r["type"] for r in ord_refs] == ["Lei Ordinária"]
        assert scraper.http.request.await_count == 3

        scraper.http.request.reset_mock()
        comp_refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2020, type="Lei Complementar"), strict_native=True
            )
        ]
        assert [r["type"] for r in comp_refs] == ["Lei Complementar"]
        assert scraper.http.request.await_count == 3

        scraper.http.request.reset_mock()
        lei_refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2020, type="Lei"), strict_native=True
            )
        ]
        assert [r["type"] for r in lei_refs] == ["Lei Ordinária", "Lei Complementar"]

    async def test_constitution_gating_in_list_type_and_search_refs(self):
        from unittest.mock import AsyncMock

        from conftest import make_mock_response

        from legisbr.core.query import Query

        page = '<object class="view-pdf-constituicao" data="/ged/cons.pdf"></object>'
        scraper = _make_scraper(years=range(1980, 2025))
        scraper.http.request = AsyncMock(return_value=make_mock_response(page))

        assert [
            r
            async for r in scraper.list_type(
                1980, "Constituição Estadual", TYPES["Constituição Estadual"]
            )
        ] == []
        scraper.http.request.assert_not_awaited()

        refs_1989 = [
            r
            async for r in scraper.list_type(
                1989, "Constituição Estadual", TYPES["Constituição Estadual"]
            )
        ]
        assert len(refs_1989) == 1 and refs_1989[0]["year"] == 1989

        # In search_refs, year=1989 finds Constitution even if scraper.years omits 1989,
        # and year=2024 does not fetch or emit 1989 Constitution.
        narrow_scraper = _make_scraper(years=range(2024, 2025))
        narrow_scraper.http.request = AsyncMock(return_value=make_mock_response(page))
        found_2024 = [
            r
            async for r in narrow_scraper.search_refs(
                Query(years=2024, type="Constituição Estadual"), strict_native=True
            )
        ]
        assert found_2024 == []
        narrow_scraper.http.request.assert_not_awaited()

        found_1989 = [
            r
            async for r in narrow_scraper.search_refs(
                Query(years=1989, type="Constituição Estadual"), strict_native=True
            )
        ]
        assert len(found_1989) == 1 and found_1989[0]["year"] == 1989

    async def test_jsf_lock_serializes_concurrent_search_refs(self):
        import asyncio
        from unittest.mock import AsyncMock

        from conftest import make_mock_response

        from legisbr.core.query import Query

        scraper = _make_scraper()
        active_sequences = 0
        max_concurrent = 0

        async def fake_request(url: str, method: str = "GET", data=None, **_kw):
            nonlocal active_sequences, max_concurrent
            if method == "GET":
                active_sequences += 1
                max_concurrent = max(max_concurrent, active_sequences)
                await asyncio.sleep(0.02)
                return make_mock_response(_make_search_page_html())
            await asyncio.sleep(0.02)
            active_sequences -= 1
            return make_mock_response(
                _make_search_page_html(
                    total=1,
                    rows_html=_make_result_rows_html(
                        count=1, norm_label="Emenda Constitucional"
                    ),
                )
            )

        scraper.http.request = AsyncMock(side_effect=fake_request)

        async def _collect():
            return [
                r
                async for r in scraper.search_refs(
                    Query(years=2020, type="Emenda Constitucional")
                )
            ]

        r1, r2 = await asyncio.gather(_collect(), _collect())
        assert len(r1) == 1 and len(r2) == 1
        assert max_concurrent == 1

    async def test_malformed_search_response_raises_while_zero_results_returns_empty(
        self,
    ):
        from unittest.mock import AsyncMock

        import pytest
        from conftest import make_mock_response

        # 1) POST returns unsubmitted form (no count header, no table_resultados, no empty marker) -> ValueError
        scraper = _make_scraper()
        scraper.http.request = AsyncMock(
            side_effect=[
                make_mock_response(_make_search_page_html()),
                make_mock_response(_make_search_page_html(total=None)),
            ]
        )
        with pytest.raises(ValueError, match="malformed results page"):
            _ = [
                r
                async for r in scraper.list_type(
                    2024, "Emenda Constitucional", TYPES["Emenda Constitucional"]
                )
            ]

        # 2) Valid 0-result response ("0 registro(s) encontrado(s)") -> clean []
        scraper_empty = _make_scraper()
        scraper_empty.http.request = AsyncMock(
            side_effect=[
                make_mock_response(_make_search_page_html()),
                make_mock_response(_make_search_page_html(total=0)),
            ]
        )
        refs = [
            r
            async for r in scraper_empty.list_type(
                2024, "Emenda Constitucional", TYPES["Emenda Constitucional"]
            )
        ]
        assert refs == []

    async def test_primefaces_growl_empty_marker_returns_empty_while_errors_and_malformed_raise(
        self,
    ):
        from unittest.mock import AsyncMock

        import pytest
        from conftest import make_mock_response

        from legisbr.core.query import Query

        base_form = _make_search_page_html(total=None)

        def _with_body_snippet(snippet: str) -> str:
            return base_form.replace("</body>", f"{snippet}</body>")

        # 1) Real ALEMA 0-result response: PrimeFaces Growl info script, no table_resultados.
        alema_empty_growl = _with_body_snippet(
            '<span id="growl"></span>'
            '<script id="growl_s" type="text/javascript">'
            '$(function(){PrimeFaces.cw("Growl","widget_growl",'
            '{id:"growl",sticky:false,life:6000,escape:true,keepAlive:false,'
            'msgs:[{summary:"Nenhum resultado encontrado. Verifique os dados informados '
            'ou entre em contato através da opção Fale Conosco.",'
            "detail:\"\",severity:'info',severityText:'Informação'}]});});"
            "</script>"
        )
        scraper = _make_scraper()
        scraper.http.request = AsyncMock(
            side_effect=[
                make_mock_response(_make_search_page_html()),
                make_mock_response(alema_empty_growl),
            ]
        )
        refs = [
            r
            async for r in scraper.list_type(
                2012,
                "Resolução Administrativa",
                TYPES["Resolução Administrativa"],
            )
        ]
        assert refs == []

        # Also verify search_refs reports zero errors on valid empty Growl page.
        errors: list[tuple[dict, Exception]] = []
        scraper_search = _make_scraper()
        scraper_search.http.request = AsyncMock(
            side_effect=[
                make_mock_response(_make_search_page_html()),
                make_mock_response(alema_empty_growl),
            ]
        )
        found = [
            r
            async for r in scraper_search.search_refs(
                Query(years=2012, type="Resolução Administrativa"),
                strict_native=True,
                on_error=lambda ref, exc: errors.append((ref, exc)),
            )
        ]
        assert found == []
        assert errors == []

        # 2) Visible HTML empty marker still returns [].
        visible_empty = _with_body_snippet(
            '<div class="ui-messages">Nenhum resultado encontrado</div>'
        )
        scraper_visible = _make_scraper()
        scraper_visible.http.request = AsyncMock(
            side_effect=[
                make_mock_response(_make_search_page_html()),
                make_mock_response(visible_empty),
            ]
        )
        assert [
            r
            async for r in scraper_visible.list_type(
                2012,
                "Resolução Administrativa",
                TYPES["Resolução Administrativa"],
            )
        ] == []

        # 3) Unsubmitted form with empty Growl (msgs:[]) -> ValueError.
        unsubmitted_empty_growl = _with_body_snippet(
            '<span id="growl"></span>'
            '<script id="growl_s" type="text/javascript">'
            '$(function(){PrimeFaces.cw("Growl","widget_growl",{id:"growl",msgs:[]});});'
            "</script>"
        )
        # 4) PrimeFaces Growl with severity:'error' (even if summary mentions empty text) -> ValueError.
        error_growl = _with_body_snippet(
            '<script id="growl_s" type="text/javascript">'
            '$(function(){PrimeFaces.cw("Growl","widget_growl",'
            '{id:"growl",msgs:[{summary:"Tipo de documento: campo obrigatório não informado.",'
            "detail:\"\",severity:'error',severityText:'Erro'}]});});"
            "</script>"
        )
        error_growl_with_empty_phrase = _with_body_snippet(
            '<script id="growl_s" type="text/javascript">'
            '$(function(){PrimeFaces.cw("Growl","widget_growl",'
            '{id:"growl",msgs:[{summary:"Erro interno: nenhum resultado encontrado.",'
            "detail:\"\",severity:'error',severityText:'Erro'}]});});"
            "</script>"
        )
        # 5) Visible JSF error banner alongside empty phrase -> ValueError.
        visible_jsf_error = _with_body_snippet(
            '<div class="ui-messages-error">Erro ao processar consulta</div>'
            "<div>Nenhum resultado encontrado</div>"
        )
        # 6) Unrelated non-Growl <script> or trailing code after msgs:[] -> ValueError.
        unrelated_script = _with_body_snippet(
            '<script type="text/javascript">'
            'const I18N = { empty: "Nenhum resultado encontrado" };'
            "</script>"
        )
        empty_growl_with_unrelated_js = _with_body_snippet(
            '<script id="growl_s" type="text/javascript">'
            '$(function(){PrimeFaces.cw("Growl","widget_growl",{id:"growl",msgs:[]});});'
            'const I18N = { empty: "Nenhum resultado encontrado" };'
            "</script>"
        )

        for bad_html in (
            unsubmitted_empty_growl,
            error_growl,
            error_growl_with_empty_phrase,
            visible_jsf_error,
            unrelated_script,
            empty_growl_with_unrelated_js,
        ):
            bad_scraper = _make_scraper()
            bad_scraper.http.request = AsyncMock(
                side_effect=[
                    make_mock_response(_make_search_page_html()),
                    make_mock_response(bad_html),
                ]
            )
            with pytest.raises(ValueError, match="malformed results page"):
                _ = [
                    r
                    async for r in bad_scraper.list_type(
                        2012,
                        "Resolução Administrativa",
                        TYPES["Resolução Administrativa"],
                    )
                ]

        # 7) HTTP 200 maintenance / error HTML without search form -> ValueError.
        maint_scraper = _make_scraper()
        maint_scraper.http.request = AsyncMock(
            side_effect=[
                make_mock_response(_make_search_page_html()),
                make_mock_response(
                    "<html><body><h1>Sistema em manutenção</h1></body></html>"
                ),
            ]
        )
        with pytest.raises(ValueError, match="did not return form state"):
            _ = [
                r
                async for r in maint_scraper.list_type(
                    2012,
                    "Resolução Administrativa",
                    TYPES["Resolução Administrativa"],
                )
            ]

    async def test_constitution_ref_uses_internal_underscore_flag(self):
        from unittest.mock import AsyncMock

        from conftest import make_mock_response

        scraper = _make_scraper()
        page = '<object class="view-pdf-constituicao" data="/ged/cons.pdf"></object>'
        scraper.http.request = AsyncMock(return_value=make_mock_response(page))
        (ref,) = [
            r
            async for r in scraper.list_type(
                2024, "Constituição Estadual", TYPES["Constituição Estadual"]
            )
        ]
        assert ref.get("_constitution") is True
        assert "constitution" not in ref
