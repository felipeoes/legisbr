"Parser and metadata regression tests for santa_catarina_scraper."

from __future__ import annotations

import pytest
from conftest import make_mock_response, make_scraper
from parser_assertions import (
    ScraperClassTests,
    SituationsConstantTests,
    TypesConstantTests,
)

from legisbr.core.query import Query
from legisbr.core.scraper import BaseScraper
from legisbr.scrapers.states.sc import SITUATIONS, TYPES, SantaCatarinaScraper


def _make_scraper(**kwargs) -> SantaCatarinaScraper:
    """Instantiate SantaCatarinaScraper with injected dependencies."""
    return make_scraper(SantaCatarinaScraper, **kwargs)


class TestTypesConstant(TypesConstantTests):
    TYPES = TYPES
    EXPECTED_COUNT = 3
    REQUIRED_KEYS = {"Constituição Estadual", "Legislativo", "Executivo"}
    REQUIRE_INT_VALUES = False


class TestSituationsConstant(SituationsConstantTests):
    SITUATIONS = SITUATIONS
    EXPECTED_TYPE = list
    EXPECTED_EMPTY = True


class TestClassAttributes(ScraperClassTests):
    SCRAPER_CLS = SantaCatarinaScraper
    STATE_NAME = "Santa Catarina"


_FOOTER = (
    '<footer><ul><li><a href="/ato-normativo/legislativo/52785">Completa</a></li>'
    '<li><a href="/ato-normativo/legislativo/52785">Constituição</a></li></ul></footer>'
)


def _listing(cards: str = "") -> str:
    """Every listing page repeats the constitution links in its footer."""
    return f"<html><body><p>Resultados da Pesquisa</p>{cards}{_FOOTER}</body></html>"


def _card(href: str, title: str) -> str:
    return (
        f'<div class="mb-3 card"><div class="card-body"><div class="card-title h5">'
        f'<span class="external-link-wrapper"><a href="{href}">{title}</a></span>'
        f"</div></div></div>"
    )


class TestListing:
    async def test_footer_constitution_links_are_not_listed(self):
        scraper = _make_scraper()
        scraper.http.request.side_effect = [
            make_mock_response(
                _listing(_card("/ato-normativo/legislativo/1", "LEI Nº 1"))
            ),
            make_mock_response(_listing()),
        ]
        refs = [
            ref async for ref in scraper.list_type(2024, "Legislativo", "legislativo")
        ]
        assert [ref["title"] for ref in refs] == ["LEI Nº 1"]

    async def test_constitution_listed_once(self):
        scraper = _make_scraper()
        scraper.http.request.side_effect = [
            make_mock_response(
                _listing(_card("/ato-normativo/legislativo/1", "LEI Nº 1"))
            ),
            make_mock_response(_listing()),
            make_mock_response(
                _listing(_card("/ato-normativo/executivo/2", "DEC-000002 01/01/2024"))
            ),
            make_mock_response(_listing()),
        ]
        refs = [ref async for ref in scraper.list_documents(2024)]
        constitutions = [ref for ref in refs if "52785" in ref["document_url"]]
        assert len(constitutions) == 1
        assert constitutions[0]["type"] == "Constituição Estadual"
        assert len(refs) == 3

    async def test_malformed_listing_raises(self):
        scraper = _make_scraper()
        scraper.http.request.side_effect = [make_mock_response("<html>erro</html>")]
        with pytest.raises(ValueError, match="listing"):
            [ref async for ref in scraper.list_type(2024, "Executivo", "executivo")]

    async def test_new_exibindo_and_nenhum_resultado_listing_pages(self):
        scraper = _make_scraper()
        page1 = (
            "<html><body><p>Exibindo 1 - 5 de 264</p>"
            f"{_card('/ato-normativo/legislativo/10', 'LEI Nº 10')}"
            f"{_FOOTER}</body></html>"
        )
        page2 = (
            f"<html><body><p>Nenhum resultado encontrado.</p>{_FOOTER}</body></html>"
        )
        scraper.http.request.side_effect = [
            make_mock_response(page1),
            *(make_mock_response(page2) for _ in range(5)),
        ]
        refs = [
            ref async for ref in scraper.list_type(2012, "Legislativo", "legislativo")
        ]
        assert [ref["title"] for ref in refs] == ["LEI Nº 10"]

    async def test_listing_uses_page_size_50_parallel_paginate_and_deterministic_dedup(
        self,
    ):
        import asyncio
        from urllib.parse import parse_qs, urlsplit

        scraper = _make_scraper(workers=4)
        active = 0
        max_active = 0
        requested_urls: list[str] = []

        async def fake_request(url: str, **_kwargs: object):
            nonlocal active, max_active
            requested_urls.append(url)
            q = parse_qs(urlsplit(url).query)
            page = int(q["page"][0])
            if page == 1:
                cards = _card("/ato-normativo/legislativo/1", "LEI Nº 1") + _card(
                    "/ato-normativo/legislativo/2", "LEI Nº 2"
                )
                return make_mock_response(
                    f"<html><body><p>Exibindo 1 - 50 de 200</p>{cards}{_FOOTER}</body></html>"
                )
            active += 1
            max_active = max(max_active, active)
            try:
                # Reverse sleep so later pages finish first; output order must still be deterministic!
                await asyncio.sleep(0.03 if page == 2 else 0.01)
                if page == 2:
                    # Repeats href /2 from page 1 and duplicates /3 within page 2.
                    cards = (
                        _card("/ato-normativo/legislativo/2", "LEI Nº 2")
                        + _card("/ato-normativo/legislativo/3", "LEI Nº 3")
                        + _card("/ato-normativo/legislativo/3", "LEI Nº 3")
                    )
                elif page == 3:
                    # Repeats /3 from page 2 and adds /4.
                    cards = _card("/ato-normativo/legislativo/3", "LEI Nº 3") + _card(
                        "/ato-normativo/legislativo/4", "LEI Nº 4"
                    )
                elif page == 4:
                    cards = _card("/ato-normativo/legislativo/5", "LEI Nº 5")
                else:
                    return make_mock_response(
                        f"<html><body><p>Nenhum resultado encontrado.</p>{_FOOTER}</body></html>"
                    )
                return make_mock_response(
                    f"<html><body><p>Exibindo {(page - 1) * 50 + 1} - {page * 50} de 200</p>{cards}{_FOOTER}</body></html>"
                )
            finally:
                active -= 1

        scraper.http.request.side_effect = fake_request
        refs = [
            ref async for ref in scraper.list_type(2024, "Legislativo", "legislativo")
        ]

        assert [ref["title"] for ref in refs] == [
            "LEI Nº 1",
            "LEI Nº 2",
            "LEI Nº 3",
            "LEI Nº 4",
            "LEI Nº 5",
        ]
        assert all("_href" not in ref for ref in refs)
        assert len(requested_urls) == 4
        assert all("&pageSize=50&sort=data_desc" in url for url in requested_urls)
        assert max_active >= 2

    async def test_listing_parses_dot_formatted_total_and_skips_page2_for_single_page(
        self,
    ):
        scraper = _make_scraper(workers=4)

        async def fake_request(url: str, **_kwargs: object):
            from urllib.parse import parse_qs, urlsplit

            page = int(parse_qs(urlsplit(url).query)["page"][0])
            if page > 25:
                return make_mock_response(
                    f"<html><body><p>Nenhum resultado encontrado.</p>{_FOOTER}</body></html>"
                )
            return make_mock_response(
                f"<html><body><p>Exibindo 1 - 50 de 1.001</p>"
                f"{_card(f'/ato-normativo/executivo/{page}', f'DEC-{page:06d} 01/01/2024')}"
                f"{_FOOTER}</body></html>"
            )

        scraper.http.request.side_effect = fake_request
        refs = [ref async for ref in scraper.list_type(2024, "Executivo", "executivo")]
        # calc_pages(1001, 50) == 21 pages.
        assert len(refs) == 21
        assert scraper.http.request.await_count == 21

        # Single page (total <= 50) makes only 1 HTTP request.
        scraper.http.request.reset_mock()
        scraper.http.request.side_effect = [
            make_mock_response(
                "<html><body><p>Exibindo 1 - 10 de 10</p>"
                f"{_card('/ato-normativo/executivo/99', 'DEC-000099 01/01/2024')}"
                f"{_FOOTER}</body></html>"
            )
        ]
        single = [
            ref async for ref in scraper.list_type(2024, "Executivo", "executivo")
        ]
        assert len(single) == 1
        assert scraper.http.request.await_count == 1

    async def test_empty_icon_link_before_titled_link_is_not_shadowed(self):
        scraper = _make_scraper()
        card_with_icon_first = (
            '<div class="mb-3 card"><div class="card-body"><div class="card-title h5">'
            '<a href="/ato-normativo/legislativo/42"><svg></svg></a>'
            '<span class="external-link-wrapper">'
            '<a href="/ato-normativo/legislativo/42">LEI Nº 42</a>'
            "</span></div></div></div>"
        )
        page1 = f"<html><body><p>Exibindo 1 - 1 de 1</p>{card_with_icon_first}{_FOOTER}</body></html>"
        page2 = (
            f"<html><body><p>Nenhum resultado encontrado.</p>{_FOOTER}</body></html>"
        )
        scraper.http.request.side_effect = [
            make_mock_response(page1),
            make_mock_response(page2),
        ]
        refs = [
            ref async for ref in scraper.list_type(2012, "Legislativo", "legislativo")
        ]
        assert len(refs) == 1
        assert refs[0]["title"] == "LEI Nº 42"
        assert (
            refs[0]["document_url"]
            == "https://leis.alesc.sc.gov.br/ato-normativo/legislativo/42"
        )


def _doc_page(title: str) -> str:
    return (
        f"<html><head><title>{title}</title></head><body><nav>menu</nav>"
        f"<p>{title}</p><p>Art. 1º Fica regulamentado o procedimento administrativo "
        "estadual de teste.</p></body></html>"
    )


class TestFetch:
    @staticmethod
    def _ref(
        title: str, url: str = "https://leis.alesc.sc.gov.br/ato-normativo/executivo/1"
    ) -> dict:
        return {
            "year": 2012,
            "type": "Executivo",
            "title": title,
            "document_url": url,
            "situation": "Não consta",
        }

    @pytest.mark.parametrize(
        ("title", "expected"),
        [
            ("DEC-000952 08/05/2012", "Decreto"),
            ("DEL-000414 13/03/1947", "Decreto-Lei"),
            ("INT-000001 23/01/2012", "Instrução Normativa"),
            ("MPV-000180 28/04/2010", "Medida Provisória"),
            ("ONI-000001 07/03/2025", "Orientação Normativa"),
            ("PRT-001365 21/08/2002", "Portaria"),
            ("PRV-000001 09/08/2012", "Provimento"),
            ("RES-000006 03/12/2001", "Resolução"),
            ("LEI COMPLEMENTAR Nº 582, de 30 de novembro de 2012", "Lei Complementar"),
            ("ATO DA MESA Nº 191, de 12 de abril de 2012", "Ato da Mesa"),
        ],
    )
    async def test_type_from_site_code(self, title, expected):
        scraper = _make_scraper()
        body = _doc_page(title)
        scraper.http.request.side_effect = [make_mock_response(body)]
        doc = await scraper.fetch(self._ref(title))
        assert doc.type == expected
        assert doc.raw == body.encode()
        assert doc.raw_ext == ".html"
        assert "procedimento administrativo" in doc.text_markdown

    async def test_unknown_code_raises_instead_of_becoming_type(self):
        scraper = _make_scraper()
        scraper.http.request.side_effect = [make_mock_response(_doc_page("XYZ-000001"))]
        with pytest.raises(ValueError, match="XYZ"):
            await scraper.fetch(self._ref("XYZ-000001 23/01/2012"))

    async def test_constitution_keeps_its_type(self):
        scraper = _make_scraper()
        title = "CONSTITUIÇÃO DO ESTADO DE SANTA CATARINA DE 1989"
        scraper.http.request.side_effect = [make_mock_response(_doc_page(title))]
        ref = {
            **self._ref(title),
            "type": "Constituição Estadual",
            "_constitution": True,
        }
        doc = await scraper.fetch(ref)
        assert doc.type == "Constituição Estadual"
        dumped = doc.model_dump()
        assert "constitution" not in dumped
        assert "_constitution" not in dumped

    async def test_populates_summary_and_situation_from_executivo_meta_tags(self):
        scraper = _make_scraper()
        html = (
            '<html><head><meta name="Ementa" content="APROVA A CLASSIFICAÇÃO DA\n  DESPESA PUBLICA.">'
            '<meta name="Vigente" content="Sim"></head>'
            "<body><p>DECRETO Nº 1.323</p><p>Art. 1º Fica aprovada a classificação da despesa estadual.</p></body></html>"
        )
        scraper.http.request.side_effect = [make_mock_response(html)]
        doc = await scraper.fetch(self._ref("DEC-001323 21/12/2012"))
        assert doc.summary == "APROVA A CLASSIFICAÇÃO DA DESPESA PUBLICA."
        assert doc.situation == "Vigente"

        html_nao = html.replace('content="Sim"', 'content="Nao"')
        scraper.http.request.side_effect = [make_mock_response(html_nao)]
        doc_nao = await scraper.fetch(self._ref("PRV-000001 09/08/2012"))
        assert doc_nao.situation == "Não vigente"

    async def test_populates_summary_and_revocation_from_legislativo_html(self):
        scraper = _make_scraper()
        html = (
            "<html><body>"
            "<p>Consolidada e Revogada pela Lei nº 16.719/2015</p>"
            '<p class="ementa">Institui o Dia Estadual\n do Garçom.</p>'
            "<p>Art. 1º Fica instituído o Dia Estadual do Garçom no Estado de Santa Catarina.</p>"
            "</body></html>"
        )
        scraper.http.request.side_effect = [make_mock_response(html)]
        doc = await scraper.fetch(
            self._ref(
                "LEI Nº 15.805, de 13 de abril de 2012",
                "https://leis.alesc.sc.gov.br/ato-normativo/legislativo/1",
            )
        )
        assert doc.summary == "Institui o Dia Estadual do Garçom."
        assert doc.situation == "Revogada"

    async def test_extracts_revocation_after_stripping_large_header_nav_chrome(self):
        scraper = _make_scraper()
        nav_items = "".join(f"<span>Item {i}</span>" for i in range(50))
        html = (
            f"<html><body><header><nav>{nav_items}</nav></header>"
            "<main>"
            "<p>Consolidada e Revogada pela Lei nº 16.719/2015</p>"
            '<p class="ementa">Institui norma de teste.</p>'
            "<p>Art. 1º Fica instituído o programa estadual de teste em Santa Catarina.</p>"
            "</main></body></html>"
        )
        scraper.http.request.side_effect = [make_mock_response(html)]
        doc = await scraper.fetch(
            self._ref(
                "LEI Nº 15.805, de 13 de abril de 2012",
                "https://leis.alesc.sc.gov.br/ato-normativo/legislativo/1",
            )
        )
        assert doc.situation == "Revogada"

    async def test_search_refs_narrows_to_requested_type_only(self):
        assert SantaCatarinaScraper.list_documents is BaseScraper.list_documents
        scraper = _make_scraper(years=range(1946, 2026))
        scraper.http.request.side_effect = [
            make_mock_response(
                _listing(_card("/ato-normativo/legislativo/1", "LEI Nº 1"))
            ),
            make_mock_response(_listing()),
        ]
        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2024, type="Legislativo"), strict_native=True
            )
        ]
        assert [ref["title"] for ref in refs] == ["LEI Nº 1"]
        called_urls = [call.args[0] for call in scraper.http.request.await_args_list]
        assert all("/legislativo?ano=2024" in url for url in called_urls)
        assert not any("/executivo" in url for url in called_urls)

        # Constitution is searchable by year 1989 with zero HTTP calls.
        scraper.http.request.reset_mock()
        const = [
            ref
            async for ref in scraper.search_refs(
                Query(years=1989, type="Constituição Estadual"), strict_native=True
            )
        ]
        assert len(const) == 1 and "52785" in const[0]["document_url"]
        scraper.http.request.assert_not_awaited()

    async def test_list_type_deduplicates_duplicate_hrefs_within_same_page(self):
        scraper = _make_scraper()
        dup_cards = _card("/ato-normativo/legislativo/1", "LEI Nº 1") + _card(
            "/ato-normativo/legislativo/1", "LEI Nº 1"
        )
        scraper.http.request.side_effect = [
            make_mock_response(_listing(dup_cards)),
            make_mock_response(_listing()),
        ]
        refs = [
            ref async for ref in scraper.list_type(2024, "Legislativo", "legislativo")
        ]
        assert len(refs) == 1

    async def test_search_refs_supports_real_norm_types_with_branch_narrowing(self):
        assert SantaCatarinaScraper.list_documents is BaseScraper.list_documents
        scraper = _make_scraper(years=range(1946, 2026))
        # Legislative norm type ("Lei") queries only /legislativo and excludes Lei Complementar.
        leg_cards = _card(
            "/ato-normativo/legislativo/1", "LEI Nº 15.805, de 13 de abril de 2024"
        ) + _card(
            "/ato-normativo/legislativo/2",
            "LEI COMPLEMENTAR Nº 582, de 30 de novembro de 2024",
        )
        scraper.http.request.side_effect = [
            make_mock_response(_listing(leg_cards)),
            make_mock_response(_listing()),
        ]
        leis = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2024, type="Lei"), strict_native=True
            )
        ]
        assert [ref["type"] for ref in leis] == ["Lei"]
        assert [ref["title"] for ref in leis] == [
            "LEI Nº 15.805, de 13 de abril de 2024"
        ]
        called_urls = [call.args[0] for call in scraper.http.request.await_args_list]
        assert all("/legislativo?ano=2024" in url for url in called_urls)

        # Executive norm type ("Decreto") queries only /executivo and filters out Portaria.
        scraper.http.request.reset_mock()
        exec_cards = _card(
            "/ato-normativo/executivo/10", "DEC-000952 08/05/2024"
        ) + _card("/ato-normativo/executivo/11", "PRT-001365 21/08/2024")
        scraper.http.request.side_effect = [
            make_mock_response(_listing(exec_cards)),
            make_mock_response(_listing()),
        ]
        decretos = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2024, type="Decreto"), strict_native=True
            )
        ]
        assert [ref["type"] for ref in decretos] == ["Decreto"]
        assert [ref["title"] for ref in decretos] == ["DEC-000952 08/05/2024"]
        called_urls = [call.args[0] for call in scraper.http.request.await_args_list]
        assert all("/executivo?ano=2024" in url for url in called_urls)

        # Unknown type returns early with 0 HTTP calls.
        scraper.http.request.reset_mock()
        unknown = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2024, type="TipoInexistente"), strict_native=True
            )
        ]
        assert unknown == []
        scraper.http.request.assert_not_awaited()

    async def test_search_refs_routes_paginate_errors_to_on_error_and_resets_handler(
        self,
    ):
        from urllib.parse import parse_qs, urlsplit

        from legisbr.core.http import HttpError
        from legisbr.core.scraper import _search_error_handler
        from legisbr.core.sink import ErrorRecord, NullSink

        store_errors: list[ErrorRecord] = []
        search_errors: list[tuple[dict, Exception]] = []
        scraper = _make_scraper(
            years=range(1946, 2026),
            workers=2,
            store=NullSink(on_error=store_errors.append),
        )

        async def fake_request(url: str, **_kwargs: object):
            page = int(parse_qs(urlsplit(url).query)["page"][0])
            if page == 1:
                # Include both a non-matching item (Lei Complementar) and a matching item (Lei)
                # so the non-matching branch is exercised before paginating page 2+.
                cards = _card(
                    "/ato-normativo/legislativo/1",
                    "LEI COMPLEMENTAR Nº 1, de 01 de janeiro de 2024",
                ) + _card(
                    "/ato-normativo/legislativo/2",
                    "LEI Nº 10, de 02 de janeiro de 2024",
                )
                return make_mock_response(
                    f"<html><body><p>Exibindo 1 - 50 de 150</p>{cards}{_FOOTER}</body></html>"
                )
            if page == 2:
                raise HttpError(url, 503, "Service Unavailable")
            cards = _card(
                "/ato-normativo/legislativo/3",
                "LEI Nº 30, de 03 de janeiro de 2024",
            )
            return make_mock_response(
                f"<html><body><p>Exibindo 101 - 150 de 150</p>{cards}{_FOOTER}</body></html>"
            )

        scraper.http.request.side_effect = fake_request

        refs: list[dict] = []
        async for ref in scraper.search_refs(
            Query(years=2024, type="Lei"),
            strict_native=True,
            on_error=lambda err_ref, exc: search_errors.append((err_ref, exc)),
        ):
            # ContextVar must be cleanly reset before yielding to caller.
            assert _search_error_handler.get() is None
            refs.append(ref)

        assert _search_error_handler.get() is None
        assert [r["title"] for r in refs] == [
            "LEI Nº 10, de 02 de janeiro de 2024",
            "LEI Nº 30, de 03 de janeiro de 2024",
        ]
        assert len(search_errors) == 1
        assert search_errors[0][0] == {"title": "listing page 2"}
        assert isinstance(search_errors[0][1], HttpError)
        assert store_errors == []
        assert scraper._result.errors == 0

        # Early return via limit also leaves _search_error_handler cleanly reset.
        limited = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2024, type="Lei", limit=1),
                strict_native=True,
                on_error=lambda err_ref, exc: search_errors.append((err_ref, exc)),
            )
        ]
        assert len(limited) == 1
        assert _search_error_handler.get() is None

    async def test_list_type_infers_real_norm_types_and_iter_year_refs_narrows_branches(
        self,
    ):
        scraper = _make_scraper(years=range(1946, 2026))
        leg_cards = _card(
            "/ato-normativo/legislativo/1", "LEI Nº 15.805, de 13 de abril de 2024"
        ) + _card(
            "/ato-normativo/legislativo/2",
            "LEI COMPLEMENTAR Nº 582, de 30 de novembro de 2024",
        )
        scraper.http.request.side_effect = [
            make_mock_response(_listing(leg_cards)),
            make_mock_response(_listing()),
        ]
        leg_refs = [
            ref async for ref in scraper.list_type(2024, "Legislativo", "legislativo")
        ]
        assert [r["type"] for r in leg_refs] == ["Lei", "Lei Complementar"]

        # _iter_year_refs narrows to /legislativo and filters to "Lei" only.
        scraper.http.request.reset_mock()
        scraper.http.request.side_effect = [
            make_mock_response(_listing(leg_cards)),
            make_mock_response(_listing()),
        ]
        only_leis = [r async for r in scraper._iter_year_refs(2024, ["Lei"])]
        assert [r["type"] for r in only_leis] == ["Lei"]
        assert all(
            "/legislativo?ano=2024" in call.args[0]
            for call in scraper.http.request.await_args_list
        )

        # Branch-wide filter ("Legislativo") yields all legislative norm types.
        scraper.http.request.reset_mock()
        scraper.http.request.side_effect = [
            make_mock_response(_listing(leg_cards)),
            make_mock_response(_listing()),
        ]
        branch_refs = [r async for r in scraper._iter_year_refs(2024, ["Legislativo"])]
        assert [r["type"] for r in branch_refs] == ["Lei", "Lei Complementar"]

        # Executive real norm type ("Decreto") queries only /executivo and emits real type.
        scraper.http.request.reset_mock()
        exec_cards = _card(
            "/ato-normativo/executivo/10", "DEC-000952 08/05/2024"
        ) + _card("/ato-normativo/executivo/11", "PRT-001365 21/08/2024")
        scraper.http.request.side_effect = [
            make_mock_response(_listing(exec_cards)),
            make_mock_response(_listing()),
        ]
        decretos = [r async for r in scraper._iter_year_refs(2024, ["Decreto"])]
        assert [r["type"] for r in decretos] == ["Decreto"]
        assert all(
            "/executivo?ano=2024" in call.args[0]
            for call in scraper.http.request.await_args_list
        )
