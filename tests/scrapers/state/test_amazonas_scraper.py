"Parser and metadata regression tests for amazonas_scraper."

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from bs4 import BeautifulSoup
from conftest import make_mock_response, make_scraper
from parser_assertions import (
    ScraperClassTests,
    SituationsConstantTests,
    TypesConstantTests,
)

from legisbr.core.http import HttpError, Response
from legisbr.scrapers.states.am import SITUATIONS, TYPES, LegislaAMScraper


def _make_scraper(**kwargs) -> LegislaAMScraper:
    """Instantiate LegislaAMScraper with injected dependencies."""
    return make_scraper(LegislaAMScraper, **kwargs)


def _make_listing_soup(
    items: list[tuple[str, str]], date_text: str = "Publicada em 04 de janeiro de 2025"
) -> BeautifulSoup:
    """Build a minimal listing page BeautifulSoup with (title, href) rows."""
    rows = ""
    for title, href in items:
        rows += f'<li class="item-li"><h5>{title}</h5><p>{date_text}</p><a href="{href}">texto</a></li>'
    html = f"<html><body><ul>{rows}</ul></body></html>"
    return BeautifulSoup(html, "lxml")


def _make_error_soup() -> BeautifulSoup:
    html = '<html><body><div id="container"><h1>Error</h1></div></body></html>'
    return BeautifulSoup(html, "lxml")


def _make_doc_soup(text: str = "A" * 200) -> BeautifulSoup:
    """Build a minimal document page BeautifulSoup with norm text."""
    html = f'<html><body><div class="materia rounded"><p>{text}</p></div></body></html>'
    return BeautifulSoup(html, "lxml")


def _make_response(soup: BeautifulSoup) -> MagicMock:
    mock = MagicMock()
    mock.__bool__ = lambda s: True
    return mock


class TestTypesConstant(TypesConstantTests):
    TYPES = TYPES
    EXPECTED_COUNT = 9
    REQUIRED_KEYS = {
        "Constituição Estadual",
        "Emendas Constitucionais",
        "Lei Complementar",
        "Lei Delegada",
        "Lei Ordinária",
        "Decreto Legislativo",
        "Decreto",
        "Lei Promulgada",
        "Regimento Interno",
    }
    REQUIRE_INT_VALUES = False


class TestSituationsConstant(SituationsConstantTests):
    SITUATIONS = SITUATIONS
    EXPECTED_TYPE = dict
    EXPECTED_EMPTY = False


class TestClassAttributes(ScraperClassTests):
    SCRAPER_CLS = LegislaAMScraper
    STATE_NAME = "Amazonas"

    def test_situations_is_empty_in_instance(self):
        scraper = _make_scraper()
        assert scraper.situations == {}

    def test_parallel_types_enabled_without_overriding_list_documents(self):
        from legisbr.core.scraper import BaseScraper

        assert LegislaAMScraper.parallel_types is True
        assert LegislaAMScraper.list_documents is BaseScraper.list_documents


class TestFormatSearchUrl:
    def test_url_contains_type_id_year_page_and_limit_100(self):
        scraper = _make_scraper()
        url = scraper._format_search_url(41535, 2022, 3)
        assert "41535" in url
        assert "2022" in url
        assert "page=3" in url
        assert "limit=100" in url

    def test_url_starts_with_base_url(self):
        scraper = _make_scraper()
        url = scraper._format_search_url(12, 2020, 1)
        assert url.startswith(scraper.base_url)

    def test_url_has_diario_am_path(self):
        scraper = _make_scraper()
        url = scraper._format_search_url(10, 2021, 1)
        assert "/diario_am/" in url


class TestGetNormText:
    def test_short_text_returns_none(self):
        scraper = _make_scraper()
        html = (
            '<html><body><div class="materia rounded"><p>Curto</p></div></body></html>'
        )
        soup = BeautifulSoup(html, "lxml")
        result = scraper._get_norm_text(soup)
        assert result is None

    def test_valid_text_returns_beautifulsoup(self):
        scraper = _make_scraper()
        long_text = "A" * 200
        html = f'<html><body><div class="materia rounded"><p>{long_text}</p></div></body></html>'
        soup = BeautifulSoup(html, "lxml")
        result = scraper._get_norm_text(soup)
        assert result is not None
        assert hasattr(result, "find")

    def test_valid_text_wraps_in_html_structure(self):
        scraper = _make_scraper()
        long_text = "B" * 200
        html = f'<html><body><div class="materia rounded"><p>{long_text}</p></div></body></html>'
        soup = BeautifulSoup(html, "lxml")
        result = scraper._get_norm_text(soup)
        assert result.find("body") is not None


def _listing_response(
    href: str = "/diario_am/12/2012/4/2403",
    *,
    title: str = "Lei nº 1",
    pager_links: list[tuple[str, str, str]] | None = None,
) -> Response:
    """Build a mocked Amazonas listing response with optional pager links.

    Each ``pager_links`` item is ``(label, href, extra_attrs)``.
    """
    pager_html = ""
    if pager_links:
        anchors = "".join(
            f'<a class="m-datatable__pager-link" href="{p_href}" {attrs}>{label}</a>'
            for label, p_href, attrs in pager_links
        )
        pager_html = f'<ul class="m-datatable__pager-nav">{anchors}</ul>'
    html = (
        "<html><body><ul>"
        f'<li class="item-li"><h5>{title}</h5>'
        "<p>Publicada em 04 de janeiro de 2012</p>"
        f'<a href="{href}">texto</a></li>'
        f"</ul>{pager_html}</body></html>"
    )
    return make_mock_response(html)


class TestListTypePagination:
    async def test_single_page_without_next_links_stops_without_trailing_404(self):
        scraper = _make_scraper()
        scraper.http.request = AsyncMock(return_value=_listing_response())
        refs = [ref async for ref in scraper.list_type(2012, "Lei Ordinária", 12)]
        assert [ref["title"] for ref in refs] == ["Lei nº 1"]
        assert scraper.http.request.await_count == 1
        assert "limit=100" in scraper.http.request.await_args.args[0]

    async def test_404_after_last_page_ends_listing(self):
        scraper = _make_scraper()
        page1 = _listing_response(
            pager_links=[
                ("2", "/diario_am/12/2012?page=2&limit=100", ""),
                (
                    "",
                    "/diario_am/12/2012?page=2&limit=100",
                    'rel="next" aria-label="Next"',
                ),
            ]
        )
        scraper.http.request = AsyncMock(
            side_effect=[page1, HttpError("page2", 404, "Not Found")]
        )
        refs = [ref async for ref in scraper.list_type(2012, "Lei Ordinária", 12)]
        assert [ref["title"] for ref in refs] == ["Lei nº 1"]
        assert scraper.http.request.await_count == 2

    async def test_multi_page_fetches_pages_2_to_n_concurrently_without_404(self):
        import asyncio

        scraper = _make_scraper(workers=4)
        active = 0
        max_active = 0

        pages = {
            1: _listing_response(
                "/diario_am/12/2022/1",
                title="Lei nº 1",
                pager_links=[
                    ("2", "/diario_am/12/2022?page=2&limit=100", ""),
                    ("3", "/diario_am/12/2022?page=3&limit=100", ""),
                    ("4", "/diario_am/12/2022?page=4&limit=100", ""),
                    (
                        "",
                        "/diario_am/12/2022?page=2&limit=100",
                        'rel="next" aria-label="Next"',
                    ),
                ],
            ),
            2: _listing_response(
                "/diario_am/12/2022/2",
                title="Lei nº 2",
                pager_links=[
                    ("3", "/diario_am/12/2022?page=3&limit=100", ""),
                    ("4", "/diario_am/12/2022?page=4&limit=100", ""),
                    (
                        "",
                        "/diario_am/12/2022?page=3&limit=100",
                        'rel="next" aria-label="Next"',
                    ),
                ],
            ),
            3: _listing_response(
                "/diario_am/12/2022/3",
                title="Lei nº 3",
                pager_links=[
                    ("4", "/diario_am/12/2022?page=4&limit=100", ""),
                    (
                        "",
                        "/diario_am/12/2022?page=4&limit=100",
                        'rel="next" aria-label="Next"',
                    ),
                ],
            ),
            4: _listing_response(
                "/diario_am/12/2022/4",
                title="Lei nº 4",
                pager_links=[
                    ("1", "/diario_am/12/2022?limit=100", ""),
                    (
                        "",
                        "",
                        'class="m-datatable__pager-link m-datatable__pager-link--disabled"',
                    ),
                ],
            ),
        }

        async def fake_request(url: str, **_kwargs):
            nonlocal active, max_active
            page_num = int(url.split("page=")[1].split("&")[0])
            if page_num > 1:
                active += 1
                max_active = max(max_active, active)
                try:
                    await asyncio.sleep(0.02)
                    return pages[page_num]
                finally:
                    active -= 1
            return pages[1]

        scraper.http.request = AsyncMock(side_effect=fake_request)
        refs = [ref async for ref in scraper.list_type(2022, "Lei Ordinária", 12)]
        assert [ref["title"] for ref in refs] == [
            "Lei nº 1",
            "Lei nº 2",
            "Lei nº 3",
            "Lei nº 4",
        ]
        assert scraper.http.request.await_count == 4
        assert max_active == 3

    async def test_windowed_pager_continues_past_initial_max_page(self):
        scraper = _make_scraper(workers=4)
        pages = {
            1: _listing_response(
                "/diario_am/12/2022/1",
                title="Lei nº 1",
                pager_links=[
                    ("2", "/diario_am/12/2022?page=2&limit=100", ""),
                    ("3", "/diario_am/12/2022?page=3&limit=100", ""),
                    ("", "/diario_am/12/2022?page=2&limit=100", 'rel="next"'),
                ],
            ),
            2: _listing_response(
                "/diario_am/12/2022/2",
                title="Lei nº 2",
                pager_links=[
                    ("3", "/diario_am/12/2022?page=3&limit=100", ""),
                    ("", "/diario_am/12/2022?page=3&limit=100", 'rel="next"'),
                ],
            ),
            3: _listing_response(
                "/diario_am/12/2022/3",
                title="Lei nº 3",
                pager_links=[
                    ("4", "/diario_am/12/2022?page=4&limit=100", ""),
                    ("5", "/diario_am/12/2022?page=5&limit=100", ""),
                    ("", "/diario_am/12/2022?page=4&limit=100", 'rel="next"'),
                ],
            ),
            4: _listing_response(
                "/diario_am/12/2022/4",
                title="Lei nº 4",
                pager_links=[
                    ("5", "/diario_am/12/2022?page=5&limit=100", ""),
                    ("", "/diario_am/12/2022?page=5&limit=100", 'rel="next"'),
                ],
            ),
            5: _listing_response(
                "/diario_am/12/2022/5",
                title="Lei nº 5",
                pager_links=[("1", "/diario_am/12/2022?limit=100", "")],
            ),
        }

        async def fake_request(url: str, **_kwargs):
            page_num = int(url.split("page=")[1].split("&")[0])
            return pages[page_num]

        scraper.http.request = AsyncMock(side_effect=fake_request)
        refs = [ref async for ref in scraper.list_type(2022, "Lei Ordinária", 12)]
        assert [ref["title"] for ref in refs] == [f"Lei nº {i}" for i in range(1, 6)]
        assert scraper.http.request.await_count == 5

    async def test_404_on_first_page_is_an_error(self):
        scraper = _make_scraper()
        scraper.http.request = AsyncMock(
            side_effect=HttpError("page1", 404, "Not Found")
        )
        with pytest.raises(HttpError):
            [ref async for ref in scraper.list_type(2012, "Lei Ordinária", 12)]


async def test_fetch_builds_document_from_http_body():
    scraper = _make_scraper()
    body = f'<html><body><div class="materia rounded"><p>{"Art. 1º Texto da lei. " * 5}</p></div></body></html>'.encode()
    scraper.http.request = AsyncMock(return_value=make_mock_response(body))
    ref = {
        "year": 2012,
        "type": "Lei Ordinária",
        "title": "Lei nº 1",
        "situation": "Não consta revogação expressa",
        "document_url": "https://legisla.imprensaoficial.am.gov.br/diario_am/12/2012/4/2403",
        "_html_link": "/diario_am/12/2012/4/2403",
    }
    doc = await scraper.fetch(ref)
    scraper.http.request.assert_awaited_once_with(ref["document_url"])
    assert "Art. 1º Texto da lei." in doc.text_markdown
    assert doc.raw == body and doc.raw_ext == ".html"


class TestAmazonasRegressions:
    async def test_constitution_only_yielded_for_1989(self):
        scraper = _make_scraper(years=range(2024, 2025))
        refs_2024 = [
            r
            async for r in scraper.list_type(
                2024, "Constituição Estadual", TYPES["Constituição Estadual"]
            )
        ]
        assert refs_2024 == []
        refs_1989 = [
            r
            async for r in scraper.list_type(
                1989, "Constituição Estadual", TYPES["Constituição Estadual"]
            )
        ]
        assert len(refs_1989) == 1 and refs_1989[0]["year"] == 1989

    async def test_pagination_cycle_raises_value_error(self):
        scraper = _make_scraper()
        cycled_page = _listing_response(
            pager_links=[
                ("2", "/diario_am/12/2012?page=2&limit=100", ""),
                ("", "/diario_am/12/2012?page=2&limit=100", 'rel="next"'),
            ]
        )
        scraper.http.request = AsyncMock(return_value=cycled_page)
        with pytest.raises(ValueError, match="did not advance"):
            _ = [r async for r in scraper.list_type(2012, "Lei Ordinária", 12)]

    async def test_get_docs_links_skips_items_missing_h5_or_href(self):
        scraper = _make_scraper()
        html = (
            "<html><body><ul>"
            '<li class="item-li"><a href="/ok1">sem h5</a></li>'
            '<li class="item-li"><h5>Sem href</h5><a>texto</a></li>'
            '<li class="item-li"><h5>Lei nº 9</h5><p>Publicada em 04 de janeiro de 2012</p><a href="/diario_am/12/2012/9">texto</a></li>'
            "</ul></body></html>"
        )
        scraper.http.request = AsyncMock(return_value=make_mock_response(html))
        docs, reached_end = await scraper._get_docs_links("https://example.org")
        assert reached_end is False
        assert len(docs) == 1 and docs[0]["title"] == "Lei nº 9"

    async def test_fetch_falls_back_to_document_url(self):
        scraper = _make_scraper()
        body = f'<html><body><div class="materia rounded"><p>{"Art. 1º Texto da lei. " * 5}</p></div></body></html>'.encode()
        scraper.http.request = AsyncMock(return_value=make_mock_response(body))
        url = "https://legisla.imprensaoficial.am.gov.br/diario_am/12/2012/4/2403"
        doc = await scraper.fetch(
            {
                "year": 2012,
                "type": "Lei Ordinária",
                "title": "Lei nº 1",
                "situation": "Não consta revogação expressa",
                "document_url": url,
            }
        )
        scraper.http.request.assert_awaited_once_with(url)
        assert doc is not None and doc.document_url == url
