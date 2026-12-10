from __future__ import annotations
from pathlib import Path
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlsplit

import pytest
from conftest import make_mock_response, make_scraper
from parser_assertions import TypesConstantTests

from legisbr.core.scraper import DEFAULT_VALID_SITUATION
from legisbr.scrapers.states.ap import TYPES, AmapaAlapScraper

FIXTURES = Path(__file__).parents[2] / "fixtures" / "amapa"
PORTAL = "https://elegis.al.ap.leg.br/portal"


def _html(name: str, **replace: str) -> object:
    body = (FIXTURES / name).read_text(encoding="utf-8")
    for old, new in replace.items():
        body = body.replace(old, new)
    return make_mock_response(body, content_type="text/html; charset=utf-8")


def _query(call: object) -> dict[str, str]:
    return {k: v[0] for k, v in parse_qs(urlsplit(call.args[0]).query).items()}


async def _list(scraper: AmapaAlapScraper, year: int = 2012) -> list[dict]:
    return [ref async for ref in scraper.list_type(year, "Lei Ordinária", 1)]


class TestTypesConstant(TypesConstantTests):
    TYPES = TYPES
    EXPECTED_COUNT = 5
    REQUIRED_KEYS = {
        "Decreto Legislativo",
        "Lei Complementar",
        "Lei Ordinária",
        "Resolução",
        "Emenda Constitucional",
    }
    REQUIRE_INT_VALUES = True


async def test_listing_rows_parse_metadata_and_text_links():
    scraper = make_scraper(AmapaAlapScraper)
    listing = _html("listing.html", **{"<strong>131</strong>": "<strong>4</strong>"})
    scraper.http.request = AsyncMock(return_value=listing)
    refs = await _list(scraper)
    scraper.http.request.assert_awaited_once()
    assert _query(scraper.http.request.call_args) == {
        "ano": "2012",
        "tipo_proposicao_id": "1",
        "page": "1",
    }
    assert refs[0] == {
        "year": 2015,
        "type": "Lei Ordinária",
        "situation": DEFAULT_VALID_SITUATION,
        "title": "Lei Ordinária nº 1890, de 06/05/15",
        "summary": "Autoriza a criação do Centro de Atendimento a Crianças e Jovens Dependentes de Substâncias Químicas.",
        "doe_number": "5949",
        "publication_date": "06/05/2015",
        "proposition": "Projeto de Lei Ordinária nº 0122/12-AL",
        "document_url": f"{PORTAL}/proposicao/21649",
        "_html_link": f"{PORTAL}/legislacao/1660/imprimir",
    }
    # No publication date: the year comes from the norm date in the title.
    assert (refs[1]["year"], refs[1]["publication_date"]) == (2015, "")
    # Only the full text: fall back to it.
    assert refs[2]["year"] == 2012
    assert refs[2]["_html_link"] == f"{PORTAL}/proposicao/22607/texto-integral/imprimir"
    # No text link at all (recent norms): listed, fetch fails visibly.
    assert refs[3]["_html_link"] is None
    assert refs[3]["document_url"] == f"{PORTAL}/proposicao/102832"


async def test_listing_fetches_remaining_pages_from_counter():
    scraper = make_scraper(AmapaAlapScraper)
    scraper.http.request = AsyncMock(return_value=_html("listing.html"))
    refs = await _list(scraper)
    pages = sorted(int(_query(c)["page"]) for c in scraper.http.request.call_args_list)
    assert pages == [1, 2, 3, 4, 5, 6, 7]  # 131 items, 20 per page
    assert len(refs) == 4 * 7


async def test_empty_listing_yields_nothing():
    scraper = make_scraper(AmapaAlapScraper)
    scraper.http.request = AsyncMock(return_value=_html("listing_empty.html"))
    assert await _list(scraper, 1991) == []
    scraper.http.request.assert_awaited_once()


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("<html><body><p>Erro</p></body></html>", "counter"),
        (
            (FIXTURES / "listing_empty.html")
            .read_text(encoding="utf-8")
            .replace("<strong>0</strong>", "<strong>3</strong>"),
            "no rows",
        ),
    ],
)
async def test_malformed_listing_raises(body, match):
    scraper = make_scraper(AmapaAlapScraper)
    scraper.http.request = AsyncMock(return_value=make_mock_response(body))
    with pytest.raises(ValueError, match=match):
        await _list(scraper)


async def test_fetch_uses_printable_text_and_keeps_listing_metadata():
    scraper = make_scraper(AmapaAlapScraper)
    scraper.http.request = AsyncMock(return_value=_html("listing.html"))
    ref = (await _list(scraper))[0]
    scraper.http.request = AsyncMock(return_value=_html("consolidado_imprimir.html"))
    doc = await scraper.fetch(dict(ref))
    scraper.http.request.assert_awaited_once_with(f"{PORTAL}/legislacao/1660/imprimir")
    assert doc.document_url == f"{PORTAL}/legislacao/1660"
    assert (doc.year, doc.type, doc.title) == (2015, ref["type"], ref["title"])
    assert doc.situation == DEFAULT_VALID_SITUATION
    assert doc.summary == ref["summary"]
    assert "LEI Nº 1.890, DE 06 DE MAIO DE 2015" in doc.text_markdown
    assert "Art. 3º" in doc.text_markdown
    assert "print" not in doc.text_markdown
    assert doc.raw_ext == ".html" and doc.raw.startswith(b"<p")


async def test_fetch_without_text_link_fails_without_requests():
    scraper = make_scraper(AmapaAlapScraper)
    scraper.http.request = AsyncMock(return_value=_html("listing.html"))
    ref = (await _list(scraper))[3]
    scraper.http.request.reset_mock()
    with pytest.raises(ValueError, match="no text"):
        await scraper.fetch(dict(ref))
    scraper.http.request.assert_not_awaited()


async def test_date_re_matches_non_trailing_dates_and_parse_row_guards_relative_and_missing_href():
    from bs4 import BeautifulSoup

    from legisbr.scrapers.states.ap import _year

    assert _year("Lei Ordinária nº 1890, de 06/05/2015 (alterada)") == 2015
    assert _year("06/05/15.") == 2015

    scraper = make_scraper(AmapaAlapScraper)
    rel_row = BeautifulSoup(
        "<table><tr>"
        "<td>Lei nº 1, de 06/05/2015 (alterada)</td>"
        "<td>Ementa</td><td>100</td><td></td>"
        '<td><a href="/portal/proposicao/99">PL 1</a></td>'
        '<td><a href="/portal/legislacao/10">Texto Consolidado</a></td>'
        "</tr></table>",
        "lxml",
    ).find("tr")
    parsed = scraper._parse_row(rel_row, 2012, "Lei Ordinária")
    assert parsed["year"] == 2015
    assert parsed["document_url"] == "https://elegis.al.ap.leg.br/portal/proposicao/99"

    bad_row = BeautifulSoup(
        "<table><tr>"
        "<td>Lei nº 1</td><td>E</td><td>1</td><td></td>"
        "<td><a>Sem href</a></td><td></td>"
        "</tr></table>",
        "lxml",
    ).find("tr")
    with pytest.raises(ValueError, match="Unexpected eLegis listing row"):
        scraper._parse_row(bad_row, 2012, "Lei Ordinária")


async def test_fetch_passes_imprimir_url_as_base_url_for_inlining_images():
    scraper = make_scraper(AmapaAlapScraper)
    scraper.http.request = AsyncMock(return_value=_html("listing.html"))
    ref = (await _list(scraper))[0]
    scraper.http.request = AsyncMock(return_value=_html("consolidado_imprimir.html"))
    captured: list[str | None] = []
    orig_md = scraper.markdown

    async def spy_md(*, html: str, base_url: str | None = None) -> str:
        captured.append(base_url)
        return await orig_md(html=html, base_url=base_url)

    scraper.markdown = spy_md  # type: ignore[method-assign]
    doc = await scraper.fetch(dict(ref))
    assert captured == [f"{PORTAL}/legislacao/1660/imprimir"]
    assert doc.document_url == f"{PORTAL}/legislacao/1660"


async def test_total_counter_handles_singular_item_and_thousands_separator():
    scraper = make_scraper(AmapaAlapScraper)
    singular = _html(
        "listing.html",
        **{
            "<strong>131</strong> itens encontrados": "<strong>1</strong> item encontrado"
        },
    )
    scraper.http.request = AsyncMock(return_value=singular)
    refs = await _list(scraper)
    assert len(refs) == 4
    scraper.http.request.assert_awaited_once()

    # Dot-formatted total (e.g. 1.050 itens encontrados -> 53 pages).
    from legisbr.scrapers.states.ap import _TOTAL_RE

    match = _TOTAL_RE.search("Exibindo 1 - 20 de 1.050 itens encontrados")
    assert match is not None
    assert int(match.group(1).replace(".", "")) == 1050


async def test_capabilities_native_year_false_and_search_refs_scans_prior_bill_years():
    from legisbr.core.query import Query, SearchCapabilities, UnsupportedQueryError

    assert AmapaAlapScraper.capabilities == SearchCapabilities(
        native_year=False, native_type=True
    )

    scraper = make_scraper(AmapaAlapScraper, years=range(2010, 2018))
    with pytest.raises(UnsupportedQueryError):
        [
            ref
            async for ref in scraper.search_refs(
                Query(years=2015, type="Lei Ordinária"), strict_native=True
            )
        ]

    # strict_native=True permits type-only queries without year.
    scraper.http.request = AsyncMock(return_value=_html("listing_empty.html"))
    assert [
        ref
        async for ref in scraper.search_refs(
            Query(type="Lei Ordinária"), strict_native=True
        )
    ] == []

    # Lei 1890/2015 originates from a 2012 bill (?ano=2012).
    # Searching years=2015 must scan backwards from 2015 (skipping 2016-2017), find it at 2012, and stop on limit=1.
    listing_2012 = _html(
        "listing.html", **{"<strong>131</strong>": "<strong>4</strong>"}
    )
    queried_years: list[int] = []

    async def fake_request(url: str, **_kwargs):
        q = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
        yr = int(q["ano"])
        queried_years.append(yr)
        if yr == 2012:
            return listing_2012
        return _html("listing_empty.html")

    scraper.http.request = AsyncMock(side_effect=fake_request)
    refs = [
        ref
        async for ref in scraper.search_refs(
            Query(years=2015, number=1890, type="Lei Ordinária", limit=1),
            strict_native=False,
        )
    ]
    assert len(refs) == 1
    assert refs[0]["year"] == 2015
    assert "1890" in refs[0]["title"]
    assert queried_years == [2015, 2014, 2013, 2012]


@pytest.mark.integration
async def test_live_2012_complementary_laws(integration_scraper_factory):
    async with integration_scraper_factory(AmapaAlapScraper, year=2012) as scraper:
        refs = [ref async for ref in scraper.list_type(2012, "Lei Complementar", 2)]
        assert len(refs) >= 9
        doc = await scraper.fetch(next(r for r in refs if r["_html_link"]))
        assert "Art" in doc.text_markdown
