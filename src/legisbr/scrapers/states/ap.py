from __future__ import annotations

import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from contextvars import Token
from typing import Any
from urllib.parse import urlencode, urljoin

from bs4 import BeautifulSoup, Tag

from legisbr.core.convert import calc_pages
from legisbr.core.document import DocRef, Document, clean_title
from legisbr.core.query import (
    Query,
    SearchCapabilities,
    UnsupportedQueryError,
    match_type_entry,
    matches_query,
)
from legisbr.core.scraper import (
    DEFAULT_VALID_SITUATION,
    BaseScraper,
    _search_error_handler,
)

TYPES = {
    "Lei Ordinária": 1,
    "Lei Complementar": 2,
    "Emenda Constitucional": 4,
    "Resolução": 9,
    "Decreto Legislativo": 10,
}
_PAGE_SIZE = 20
_TOTAL_RE = re.compile(r"(\d[\d.]*)\s+ite(?:m|ns)\s+encontrados?", re.IGNORECASE)
_DATE_RE = re.compile(r"\d{2}[/.]\d{2}[/.](\d{4}|\d{2})\b")


def _year(text: str) -> int | None:
    """Year of a trailing dd/mm/yy(yy) date; malformed source dates yield None."""
    if match := _DATE_RE.search(text):
        year = int(match[1])
        return year if year > 100 else year + (1900 if year > 50 else 2000)
    return None


class AmapaAlapScraper(BaseScraper):
    """Webscraper for Amapa Legislative Assembly norms on eLegis (https://elegis.al.ap.leg.br/portal/legislacao).

    Year start (earliest on source): 1991

    eLegis filters ``ano`` by the year of the originating bill, so listing year Y yields
    the norms of Y's bills, each filed under its own publication year (often Y+1..Y+4).

    Example search request: https://elegis.al.ap.leg.br/portal/legislacao?ano=2012&tipo_proposicao_id=1&page=2
    """

    name = "AMAPA"
    types = TYPES
    base_url = "https://elegis.al.ap.leg.br"
    capabilities = SearchCapabilities(native_year=False, native_type=True)

    def _listing_url(self, year: int, type_id: int, page: int) -> str:
        query = urlencode({"ano": year, "tipo_proposicao_id": type_id, "page": page})
        return f"{self.base_url}/portal/legislacao?{query}"

    @classmethod
    def _parse_row(cls, row: Tag, year: int, name: str) -> dict:
        tds = row.find_all("td", recursive=False)
        prop_href = (
            tds[4].a.get("href") if len(tds) == 6 and tds[4].a is not None else None
        )
        if len(tds) != 6 or not isinstance(prop_href, str) or not prop_href.strip():
            raise ValueError(
                f"Unexpected eLegis listing row: {row.get_text(' ', strip=True)}"
            )
        title, summary, doe, published, proposition = (
            " ".join(td.get_text(" ", strip=True).split()) for td in tds[:5]
        )
        texts = {
            a.get_text(strip=True): a["href"] for a in tds[5].find_all("a", href=True)
        }
        # The consolidated text is the enacted law; the full text is often the bill.
        text = texts.get("Texto Consolidado") or texts.get("Texto Integral")
        return {
            "year": _year(published) or _year(title) or year,
            "type": name,
            "situation": DEFAULT_VALID_SITUATION,  # eLegis publishes no situation
            "title": title,
            "summary": summary,
            "doe_number": doe,
            "publication_date": published,
            "proposition": proposition,
            "document_url": urljoin(cls.base_url, prop_href.strip()),
            "_html_link": f"{text}/imprimir" if text else None,
        }

    def _parse_listing(
        self, soup: BeautifulSoup, year: int, name: str
    ) -> tuple[int, list[dict]]:
        counter = _TOTAL_RE.search(soup.get_text(" ", strip=True))
        if counter is None:
            raise ValueError("eLegis listing has no result counter")
        total = int(counter[1].replace(".", ""))
        rows = soup.select("table.ls-table > tbody > tr")
        if total and not rows:
            raise ValueError("eLegis listing reports results but has no rows")
        return total, [self._parse_row(row, year, name) for row in rows]

    async def search_refs(
        self,
        query: Query,
        *,
        strict_native: bool = False,
        on_error: Callable[[DocRef, Exception], Awaitable[None] | None] | None = None,
    ) -> AsyncIterator[DocRef]:
        """Scan originating bill years <= target enactment year so post-bill-year norms are findable."""
        if strict_native and not self.capabilities.supports_query(query):
            raise UnsupportedQueryError(
                f"{self.name} does not natively support {query!r} "
                f"(capabilities={self.capabilities!r})"
            )
        if query.limit == 0:
            return
        if query.type is not None:
            matched = match_type_entry(self.types, query.type)
            if matched is None:
                return
            selected_types = [matched]
        else:
            selected_types = list(self.types.items())

        if query.years is None:
            bill_years = list(reversed(self.years))
        else:
            target_years = query.year_range(self.years)
            bill_years = [y for y in reversed(self.years) if y < target_years.stop]
            if not bill_years:
                bill_years = list(reversed(target_years))

        async def _on_search_error(err_ref: DocRef, exc: Exception) -> None:
            await self._report_search_error(err_ref, exc, on_error)

        yielded = 0
        seen_urls: set[str] = set()
        token: Token[Callable[[DocRef, Exception], Awaitable[None]] | None] | None = (
            None
        )
        try:
            for bill_year in bill_years:
                for type_name, type_value in selected_types:
                    try:
                        token = _search_error_handler.set(_on_search_error)
                        async with aclosing(
                            self.list_type(bill_year, type_name, type_value)
                        ) as refs:
                            async for raw_ref in refs:
                                _search_error_handler.reset(token)
                                token = None
                                ref = dict(raw_ref)
                                ref.setdefault("year", bill_year)
                                if isinstance(ref.get("title"), str):
                                    ref["title"] = clean_title(ref["title"])
                                doc_url = str(ref.get("document_url") or "")
                                if doc_url and doc_url in seen_urls:
                                    token = _search_error_handler.set(_on_search_error)
                                    continue
                                if matches_query(ref, query):
                                    if doc_url:
                                        seen_urls.add(doc_url)
                                    yield ref
                                    yielded += 1
                                    if (
                                        query.limit is not None
                                        and yielded >= query.limit
                                    ):
                                        return
                                token = _search_error_handler.set(_on_search_error)
                    except Exception as exc:
                        if token is not None:
                            _search_error_handler.reset(token)
                            token = None
                        await self._report_search_error(
                            {"year": bill_year, "type": type_name}, exc, on_error
                        )
                    finally:
                        if token is not None:
                            _search_error_handler.reset(token)
                            token = None
        finally:
            if token is not None:
                _search_error_handler.reset(token)

    async def list_type(
        self, year: int | None, name: str, value: Any
    ) -> AsyncIterator[dict]:
        async def fetch_page(page: int) -> list[dict]:
            response = await self.http.request(self._listing_url(year, value, page))
            return self._parse_listing(response.soup(), year, name)[1]

        response = await self.http.request(self._listing_url(year, value, 1))
        total, refs = self._parse_listing(response.soup(), year, name)
        for ref in refs:
            yield ref
        async with aclosing(
            self.paginate(fetch_page, calc_pages(total, _PAGE_SIZE), start=2)
        ) as page_refs:
            async for ref in page_refs:
                yield ref

    async def fetch(self, ref: dict) -> Document:
        if not ref.get("_html_link"):
            raise ValueError(
                "eLegis has no text for this norm, only the scanned bill PDF"
            )
        url = urljoin(self.base_url, ref["_html_link"])
        response = await self.http.request(url)
        soup = response.soup()
        for tag in soup(
            ["script", "style"]
        ):  # the printable page auto-runs window.print()
            tag.decompose()
        text_markdown = await self.markdown(html=str(soup), base_url=url)
        return Document(
            **{
                **ref,
                "document_url": url.removesuffix("/imprimir"),
                "text_markdown": text_markdown,
                "raw": response.content,
                "raw_ext": ".html",
            }
        )
