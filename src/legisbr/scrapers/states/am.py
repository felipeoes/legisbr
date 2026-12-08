from __future__ import annotations

import re
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any
from urllib.parse import parse_qs, urljoin, urlsplit

from bs4 import BeautifulSoup

from legisbr.core.convert import clean_norm_soup
from legisbr.core.document import Document
from legisbr.core.http import HttpError
from legisbr.core.query import SearchCapabilities
from legisbr.core.scraper import DEFAULT_VALID_SITUATION, BaseScraper

_PAGE_LIMIT = 100

_PT_MONTHS = {
    "janeiro": "01",
    "fevereiro": "02",
    "março": "03",
    "abril": "04",
    "maio": "05",
    "junho": "06",
    "julho": "07",
    "agosto": "08",
    "setembro": "09",
    "outubro": "10",
    "novembro": "11",
    "dezembro": "12",
}


def _parse_pt_date(text: str) -> str | None:
    """Parse 'Publicada em DD de mês de YYYY' → 'YYYY-MM-DD'."""
    m = re.search("(\\d{1,2})\\s+de\\s+(\\w+)\\s+de\\s+(\\d{4})", text, re.IGNORECASE)
    if not m:
        return None
    day = m.group(1).zfill(2)
    month = _PT_MONTHS.get(m.group(2).lower())
    year = m.group(3)
    return f"{year}-{month}-{day}" if month else None


TYPES = {
    "Decreto Legislativo": 41535,
    "Decreto": 41536,
    "Emendas Constitucionais": 41533,
    "Lei Complementar": 10,
    "Lei Delegada": 11,
    "Lei Ordinária": 12,
    "Lei Promulgada": 41534,
    "Regimento Interno": 41538,
    "Constituição Estadual": "12/1989/10/746",
}
SITUATIONS = {"Não consta": "Não consta"}


class LegislaAMScraper(BaseScraper):
    """Webscraper for Amazonas state legislation website (https://legisla.imprensaoficial.am.gov.br/)

    Year start (earliest on source): 1956

    Example search request: https://legisla.imprensaoficial.am.gov.br/diario_am/41535/2022?page=1
    """

    name = "AMAZONAS"
    types = TYPES
    situations = {}
    base_url = "https://legisla.imprensaoficial.am.gov.br"
    parallel_types = True
    capabilities = SearchCapabilities(native_year=True, native_type=True)

    def _format_search_url(self, norm_type_id: str | int, year: int, page: int) -> str:
        """Format url for search request."""
        return (
            f"{self.base_url}/diario_am/{norm_type_id}/{year}"
            f"?page={page}&limit={_PAGE_LIMIT}"
        )

    @staticmethod
    def _extract_pager_info(soup: BeautifulSoup) -> tuple[int, bool]:
        """Return ``(max_visible_page, has_next)`` from Amazonas pager links."""
        max_page = 1
        has_next = False
        for a in soup.select("a.m-datatable__pager-link[href]"):
            href = str(a.get("href") or "").strip()
            if not href or href == "#":
                continue
            classes = {c.lower() for c in (a.get("class") or [])}
            if "m-datatable__pager-link--disabled" in classes or "disabled" in classes:
                continue
            qs = parse_qs(urlsplit(href).query)
            for val in qs.get("page", ()):
                if val.isdigit():
                    max_page = max(max_page, int(val))
            rel = a.get("rel")
            rel_values = (
                {r.lower() for r in rel}
                if isinstance(rel, list)
                else ({rel.lower()} if isinstance(rel, str) else set())
            )
            aria_label = str(a.get("aria-label") or "").strip().lower()
            if "next" in rel_values or aria_label == "next":
                has_next = True
        return (max_page, has_next)

    def _parse_docs_links(
        self, soup: BeautifulSoup | None
    ) -> tuple[list[dict[str, Any]], bool, int, bool]:
        """Parse listing items and pager metadata from a page soup."""
        if not soup:
            return ([], True, 1, False)
        container = soup.find("div", id="container")
        if container:
            error = container.find("h1")
            if error and error.text == "Error":
                raise ValueError("Amazonas listing returned an error page")
        items = soup.find_all("li", class_="item-li")
        if not items:
            return ([], True, 1, False)
        docs: list[dict[str, Any]] = []
        for item in items:
            title_tag = item.find("h5")
            link_tag = item.find("a", href=True)
            if not title_tag or not link_tag:
                continue
            html_link = link_tag.get("href")
            if not isinstance(html_link, str) or not html_link.strip():
                continue
            title = title_tag.get_text(" ", strip=True)
            date_tag = item.find("p")
            date_str = _parse_pt_date(date_tag.text) if date_tag else None
            docs.append(
                {
                    "title": title,
                    "summary": "",
                    "_html_link": html_link.strip(),
                    "date": date_str,
                }
            )
        max_page, has_next = self._extract_pager_info(soup)
        return (docs, False, max_page, has_next)

    async def _fetch_listing_page(
        self, url: str
    ) -> tuple[list[dict[str, Any]], bool, int, bool]:
        """Fetch a listing page and return ``(docs, reached_end, max_page, has_next)``."""
        soup = (await self.http.request(url)).soup()
        return self._parse_docs_links(soup)

    async def _get_docs_links(self, url: str) -> tuple[list[dict[str, Any]], bool]:
        """Get documents html links from given page.
        Returns a tuple of (docs, reached_end) where docs is a list of dicts
        with keys 'title', 'summary', '_html_link' and reached_end indicates
        there are no more pages."""
        docs, reached_end, _, _ = await self._fetch_listing_page(url)
        return (docs, reached_end)

    def _build_ref(
        self, ref: dict[str, Any], year: int, norm_type: str
    ) -> dict[str, Any]:
        return {
            **ref,
            "year": year,
            "type": norm_type,
            "situation": DEFAULT_VALID_SITUATION,
            "document_url": urljoin(self.base_url, ref["_html_link"]),
        }

    def _get_norm_text(self, soup: BeautifulSoup) -> BeautifulSoup:
        """Get norm text from given document soup"""
        norm_element = soup.find("div", class_="materia rounded")
        if norm_element is None:
            return None
        norm_text = norm_element.text
        if len(norm_text) < 70:
            return None
        clean_norm_soup(norm_element)
        empty_soup = BeautifulSoup("<html><head></head><body></body></html>", "lxml")
        empty_soup.body.append(norm_element)
        return empty_soup

    async def fetch(self, doc_info: dict) -> Document | None:
        """Get document data from given document dict"""
        doc_info = dict(doc_info)
        html_link = doc_info.pop("_html_link", None) or doc_info.get("document_url", "")
        if not html_link:
            raise ValueError("Missing Amazonas document link")
        url = urljoin(self.base_url, html_link)
        response = await self.http.request(url)
        html_content = self._get_norm_text(response.soup())
        if html_content is None:
            raise ValueError("No norm text found in page")
        return await self.fetch_html(
            doc_info, str(html_content), url, response.content, raw_ext=".html"
        )

    async def list_type(
        self, year: int, norm_type: str, norm_type_id: str | int
    ) -> AsyncIterator[dict[str, Any]]:
        if norm_type == "Constituição Estadual":
            if year == 1989:
                url = f"{self.base_url}/diario_am/{norm_type_id}"
                yield {
                    "year": 1989,
                    "type": norm_type,
                    "title": norm_type,
                    "document_url": url,
                    "_html_link": url,
                    "situation": DEFAULT_VALID_SITUATION,
                }
            return
        refs1, reached_end, cur_max, cur_has_next = await self._fetch_listing_page(
            self._format_search_url(norm_type_id, year, 1)
        )
        if reached_end or not refs1:
            return
        seen_pages: set[tuple[str, ...]] = {tuple(ref["_html_link"] for ref in refs1)}
        for ref in refs1:
            yield self._build_ref(ref, year, norm_type)
        if cur_max <= 1 and not cur_has_next:
            return

        page_meta: dict[int, tuple[bool, int, bool, tuple[str, ...]]] = {}

        async def fetch_page(page: int) -> list[dict[str, Any]]:
            try:
                (
                    refs,
                    page_end,
                    page_max,
                    page_has_next,
                ) = await self._fetch_listing_page(
                    self._format_search_url(norm_type_id, year, page)
                )
            except HttpError as exc:
                # The site answers 404 for the page after the last one.
                if exc.status == 404:
                    page_meta[page] = (True, 1, False, ())
                    return []
                raise
            sig = tuple(ref["_html_link"] for ref in refs)
            page_meta[page] = (page_end, page_max, page_has_next, sig)
            if page_end or not refs:
                return []
            return [{"_page": page, "_sig": sig, "_refs": refs}]

        next_start = 2
        while True:
            window_end = (
                cur_max
                if cur_max >= next_start
                else (next_start if cur_has_next else next_start - 1)
            )
            if window_end < next_start:
                break
            advanced = False
            window_max = cur_max
            last_page = 0
            last_has_next = False
            async with aclosing(
                self.paginate(fetch_page, window_end, start=next_start)
            ) as batches:
                async for batch in batches:
                    page = batch["_page"]
                    sig = batch["_sig"]
                    refs = batch["_refs"]
                    if sig in seen_pages:
                        raise ValueError("Amazonas pagination did not advance")
                    seen_pages.add(sig)
                    advanced = True
                    _, page_max, page_has_next, _ = page_meta[page]
                    window_max = max(window_max, page_max)
                    if page >= last_page:
                        last_page = page
                        last_has_next = page_has_next
                    for ref in refs:
                        yield self._build_ref(ref, year, norm_type)

            hit_end = any(
                page_meta[p][0]
                for p in range(next_start, window_end + 1)
                if p in page_meta
            )
            if not advanced or hit_end:
                break
            next_start = window_end + 1
            cur_max = window_max
            cur_has_next = last_has_next
