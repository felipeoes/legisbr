from __future__ import annotations
import re
from collections.abc import AsyncIterator
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from legisbr.core.convert import clean_norm_soup
from legisbr.core.document import Document
from legisbr.core.query import SearchCapabilities
from legisbr.core.scraper import DEFAULT_VALID_SITUATION, BaseScraper

TYPES = {
    "Lei Ordinária": "lei_ordinarias",
    "Lei Complementar": "lei_complementares",
    "Constituição Estadual": "detalhar_constituicao",
    "Decreto": "lei_decretos",
    "Emenda Constitucional": "emendas",
}
SITUATIONS = {"Não consta revogação expressa": "Não consta revogação expressa"}


class AcreLegisScraper(BaseScraper):
    """Webscraper for Legis - Acre website (https://legis.ac.gov.br)

    Year start (earliest on source): 1963

    Example search request: https://legis.ac.gov.br/principal/1
    """

    name = "ACRE"
    yearless = True
    year_regex = re.compile(r"\b((?:19|20)\d{2})\b")
    types = TYPES
    situations = SITUATIONS
    base_url = "https://legis.ac.gov.br/principal"
    capabilities = SearchCapabilities(native_year=False, fast_catalog=True)

    def _format_search_url(self, norm_type_id: str) -> str:
        """Format url for search request"""
        return f"{self.base_url}/{norm_type_id}"

    async def _get_docs_links(self, soup: BeautifulSoup, norm_type_id: str) -> list:
        """Get documents html links from soup object.
        Returns a list of dicts with keys 'title', 'year', 'summary' and '_html_link'
        """
        container = soup.find("div", id=norm_type_id)
        if container is None:
            raise ValueError(f"Missing Acre listing container div#{norm_type_id}")
        table = container.find("table")
        if table is None:
            raise ValueError(f"Missing Acre listing table inside div#{norm_type_id}")
        trs = table.find_all("tr", {"class": "visaoQuadrosTr"})
        html_links = []
        for tr in trs:
            a = tr.find("a", href=True)
            if a is None:
                continue
            href = a.get("href")
            if not isinstance(href, str) or not href.strip():
                continue
            title = a.text.strip()
            html_link = href.strip()
            tds = tr.find_all("td", recursive=False)
            raw_summary = tds[1].text if len(tds) > 1 else ""
            raw_summary = re.sub(
                r"^\s*Ementa\s*(?::\s*|\r?\n\s*)", "", raw_summary, flags=re.IGNORECASE
            )
            summary = " ".join(raw_summary.split())
            matches = re.findall(r"\b((?:19|20)\d{2})\b", title.split(",")[-1])
            year = matches[-1] if matches else None
            html_links.append(
                {
                    "title": title,
                    "year": year,
                    "summary": summary,
                    "_html_link": html_link,
                }
            )
        return html_links

    def _clean_acre_html(self, soup: "BeautifulSoup") -> str:
        """Extract and clean HTML content from an Acre legislation page."""
        html_tag = soup.find("div", id="body-law") or soup.find("div", id="exportacao")
        if not html_tag:
            return ""
        for row in html_tag.find_all("div", class_="row"):
            row.decompose()
        doe_span = html_tag.find("span", id="texto_publicado_doe")
        if doe_span:
            doe_span.decompose()
        topo = html_tag.find("div", class_="topo-lei")
        if topo:
            topo.decompose()
        first_table = html_tag.find("table")
        if first_table and not first_table.find("img"):
            if not first_table.get_text(strip=True):
                first_table.decompose()
            else:
                rows = first_table.find_all("tr")
                if len(rows) == 1:
                    cells = rows[0].find_all(["td", "th"], recursive=False)
                    if (
                        len(cells) == 2
                        and not cells[0].get_text(strip=True)
                        and not re.search(
                            r"\bart\.?\s*\d",
                            cells[1].get_text(" ", strip=True),
                            re.IGNORECASE,
                        )
                    ):
                        first_table.decompose()
        for bq in list(html_tag.find_all("blockquote")):
            style = str(bq.get("style") or "").lower()
            if "clear" in style:
                bq.unwrap()
        clean_norm_soup(html_tag, unwrap_links=True, remove_disclaimers=True)
        return str(html_tag)

    async def fetch(self, doc_info: dict) -> Document | None:
        """Get document data from the server-rendered law page."""
        url = doc_info["document_url"]
        response = await self.http.request(url)
        html_string = self._clean_acre_html(response.soup())
        return await self.fetch_html(
            doc_info, html_string, url, response.content, raw_ext=".html"
        )

    async def list_documents(self, year: int | None) -> AsyncIterator[dict]:
        soup = (await self.http.request(self._format_search_url(1))).soup()
        for norm_type, norm_type_id in self.types.items():
            if norm_type == "Constituição Estadual":
                url = "https://legis.ac.gov.br/detalhar_constituicao"
                yield {
                    "year": 1989,
                    "type": norm_type,
                    "title": norm_type,
                    "document_url": url,
                    "_html_link": url,
                    "situation": DEFAULT_VALID_SITUATION,
                }
                continue
            for ref in await self._get_docs_links(soup, norm_type_id):
                yield {
                    **ref,
                    "year": int(ref["year"]) if ref["year"] else None,
                    "type": norm_type,
                    "situation": DEFAULT_VALID_SITUATION,
                    "document_url": urljoin(self.base_url, ref["_html_link"]),
                }
