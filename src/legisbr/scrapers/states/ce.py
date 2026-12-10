from __future__ import annotations

import asyncio
import base64
import logging
import re
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import aclosing
from contextvars import ContextVar
from datetime import datetime
from typing import Any
from urllib.parse import parse_qs, urlencode, urljoin, urlparse

from bs4 import BeautifulSoup, Tag

from legisbr.core.convert import (
    clean_markdown,
    clean_norm_soup,
    remove_summary_element,
    valid_markdown,
)
from legisbr.core.document import Document
from legisbr.core.images import (
    DEFAULT_MAX_IMAGE_BYTES,
    _detect_image_mime,
    _get_image_source,
)
from legisbr.core.query import SearchCapabilities
from legisbr.core.scraper import DEFAULT_VALID_SITUATION, BaseScraper

logger = logging.getLogger(__name__)
_in_bulk_scrape: ContextVar[bool] = ContextVar("_ce_in_bulk_scrape", default=False)

_MD_BASE64_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(data:image/[^;]+;base64,([^)]+)\)")
_CEARA_DISCLAIMER_RE = re.compile(
    r"O\s+texto\s+desta\s+Lei\b.*?n[aã]o\s+substitui",
    re.IGNORECASE | re.DOTALL,
)
_CEARA_ARTICLE_RE = re.compile(r"\b(?:art\.?\s*\d|art\.|artigo\b)", re.IGNORECASE)
_CEARA_BLOCK_DESCENDANTS = (
    "p",
    "div",
    "table",
    "ul",
    "ol",
    "section",
    "article",
    "body",
)

TYPES = {
    "Ato Deliberativo": "ato-deliberativo",
    "Ato Normativo": "ato-normativo",
    "Decreto Legislativo": "decleg/decleg.htm",
    "Emenda Constitucional": "legislacao5/const_e/ement.htm",
    "Lei Complementar": "ementario/lc.htm",
    "Lei Ordinária": "lei_ordinaria.htm",
    "Resolução": "resolucao",
}
SITUATIONS = {"Não consta": "Não consta"}


class CearaAleceScraper(BaseScraper):
    """Webscraper for Ceara state legislation website (https://www.al.ce.gov.br/)

    Year start (earliest on source): 1968

    Example search request: https://www.al.ce.gov.br/legislativo/leis-e-normativos-internos?categoria=ato-normativo&page=1
    """

    name = "CEARA"
    types = TYPES
    situations = SITUATIONS
    base_url = "https://www.al.ce.gov.br/legislativo"
    parallel_types = True
    capabilities = SearchCapabilities(native_year=True, native_type=True)
    PAGINATED_TYPES = {"Ato Deliberativo", "Ato Normativo", "Resolução"}
    STATIC_INDEX_TYPES = {
        "Emenda Constitucional",
        "Lei Complementar",
        "Decreto Legislativo",
    }

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.params = {"categoria": "", "page": 1}
        self._lei_ordinaria_years: set[int] | None = None
        self._prefetched_docs: dict[int, dict[str, list]] = defaultdict(
            lambda: defaultdict(list)
        )
        self._loaded_categories: set[str] = set()
        self._category_locks: dict[str, asyncio.Lock] = {}

    def _get_category_lock(self, key: str) -> asyncio.Lock:
        lock = self._category_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._category_locks[key] = lock
        return lock

    def _format_search_url(
        self, norm_type_id: str, page: int, *, texto: str | None = None
    ) -> str:
        """Format url for search request."""
        params: dict[str, Any] = {
            **self.params,
            "categoria": norm_type_id,
            "page": page,
        }
        if texto is not None:
            params["texto"] = texto
        return f"{self.base_url}/leis-e-normativos-internos?{urlencode(params)}"

    @staticmethod
    def _extract_total_pages(soup: BeautifulSoup) -> int:
        pagination = soup.find("ul", class_="pagination")
        if not pagination:
            return 1
        page_nums: list[int] = []
        for a_tag in pagination.find_all("a", href=True):
            href = a_tag.get("href")
            if not isinstance(href, str):
                continue
            vals = parse_qs(urlparse(href).query).get("page")
            if vals and vals[0].isdigit():
                page_nums.append(int(vals[0]))
        return max(page_nums) if page_nums else 1

    def _use_full_history_scan(self) -> bool:
        return _in_bulk_scrape.get() and len(self.years) > 30

    async def _scrape(self, *args: Any, **kwargs: Any) -> None:
        token = _in_bulk_scrape.set(True)
        try:
            await super()._scrape(*args, **kwargs)
        finally:
            _in_bulk_scrape.reset(token)

    async def _get_docs_links(
        self, norm_type: str, url: str, soup: BeautifulSoup | None = None
    ) -> list:
        """Get documents html links from given page.
        Returns a list of dicts with keys 'title', 'year', 'norm_number', 'summary', 'document_url'
        """
        if soup is None:
            soup = (await self.http.request(url, timeout=60)).soup()
        if not soup:
            raise ValueError(f"Malformed Ceará listing page {url}: empty HTML")
        docs = []
        empty_tag = soup.find("p", class_="mt-5")
        if empty_tag and "nenhum dado localizado" in empty_tag.text.lower():
            return []
        tables = soup.find_all("table")
        if not tables:
            raise ValueError(
                f"Malformed Ceará listing page {url}: missing results table"
            )
        table = tables[0] if len(tables) < 2 else tables[1]
        items = table.find_all("tr")
        for item in items:
            tds = item.find_all("td")
            if len(tds) != 6:
                continue
            norm_number = tds[0].text.strip()
            parts = norm_number.split("/")
            if len(parts) < 2 or not parts[1].strip().isdigit():
                continue
            year = parts[1].strip()
            title = norm_number
            summary = " ".join(tds[2].text.split())
            a_tag = tds[5].find("a", href=True)
            if not a_tag:
                continue
            document_url = a_tag.get("href")
            if not isinstance(document_url, str) or not document_url.strip():
                continue
            docs.append(
                {
                    "title": f"{norm_type} {title}",
                    "year": year,
                    "norm_number": norm_number,
                    "summary": summary,
                    "document_url": urljoin(self.base_url, document_url.strip()),
                }
            )
        return docs

    async def fetch(self, doc_info: dict) -> Document | None:
        """Get document data from given document dict"""
        doc_info = dict(doc_info)
        if doc_info["type"] not in self.PAGINATED_TYPES:
            return await self._get_laws_constitution_amendments_doc_data(
                doc_info, doc_info["type"], doc_info["year"]
            )
        raw_url = doc_info["document_url"].rstrip("/")
        visualizar_url = (
            raw_url if raw_url.endswith("/visualizar") else f"{raw_url}/visualizar"
        )
        doc_info["document_url"] = visualizar_url
        response = await self.http.request(visualizar_url)
        soup = response.soup()
        content = soup.find("div", class_="card-body") or soup.find("main") or soup
        for img in list(content.find_all("img")):
            src = str(img.get("src") or "").lower()
            if "/img/logo.jpg" in src or src.endswith("img/logo.jpg"):
                img.decompose()
        clean_norm_soup(content, unwrap_links=False)
        remove_summary_element(content, doc_info.get("summary", ""))
        html_string = str(content)
        text_markdown = await self.markdown(html=html_string, base_url=visualizar_url)
        valid, reason = valid_markdown(text_markdown)
        if not valid:
            raise ValueError(reason)
        doc_info["text_markdown"] = text_markdown
        doc_info["raw"] = response.content
        doc_info["raw_ext"] = ".html"
        return Document(**doc_info)

    async def _fetch_lei_ordinaria_years(self) -> list[int]:
        """Return sorted list of available years for Lei Ordinária."""
        norm_type_id = self.types["Lei Ordinária"]
        url = f"https://www2.al.ce.gov.br/legislativo/{norm_type_id}"
        soup = (await self.http.request(url)).soup()
        if not soup:
            raise ValueError(
                f"Malformed Ceará Lei Ordinária year index {url}: empty HTML"
            )
        table = soup.find("table", {"class": "MsoNormalTable"})
        if not table:
            raise ValueError(
                f"Malformed Ceará Lei Ordinária year index {url}: missing MsoNormalTable"
            )
        rows = table.find_all("tr")
        years = []
        for row in rows[1:]:
            for td in row.find_all("td"):
                a = td.find("a")
                if a:
                    text = a.get_text(strip=True)
                    if text.isdigit():
                        years.append(int(text))
        if not years:
            raise ValueError(
                f"Malformed Ceará Lei Ordinária year index {url}: no year links found"
            )
        years.sort()
        return years

    async def _get_laws_constitution_amendments_docs_links(
        self, url: str, norm_type: str
    ) -> list:
        """Get documents html links from given page.
        Returns a list of dicts with keys 'title', 'year', 'summary', '_html_link'
        """
        soup = (await self.http.request(url)).soup()
        if not soup:
            raise ValueError(f"Malformed Ceará static listing {url}: empty HTML")
        docs = []
        tables = soup.find_all("table")
        if not tables:
            raise ValueError(
                f"Malformed Ceará static listing {url}: missing results table"
            )
        table = tables[1] if len(tables) > 1 else tables[0]
        items = table.find_all("tr")
        for item in items[1:]:
            tds = item.find_all("td")
            if len(tds) < 2:
                continue
            if norm_type == "Lei Ordinária" and len(tds) > 3:
                continue
            title = tds[0].text.strip()
            a_tag = tds[0].find("a", href=True)
            href = a_tag.get("href") if a_tag else None
            if not isinstance(href, str) or not href.strip():
                logger.debug(f"No link found for document '{title}' — skipping")
                continue
            summary = " ".join(tds[1].text.split())
            html_link = href.strip().replace("../", "")
            year = None
            if norm_type != "Lei Ordinária":
                year_match = re.search(
                    "[\\s,]\\d{1,2}°?[./]\\d{1,2}[./](\\d{2}|\\d{4})\\b", title
                )
                if not year_match:
                    year_match = re.search("\\b((?:19|20)\\d{2})\\b", title)
                if not year_match:
                    logger.warning(
                        f"Could not extract year from title '{title[:80]}' — skipping"
                    )
                    continue
                year_text = year_match.group(1)
                if len(year_text) == 2:
                    year_now = datetime.now().year
                    year_text = f"20{year_text}"
                    if int(year_text) > year_now:
                        year_text = f"19{year_text[2:]}"
                year = int(year_text)
            docs.append(
                {
                    "title": title,
                    "year": year,
                    "summary": summary,
                    "_html_link": html_link,
                }
            )
        return docs

    def construct_url(self, norm_type: str, html_link: str, year: int | None) -> str:
        """Construct the full url for the document page"""
        if "http://" in html_link or "https://" in html_link:
            return html_link.replace("http://", "https://", 1)
        if "file://" in html_link:
            html_link = html_link.split("legislacao5")[-1].replace("\\", "/")
            if html_link.startswith("/"):
                html_link = html_link[1:]
            base_url = "https://www2.al.ce.gov.br/legislativo/legislacao5/"
            return urljoin(base_url, html_link)
        if norm_type == "Lei Complementar":
            base_url = "https://www2.al.ce.gov.br/legislativo/"
            if "ementario" not in html_link:
                html_link = f"ementario/{html_link}"
        elif norm_type == "Decreto Legislativo":
            base_url = "https://www2.al.ce.gov.br/legislativo/decleg/"
        else:
            base_url = "https://www2.al.ce.gov.br/legislativo/legislacao5/"
            if norm_type == "Lei Ordinária":
                if "leis" not in html_link:
                    if year is None:
                        raise ValueError(
                            f"Year is required to construct Lei Ordinária URL for {html_link!r}"
                        )
                    year_folder = year if year >= 2000 else str(year)[2:]
                    html_link = f"leis{year_folder}/{html_link}"
                elif (
                    "legislacao5" in html_link
                    or "legislativo/legislacao5/" in html_link
                    or "/legislativo/legislacao5/" in html_link
                ):
                    html_link = (
                        html_link.replace("/legislativo/legislacao5/", "")
                        .replace("legislativo/legislacao5/", "")
                        .replace("legislacao5/", "")
                    )
        return urljoin(base_url, html_link)

    async def _get_laws_constitution_amendments_doc_data(
        self, doc_info: dict, norm_type: str, year: int | None = None
    ) -> dict | None:
        """Get document data from given document dict"""
        doc_info = dict(doc_info)
        html_link = doc_info.pop("_html_link", None) or doc_info.get("document_url", "")
        if not html_link:
            raise ValueError("Missing Ceará document link")
        url = self.construct_url(norm_type, html_link, year)
        response = await self.http.request(url)
        soup = response.soup()
        for a in soup.find_all("a"):
            if a.get_text(strip=True).upper() == "VOLTAR":
                a.decompose()
        for tag in list(
            soup.find_all(["p", "span", "font", "small", "em", "i", "b", "strong"])
        ):
            if tag.decomposed or tag.find(_CEARA_BLOCK_DESCENDANTS):
                continue
            txt = " ".join(tag.get_text(" ", strip=True).split())
            if (
                len(txt) < 300
                and _CEARA_DISCLAIMER_RE.search(txt)
                and not _CEARA_ARTICLE_RE.search(txt)
            ):
                tag.decompose()
        for node in list(soup.find_all(string=_CEARA_DISCLAIMER_RE)):
            parent = node.parent
            if parent is None or parent.decomposed:
                continue
            txt = " ".join(str(node).split())
            if len(txt) < 300 and not _CEARA_ARTICLE_RE.search(txt):
                node.extract()
        sections = soup.find_all("div", class_=re.compile("^Section\\d+$"))
        if sections:
            container = BeautifulSoup("<div></div>", "lxml").div
            for sec in sections:
                for child in list(sec.children):
                    container.append(child.extract())
            content = container
        else:
            content = soup
        remove_summary_element(content, doc_info.get("summary", ""))
        html_string = str(content).strip()
        if "NÄO EXISTE LEI COM ESTE NÚMERO".lower() in html_string.lower():
            raise ValueError("Invalid document (NÄO EXISTE LEI COM ESTE NÚMERO)")
        text_markdown = await self.markdown(html=html_string, base_url=url)
        text_only = _MD_BASE64_IMAGE_RE.sub("", text_markdown).strip()
        valid, reason = valid_markdown(text_only)
        if not valid:
            ocr_md = await self._ocr_embedded_images(content, url, text_markdown)
            if ocr_md:
                text_markdown = ocr_md
                valid, reason = valid_markdown(text_markdown)
        if not valid:
            raise ValueError(reason)
        doc_info["text_markdown"] = text_markdown
        doc_info["document_url"] = url
        doc_info["raw"] = response.content
        doc_info["raw_ext"] = ".html"
        return Document(**doc_info)

    async def _ensure_paginated_category(
        self, norm_type: str, norm_type_id: str
    ) -> None:
        async with self._get_category_lock(norm_type):
            if norm_type in self._loaded_categories:
                return
            min_year = min(self.years) if self.years else 0
            url = self._format_search_url(norm_type_id, 1)
            soup = (await self.http.request(url, timeout=60)).soup()
            pages = self._extract_total_pages(soup)
            staged: dict[int, list[dict]] = defaultdict(list)
            for page in range(1, pages + 1):
                page_url = (
                    url if page == 1 else self._format_search_url(norm_type_id, page)
                )
                refs = await self._get_docs_links(
                    norm_type, page_url, soup=soup if page == 1 else None
                )
                page_years: list[int] = []
                for ref in refs:
                    try:
                        ref_year = int(ref["year"])
                    except (TypeError, ValueError):
                        continue
                    page_years.append(ref_year)
                    staged[ref_year].append(ref)
                if min_year and page_years and max(page_years) < min_year:
                    break
            for ref_year, year_refs in staged.items():
                self._prefetched_docs[ref_year][norm_type].extend(year_refs)
            self._loaded_categories.add(norm_type)

    async def _ensure_static_category(self, norm_type: str, norm_type_id: str) -> None:
        async with self._get_category_lock(norm_type):
            if norm_type in self._loaded_categories:
                return
            url = f"https://www2.al.ce.gov.br/legislativo/{norm_type_id}"
            for ref in await self._get_laws_constitution_amendments_docs_links(
                url, norm_type
            ):
                ref_year = ref.get("year")
                if isinstance(ref_year, int):
                    self._prefetched_docs[ref_year][norm_type].append(ref)
            self._loaded_categories.add(norm_type)

    async def _ensure_lei_ordinaria_years(self) -> set[int]:
        async with self._get_category_lock("Lei Ordinária"):
            if self._lei_ordinaria_years is None:
                self._lei_ordinaria_years = set(await self._fetch_lei_ordinaria_years())
            return self._lei_ordinaria_years

    async def list_type(
        self, year: int | None, norm_type: str, norm_type_id: str
    ) -> AsyncIterator[dict]:
        if year is None:
            return
        if norm_type in self.PAGINATED_TYPES:
            if (
                norm_type in self._loaded_categories and year in self.years
            ) or self._use_full_history_scan():
                await self._ensure_paginated_category(norm_type, norm_type_id)
                for ref in self._prefetched_docs.get(year, {}).get(norm_type, []):
                    yield {
                        **ref,
                        "year": year,
                        "type": norm_type,
                        "document_url": ref["document_url"],
                        "situation": DEFAULT_VALID_SITUATION,
                    }
                return
            texto = str(year)
            url = self._format_search_url(norm_type_id, 1, texto=texto)
            soup = (await self.http.request(url, timeout=60)).soup()
            pages = self._extract_total_pages(soup)

            async def fetch_page(page: int) -> list[dict]:
                return (
                    await self._get_docs_links(norm_type, url, soup=soup)
                    if page == 1
                    else await self._get_docs_links(
                        norm_type,
                        self._format_search_url(norm_type_id, page, texto=texto),
                    )
                )

            async with aclosing(self.paginate(fetch_page, pages)) as refs:
                async for ref in refs:
                    try:
                        ref_year = int(ref["year"])
                    except (TypeError, ValueError):
                        continue
                    if ref_year != year:
                        continue
                    yield {
                        **ref,
                        "year": year,
                        "type": norm_type,
                        "document_url": ref["document_url"],
                        "situation": DEFAULT_VALID_SITUATION,
                    }
            return

        if norm_type in self.STATIC_INDEX_TYPES:
            await self._ensure_static_category(norm_type, norm_type_id)
            for ref in self._prefetched_docs.get(year, {}).get(norm_type, []):
                yield {
                    **ref,
                    "year": year,
                    "type": norm_type,
                    "document_url": ref.get("document_url")
                    or self.construct_url(norm_type, ref["_html_link"], year),
                    "situation": DEFAULT_VALID_SITUATION,
                }
            return

        if norm_type == "Lei Ordinária":
            available_years = await self._ensure_lei_ordinaria_years()
            if year not in available_years:
                return
            suffix = str(year) if year >= 2000 else str(year)[2:]
            filename = f"LEIS{year}" if year >= 2021 else f"e{suffix}"
            url = f"https://www2.al.ce.gov.br/legislativo/legislacao5/leis{suffix}/{filename}.htm"
            for ref in await self._get_laws_constitution_amendments_docs_links(
                url, "Lei Ordinária"
            ):
                yield {
                    **ref,
                    "year": year,
                    "type": "Lei Ordinária",
                    "document_url": self.construct_url(
                        "Lei Ordinária", ref["_html_link"], year
                    ),
                    "situation": DEFAULT_VALID_SITUATION,
                }

    async def setup(self) -> None:
        """No-op: all category indexes are loaded lazily in ``list_type``."""
        return

    async def _ocr_embedded_images(
        self, content: BeautifulSoup | Tag, base_url: str, rendered_markdown: str = ""
    ) -> str | None:
        """Transcribe scanned image-only pages via OCR over plain HTTP."""
        if self.ocr is None:
            return None
        images: list[bytes] = []
        for b64_payload in _MD_BASE64_IMAGE_RE.findall(rendered_markdown):
            try:
                decoded = base64.b64decode(b64_payload)
            except ValueError:
                continue
            if len(decoded) >= 100:
                images.append(decoded)
        if not images:
            for img in content.find_all("img"):
                src = _get_image_source(img)
                if not src:
                    continue
                full_url = urljoin(base_url, src)
                try:
                    data = (
                        await self.http.request(
                            full_url, max_bytes=DEFAULT_MAX_IMAGE_BYTES
                        )
                    ).content
                except Exception as exc:
                    logger.debug(
                        f"CEARA | Image fetch failed for '{full_url[:80]}': {exc}"
                    )
                    continue
                mime = _detect_image_mime(data)
                if mime is not None and mime != "image/svg+xml" and len(data) >= 100:
                    images.append(data)
        if not images:
            return None
        return clean_markdown(await self.ocr.images(images))
