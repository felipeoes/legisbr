from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from urllib.parse import urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup, Tag

from legisbr.core.convert import (
    bytes_to_markdown,
    doc_bytes_to_markdown,
    sniff_extension,
    valid_markdown,
)
from legisbr.core.document import Document
from legisbr.core.http import HttpError
from legisbr.core.ocr import OCRError
from legisbr.core.query import SearchCapabilities
from legisbr.core.scraper import DEFAULT_VALID_SITUATION, BaseScraper

TYPES = {
    "Constituição Estadual": "CE1989-2014.pdf",
    "Decreto-Lei": "declei",
    "Lei Complementar": "leicomp",
    "Lei Ordinária": "leiord",
    "Decreto Numerado": "decnum",
}
SITUATIONS = []
_CONSTITUTION_YEAR = 1989
_DECREE_STEM_RE = re.compile(r"^D(\d.*)$", re.IGNORECASE)
_COTEL_ERROR_RE = re.compile(
    r"server\s+error\s+in|runtime\s+error|502\s+bad\s+gateway|503\s+service\s+unavailable",
    re.IGNORECASE,
)
_COTEL_EMPTY_RE = re.compile(
    r"nenhum(?:a)?\s+(?:registro|documento|resultado|norma|lei|decreto)\s+(?:foi\s+)?encontrad[oa]",
    re.IGNORECASE,
)


class RondoniaCotelScraper(BaseScraper):
    """Webscraper for Rondônia state legislation website (https://ditel.casacivil.ro.gov.br/)

    Year start (earliest on source): 1981

    Example search request: https://ditel.casacivil.ro.gov.br/COTEL/Livros/listdeclei.aspx?ano=2025
    """

    types = TYPES
    situations = SITUATIONS
    name = "RONDONIA"
    base_url = "https://ditel.casacivil.ro.gov.br/COTEL"
    capabilities = SearchCapabilities(native_year=True, native_type=True)

    def _format_search_url(self, norm_type_id: str, year: int) -> str:
        """Format url for search request"""
        return f"{self.base_url}/Livros/list{norm_type_id}.aspx?ano={year}"

    @staticmethod
    def _is_valid_empty_page(soup: BeautifulSoup) -> bool:
        """Return True when a page without ``DataList1`` is a valid empty COTEL response."""
        page_text = soup.get_text(" ", strip=True)
        if _COTEL_ERROR_RE.search(page_text):
            return False
        if _COTEL_EMPTY_RE.search(page_text):
            return True
        if soup.find("form") is not None and (
            soup.find("input", attrs={"name": "__VIEWSTATE"}) is not None
            or soup.find(id=re.compile(r"^ContentPlaceHolder1", re.IGNORECASE))
            is not None
        ):
            return True
        return False

    async def _get_docs_links(self, url: str) -> list:
        """Get document links from search request."""
        soup = (await self.http.request(url)).soup()
        docs = []
        if not soup:
            raise ValueError(f"Malformed Rondônia COTEL listing page: {url}")
        table = soup.find("table", {"id": "ContentPlaceHolder1_DataList1"})
        if not table or not isinstance(table, Tag):
            if self._is_valid_empty_page(soup):
                return []
            raise ValueError(f"Malformed Rondônia COTEL listing page: {url}")
        tbody = table.find("tbody")
        if tbody and isinstance(tbody, Tag):
            rows = tbody.find_all("tr")
        else:
            rows = table.find_all("tr")
        for row in rows:
            if not isinstance(row, Tag):
                continue
            cell = row.find("td")
            if not cell or not isinstance(cell, Tag):
                continue
            div = cell.find("div")
            if not div or not isinstance(div, Tag):
                continue
            title_links = div.find_all("a")
            title_link = None
            pdf_link = None
            for link in title_links:
                if not isinstance(link, Tag):
                    continue
                href = link.get("href")
                if href and isinstance(href, str):
                    if "detalhes.aspx" in href:
                        title_link = link
                    elif urlsplit(href).path.lower().endswith(".pdf"):
                        pdf_link = link
            if not title_link or not pdf_link:
                continue
            title = title_link.get_text(strip=True)
            pdf_href = pdf_link.get("href")
            if not pdf_href or not isinstance(pdf_href, str):
                continue
            resolved_pdf = urljoin(url, pdf_href)
            summary_spans = div.find_all("span")
            summary = ""
            doc_id = ""
            for span in summary_spans:
                if not isinstance(span, Tag):
                    continue
                span_id = span.get("id")
                if span_id and isinstance(span_id, str):
                    if "ementadoc" in span_id:
                        summary = span.get_text(strip=True)
                    elif "coddocLabel" in span_id:
                        doc_id = span.get_text(strip=True)
            if summary.lower() == "não utilizado":
                continue
            doc = {
                "id": doc_id,
                "title": title,
                "situation": "Não consta",
                "summary": summary,
                "_pdf_link": resolved_pdf,
            }
            docs.append(doc)
        return docs

    @staticmethod
    def _word_sidecar_urls(pdf_url: str) -> list[str]:
        parts = urlsplit(pdf_url)
        if not parts.path.lower().endswith(".pdf"):
            return []
        dir_path, sep, filename = parts.path.rpartition("/")
        stem = filename[:-4]
        if not stem:
            return []
        decree_match = _DECREE_STEM_RE.match(stem)
        stems = [f"DEC{decree_match.group(1)}", stem] if decree_match else [stem]
        prefix = f"{dir_path}{sep}"
        return [
            urlunsplit(
                (parts.scheme, parts.netloc, f"{prefix}{candidate_stem}{ext}", "", "")
            )
            for candidate_stem in stems
            for ext in (".docx", ".doc")
        ]

    async def _try_word_sidecar(self, doc_info: dict, pdf_url: str) -> Document | None:
        for candidate_url in self._word_sidecar_urls(pdf_url):
            try:
                response = await self.http.request(candidate_url, ok_statuses=(404,))
            except HttpError:
                continue
            if response.status != 200 or not response.content:
                continue
            sniffed = sniff_extension(response.content)
            try:
                if sniffed == ".docx":
                    text_markdown = await bytes_to_markdown(
                        response.content,
                        response.content_type
                        or "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        candidate_url,
                        self.http,
                        self.ocr,
                        pdf_executor=self.pdf_executor,
                        pdf_workers=self.pdf_workers,
                    )
                    raw_ext = ".docx"
                elif sniffed == ".doc":
                    text_markdown = await asyncio.to_thread(
                        doc_bytes_to_markdown, response.content
                    )
                    raw_ext = ".doc"
                else:
                    continue
            except Exception:
                continue
            valid, _ = valid_markdown(text_markdown)
            if not valid:
                continue
            cleaned_ref = {k: v for k, v in doc_info.items() if not k.startswith("_")}
            return Document(
                **{
                    **cleaned_ref,
                    "document_url": candidate_url,
                    "text_markdown": text_markdown,
                    "raw": response.content,
                    "raw_ext": raw_ext,
                }
            )
        return None

    async def fetch(self, doc_info: dict) -> Document | None:
        """Get document data, falling back to Word sidecars on 404 or PDF/OCR failure."""
        try:
            return await self.fetch_pdf(doc_info)
        except (HttpError, OCRError, ValueError) as exc:
            if isinstance(exc, HttpError) and exc.status != 404:
                raise
            pdf_url = urljoin(
                self.base_url,
                doc_info.get("_pdf_link") or doc_info.get("document_url", ""),
            )
            fallback = await self._try_word_sidecar(doc_info, pdf_url)
            if fallback is not None:
                return fallback
            raise

    async def list_type(
        self, year: int, norm_type: str, norm_type_id: str
    ) -> AsyncIterator[dict]:
        if norm_type == "Constituição Estadual":
            if year == _CONSTITUTION_YEAR or (
                bool(self.years)
                and _CONSTITUTION_YEAR not in self.years
                and year == self.years.start
            ):
                url = f"{self.base_url}/Livros/{norm_type_id}"
                yield {
                    "year": _CONSTITUTION_YEAR,
                    "type": norm_type,
                    "title": "Constituição do Estado de Rondônia",
                    "document_url": url,
                    "_pdf_link": url,
                    "situation": DEFAULT_VALID_SITUATION,
                }
            return
        for ref in await self._get_docs_links(
            self._format_search_url(norm_type_id, year)
        ):
            yield {
                "year": year,
                "type": norm_type,
                **ref,
                "document_url": ref["_pdf_link"],
            }
