from __future__ import annotations

import re
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import aclosing
from dataclasses import replace
from typing import Any
from urllib.parse import urlencode, urlsplit

from legisbr.core.convert import (
    _is_image_bytes,
    bytes_to_markdown,
    calc_pages,
    detect_extension,
    is_pdf,
    sniff_extension,
)
from legisbr.core.document import DocRef, Document, clean_title
from legisbr.core.query import (
    Query,
    SearchCapabilities,
    UnsupportedQueryError,
    match_type_entry,
    matches_query,
    normalize_number,
    normalize_search_text,
)
from legisbr.core.scraper import (
    DEFAULT_VALID_SITUATION,
    BaseScraper,
    _search_error_handler,
)

API_URL = "https://baleg-api-prd.al.sp.gov.br"
SITE_URL = "https://www.al.sp.gov.br"
PAGE_SIZE = 500
_HOME_LINKS = {"http://www.al.sp.gov.br", "https://www.al.sp.gov.br"}

# Ids from the API's /situacoesNormas endpoint.
VALID_SITUATIONS = {"Sem revogação expressa": 1}
INVALID_SITUATIONS = {
    "Declarada inconstitucional": 2,
    "Eficácia suspensa": 3,
    "Eficácia exaurida": 4,
    "Revogada": 5,
    "Anulada": 6,
}
SITUATIONS = {**VALID_SITUATIONS, **INVALID_SITUATIONS}
_SITUATION_ALIASES = {
    normalize_search_text(DEFAULT_VALID_SITUATION): "Sem revogação expressa",
}
# idTipoNorma values used by the site's search form; the API returns the name in "tipo".
TYPES = {
    "Constituição Estadual": 59,
    "Emenda Constitucional": 55,
    "Decreto": 3,
    "Decreto-Lei": 25,
    "Decreto-Lei Complementar": 1,
    "Decreto Legislativo": 28,
    "Lei": 9,
    "Lei Complementar": 2,
    "Resolução": 14,
    "Resolução da Alesp": 19,
    "Ato da Mesa": 21,
    "Ato do Presidente": 22,
    "Decisão da Mesa": 12,
    "Decisão do Presidente": 23,
}


class SaoPauloAlespScraper(BaseScraper):
    """São Paulo legislation from ALESP (Assembleia Legislativa do Estado de São Paulo), https://www.al.sp.gov.br/legislacao

    Year start (earliest on source): 1835

    Example listing request: https://baleg-api-prd.al.sp.gov.br/normas?ano=2012&idsSituacao=1&page=0&size=500&sort=desc
    """

    name = "SAO_PAULO"
    base_url = SITE_URL
    types = TYPES
    situations = SITUATIONS
    capabilities = SearchCapabilities(
        native_year=True,
        native_type=True,
        native_number=True,
        native_situation=True,
    )

    async def list_documents(self, year: int) -> AsyncIterator[dict]:
        # Listing rows lack the situation; filtering by it avoids a detail request per norm.
        for situation, situation_id in SITUATIONS.items():
            try:
                async with aclosing(
                    self._list_situation(year, situation, situation_id)
                ) as refs:
                    async for ref in refs:
                        yield ref
            except Exception as exc:
                await self.error({"year": year, "situation": situation}, exc)

    async def _iter_year_refs(
        self, year: int | None, types: Sequence[str] | None
    ) -> AsyncIterator[DocRef]:
        """Honor native ``--types`` narrowing via ``idTipoNorma`` without losing full-year bulk speed."""
        if year is None:
            return
        if types is None:
            async with aclosing(self.list_documents(year)) as refs:
                async for ref in refs:
                    yield ref
            return
        wanted = {normalize_search_text(t) for t in types}
        if not wanted:
            return
        selected = [
            (name, type_id)
            for name, type_id in TYPES.items()
            if normalize_search_text(name) in wanted
        ]
        for type_name, type_id in selected:
            for situation, situation_id in SITUATIONS.items():
                try:
                    async with aclosing(
                        self._list_situation(
                            year, situation, situation_id, type_id=type_id
                        )
                    ) as refs:
                        async for ref in refs:
                            yield ref
                except Exception as exc:
                    error_ref: DocRef = {
                        "year": year,
                        "type": type_name,
                        "situation": situation,
                    }
                    search_handler = _search_error_handler.get()
                    if search_handler is not None:
                        await search_handler(error_ref, exc)
                    else:
                        await self.error(error_ref, exc)

    async def _search(
        self,
        year: int,
        situation_id: int,
        page: int,
        *,
        type_id: int | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "ano": year,
            "idsSituacao": situation_id,
            "page": page,
            "size": PAGE_SIZE,
            "sort": "desc",
        }
        if type_id is not None:
            params["idTipoNorma"] = type_id
        query = urlencode(params)
        data = (await self.http.request(f"{API_URL}/normas?{query}")).json()
        if not (
            isinstance(data, dict)
            and isinstance(data.get("content"), list)
            and isinstance(data.get("totalElements"), int)
            and not isinstance(data.get("totalElements"), bool)
        ):
            raise ValueError(
                f"Malformed ALESP listing: year {year}, situation {situation_id}, page {page}"
            )
        return data

    @staticmethod
    def _clean_summary(raw: object) -> str:
        text = str(raw or "").strip()
        if not text:
            return ""
        if "<" in text and ">" in text:
            from bs4 import BeautifulSoup

            text = BeautifulSoup(text, "lxml").get_text()
        return " ".join(text.split())

    @staticmethod
    def _row_to_ref(
        row: dict[str, Any], *, year: int | None, situation: str
    ) -> dict[str, Any]:
        resolved_year = year
        if resolved_year is None:
            raw_year = row.get("ano")
            if raw_year is not None and str(raw_year).strip():
                try:
                    resolved_year = int(raw_year)
                except (TypeError, ValueError):
                    resolved_year = None
            if resolved_year is None:
                match = re.search(
                    r"\b((?:18|19|20)\d{2})\b", str(row.get("data") or "")
                )
                resolved_year = int(match.group(1)) if match else 0
        return {
            "year": resolved_year,
            "type": row["tipo"],
            "title": row["nomeNorma"],
            "summary": SaoPauloAlespScraper._clean_summary(row.get("dsEmenta")),
            "situation": situation,
            "number": row.get("nuNorma"),
            "date": row.get("data"),
            "publication_date": row.get("dataPublicacao"),
            "publication_url": row.get("urlPublicacaoDO"),
            "document_url": f"{SITE_URL}/norma/{row['idNorma']}",
            # Same preference as the site's result list.
            "text_url": row.get("urlTextoAtualizado")
            or row.get("urlIntegraListaPesquisa"),
        }

    async def _list_situation(
        self,
        year: int,
        situation: str,
        situation_id: int,
        *,
        type_id: int | None = None,
    ) -> AsyncIterator[dict]:
        first = await self._search(year, situation_id, 0, type_id=type_id)

        async def fetch_page(page: int) -> list[dict]:
            data = (
                first
                if page == 0
                else await self._search(year, situation_id, page, type_id=type_id)
            )
            return data["content"]

        pages = calc_pages(first["totalElements"], PAGE_SIZE)
        async with aclosing(self.paginate(fetch_page, pages - 1, start=0)) as rows:
            async for row in rows:
                yield self._row_to_ref(row, year=year, situation=situation)

    @staticmethod
    def _resolve_situations(query_situation: str) -> list[tuple[str, int]]:
        target = normalize_search_text(query_situation)
        if not target:
            return []
        exact = match_type_entry(SITUATIONS, query_situation)
        if exact is not None:
            return [exact]
        alias = _SITUATION_ALIASES.get(target)
        if alias is not None:
            return [(alias, SITUATIONS[alias])]
        return [
            (label, sit_id)
            for label, sit_id in SITUATIONS.items()
            if target in normalize_search_text(label)
        ]

    async def search_refs(
        self,
        query: Query,
        *,
        strict_native: bool = False,
        on_error: Callable[[DocRef, Exception], Awaitable[None] | None] | None = None,
    ) -> AsyncIterator[DocRef]:
        """Targeted ALESP REST search without looping every situation."""
        if strict_native and not self.capabilities.supports_query(query):
            raise UnsupportedQueryError(f"{self.name} does not support {query!r}")
        if query.limit == 0:
            return

        base_params: dict[str, Any] = {"sort": "desc"}
        if query.type is not None:
            matched_type = match_type_entry(TYPES, query.type)
            if matched_type is None:
                return
            base_params["idTipoNorma"] = matched_type[1]
        if query.number is not None:
            head = query.number.partition("/")[0]
            base_params["numero"] = normalize_number(head) or query.number
        target_situations: list[tuple[str, int | None]]
        if query.situation is not None:
            matched_sits = self._resolve_situations(query.situation)
            if not matched_sits:
                return
            target_situations = [(label, sit_id) for label, sit_id in matched_sits]
        else:
            target_situations = [("Não informada", None)]

        page_size = (
            min(PAGE_SIZE, max(20, query.limit))
            if query.limit is not None and query.text is None
            else PAGE_SIZE
        )
        target_years: list[int | None] = (
            [None]
            if query.years is None
            else ([query.years] if isinstance(query.years, int) else list(query.years))
        )

        yielded = 0
        for year in target_years:
            for situation_label, situation_id in target_situations:
                check_query = (
                    replace(query, situation=situation_label)
                    if situation_id is not None
                    else query
                )
                page = 0
                total_pages = 1
                while page < total_pages:
                    params = {**base_params, "page": page, "size": page_size}
                    if year is not None:
                        params["ano"] = year
                    if situation_id is not None:
                        params["idsSituacao"] = situation_id
                    url = f"{API_URL}/normas?{urlencode(params)}"
                    try:
                        data = (await self.http.request(url)).json()
                        if not (
                            isinstance(data, dict)
                            and isinstance(data.get("content"), list)
                            and isinstance(data.get("totalElements"), int)
                        ):
                            raise ValueError(f"Malformed ALESP search response: {url}")
                        total_pages = calc_pages(data["totalElements"], page_size)
                    except Exception as exc:
                        await self._report_search_error(
                            {"year": year, "document_url": url}, exc, on_error
                        )
                        break
                    if not data["content"]:
                        break
                    for row in data["content"]:
                        try:
                            if not isinstance(row, dict):
                                raise TypeError(
                                    f"Malformed ALESP search row: expected dict, got {type(row).__name__}"
                                )
                            ref = self._row_to_ref(
                                row,
                                year=year,
                                situation=row.get("situacao") or situation_label,
                            )
                            ref["title"] = clean_title(ref["title"])
                        except Exception as exc:
                            await self._report_search_error(
                                {"year": year, "document_url": url}, exc, on_error
                            )
                            continue
                        if not matches_query(ref, check_query):
                            continue
                        yield ref
                        yielded += 1
                        if query.limit is not None and yielded >= query.limit:
                            return
                    page += 1

    async def fetch(self, ref: dict) -> Document:
        url = ref.get("text_url")
        if not url:
            raise ValueError("ALESP publishes no text for this norm")
        response = await self.http.request(url)
        sniffed = sniff_extension(response.content)
        is_pdf_target = (
            is_pdf(response.content, response.content_type)
            or sniffed == ".pdf"
            or urlsplit(url).path.lower().endswith(".pdf")
        )
        if is_pdf_target:
            if sniffed != ".pdf":
                raise ValueError(f"Expected PDF from {url}")
            markdown = await bytes_to_markdown(
                response.content,
                response.headers.get("Content-Type", response.content_type),
                url,
                self.http,
                self.ocr,
                pdf_executor=self.pdf_executor,
                pdf_workers=self.pdf_workers,
            )
            raw, ext = response.content, ".pdf"
        elif sniffed in {".docx", ".doc", ".odt", ".xlsx", ".zip"} or _is_image_bytes(
            response.content
        ):
            markdown = await bytes_to_markdown(
                response.content,
                response.headers.get("Content-Type", response.content_type),
                url,
                self.http,
                self.ocr,
                pdf_executor=self.pdf_executor,
                pdf_workers=self.pdf_workers,
            )
            raw, ext = (
                response.content,
                sniffed or detect_extension(response.content_type, response.filename),
            )
        else:
            # soup(), not text: pages declare their latin-1 charset only in a meta tag.
            soup = response.soup()
            for link in soup.find_all("a"):
                href = link.get("href", "").rstrip("/")
                link_text = link.get_text(strip=True).casefold()
                if href in _HOME_LINKS or link_text in {
                    "ficha informativa",
                    "texto compilado",
                }:
                    link.decompose()
            markdown = await self.markdown(html=str(soup), base_url=url)
            raw, ext = response.content, ".html"
        return Document(**ref, text_markdown=markdown, raw=raw, raw_ext=ext)
