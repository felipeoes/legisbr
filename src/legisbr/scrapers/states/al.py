from __future__ import annotations

import asyncio
import base64
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import aclosing
from typing import Any
from urllib.parse import quote

from legisbr.core.convert import (
    bytes_to_markdown,
    calc_pages,
    detect_extension,
    infer_type_by_prefix,
    sniff_extension,
    valid_markdown,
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

logger = logging.getLogger(__name__)

TYPES = {
    "Constituição Estadual": "TIP080",
    "Decreto": "TIP002",
    "Decreto Autônomo": "TIP045",
    "Emenda Constitucional": "TIP081",
    "Ementário": "TIP108",
    "Lei Complementar": "TIP042",
    "Lei Delegada": "TIP044",
    "Lei Ordinária": "TIP043",
}
_DISCLAIMER_LINE_RE = re.compile(
    r"\n?[ \t]*(?:\*{1,3}[ \t]*)?Est[ea]\s+texto\s+n[aã]o\s+substitui[^\n]*",
    re.IGNORECASE,
)


class AlagoasSefazScraper(BaseScraper):
    "Webscraper for Alagoas Sefaz website."

    name = "ALAGOAS"
    types = TYPES
    situations = {}
    base_url = "https://gcs2.sefaz.al.gov.br/sfz-gcs-api/api/administrativo/documento/consultar"
    capabilities = SearchCapabilities(
        native_year=True, native_type=True, native_number=True
    )
    _LIST_CONCURRENCY = 4

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.view_doc_url = "https://gcs2.sefaz.al.gov.br/sfz-gcs-api/api/documentos/visualizarDocumento?"

    @staticmethod
    def _infer_type_from_title(title: str) -> str:
        """Infer a canonical type from a title when the API omits it."""
        aliases = {
            "Lei Complementar": "Lei Complementar",
            "Lei Delegada": "Lei Delegada",
            "Lei ": "Lei Ordinária",
            "Decreto Autônomo": "Decreto Autônomo",
            "Decreto ": "Decreto",
            "Emenda Constitucional": "Emenda Constitucional",
            "Constituição Estadual": "Constituição Estadual",
            "Ementário": "Ementário",
        }
        return infer_type_by_prefix(title, aliases)

    def _build_params(
        self,
        year: int | None,
        *,
        number: str | None = None,
        type_code: str | None = None,
    ) -> dict[str, Any]:
        """Build a fresh POST body for a SEFAZ AL document query."""
        params: dict[str, Any] = {
            "periodoInicial": (
                f"{year}-01-01T00:00:00.000-0300" if year is not None else None
            ),
            "periodoFinal": (
                f"{year}-12-31T00:00:00.000-0300" if year is not None else None
            ),
            "numero": number,
            "codigoCategoria": "CAT017",
            "codigoSetor": None,
        }
        if type_code is not None:
            params["especieLegislativa"] = type_code
        return params

    def _build_url(self, page: int = 1) -> str:
        """Build the request URL, appending the pagination query param when needed."""
        if page > 1:
            return self.base_url + f"?pagina={page}"
        return self.base_url

    async def _fetch_page_norms(self, page: int, params: dict) -> list[dict]:
        """Fetch a single page of norm listings and return the document rows."""
        try:
            response = await self.http.request(
                self._build_url(page), method="POST", json=params
            )
            data = response.json()
            if not isinstance(data, dict) or not isinstance(
                data.get("documentos"), list
            ):
                raise ValueError(f"Malformed Alagoas listing response on page {page}")
            return data["documentos"]
        except Exception as e:
            logger.warning(f"Failed to fetch Alagoas norm page: {e}")
            raise

    async def fetch(self, doc_info: dict) -> Document | None:
        "Fetch and convert a single Alagoas norm."
        link = doc_info.get("link") or {}
        if link.get("acess") and link.get("key"):
            key = quote(quote(str(link["key"])))
            doc_link = f"{self.view_doc_url}acess={link['acess']}&key={key}"
        else:
            doc_link = doc_info.get("document_url", "")
        if not doc_link:
            raise ValueError("Missing Alagoas document link")
        norm_type = (
            (doc_info.get("tipoDocumento") or {}).get("descricao")
            or doc_info.get("type")
            or ""
        ).strip()
        if norm_type.casefold() == "desconhecido":
            norm_type = ""
        number = (
            doc_info["numeroDocumento"]
            if doc_info.get("numeroDocumento") is not None
            else doc_info.get("number", "")
        )
        year = int(doc_info.get("year") or doc_info.get("_year") or 0)
        if not norm_type:
            norm_type = self._infer_type_from_title(str(doc_info.get("title") or ""))
        title = f"{norm_type} {number} de {year}".strip()
        ext = ".pdf"
        pdf_bytes = b""
        try:
            response = await self.http.request(doc_link, ok_statuses=(500,))
        except Exception as e:
            raise ValueError(f"Error processing document: {e}") from e
        if response.status == 500:
            if "error.http.500" in response.text:
                raise ValueError(f"SEFAZ AL broken document key (HTTP 500): {doc_link}")
            response = await self.http.request(doc_link)
        try:
            data = response.json()
            full_filename = data["arquivo"]["nomeArquivo"]
            pdf_bytes = base64.b64decode(data["arquivo"]["base64"])
            # File names lie: some ".pdf" names hold Word documents.
            ext = sniff_extension(pdf_bytes) or detect_extension("", full_filename)
            if not norm_type:
                norm_type = self._infer_type_from_title(full_filename.replace("_", " "))
                if norm_type:
                    title = f"{norm_type} {number} de {year}".strip()
            if 0 < year < 2000 and ext == ".pdf":
                if self.ocr:
                    text_markdown = await self.ocr.pdf(pdf_bytes)
                else:
                    logger.warning(
                        f"ALAGOAS | {year} | No OCR service configured for pre-2000 scanned PDF — trying digital text extraction."
                    )
                    text_markdown = await bytes_to_markdown(
                        pdf_bytes,
                        "",
                        doc_link,
                        self.http,
                        self.ocr,
                        pdf_executor=self.pdf_executor,
                        pdf_workers=self.pdf_workers,
                    )
            else:
                text_markdown = await bytes_to_markdown(
                    pdf_bytes,
                    "",
                    doc_link,
                    self.http,
                    self.ocr,
                    pdf_executor=self.pdf_executor,
                    pdf_workers=self.pdf_workers,
                )
        except Exception as e:
            raise ValueError(f"Error processing document: {e}") from e
        if not text_markdown:
            raise ValueError("Empty markdown extracted from document")
        valid, reason = valid_markdown(text_markdown)
        if not valid:
            raise ValueError(f"Invalid markdown: {reason}")
        text_markdown = _DISCLAIMER_LINE_RE.sub("", text_markdown).strip()
        summary = doc_info.get("textoEmenta") or doc_info.get("summary") or ""
        situation = doc_info.get("situation") or DEFAULT_VALID_SITUATION
        return Document(
            year=year,
            id=number,
            number=number,
            title=title,
            type=norm_type or "Desconhecido",
            summary=summary,
            category=(doc_info.get("categoria") or {}).get("descricao", ""),
            publication_date=doc_info.get("dataPublicacao", ""),
            text_markdown=text_markdown,
            document_url=doc_link,
            raw=pdf_bytes,
            raw_ext=ext,
            situation=situation,
        )

    def _row_to_ref(self, ref: dict[str, Any], year: int | None) -> DocRef | None:
        link = ref.get("link") or {}
        acess = link.get("acess")
        key = link.get("key")
        if not acess or not key:
            logger.debug(
                f"Skipping Alagoas row without link: {ref.get('numeroDocumento')}"
            )
            return None
        norm_type = (ref.get("tipoDocumento") or {}).get("descricao") or "Desconhecido"
        row_year = year
        if row_year is None:
            for field in (ref.get("dataDocumento"), ref.get("dataPublicacao")):
                if isinstance(field, str) and len(field) >= 4 and field[:4].isdigit():
                    row_year = int(field[:4])
                    break
            else:
                row_year = 0
        number = ref.get("numeroDocumento")
        title_suffix = f" de {row_year}" if row_year else ""
        url = f"{self.view_doc_url}acess={acess}&key={quote(quote(str(key)))}"
        return {
            **ref,
            "year": row_year,
            "_year": row_year,
            "type": norm_type,
            "number": number,
            "summary": ref.get("textoEmenta") or "",
            "title": (
                f"{norm_type} {number if number is not None else ''}{title_suffix}"
            ).strip(),
            "document_url": url,
            "situation": DEFAULT_VALID_SITUATION,
        }

    async def _list_params(
        self, year: int, params: dict[str, Any]
    ) -> AsyncIterator[DocRef]:
        data = (
            await self.http.request(self._build_url(), method="POST", json=params)
        ).json()
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("registrosTotais"), int)
            or isinstance(data.get("registrosTotais"), bool)
        ):
            raise ValueError("Malformed Alagoas listing response on page 1")
        pages = calc_pages(
            data["registrosTotais"], data.get("registrosPorPagina") or 10
        )
        if pages > 0 and not isinstance(data.get("documentos"), list):
            raise ValueError("Malformed Alagoas listing response on page 1")
        # SEFAZ AL's /consultar?pagina=N backend suffers server-side page collisions
        # at high listing concurrency (>4 in-flight POSTs). Keep listing bounded
        # while all 64 fetch workers run at full speed on /visualizarDocumento.
        list_sem = asyncio.Semaphore(self._LIST_CONCURRENCY)

        async def fetch_page(page: int) -> list[dict[str, Any]]:
            if page == 1:
                return [{"_page": 1, "_rows": data.get("documentos") or []}]
            async with list_sem:
                rows = await self._fetch_page_norms(page, params)
            return [{"_page": page, "_rows": rows}]

        seen_urls: set[str] = set()
        async with aclosing(self.paginate(fetch_page, pages)) as batches:
            async for batch in batches:
                page_num = int(batch["_page"])
                rows = batch["_rows"]
                refs = [
                    ref
                    for row in rows
                    if (ref := self._row_to_ref(row, year)) is not None
                ]
                if (
                    page_num > 1
                    and refs
                    and all(ref["document_url"] in seen_urls for ref in refs)
                ):
                    # Re-fetch once serially if the server echoed an adjacent page.
                    try:
                        async with list_sem:
                            retry_rows = await self._fetch_page_norms(page_num, params)
                    except Exception as exc:
                        await self.error({"title": f"listing page {page_num}"}, exc)
                        continue
                    refs = [
                        ref
                        for row in retry_rows
                        if (ref := self._row_to_ref(row, year)) is not None
                    ]
                for ref in refs:
                    url = ref["document_url"]
                    if url in seen_urls:
                        continue
                    seen_urls.add(url)
                    yield ref

    async def list_documents(self, year: int) -> AsyncIterator[dict]:
        async with aclosing(self._list_params(year, self._build_params(year))) as refs:
            async for ref in refs:
                yield ref

    async def _iter_year_refs(
        self, year: int | None, types: Sequence[str] | None
    ) -> AsyncIterator[DocRef]:
        """Honor native ``--types`` narrowing via ``especieLegislativa``."""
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
            (name, code)
            for name, code in TYPES.items()
            if normalize_search_text(name) in wanted
        ]
        for type_name, type_code in selected:
            params = self._build_params(year, type_code=type_code)
            try:
                async with aclosing(self._list_params(year, params)) as refs:
                    async for ref in refs:
                        yield ref
            except Exception as exc:
                error_ref: DocRef = {"year": year, "type": type_name}
                search_handler = _search_error_handler.get()
                if search_handler is not None:
                    await search_handler(error_ref, exc)
                else:
                    await self.error(error_ref, exc)

    async def search_refs(
        self,
        query: Query,
        *,
        strict_native: bool = False,
        on_error: Callable[[DocRef, Exception], Awaitable[None] | None] | None = None,
    ) -> AsyncIterator[DocRef]:
        """Targeted SEFAZ AL search using native ``numero`` and ``especieLegislativa``."""
        if strict_native and not self.capabilities.supports_query(query):
            raise UnsupportedQueryError(
                f"{self.name} does not natively support {query!r} "
                f"(capabilities={self.capabilities!r})"
            )
        if query.limit == 0:
            return

        type_code: str | None = None
        if query.type is not None:
            matched = match_type_entry(TYPES, query.type)
            if matched is None:
                return
            type_code = matched[1]

        number_param: str | None = None
        if query.number is not None:
            head = query.number.partition("/")[0]
            number_param = normalize_number(head) or None

        target_years: list[int | None] = (
            [None]
            if query.years is None
            else ([query.years] if isinstance(query.years, int) else list(query.years))
        )

        yielded = 0
        for year in target_years:
            params = self._build_params(year, number=number_param, type_code=type_code)
            try:
                first = (
                    await self.http.request(
                        self._build_url(1), method="POST", json=params
                    )
                ).json()
                if (
                    not isinstance(first, dict)
                    or not isinstance(first.get("registrosTotais"), int)
                    or isinstance(first.get("registrosTotais"), bool)
                ):
                    raise ValueError("Malformed Alagoas search response on page 1")
                pages = calc_pages(
                    first["registrosTotais"],
                    first.get("registrosPorPagina") or 10,
                )
                if pages > 0 and not isinstance(first.get("documentos"), list):
                    raise ValueError("Malformed Alagoas search response on page 1")
            except Exception as exc:
                await self._report_search_error(
                    {"year": year, "document_url": self._build_url(1)}, exc, on_error
                )
                continue

            for page in range(1, pages + 1):
                try:
                    rows = (
                        first.get("documentos") or []
                        if page == 1
                        else await self._fetch_page_norms(page, params)
                    )
                except Exception as exc:
                    await self._report_search_error(
                        {"year": year, "document_url": self._build_url(page)},
                        exc,
                        on_error,
                    )
                    break
                for row in rows:
                    ref = self._row_to_ref(row, year)
                    if ref is None:
                        continue
                    ref["title"] = clean_title(ref["title"])
                    if not matches_query(ref, query):
                        continue
                    yield ref
                    yielded += 1
                    if query.limit is not None and yielded >= query.limit:
                        return
