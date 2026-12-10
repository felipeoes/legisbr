from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from typing import Any
from urllib.parse import urlencode

from legisbr.core.convert import clean_markdown
from legisbr.core.document import DocRef, Document, clean_title
from legisbr.core.query import (
    Query,
    SearchCapabilities,
    UnsupportedQueryError,
    match_type_entry,
    matches_query,
    normalize_number,
)
from legisbr.core.scraper import DEFAULT_VALID_SITUATION, BaseScraper

API_URL = "https://api.legislacao.se.gov.br/api/v1/public"
PAGE_SIZE = 50  # the API silently caps Quantity at 50
TYPES = {
    "Lei Ordinária": 3,
    "Lei Complementar": 2,
    "Decreto": 4,  # "Decreto Numerado" on the portal; label kept for archive continuity
    "Emenda Constitucional": 8,
}
_ID_TO_TYPE = {type_id: name for name, type_id in TYPES.items()}
VALID_SITUATIONS = {1: "Em Vigor"}
INVALID_SITUATIONS = {2: "Revogado", 3: "Declarado Inconstitucional"}
SITUATIONS = VALID_SITUATIONS | INVALID_SITUATIONS


class SergipeLegsonScraper(BaseScraper):
    """Sergipe state legislation from the PGE LegisOn API (https://legislacao.se.gov.br).

    Year start (earliest on source): 1940

    Example listing request: https://api.legislacao.se.gov.br/api/v1/public/acts?Year=2012&TypeAct=3&Page=1&Quantity=50
    """

    types = TYPES
    situations = SITUATIONS
    name = "SERGIPE"
    base_url = API_URL
    capabilities = SearchCapabilities(
        native_year=True, native_type=True, native_number=True
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # KrakenD 2.9.4 hits HTTP 500s around >=12 simultaneous MinIO downloads.
        self._minio_sem = asyncio.Semaphore(6)

    def _clean_legison_markdown(self, text_markdown: str) -> str:
        """Remove LegisOn portal boilerplate from extracted text."""
        cleaned = clean_markdown(
            text_markdown,
            replace=[
                (
                    "\\n?Extra[ií]do do Portal de Legisla[cç][aã]o do Governo de Sergipe - LegisOn(?:\\s*https?://legislacao\\.se\\.gov\\.br?/?)?\\s*",
                    "\n",
                ),
                ("\\n?https?://legislacao\\.se\\.gov\\.br/?\\s*", "\n"),
                (
                    "\\n?Este texto n[aã]o substitui o publicado no Di[aá]rio Oficial do Estado\\.?\\s*",
                    "\n",
                ),
                ("\\n?P[aá]gina\\s+\\d+(?:\\s+de\\s+\\d+)?\\s*", "\n"),
                (
                    "\\n\\n\\s*\\d{1,3}\\s*\\n\\n",
                    "\n\n",
                ),  # bare page numbers between blank lines
            ],
        )
        return re.sub("\\n{3,}", "\n\n", cleaned).strip()

    async def _acts_page(
        self, year: int, type_id: int, page: int
    ) -> tuple[list[dict], int]:
        """Return one listing page and the total page count from ``x-pagination``."""
        query = urlencode(
            {"Year": year, "TypeAct": type_id, "Page": page, "Quantity": PAGE_SIZE}
        )
        response = await self.http.request(f"{API_URL}/acts?{query}")
        payload = response.json()
        pagination = response.headers.get("x-pagination")
        if (
            not pagination
            or not isinstance(payload, dict)
            or payload.get("success") is not True
            or not isinstance(payload.get("data"), list)
        ):
            raise ValueError(f"Malformed Sergipe listing: {response.url}")
        return payload["data"], json.loads(pagination)["totalPages"]

    async def list_type(self, year: int, name: str, value: int) -> AsyncIterator[dict]:
        first, total_pages = await self._acts_page(year, value, 1)

        async def fetch_page(page: int) -> list[dict]:
            return first if page == 1 else (await self._acts_page(year, value, page))[0]

        async with aclosing(self.paginate(fetch_page, total_pages)) as acts:
            async for act in acts:
                yield {
                    "year": year,
                    "type": name,
                    "title": f"{name} {act['number']} de {year}",
                    "summary": act.get("summary") or "",
                    "number": act["number"],
                    "date": (act.get("actDate") or "")[:10],
                    "publication_date": (act.get("publicationDate") or "")[:10],
                    # By id: decree numbers restarted in 2022, so number is not unique.
                    "document_url": f"{API_URL}/{act['id']}/act",
                }

    @staticmethod
    def _format_details_number(raw_number: str) -> str:
        raw = raw_number.strip()
        head, sep, tail = raw.partition("/")
        if sep and tail.strip().isdigit():
            return normalize_number(head) or raw
        if sep:
            return raw.replace(".", "")
        return normalize_number(raw) or raw

    async def search_refs(
        self,
        query: Query,
        *,
        strict_native: bool = False,
        on_error: Callable[[DocRef, Exception], Awaitable[None] | None] | None = None,
    ) -> AsyncIterator[DocRef]:
        """Use ``/act/details`` for direct number lookups; fall back to ``/acts`` otherwise."""
        if query.number is None:
            async with aclosing(
                super().search_refs(
                    query, strict_native=strict_native, on_error=on_error
                )
            ) as refs:
                async for ref in refs:
                    yield ref
            return

        if strict_native and not self.capabilities.supports_query(query):
            raise UnsupportedQueryError(
                f"{self.name} does not natively support {query!r} "
                f"(capabilities={self.capabilities!r})"
            )
        if query.limit == 0:
            return

        if query.type is not None:
            matched = match_type_entry(TYPES, query.type)
            if matched is None:
                return
            selected_types = [matched]
        else:
            selected_types = list(TYPES.items())

        api_number = self._format_details_number(query.number)
        yielded = 0
        for type_name, type_id in selected_types:
            params = urlencode({"Number": api_number, "ActTypeId": type_id})
            url = f"{API_URL}/act/details?{params}"
            try:
                response = await self.http.request(url, ok_statuses=(404,))
                if response.status == 404:
                    continue
                payload = response.json()
                if not isinstance(payload, dict):
                    raise ValueError(f"Malformed Sergipe act details response: {url}")
                if payload.get("success") is False or payload.get("data") is None:
                    continue
                data = payload["data"]
                if isinstance(data, dict):
                    acts = [data]
                elif isinstance(data, list):
                    acts = [item for item in data if isinstance(item, dict)]
                else:
                    raise ValueError(f"Malformed Sergipe act details response: {url}")
            except Exception as exc:
                await self._report_search_error(
                    {"type": type_name, "document_url": url}, exc, on_error
                )
                continue

            for act in acts:
                act_id = act.get("id")
                if act_id is None:
                    continue
                act_date = str(act.get("dataAto") or act.get("actDate") or "")[:10]
                pub_date = str(
                    act.get("dataPublicacao") or act.get("publicationDate") or ""
                )[:10]
                act_year = 0
                for candidate_date in (act_date, pub_date):
                    if len(candidate_date) >= 4 and candidate_date[:4].isdigit():
                        act_year = int(candidate_date[:4])
                        break
                number_str = str(
                    act["numero"]
                    if act.get("numero") is not None
                    else act.get("number") or api_number
                )
                resolved_type = _ID_TO_TYPE.get(act.get("idTipoAto"), type_name)
                title_suffix = f" de {act_year}" if act_year else ""
                ref: DocRef = {
                    "year": act_year,
                    "type": resolved_type,
                    "title": clean_title(f"{resolved_type} {number_str}{title_suffix}"),
                    "summary": str(act.get("ementa") or act.get("summary") or ""),
                    "number": number_str,
                    "date": act_date,
                    "publication_date": pub_date,
                    "situation": SITUATIONS.get(
                        act.get("idSituacao"), DEFAULT_VALID_SITUATION
                    ),
                    "document_url": f"{API_URL}/{act_id}/act",
                }
                if not matches_query(ref, query):
                    continue
                yield ref
                yielded += 1
                if query.limit is not None and yielded >= query.limit:
                    return

    async def fetch(self, ref: dict) -> Document:
        url = ref["document_url"]
        response = await self.http.request(url, ok_statuses=(500,))
        if response.status == 500:
            if "ObjectNotFoundException" in response.text:
                raise ValueError(f"Sergipe act PDF missing in MinIO: {url}")
            response = await self.http.request(url)
        payload = response.json()
        act = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(act, dict):
            raise ValueError(f"Malformed Sergipe act response: {url}")
        # Prefer the consolidated text; originals are often scans.
        file = act.get("arquivoAtualizadoPdf") or act.get("arquivo")
        caminho = file.get("caminho") if isinstance(file, dict) else None
        if not caminho:
            raise ValueError("Act has no PDF file")
        # The file URL is presigned and expires in an hour, so it is not stored.
        async with self._minio_sem:
            markdown, raw, ext = await self.download(caminho)
        situation = act.get("idSituacao")
        return Document(
            **{
                **ref,
                "situation": SITUATIONS.get(situation, DEFAULT_VALID_SITUATION),
                "summary": act.get("ementa") or ref.get("summary", ""),
                "text_markdown": self._clean_legison_markdown(markdown),
                "raw": raw,
                "raw_ext": ext,
            }
        )
