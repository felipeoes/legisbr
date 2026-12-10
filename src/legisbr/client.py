"""Public sync ``Client``, async ``AsyncClient``, and top-level search/scrape helpers."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import threading
import weakref
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Mapping,
    Sequence,
)
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Self, TypeVar

from legisbr._sync import DocumentStream, _BridgeStream, _LoopThread
from legisbr.core.document import DocRef, Document, clean_title
from legisbr.core.http import HttpClient
from legisbr.core.images import ImageCache
from legisbr.core.ocr import OCR
from legisbr.core.pdf import PdfExecutor, PdfRunner, active_pdf_runner
from legisbr.core.proxy import ProxyService
from legisbr.core.query import (
    NormNotFoundError,
    NormRef,
    Query,
    SearchResults,
    UnsupportedQueryError,
    normalize_search_text,
    normalize_year_filter,
    rank_best_ref,
)
from legisbr.core.scraper import BaseScraper, RunResult, _search_error_handler
from legisbr.core.sink import DocumentSink, ErrorRecord, NullSink
from legisbr.core.store import Store
from legisbr.registry import ScraperSpec, Source, SourceInfo, SourceInput, get_spec
from legisbr.registry import sources as registry_sources

logger = logging.getLogger(__name__)

_T = TypeVar("_T")
_SHUTDOWN_TASKS: set[asyncio.Task[None]] = set()
UrlValidator = Callable[[str], None] | Mapping[SourceInput, Callable[[str], None]]


def _validate_limit(limit: int | None) -> None:
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or limit < 0
    ):
        raise ValueError("limit must be non-negative or None")


def _normalize_types(types: Sequence[str] | None) -> set[str] | None:
    if types is None:
        return None
    if isinstance(types, str):
        raise TypeError("types must be a sequence of strings, not a single str")
    return {normalize_search_text(t) for t in types}


class AsyncClient:
    """Native async library client managing per-source HTTP pools, OCR, and scrapers."""

    def __init__(
        self,
        *,
        ocr: OCR | str | None = None,
        proxy_file: str | Path | None = None,
        proxy_endpoint: str | None = None,
        workers: int | None = None,
        rps: float | None = None,
        force_rps: bool = False,
        low_memory: bool = False,
        verify_ssl: bool | None = None,
        pdf_executor: PdfExecutor = "auto",
        pdf_workers: int | None = None,
        image_cache_mb: int = 16,
        on_error: Callable[[ErrorRecord], Awaitable[None] | None] | None = None,
        url_validator: UrlValidator | None = None,
        block_private_ips: bool = False,
        max_response_bytes: int | None = None,
    ) -> None:
        if workers is not None and (
            isinstance(workers, bool) or not isinstance(workers, int) or workers < 1
        ):
            raise ValueError("workers must be positive")
        if rps is not None and (
            isinstance(rps, bool)
            or not isinstance(rps, (int, float))
            or not math.isfinite(rps)
            or rps <= 0
        ):
            raise ValueError("rps must be positive")
        if (
            isinstance(image_cache_mb, bool)
            or not isinstance(image_cache_mb, int)
            or image_cache_mb < 1
        ):
            raise ValueError("image_cache_mb must be positive")
        if pdf_workers is not None and (
            isinstance(pdf_workers, bool)
            or not isinstance(pdf_workers, int)
            or pdf_workers < 0
        ):
            raise ValueError("pdf_workers must be non-negative or None")
        if max_response_bytes is not None and (
            isinstance(max_response_bytes, bool)
            or not isinstance(max_response_bytes, int)
            or max_response_bytes < 1
        ):
            raise ValueError("max_response_bytes must be positive")

        self._init_kwargs: dict[str, Any] = {
            "ocr": ocr,
            "proxy_file": proxy_file,
            "proxy_endpoint": proxy_endpoint,
            "workers": workers,
            "rps": rps,
            "force_rps": force_rps,
            "low_memory": low_memory,
            "verify_ssl": verify_ssl,
            "pdf_executor": pdf_executor,
            "pdf_workers": pdf_workers,
            "image_cache_mb": image_cache_mb,
            "on_error": on_error,
            "url_validator": url_validator,
            "block_private_ips": block_private_ips,
            "max_response_bytes": max_response_bytes,
        }

        self.low_memory = low_memory
        self.proxy_file = Path(proxy_file) if proxy_file is not None else None
        self.proxy_endpoint = proxy_endpoint
        self.rps = rps
        self.force_rps = force_rps
        self.verify_ssl = verify_ssl
        self.on_error = on_error
        self.url_validator = url_validator
        self.block_private_ips = block_private_ips
        self._max_response_bytes = max_response_bytes

        if low_memory:
            self.workers: int | None = min(workers, 4) if workers is not None else 4
            self.pdf_executor: PdfExecutor = "thread"
            self.pdf_workers: int | None = 1
            self.image_cache_mb: int = min(image_cache_mb, 2)
            self._ocr_concurrency = 2
            self._ocr_dpi = 120
        else:
            self.workers = workers
            self.pdf_executor = pdf_executor
            self.pdf_workers = pdf_workers
            self.image_cache_mb = image_cache_mb
            self._ocr_concurrency = 8
            self._ocr_dpi = 120

        if isinstance(ocr, str):
            self._ocr_model: str = ocr.strip()
            self._ocr: OCR | None = None
            self._owns_ocr = bool(self._ocr_model)
        else:
            self._ocr_model = ""
            self._ocr = ocr
            self._owns_ocr = False

        self._entered = False
        self._closed = False
        self._enter_lock = asyncio.Lock()
        self._stack = AsyncExitStack()
        self._ocr_lock = asyncio.Lock()
        self._pdf_runner: PdfRunner | None = None
        self._http_clients: dict[str, HttpClient] = {}
        self._scrapers: dict[str, BaseScraper] = {}
        self._setup_done: set[str] = set()
        self._setup_locks: dict[str, asyncio.Lock] = {}

    @property
    def max_response_bytes(self) -> int | None:
        return self._max_response_bytes

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("Client is closed")

    def _ensure_pdf_runner(self) -> PdfRunner:
        self._check_open()
        if self._pdf_runner is None:
            self._pdf_runner = PdfRunner(
                executor=self.pdf_executor,
                max_workers=self.pdf_workers,
            )
        return self._pdf_runner

    def _fallback_init_kwargs(self) -> dict[str, Any]:
        kwargs = dict(self._init_kwargs)
        if not self._owns_ocr and kwargs.get("ocr") is not None:
            kwargs["ocr"] = None
        return kwargs

    async def __aenter__(self) -> Self:
        async with self._enter_lock:
            self._check_open()
            if self._entered:
                return self
            if self._ocr is not None:
                await self._stack.enter_async_context(self._ocr.agent)
            self._check_open()
            self._entered = True
            return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    async def close(self) -> None:
        """Close all per-source HTTP clients and managed async resources."""
        self._closed = True
        self._entered = False
        async with self._enter_lock:
            self._closed = True
            self._entered = False
            clients = list(self._http_clients.values())
            self._http_clients.clear()
            self._scrapers.clear()
            self._setup_done.clear()
            self._setup_locks.clear()
            pdf_runner = self._pdf_runner
            self._pdf_runner = None
        errors: list[Exception] = []
        try:
            if clients:
                results = await asyncio.gather(
                    *(client.close() for client in clients), return_exceptions=True
                )
                errors.extend(r for r in results if isinstance(r, Exception))
        finally:
            try:
                await self._stack.aclose()
            except Exception as exc:
                errors.append(exc)
            finally:
                if pdf_runner is not None:
                    try:
                        pdf_runner.shutdown(wait=False)
                    except Exception as exc:
                        errors.append(exc)
                if self._owns_ocr:
                    self._ocr = None
                self._entered = False
                self._closed = True
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise ExceptionGroup("AsyncClient cleanup failed", errors)

    def sources(self) -> list[SourceInfo]:
        """Return lightweight metadata for all 30 registered legislation sources."""
        return registry_sources()

    def _effective_workers(self, spec: ScraperSpec) -> int:
        count = self.workers if self.workers is not None else spec.workers
        if self.low_memory:
            count = min(count, 4)
        if spec.needs_proxy and self._proxy_config() is None:
            count = min(count, 16)
        return count

    def _effective_rps(self, spec: ScraperSpec) -> float:
        if self.rps is None:
            return spec.rps
        if self.force_rps:
            return self.rps
        return min(self.rps, spec.rps)

    def _proxy_config(self) -> dict[str, str] | None:
        if not (self.proxy_file or self.proxy_endpoint):
            return None
        cfg: dict[str, str] = {}
        if self.proxy_file is not None:
            cfg["file_path"] = str(self.proxy_file)
        if self.proxy_endpoint:
            cfg["endpoint"] = self.proxy_endpoint
        return cfg

    def _resolve_url_validator(self, spec: ScraperSpec) -> Callable[[str], None] | None:
        if self.url_validator is None:
            return None
        if isinstance(self.url_validator, Mapping):
            validator = self.url_validator.get(spec.code)
            if validator is None:
                validator = self.url_validator.get(spec.code.value)
            if validator is None:
                raise ValueError(
                    f"No URL validator configured for source {spec.code!r}"
                )
            return validator
        return self.url_validator

    def _get_http_client(self, spec: ScraperSpec) -> HttpClient:
        self._check_open()
        http = self._http_clients.get(spec.code)
        if http is not None:
            return http
        proxy_cfg = self._proxy_config() if spec.needs_proxy else None
        workers = self._effective_workers(spec)
        verify_ssl = (
            (not spec.insecure_tls) if self.verify_ssl is None else self.verify_ssl
        )
        http = HttpClient(
            rps=self._effective_rps(spec),
            max_retries=spec.max_retries,
            proxy_service=ProxyService(proxy_cfg) if proxy_cfg else None,
            verify_ssl=verify_ssl,
            legacy_tls_ciphers=spec.legacy_tls_ciphers,
            disable_cookies=spec.disable_cookies,
            pause_on_403=spec.pause_on_403,
            max_connections=max(100, workers),
            max_connections_per_host=max(16, workers),
            image_cache=ImageCache(max_bytes=self.image_cache_mb * 1024 * 1024),
            url_validator=self._resolve_url_validator(spec),
            block_private_ips=self.block_private_ips,
            max_response_bytes=self._max_response_bytes,
        )
        self._http_clients[spec.code] = http
        return http

    async def _ensure_ocr(self, spec: ScraperSpec) -> OCR | None:
        self._check_open()
        if not spec.needs_ocr:
            return None
        if self._ocr is None and self._ocr_model:
            async with self._ocr_lock:
                self._check_open()
                if self._ocr is None and self._ocr_model:
                    ocr = OCR(
                        models=self._ocr_model,
                        concurrency=self._ocr_concurrency,
                        dpi=self._ocr_dpi,
                    )
                    if self._entered and not self._closed:
                        await self._stack.enter_async_context(ocr.agent)
                        if self._closed:
                            await self._stack.aclose()
                            raise RuntimeError("Client is closed")
                    self._ocr = ocr
        return self._ocr

    def _build_scraper(
        self,
        spec: ScraperSpec,
        *,
        years: range,
        store: DocumentSink | None = None,
        overwrite: bool = False,
        ocr: OCR | None = None,
    ) -> BaseScraper:
        http = self._get_http_client(spec)
        return spec.load_cls()(
            store=store if store is not None else NullSink(on_error=self.on_error),
            http=http,
            years=years,
            ocr=ocr,
            workers=self._effective_workers(spec),
            overwrite=overwrite,
            image_cache=http.image_cache,
            on_error=self.on_error,
            pdf_executor=self.pdf_executor,
            pdf_workers=self.pdf_workers,
        )

    async def _get_scraper(
        self,
        spec: ScraperSpec,
        *,
        ensure_setup: bool = True,
        need_ocr: bool = False,
    ) -> BaseScraper:
        self._check_open()
        scraper = self._scrapers.get(spec.code)
        needs_ocr_attach = (
            need_ocr
            and spec.needs_ocr
            and (scraper is None or scraper.ocr is None)
            and (self._ocr is not None or bool(self._ocr_model))
        )
        needs_setup_now = ensure_setup and spec.code not in self._setup_done
        if scraper is not None and not needs_ocr_attach and not needs_setup_now:
            return scraper
        lock = self._setup_locks.setdefault(spec.code, asyncio.Lock())
        async with lock:
            self._check_open()
            scraper = self._scrapers.get(spec.code)
            created_new = False
            if scraper is None:
                ocr = await self._ensure_ocr(spec) if need_ocr else None
                self._check_open()
                scraper = self._build_scraper(spec, years=spec.years, ocr=ocr)
                created_new = True
            elif need_ocr and scraper.ocr is None:
                ocr = await self._ensure_ocr(spec)
                self._check_open()
                scraper.ocr = ocr
            if ensure_setup and spec.code not in self._setup_done:
                try:
                    await scraper.setup()
                except BaseException:
                    if not created_new and self._scrapers.get(spec.code) is scraper:
                        self._scrapers.pop(spec.code, None)
                    if self._closed:
                        await scraper.http.close()
                    raise
                if self._closed:
                    await scraper.http.close()
                    raise RuntimeError("Client is closed")
                self._setup_done.add(spec.code)
            if created_new:
                self._check_open()
                self._scrapers[spec.code] = scraper
            return scraper

    def _bind_ref(self, source: SourceInput, raw: Mapping[str, Any]) -> NormRef:
        client_ref = weakref.ref(self)
        fallback_kwargs = self._fallback_init_kwargs()

        async def _async_fetch(ref: NormRef) -> Document:
            live = client_ref()
            if live is not None and not live._closed:
                try:
                    return await live.fetch(ref)
                except RuntimeError as exc:
                    if str(exc) != "Client is closed":
                        raise
            async with AsyncClient(**fallback_kwargs) as temp:
                return await temp.fetch(ref)

        def _sync_fetch(ref: NormRef) -> Document:
            with Client(**fallback_kwargs) as temp:
                return temp.fetch(ref)

        return NormRef.from_raw(
            source,
            raw,
            sync_fetch=_sync_fetch,
            async_fetch=_async_fetch,
        )

    def _bind_results(
        self, source: SourceInput, query: Query, items: Sequence[NormRef]
    ) -> SearchResults:
        client_ref = weakref.ref(self)
        fallback_kwargs = self._fallback_init_kwargs()

        async def _async_fetch_many(
            refs: Sequence[NormRef], concurrency: int | None
        ) -> list[Document]:
            live = client_ref()
            if live is not None and not live._closed:
                try:
                    return await live.fetch_many(refs, concurrency=concurrency)
                except RuntimeError as exc:
                    if str(exc) != "Client is closed":
                        raise
            async with AsyncClient(**fallback_kwargs) as temp:
                return await temp.fetch_many(refs, concurrency=concurrency)

        def _sync_fetch_many(
            refs: Sequence[NormRef], concurrency: int | None
        ) -> list[Document]:
            with Client(**fallback_kwargs) as temp:
                return temp.fetch_many(refs, concurrency=concurrency)

        return SearchResults(
            source=source,
            query=query,
            items=tuple(items),
            _sync_fetch_many=_sync_fetch_many,
            _async_fetch_many=_async_fetch_many,
        )

    async def _dispatch_search_error(self, ref: DocRef, exc: Exception) -> None:
        if self.on_error is None:
            logger.warning("Search failed for %s: %s", ref, exc)
            return
        record = ErrorRecord(
            message=str(exc),
            year=ref.get("year"),
            type=str(ref.get("type", "") or ""),
            situation=str(ref.get("situation", "") or ""),
            title=str(ref.get("title", "") or ""),
            url=str(ref.get("document_url", "") or ""),
        )
        outcome = self.on_error(record)
        if inspect.isawaitable(outcome):
            await outcome

    async def _iter_list_refs(
        self,
        source: SourceInput,
        *,
        year: int | None = None,
        years: int | range | None = None,
        types: Sequence[str] | None = None,
    ) -> AsyncIterator[tuple[Source, dict[str, Any]]]:
        self._check_open()
        effective_years = normalize_year_filter(year, years)
        spec = get_spec(source)
        target_years = Query(years=effective_years).year_range(spec.years)
        wanted_types = _normalize_types(types)
        if wanted_types is not None and not wanted_types:
            return
        scraper_cls = spec.load_cls()
        if scraper_cls.yearless and target_years != spec.years:
            scraper = self._build_scraper(spec, years=target_years)
            try:
                await scraper.setup()
            except BaseException:
                if self._closed:
                    await scraper.http.close()
                raise
            if self._closed:
                await scraper.http.close()
                raise RuntimeError("Client is closed")
        else:
            scraper = await self._get_scraper(spec, ensure_setup=True)

        token = None
        try:
            for cur_year in [None] if scraper.yearless else target_years:
                try:
                    token = _search_error_handler.set(self._dispatch_search_error)
                    async with aclosing(
                        scraper._iter_year_refs(cur_year, types)
                    ) as raw_refs:
                        async for raw in raw_refs:
                            _search_error_handler.reset(token)
                            token = None
                            ref = dict(raw)
                            if cur_year is not None:
                                ref.setdefault("year", cur_year)
                            if scraper.yearless:
                                raw_year = ref.get("year")
                                if raw_year is None or isinstance(raw_year, bool):
                                    token = _search_error_handler.set(
                                        self._dispatch_search_error
                                    )
                                    continue
                                try:
                                    ref_year = int(raw_year)
                                except (TypeError, ValueError):
                                    token = _search_error_handler.set(
                                        self._dispatch_search_error
                                    )
                                    continue
                                if ref_year not in target_years:
                                    token = _search_error_handler.set(
                                        self._dispatch_search_error
                                    )
                                    continue
                            if isinstance(ref.get("title"), str):
                                ref["title"] = clean_title(ref["title"])
                            yield spec.code, ref
                            token = _search_error_handler.set(
                                self._dispatch_search_error
                            )
                except Exception as exc:
                    if token is not None:
                        _search_error_handler.reset(token)
                        token = None
                    await self._dispatch_search_error({"year": cur_year}, exc)
                finally:
                    if token is not None:
                        _search_error_handler.reset(token)
                        token = None
        finally:
            if token is not None:
                _search_error_handler.reset(token)

    async def list_refs(
        self,
        source: SourceInput,
        *,
        year: int | None = None,
        years: int | range | None = None,
        types: Sequence[str] | None = None,
    ) -> AsyncIterator[NormRef]:
        """Stream typed document references from *source* without downloading full texts."""
        async with aclosing(
            self._iter_list_refs(source, year=year, years=years, types=types)
        ) as refs:
            async for code, ref in refs:
                yield self._bind_ref(code, ref)

    async def _iter_search_refs(
        self,
        source: SourceInput,
        *,
        year: int | None = None,
        years: int | range | None = None,
        number: str | int | None = None,
        type: str | None = None,
        text: str | None = None,
        situation: str | None = None,
        limit: int | None = 20,
        strict_native: bool = False,
    ) -> AsyncIterator[tuple[Source, DocRef]]:
        self._check_open()
        effective_years = normalize_year_filter(year, years)
        spec = get_spec(source)
        query = Query(
            years=effective_years,
            number=number,
            type=type,
            text=text,
            situation=situation,
            limit=limit,
        )
        if strict_native and not spec.capabilities.supports_query(query):
            raise UnsupportedQueryError(
                f"{spec.name} does not natively support {query!r} "
                f"(capabilities={spec.capabilities!r})"
            )
        if query.limit == 0:
            return
        # Native search_refs() overrides (Camara, SAPL, SP, MG, PR) query portals
        # directly without setup() (e.g. skipping SAPL's assuntonorma preload).
        # Scrapers using BaseScraper.search_refs() delegate to list_documents() /
        # list_type(), so session setup() (e.g. DF's ASP.NET cookie) must still run.
        needs_setup = spec.load_cls().search_refs is BaseScraper.search_refs
        scraper = await self._get_scraper(spec, ensure_setup=needs_setup)
        async with aclosing(
            scraper.search_refs(
                query,
                strict_native=strict_native,
                on_error=(
                    self._dispatch_search_error if self.on_error is not None else None
                ),
            )
        ) as refs:
            async for ref in refs:
                yield spec.code, ref

    async def search_refs(
        self,
        source: SourceInput,
        *,
        year: int | None = None,
        years: int | range | None = None,
        number: str | int | None = None,
        type: str | None = None,
        text: str | None = None,
        situation: str | None = None,
        limit: int | None = 20,
        strict_native: bool = False,
    ) -> AsyncIterator[NormRef]:
        """Stream typed ``NormRef`` objects matching a query (for large/unbounded searches)."""
        async with aclosing(
            self._iter_search_refs(
                source,
                year=year,
                years=years,
                number=number,
                type=type,
                text=text,
                situation=situation,
                limit=limit,
                strict_native=strict_native,
            )
        ) as refs:
            async for code, ref in refs:
                yield self._bind_ref(code, ref)

    async def _search_raw(
        self,
        source: SourceInput,
        *,
        year: int | None = None,
        years: int | range | None = None,
        number: str | int | None = None,
        type: str | None = None,
        text: str | None = None,
        situation: str | None = None,
        limit: int | None = 20,
        strict_native: bool = False,
    ) -> tuple[Source, Query, list[DocRef]]:
        self._check_open()
        effective_years = normalize_year_filter(year, years)
        spec = get_spec(source)
        query = Query(
            years=effective_years,
            number=number,
            type=type,
            text=text,
            situation=situation,
            limit=limit,
        )
        raw_items: list[DocRef] = []
        async with aclosing(
            self._iter_search_refs(
                source,
                years=effective_years,
                number=query.number,
                type=query.type,
                text=query.text,
                situation=query.situation,
                limit=query.limit,
                strict_native=strict_native,
            )
        ) as refs:
            async for _, ref in refs:
                raw_items.append(ref)
        return spec.code, query, raw_items

    async def search(
        self,
        source: SourceInput,
        *,
        year: int | None = None,
        years: int | range | None = None,
        number: str | int | None = None,
        type: str | None = None,
        text: str | None = None,
        situation: str | None = None,
        limit: int | None = 20,
        strict_native: bool = False,
    ) -> SearchResults:
        """Search *source* and return typed ``SearchResults[NormRef]`` bound to this client."""
        code, query, raw_items = await self._search_raw(
            source,
            year=year,
            years=years,
            number=number,
            type=type,
            text=text,
            situation=situation,
            limit=limit,
            strict_native=strict_native,
        )
        items = [self._bind_ref(code, ref) for ref in raw_items]
        return self._bind_results(code, query, items)

    async def get(
        self,
        source: SourceInput,
        *,
        year: int | None = None,
        years: int | range | None = None,
        number: str | int | None = None,
        type: str | None = None,
        text: str | None = None,
        situation: str | None = None,
        strict_native: bool = False,
    ) -> Document:
        """Search *source*, pick the best matching norm, fetch and return its ``Document``."""
        self._check_open()
        effective_years = normalize_year_filter(year, years)
        base_query = Query(
            years=effective_years,
            number=number,
            type=type,
            text=text,
            situation=situation,
        )
        search_limit = 10 if base_query.number is not None else 1
        probe_query = replace(base_query, limit=search_limit)
        results = await self.search(
            source,
            years=effective_years,
            number=probe_query.number,
            type=probe_query.type,
            text=probe_query.text,
            situation=probe_query.situation,
            limit=search_limit,
            strict_native=strict_native,
        )
        if not results:
            raise NormNotFoundError(
                f"No matching norm found for source={source!r} with {probe_query!r}"
            )
        best = rank_best_ref(results, probe_query)
        return await self.fetch(best)

    async def fetch(self, ref: NormRef) -> Document:
        """Fetch and convert a typed ``NormRef`` using ``ref.source``."""
        return await self.fetch_ref(ref.source, ref)

    async def fetch_ref(self, source: SourceInput, ref: DocRef | NormRef) -> Document:
        """Fetch and convert a single document reference, reusing cached scraper setup."""
        self._check_open()
        spec = get_spec(source)
        scraper = await self._get_scraper(
            spec,
            ensure_setup=not spec.capabilities.heavy_setup,
            need_ocr=True,
        )
        payload = ref.raw_payload() if isinstance(ref, NormRef) else dict(ref)
        if not str(payload.get("document_url") or "").strip() and payload.get("url"):
            payload["document_url"] = str(payload["url"]).strip()
        token = active_pdf_runner.set(self._ensure_pdf_runner())
        try:
            doc = await scraper.fetch(payload)
        finally:
            active_pdf_runner.reset(token)
        if doc is None:
            raise ValueError("Fetch produced no document")
        if self.low_memory:
            doc.raw = None
        return doc

    async def fetch_many(
        self,
        refs: Sequence[NormRef],
        *,
        concurrency: int | None = None,
    ) -> list[Document]:
        """Concurrently fetch multiple ``NormRef`` objects preserving input order."""
        self._check_open()
        if concurrency is not None and (
            isinstance(concurrency, bool)
            or not isinstance(concurrency, int)
            or concurrency < 1
        ):
            raise ValueError("concurrency must be positive")
        if not refs:
            return []

        global_sem = asyncio.Semaphore(concurrency) if concurrency is not None else None
        source_sems: dict[str, asyncio.Semaphore] = {}

        def _source_sem(source: SourceInput) -> asyncio.Semaphore:
            spec = get_spec(source)
            sem = source_sems.get(spec.code)
            if sem is None:
                cap = self._effective_workers(spec)
                if concurrency is not None:
                    cap = min(cap, concurrency)
                sem = asyncio.Semaphore(max(1, cap))
                source_sems[spec.code] = sem
            return sem

        docs: list[Document | None] = [None] * len(refs)

        async def _fetch_one(idx: int, ref: NormRef) -> None:
            s_sem = _source_sem(ref.source)
            async with s_sem:
                if global_sem is not None:
                    async with global_sem:
                        docs[idx] = await self.fetch(ref)
                else:
                    docs[idx] = await self.fetch(ref)

        try:
            async with asyncio.TaskGroup() as group:
                for idx, ref in enumerate(refs):
                    group.create_task(_fetch_one(idx, ref))
        except ExceptionGroup as eg:
            if len(eg.exceptions) == 1:
                raise eg.exceptions[0] from None
            raise

        return [doc for doc in docs if doc is not None]

    async def _prepare_run_scraper(
        self,
        source: SourceInput,
        *,
        year: int | None,
        years: int | range | None,
        types: Sequence[str] | None,
        limit: int | None,
        store: DocumentSink | None,
        overwrite: bool,
    ) -> tuple[BaseScraper, bool, bool]:
        self._check_open()
        _validate_limit(limit)
        if isinstance(types, str):
            raise TypeError("types must be a sequence of strings, not a single str")
        effective_years = normalize_year_filter(year, years)
        spec = get_spec(source)
        target_years = Query(years=effective_years).year_range(spec.years)
        ocr = await self._ensure_ocr(spec)
        scraper = self._build_scraper(
            spec,
            years=target_years,
            store=store,
            overwrite=overwrite,
            ocr=ocr,
        )
        # Manage lifecycle only for unopened built-in Store instances; pre-opened Stores
        # and caller-supplied custom DocumentSinks remain owned by the caller.
        owns_store = isinstance(store, Store) and store._connection is None
        drop_raw = self.low_memory and store is None
        return scraper, owns_store, drop_raw

    @asynccontextmanager
    async def scrape(
        self,
        source: SourceInput,
        *,
        year: int | None = None,
        years: int | range | None = None,
        types: Sequence[str] | None = None,
        limit: int | None = None,
        store: DocumentSink | None = None,
        overwrite: bool = False,
    ) -> AsyncIterator[AsyncIterator[Document]]:
        """Stream validated ``Document`` objects with zero disk writes unless *store* is passed."""
        scraper, owns_store, drop_raw = await self._prepare_run_scraper(
            source,
            year=year,
            years=years,
            types=types,
            limit=limit,
            store=store,
            overwrite=overwrite,
        )
        token = active_pdf_runner.set(self._ensure_pdf_runner())
        try:
            async with AsyncExitStack() as stack:
                if owns_store:
                    assert store is not None
                    await stack.enter_async_context(store)
                async with scraper.stream(
                    types=types,
                    limit=limit,
                    drop_raw=drop_raw,
                    run_setup=True,
                ) as docs:
                    yield docs
        finally:
            active_pdf_runner.reset(token)

    async def run(
        self,
        source: SourceInput,
        *,
        year: int | None = None,
        years: int | range | None = None,
        types: Sequence[str] | None = None,
        limit: int | None = None,
        store: DocumentSink | None = None,
        overwrite: bool = False,
    ) -> RunResult:
        """Run a scrape to completion (persisting into *store* if provided) and return ``RunResult``."""
        scraper, owns_store, drop_raw = await self._prepare_run_scraper(
            source,
            year=year,
            years=years,
            types=types,
            limit=limit,
            store=store,
            overwrite=overwrite,
        )
        token = active_pdf_runner.set(self._ensure_pdf_runner())
        try:
            async with AsyncExitStack() as stack:
                if owns_store:
                    assert store is not None
                    await stack.enter_async_context(store)
                if limit is None:
                    return await scraper.run(types=types)
                # BaseScraper.stream() handles per-doc store.save() errors with full
                # ref metadata and continues; catch only fatal setup/pipeline errors
                # here for parity with BaseScraper.run().
                async with scraper.stream(
                    types=types,
                    limit=limit,
                    drop_raw=drop_raw,
                    run_setup=True,
                ) as docs:
                    try:
                        async for _ in docs:
                            pass
                    except Exception as exc:
                        await scraper.error({}, exc)
                return scraper._result
        finally:
            active_pdf_runner.reset(token)


def _close_sync_client_resources(
    async_client: AsyncClient, loop_thread: _LoopThread
) -> None:
    if loop_thread.is_on_loop_thread():
        loop = loop_thread._loop
        if loop is not None and not loop.is_closed():

            async def _shutdown_on_loop() -> None:
                try:
                    await async_client.close()
                finally:
                    loop_thread.close()

            try:
                task = loop.create_task(_shutdown_on_loop())
                _SHUTDOWN_TASKS.add(task)
                task.add_done_callback(_SHUTDOWN_TASKS.discard)
                return
            except RuntimeError:
                pass
        loop_thread.close()
        return
    try:
        if loop_thread.is_running:
            try:
                loop_thread.submit(async_client.close())
            except RuntimeError:
                pass
    finally:
        loop_thread.close()


class Client:
    """First-class synchronous library client backed by a Jupyter-safe private event loop."""

    def __init__(
        self,
        *,
        ocr: OCR | str | None = None,
        proxy_file: str | Path | None = None,
        proxy_endpoint: str | None = None,
        workers: int | None = None,
        rps: float | None = None,
        force_rps: bool = False,
        low_memory: bool = False,
        verify_ssl: bool | None = None,
        pdf_executor: PdfExecutor = "auto",
        pdf_workers: int | None = None,
        image_cache_mb: int = 16,
        on_error: Callable[[ErrorRecord], Awaitable[None] | None] | None = None,
        url_validator: UrlValidator | None = None,
        block_private_ips: bool = False,
        max_response_bytes: int | None = None,
    ) -> None:
        self._async_client = AsyncClient(
            ocr=ocr,
            proxy_file=proxy_file,
            proxy_endpoint=proxy_endpoint,
            workers=workers,
            rps=rps,
            force_rps=force_rps,
            low_memory=low_memory,
            verify_ssl=verify_ssl,
            pdf_executor=pdf_executor,
            pdf_workers=pdf_workers,
            image_cache_mb=image_cache_mb,
            on_error=on_error,
            url_validator=url_validator,
            block_private_ips=block_private_ips,
            max_response_bytes=max_response_bytes,
        )
        self._init_kwargs = dict(self._async_client._init_kwargs)
        self._loop_thread = _LoopThread()
        self._lock = threading.Lock()
        self._closing_thread: int | None = None
        self._close_done = threading.Event()
        self._active_streams: weakref.WeakSet[_BridgeStream[Any]] = weakref.WeakSet()
        self._closed = False
        self._finalizer = weakref.finalize(
            self,
            _close_sync_client_resources,
            self._async_client,
            self._loop_thread,
        )

    @property
    def workers(self) -> int | None:
        return self._async_client.workers

    @property
    def rps(self) -> float | None:
        return self._async_client.rps

    @property
    def force_rps(self) -> bool:
        return self._async_client.force_rps

    @property
    def low_memory(self) -> bool:
        return self._async_client.low_memory

    @property
    def verify_ssl(self) -> bool | None:
        return self._async_client.verify_ssl

    @property
    def pdf_executor(self) -> PdfExecutor:
        return self._async_client.pdf_executor

    @property
    def pdf_workers(self) -> int | None:
        return self._async_client.pdf_workers

    @property
    def image_cache_mb(self) -> int:
        return self._async_client.image_cache_mb

    @property
    def proxy_file(self) -> Path | None:
        return self._async_client.proxy_file

    @property
    def proxy_endpoint(self) -> str | None:
        return self._async_client.proxy_endpoint

    @property
    def on_error(self) -> Callable[[ErrorRecord], Awaitable[None] | None] | None:
        return self._async_client.on_error

    @property
    def url_validator(self) -> UrlValidator | None:
        return self._async_client.url_validator

    @property
    def block_private_ips(self) -> bool:
        return self._async_client.block_private_ips

    @property
    def max_response_bytes(self) -> int | None:
        return self._async_client.max_response_bytes

    def __enter__(self) -> Self:
        with self._lock:
            if self._closed:
                raise RuntimeError("Client is closed")
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close all underlying HTTP pools, async resources, and the private event loop."""
        tid = threading.get_ident()
        streams: list[_BridgeStream[Any]] = []
        with self._lock:
            if self._closed:
                do_close = False
                wait = (
                    self._closing_thread != tid
                    and not self._loop_thread.is_on_loop_thread()
                )
            else:
                self._closed = True
                self._closing_thread = tid
                streams = list(self._active_streams)
                self._active_streams.clear()
                do_close = True
                wait = False
        if not do_close:
            if wait:
                self._close_done.wait()
            return
        try:
            for stream in streams:
                stream._close_with_error(RuntimeError("Client is closed"))
            self._finalizer()
        finally:
            with self._lock:
                self._closing_thread = None
            self._close_done.set()

    def _register_stream(self, stream: _BridgeStream[_T]) -> _BridgeStream[_T]:
        with self._lock:
            if self._closed:
                closed = True
            else:
                self._active_streams.add(stream)
                closed = False
        if closed:
            stream._close_with_error(RuntimeError("Client is closed"))
            raise RuntimeError("Client is closed")
        return stream

    async def _ensure_async_entered(self) -> None:
        if not self._async_client._entered:
            await self._async_client.__aenter__()

    def _run_coro(self, coro_fn: Callable[[], Awaitable[_T]]) -> _T:
        with self._lock:
            if self._closed:
                raise RuntimeError("Client is closed")

        async def _wrapped() -> _T:
            await self._ensure_async_entered()
            return await coro_fn()

        return self._loop_thread.submit(_wrapped())

    def _bind_ref(self, source: SourceInput, raw: Mapping[str, Any]) -> NormRef:
        client_ref = weakref.ref(self)
        fallback_kwargs = self._async_client._fallback_init_kwargs()

        def _sync_fetch(target: NormRef) -> Document:
            live = client_ref()
            if live is not None and not live._closed:
                try:
                    return live.fetch(target)
                except RuntimeError as exc:
                    if str(exc) != "Client is closed":
                        raise
            with Client(**fallback_kwargs) as temp:
                return temp.fetch(target)

        async def _async_fetch(target: NormRef) -> Document:
            # Async callers run on their own event loop; never share _loop_thread's aiohttp pool.
            async with AsyncClient(**fallback_kwargs) as temp:
                return await temp.fetch(target)

        return NormRef.from_raw(
            source,
            raw,
            sync_fetch=_sync_fetch,
            async_fetch=_async_fetch,
        )

    def _bind_results(
        self, source: SourceInput, query: Query, items: Sequence[NormRef]
    ) -> SearchResults:
        client_ref = weakref.ref(self)
        fallback_kwargs = self._async_client._fallback_init_kwargs()

        def _sync_fetch_many(
            refs: Sequence[NormRef], concurrency: int | None
        ) -> list[Document]:
            live = client_ref()
            if live is not None and not live._closed:
                try:
                    return live.fetch_many(refs, concurrency=concurrency)
                except RuntimeError as exc:
                    if str(exc) != "Client is closed":
                        raise
            with Client(**fallback_kwargs) as temp:
                return temp.fetch_many(refs, concurrency=concurrency)

        async def _async_fetch_many(
            refs: Sequence[NormRef], concurrency: int | None
        ) -> list[Document]:
            async with AsyncClient(**fallback_kwargs) as temp:
                return await temp.fetch_many(refs, concurrency=concurrency)

        return SearchResults(
            source=source,
            query=query,
            items=tuple(items),
            _sync_fetch_many=_sync_fetch_many,
            _async_fetch_many=_async_fetch_many,
        )

    def sources(self) -> list[SourceInfo]:
        """Return lightweight metadata for all 30 registered legislation sources."""
        return registry_sources()

    def get(
        self,
        source: SourceInput,
        *,
        year: int | None = None,
        years: int | range | None = None,
        number: str | int | None = None,
        type: str | None = None,
        text: str | None = None,
        situation: str | None = None,
        strict_native: bool = False,
    ) -> Document:
        """Search *source*, pick the best matching norm, fetch and return its ``Document``."""
        return self._run_coro(
            lambda: self._async_client.get(
                source,
                year=year,
                years=years,
                number=number,
                type=type,
                text=text,
                situation=situation,
                strict_native=strict_native,
            )
        )

    def search(
        self,
        source: SourceInput,
        *,
        year: int | None = None,
        years: int | range | None = None,
        number: str | int | None = None,
        type: str | None = None,
        text: str | None = None,
        situation: str | None = None,
        limit: int | None = 20,
        strict_native: bool = False,
    ) -> SearchResults:
        """Search *source* and return typed ``SearchResults[NormRef]`` bound to this client."""
        code, query, raw_items = self._run_coro(
            lambda: self._async_client._search_raw(
                source,
                year=year,
                years=years,
                number=number,
                type=type,
                text=text,
                situation=situation,
                limit=limit,
                strict_native=strict_native,
            )
        )
        items = tuple(self._bind_ref(code, ref) for ref in raw_items)
        return self._bind_results(code, query, items)

    def fetch(self, ref: NormRef) -> Document:
        """Fetch and convert a typed ``NormRef`` using ``ref.source``."""
        return self._run_coro(lambda: self._async_client.fetch(ref))

    def fetch_ref(self, source: SourceInput, ref: DocRef | NormRef) -> Document:
        """Fetch and convert a single document reference, reusing cached scraper setup."""
        return self._run_coro(lambda: self._async_client.fetch_ref(source, ref))

    def fetch_many(
        self,
        refs: Sequence[NormRef],
        *,
        concurrency: int | None = None,
    ) -> list[Document]:
        """Concurrently fetch multiple ``NormRef`` objects preserving input order."""
        return self._run_coro(
            lambda: self._async_client.fetch_many(refs, concurrency=concurrency)
        )

    def list_refs(
        self,
        source: SourceInput,
        *,
        year: int | None = None,
        years: int | range | None = None,
        types: Sequence[str] | None = None,
    ) -> _BridgeStream[NormRef]:
        """Stream typed ``NormRef`` objects from *source* without downloading full texts."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Client is closed")
        effective_years = normalize_year_filter(year, years)
        spec = get_spec(source)
        _normalize_types(types)
        maxsize = max(16, self._async_client._effective_workers(spec) * 2)

        async def _bound_gen() -> AsyncIterator[NormRef]:
            async with aclosing(
                self._async_client._iter_list_refs(
                    source, years=effective_years, types=types
                )
            ) as refs:
                async for code, ref in refs:
                    yield self._bind_ref(code, ref)

        stream = _BridgeStream(
            self._loop_thread,
            lambda: aclosing(_bound_gen()),
            maxsize=maxsize,
            before_enter=self._ensure_async_entered,
        )
        return self._register_stream(stream)

    def search_refs(
        self,
        source: SourceInput,
        *,
        year: int | None = None,
        years: int | range | None = None,
        number: str | int | None = None,
        type: str | None = None,
        text: str | None = None,
        situation: str | None = None,
        limit: int | None = 20,
        strict_native: bool = False,
    ) -> _BridgeStream[NormRef]:
        """Stream typed ``NormRef`` objects matching a query (for large/unbounded searches)."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Client is closed")
        effective_years = normalize_year_filter(year, years)
        spec = get_spec(source)
        query = Query(
            years=effective_years,
            number=number,
            type=type,
            text=text,
            situation=situation,
            limit=limit,
        )
        if strict_native and not spec.capabilities.supports_query(query):
            raise UnsupportedQueryError(
                f"{spec.name} does not natively support {query!r} "
                f"(capabilities={spec.capabilities!r})"
            )
        maxsize = max(16, self._async_client._effective_workers(spec) * 2)

        async def _bound_gen() -> AsyncIterator[NormRef]:
            async with aclosing(
                self._async_client._iter_search_refs(
                    source,
                    years=effective_years,
                    number=query.number,
                    type=query.type,
                    text=query.text,
                    situation=query.situation,
                    limit=query.limit,
                    strict_native=strict_native,
                )
            ) as refs:
                async for code, ref in refs:
                    yield self._bind_ref(code, ref)

        stream = _BridgeStream(
            self._loop_thread,
            lambda: aclosing(_bound_gen()),
            maxsize=maxsize,
            before_enter=self._ensure_async_entered,
        )
        return self._register_stream(stream)

    def _open_scrape_stream(
        self,
        source: SourceInput,
        *,
        year: int | None = None,
        years: int | range | None = None,
        types: Sequence[str] | None = None,
        limit: int | None = None,
        store: DocumentSink | None = None,
        overwrite: bool = False,
        owns_client: bool = False,
    ) -> DocumentStream:
        with self._lock:
            if self._closed:
                raise RuntimeError("Client is closed")
        _validate_limit(limit)
        if isinstance(types, str):
            raise TypeError("types must be a sequence of strings, not a single str")
        effective_years = normalize_year_filter(year, years)
        spec = get_spec(source)
        maxsize = max(16, self._async_client._effective_workers(spec) * 2)
        on_close = self.close if owns_client else None
        stream = DocumentStream(
            self._loop_thread,
            lambda: self._async_client.scrape(
                source,
                years=effective_years,
                types=types,
                limit=limit,
                store=store,
                overwrite=overwrite,
            ),
            maxsize=maxsize,
            before_enter=self._ensure_async_entered,
            on_close=on_close,
        )
        registered = self._register_stream(stream)
        assert isinstance(registered, DocumentStream)
        return registered

    def scrape(
        self,
        source: SourceInput,
        *,
        year: int | None = None,
        years: int | range | None = None,
        types: Sequence[str] | None = None,
        limit: int | None = None,
        store: DocumentSink | None = None,
        overwrite: bool = False,
    ) -> DocumentStream:
        """Stream validated ``Document`` objects with backpressure and deterministic cleanup."""
        return self._open_scrape_stream(
            source,
            year=year,
            years=years,
            types=types,
            limit=limit,
            store=store,
            overwrite=overwrite,
            owns_client=False,
        )

    def run(
        self,
        source: SourceInput,
        *,
        year: int | None = None,
        years: int | range | None = None,
        types: Sequence[str] | None = None,
        limit: int | None = None,
        store: DocumentSink | None = None,
        overwrite: bool = False,
    ) -> RunResult:
        """Run a scrape to completion (persisting into *store* if provided) and return ``RunResult``."""
        return self._run_coro(
            lambda: self._async_client.run(
                source,
                year=year,
                years=years,
                types=types,
                limit=limit,
                store=store,
                overwrite=overwrite,
            )
        )


def get(
    source: SourceInput,
    *,
    year: int | None = None,
    years: int | range | None = None,
    number: str | int | None = None,
    type: str | None = None,
    text: str | None = None,
    situation: str | None = None,
    strict_native: bool = False,
    **client_kwargs: Any,
) -> Document:
    """Synchronously search *source*, fetch the best matching norm, and return its ``Document``."""
    with Client(**client_kwargs) as client:
        return client.get(
            source,
            year=year,
            years=years,
            number=number,
            type=type,
            text=text,
            situation=situation,
            strict_native=strict_native,
        )


def search(
    source: SourceInput,
    *,
    year: int | None = None,
    years: int | range | None = None,
    number: str | int | None = None,
    type: str | None = None,
    text: str | None = None,
    situation: str | None = None,
    limit: int | None = 20,
    strict_native: bool = False,
    **client_kwargs: Any,
) -> SearchResults:
    """Synchronously search *source* and return typed ``SearchResults[NormRef]``."""
    with Client(**client_kwargs) as client:
        return client.search(
            source,
            year=year,
            years=years,
            number=number,
            type=type,
            text=text,
            situation=situation,
            limit=limit,
            strict_native=strict_native,
        )


def scrape(
    source: SourceInput,
    *,
    year: int | None = None,
    years: int | range | None = None,
    types: Sequence[str] | None = None,
    limit: int | None = None,
    store: DocumentSink | None = None,
    overwrite: bool = False,
    **client_kwargs: Any,
) -> DocumentStream:
    """Synchronously stream validated ``Document`` objects from *source*."""
    # Validate eagerly so invalid args fail before allocating a Client or thread.
    _validate_limit(limit)
    if isinstance(types, str):
        raise TypeError("types must be a sequence of strings, not a single str")
    effective_years = normalize_year_filter(year, years)
    get_spec(source)
    client = Client(**client_kwargs)
    try:
        return client._open_scrape_stream(
            source,
            years=effective_years,
            types=types,
            limit=limit,
            store=store,
            overwrite=overwrite,
            owns_client=True,
        )
    except BaseException:
        client.close()
        raise
