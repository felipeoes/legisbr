"""Bounded listing → fetch → save/stream pipeline shared by every scraper."""

from __future__ import annotations

import asyncio
import bisect
import hashlib
import inspect
import itertools
import logging
import math
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any, ClassVar
from urllib.parse import urljoin, urlsplit

from legisbr.core.convert import (
    bytes_to_markdown,
    detect_extension,
    html_to_markdown,
    sniff_extension,
)
from legisbr.core.document import DocRef, Document, clean_title
from legisbr.core.http import HttpClient
from legisbr.core.images import DEFAULT_MAX_IMAGE_BYTES, ImageCache
from legisbr.core.ocr import OCR, usage_scope
from legisbr.core.pdf import PdfExecutor
from legisbr.core.query import (
    Query,
    SearchCapabilities,
    UnsupportedQueryError,
    match_type_entry,
    matches_query,
    normalize_search_text,
)
from legisbr.core.sink import DocumentSink, ErrorRecord, NullSink

logger = logging.getLogger(__name__)

_search_error_handler: ContextVar[
    Callable[[DocRef, Exception], Awaitable[None]] | None
] = ContextVar("_search_error_handler", default=None)

DEFAULT_VALID_SITUATION = "Não consta revogação expressa"
DEFAULT_INVALID_SITUATION = "Revogada"

_RUN_SCOPE_SEQ = itertools.count(1)


def _next_usage_scope(name: str, run_id: int) -> str:
    """Return a unique per-run OCR usage scope key so separate runs never collide."""
    return f"{name}:{run_id}:{next(_RUN_SCOPE_SEQ)}"


def _resume_digest(ref_url: str, ref_title: str) -> bytes:
    """Compact 16-byte blake2b resume key owned solely by ``BaseScraper``."""
    payload = ref_url.encode("utf-8") + b"\x00" + clean_title(ref_title).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=16).digest()


class LatencyHistogram:
    """Deterministic fixed log-bucket latency histogram (O(1) memory, zero RNG)."""

    BOUNDS: ClassVar[tuple[float, ...]] = (
        0.01,
        0.025,
        0.05,
        0.1,
        0.25,
        0.5,
        1.0,
        2.5,
        5.0,
        10.0,
        25.0,
        60.0,
        180.0,
        600.0,
        math.inf,
    )

    def __init__(self) -> None:
        self.counts: list[int] = [0] * len(self.BOUNDS)
        self.count: int = 0
        self.total: float = 0.0
        self.min_val: float | None = None
        self.max_val: float | None = None

    def observe(self, value: float) -> None:
        v = max(0.0, float(value))
        idx = bisect.bisect_left(self.BOUNDS, v)
        if idx >= len(self.counts):
            idx = len(self.counts) - 1
        self.counts[idx] += 1
        self.count += 1
        self.total += v
        if self.min_val is None or v < self.min_val:
            self.min_val = v
        if self.max_val is None or v > self.max_val:
            self.max_val = v

    def merge(self, other: LatencyHistogram) -> None:
        if other.count == 0:
            return
        for i, count in enumerate(other.counts):
            self.counts[i] += count
        self.count += other.count
        self.total += other.total
        if other.min_val is not None and (
            self.min_val is None or other.min_val < self.min_val
        ):
            self.min_val = other.min_val
        if other.max_val is not None and (
            self.max_val is None or other.max_val > self.max_val
        ):
            self.max_val = other.max_val

    def quantile(self, q: float) -> float | None:
        if self.count == 0:
            return None
        if q <= 0.0:
            return self.min_val
        if q >= 1.0:
            return self.max_val
        target = q * self.count
        cumulative = 0
        lower = 0.0
        for bound, bucket_count in zip(self.BOUNDS, self.counts, strict=True):
            if cumulative + bucket_count >= target and bucket_count > 0:
                upper = self.max_val if math.isinf(bound) else bound
                assert upper is not None
                low = max(lower, self.min_val if self.min_val is not None else 0.0)
                high = min(upper, self.max_val if self.max_val is not None else upper)
                if high <= low:
                    return low
                frac = (target - cumulative) / bucket_count
                return low + frac * (high - low)
            cumulative += bucket_count
            lower = bound
        return self.max_val


class _StreamDone:
    __slots__ = ()


_STREAM_DONE = _StreamDone()


class _StreamError:
    __slots__ = ("exc",)

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


@dataclass
class RunResult:
    docs: int = 0
    errors: int = 0
    skipped: int = 0
    listed: int = 0
    seconds: float = 0.0
    listing_seconds: float = 0.0
    fetch_histogram: LatencyHistogram = field(
        default_factory=LatencyHistogram, repr=False
    )

    def stats(self) -> dict:
        """Performance summary stored with the run (see `legisbr stats`)."""
        p50 = self.fetch_histogram.quantile(0.5)
        p95 = self.fetch_histogram.quantile(0.95)
        pmax = self.fetch_histogram.max_val
        return {
            "seconds": round(self.seconds, 1),
            "listing_seconds": round(self.listing_seconds, 1),
            "listed": self.listed,
            "docs": self.docs,
            "errors": self.errors,
            "skipped": self.skipped,
            "docs_per_minute": round(self.docs * 60 / self.seconds, 1)
            if self.seconds
            else 0.0,
            "fetch_p50": round(p50, 2) if p50 is not None else None,
            "fetch_p95": round(p95, 2) if p95 is not None else None,
            "fetch_max": round(pmax, 2) if pmax is not None else None,
        }


class BaseScraper:
    name: ClassVar[str]
    base_url: ClassVar[str]
    types: ClassVar[dict | list] = {}
    situations: ClassVar[dict | list] = {}
    yearless: ClassVar[bool] = False
    parallel_types: ClassVar[bool] = False
    capabilities: ClassVar[SearchCapabilities] = SearchCapabilities()

    def __init__(
        self,
        *,
        store: DocumentSink | None = None,
        http: HttpClient,
        years: range,
        ocr: OCR | None = None,
        workers: int = 16,
        overwrite: bool = False,
        image_cache: ImageCache | None = None,
        on_error: Callable[[ErrorRecord], Awaitable[None] | None] | None = None,
        pdf_executor: PdfExecutor = "auto",
        pdf_workers: int | None = None,
    ) -> None:
        if workers < 1:
            raise ValueError("workers must be positive")
        self.store: DocumentSink = (
            store if store is not None else NullSink(on_error=on_error)
        )
        self.http, self.ocr = (http, ocr)
        self.image_cache = (
            image_cache
            if image_cache is not None
            else getattr(http, "image_cache", None) or ImageCache()
        )
        self.years, self.workers, self.overwrite = (years, workers, overwrite)
        self.pdf_executor: PdfExecutor = pdf_executor
        self.pdf_workers = pdf_workers
        self._stack = AsyncExitStack()
        self._run_id: int | None = None
        self._result = RunResult()

    async def __aenter__(self) -> BaseScraper:
        try:
            self._stack.push_async_callback(self.http.close)
            await self._stack.enter_async_context(self.store)
            return self
        except BaseException:
            await self._stack.aclose()
            raise

    async def __aexit__(self, *exc: Any) -> None:
        await self._stack.aclose()

    async def setup(self) -> None:
        pass

    async def _list_types_parallel(
        self,
        year: int | None,
        type_items: Sequence[tuple[str, Any]],
    ) -> AsyncIterator[DocRef]:
        """Run ``list_type`` concurrently across types into a bounded queue (PEP 789-safe)."""
        queue: asyncio.Queue[DocRef | _StreamDone | _StreamError] = asyncio.Queue(
            maxsize=max(64, self.workers * 4)
        )
        closing = False

        def _drain() -> None:
            while True:
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    return

        async def _run_type(name: str, value: Any) -> None:
            sent_error = False
            try:
                try:
                    async with aclosing(self.list_type(year, name, value)) as refs:
                        async for ref in refs:
                            await queue.put(ref)
                except Exception as exc:
                    error_ref: DocRef = {"year": year, "type": name}
                    search_handler = _search_error_handler.get()
                    if search_handler is not None:
                        await search_handler(error_ref, exc)
                    else:
                        await self.error(error_ref, exc)
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                if not closing:
                    sent_error = True
                    await queue.put(_StreamError(exc))
            finally:
                if not closing and not sent_error:
                    await queue.put(_STREAM_DONE)

        tasks = [
            asyncio.create_task(_run_type(name, value)) for name, value in type_items
        ]
        try:
            remaining = len(tasks)
            while remaining > 0:
                item = await queue.get()
                if isinstance(item, _StreamDone):
                    remaining -= 1
                    continue
                if isinstance(item, _StreamError):
                    raise item.exc
                yield item
        finally:
            closing = True
            for task in tasks:
                if not task.done():
                    task.cancel()
            _drain()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            _drain()

    async def list_documents(self, year: int | None) -> AsyncIterator[DocRef]:
        """List each type separately so one failing type doesn't stop the others."""
        if not self.types:
            return
        type_items = list(self.types.items())
        if self.parallel_types and len(type_items) > 1:
            async with aclosing(self._list_types_parallel(year, type_items)) as refs:
                async for ref in refs:
                    yield ref
            return
        for name, value in type_items:
            try:
                async with aclosing(self.list_type(year, name, value)) as refs:
                    async for ref in refs:
                        yield ref
            except Exception as exc:
                error_ref: DocRef = {"year": year, "type": name}
                search_handler = _search_error_handler.get()
                if search_handler is not None:
                    await search_handler(error_ref, exc)
                else:
                    await self.error(error_ref, exc)

    async def list_type(
        self, year: int | None, name: str, value: Any
    ) -> AsyncIterator[DocRef]:
        raise NotImplementedError
        yield

    async def fetch(self, ref: DocRef) -> Document | None:
        """None is recorded as an error; skip unwanted refs while listing instead."""
        raise NotImplementedError

    async def _report_search_error(
        self,
        ref: DocRef,
        exc: Exception,
        on_error: Callable[[DocRef, Exception], Awaitable[None] | None] | None,
    ) -> None:
        """Route on-demand search errors to *on_error* or logger without touching ``self.store``."""
        if on_error is not None:
            outcome = on_error(ref, exc)
            if inspect.isawaitable(outcome):
                await outcome
            return
        logger.warning(f"{self.name}: search failed for {ref}: {exc}")

    async def search_refs(
        self,
        query: Query,
        *,
        strict_native: bool = False,
        on_error: Callable[[DocRef, Exception], Awaitable[None] | None] | None = None,
    ) -> AsyncIterator[DocRef]:
        """Stream refs matching *query* with early exit on ``query.limit``."""
        if strict_native and not self.capabilities.supports_query(query):
            raise UnsupportedQueryError(
                f"{self.name} does not natively support {query!r} "
                f"(capabilities={self.capabilities!r})"
            )
        if query.limit == 0:
            return
        years: list[int | None] = (
            [None] if self.yearless else list(query.year_range(self.years))
        )
        uses_list_type = (
            type(self).list_documents is BaseScraper.list_documents
            and isinstance(self.types, dict)
            and bool(self.types)
        )
        selected_types: list[tuple[str, Any]] | None = None
        if uses_list_type:
            if query.type is not None and self.capabilities.native_type:
                matched = match_type_entry(self.types, query.type)
                if matched is None:
                    return
                selected_types = [matched]
            else:
                selected_types = list(self.types.items())

        async def _on_search_error(err_ref: DocRef, exc: Exception) -> None:
            await self._report_search_error(err_ref, exc, on_error)

        yielded = 0
        token: Token[Callable[[DocRef, Exception], Awaitable[None]] | None] | None = (
            None
        )
        try:
            for year in years:
                if selected_types is not None:
                    for type_name, type_value in selected_types:
                        try:
                            token = _search_error_handler.set(_on_search_error)
                            async with aclosing(
                                self.list_type(year, type_name, type_value)
                            ) as refs:
                                async for raw_ref in refs:
                                    _search_error_handler.reset(token)
                                    token = None
                                    ref = dict(raw_ref)
                                    if year is not None:
                                        ref.setdefault("year", year)
                                    if isinstance(ref.get("title"), str):
                                        ref["title"] = clean_title(ref["title"])
                                    if matches_query(ref, query):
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
                                {"year": year, "type": type_name}, exc, on_error
                            )
                        finally:
                            if token is not None:
                                _search_error_handler.reset(token)
                                token = None
                else:
                    try:
                        token = _search_error_handler.set(_on_search_error)
                        async with aclosing(self.list_documents(year)) as refs:
                            async for raw_ref in refs:
                                _search_error_handler.reset(token)
                                token = None
                                ref = dict(raw_ref)
                                if year is not None:
                                    ref.setdefault("year", year)
                                if isinstance(ref.get("title"), str):
                                    ref["title"] = clean_title(ref["title"])
                                if matches_query(ref, query):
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
                        await self._report_search_error({"year": year}, exc, on_error)
                    finally:
                        if token is not None:
                            _search_error_handler.reset(token)
                            token = None
        finally:
            if token is not None:
                _search_error_handler.reset(token)

    async def error(self, ref: DocRef, exc: Exception) -> None:
        self._result.errors += 1
        message = str(exc) or type(exc).__name__
        if exc.__cause__ is not None:
            cause_msg = str(exc.__cause__) or type(exc.__cause__).__name__
            message += f" (caused by {type(exc.__cause__).__name__}: {cause_msg})"
        record = ErrorRecord(
            message=message,
            run_id=self._run_id,
            year=ref.get("year"),
            type=str(ref.get("type", "") or ""),
            situation=str(ref.get("situation", "") or ""),
            title=str(ref.get("title", "") or ""),
            url=str(ref.get("document_url", "") or ""),
        )
        await self.store.record_error(record)
        if not (isinstance(self.store, NullSink) and self.store.on_error is None):
            logger.error(f"{self.name}: {ref.get('title', 'listing')}: {message}")

    async def _load_existing_keys(self) -> set[bytes]:
        if self.overwrite:
            return set()
        keys: set[bytes] = set()
        async for ref_url, ref_title in self.store.iter_keys():
            keys.add(_resume_digest(ref_url, ref_title))
        return keys

    def _run_stats(self) -> dict[str, Any]:
        return {
            **self._result.stats(),
            "years": f"{self.years.start}-{self.years.stop - 1}",
            "workers": self.workers,
            "http": dict(self.http.stats),
        }

    async def run(self, *, types: Sequence[str] | None = None) -> RunResult:
        if isinstance(types, str):
            raise TypeError("types must be a sequence of strings, not a single str")
        self._result = RunResult()
        started = time.perf_counter()
        self._run_id = await self.store.start_run(self.name)
        scope = _next_usage_scope(self.name, self._run_id)
        token = usage_scope.set(scope)
        try:
            await self.setup()
            # Overwrite re-scrapes everything; each save replaces the old row.
            await self._scrape(await self._load_existing_keys(), types=types)
        except Exception as exc:
            await self.error({}, exc)
        finally:
            self._result.seconds = time.perf_counter() - started
            try:
                await self.store.finish_run(
                    self._run_id,
                    self._result.docs,
                    self._result.errors,
                    self.ocr.usage_for(scope) if self.ocr else {},
                    self._run_stats(),
                )
            finally:
                usage_scope.reset(token)
        return self._result

    @asynccontextmanager
    async def stream(
        self,
        *,
        types: Sequence[str] | None = None,
        limit: int | None = None,
        drop_raw: bool = False,
        run_setup: bool = True,
    ) -> AsyncIterator[AsyncIterator[Document]]:
        """PEP 789-safe bounded async streaming pipeline with deterministic cleanup."""
        if isinstance(types, str):
            raise TypeError("types must be a sequence of strings, not a single str")
        if limit is not None and (isinstance(limit, bool) or limit < 0):
            raise ValueError("limit must be non-negative or None")
        self._result = RunResult()
        started = time.perf_counter()
        self._run_id = await self.store.start_run(self.name)
        scope = _next_usage_scope(self.name, self._run_id)
        token = usage_scope.set(scope)
        bg_task: asyncio.Task[None] | None = None
        closing = False
        effective_workers = (
            min(self.workers, max(1, limit))
            if limit is not None and limit > 0
            else self.workers
        )
        output: asyncio.Queue[
            tuple[DocRef, Document, str, str, float] | _StreamDone | _StreamError
        ] = asyncio.Queue(maxsize=max(1, effective_workers * 2))

        def _drain_output() -> None:
            while True:
                try:
                    output.get_nowait()
                except asyncio.QueueEmpty:
                    return

        try:
            keys: set[bytes] = set()

            async def _background() -> None:
                try:
                    if limit == 0:
                        if not closing:
                            await output.put(_STREAM_DONE)
                        return
                    if run_setup:
                        await self.setup()
                    if not self.overwrite:
                        async for ref_url, ref_title in self.store.iter_keys():
                            keys.add(_resume_digest(ref_url, ref_title))
                    await self._scrape(
                        keys,
                        types=types,
                        output=output,
                        workers=effective_workers,
                    )
                    if not closing:
                        await output.put(_STREAM_DONE)
                except asyncio.CancelledError:
                    raise
                except BaseException as exc:
                    if not closing:
                        await output.put(_StreamError(exc))

            bg_task = asyncio.create_task(_background())
            save_to_store = type(self.store).save is not NullSink.save

            async def _iter_docs() -> AsyncIterator[Document]:
                yielded = 0
                while True:
                    item = await output.get()
                    if isinstance(item, _StreamDone):
                        return
                    if isinstance(item, _StreamError):
                        raise item.exc
                    ref, doc, ref_url, ref_title, elapsed = item
                    if save_to_store:
                        try:
                            await self.store.save(
                                doc, ref_url=ref_url, ref_title=ref_title
                            )
                        except Exception as exc:
                            await self.error(ref, exc)
                            continue
                    if drop_raw:
                        doc = doc.model_copy(update={"raw": None})
                    self._result.docs += 1
                    self._result.fetch_histogram.observe(elapsed)
                    yield doc
                    yielded += 1
                    if limit is not None and yielded >= limit:
                        return

            yield _iter_docs()
        finally:
            closing = True
            _drain_output()
            try:
                if bg_task is not None:
                    if not bg_task.done():
                        bg_task.cancel()
                    try:
                        await bg_task
                    except asyncio.CancelledError:
                        pass
            finally:
                _drain_output()
                self._result.seconds = time.perf_counter() - started
                try:
                    await self.store.finish_run(
                        self._run_id,
                        self._result.docs,
                        self._result.errors,
                        self.ocr.usage_for(scope) if self.ocr else {},
                        self._run_stats(),
                    )
                finally:
                    usage_scope.reset(token)

    async def _iter_year_refs(
        self, year: int | None, types: Sequence[str] | None
    ) -> AsyncIterator[DocRef]:
        if types is None:
            async with aclosing(self.list_documents(year)) as refs:
                async for ref in refs:
                    yield ref
            return
        wanted = {normalize_search_text(t) for t in types}
        if not wanted:
            return
        uses_list_type = (
            type(self).list_documents is BaseScraper.list_documents
            and isinstance(self.types, dict)
            and bool(self.types)
        )
        if uses_list_type:
            selected = [
                (name, value)
                for name, value in self.types.items()
                if normalize_search_text(name) in wanted
            ]
            if self.parallel_types and len(selected) > 1:
                async with aclosing(self._list_types_parallel(year, selected)) as refs:
                    async for ref in refs:
                        yield ref
                return
            for name, value in selected:
                try:
                    async with aclosing(self.list_type(year, name, value)) as refs:
                        async for ref in refs:
                            yield ref
                except Exception as exc:
                    error_ref: DocRef = {"year": year, "type": name}
                    search_handler = _search_error_handler.get()
                    if search_handler is not None:
                        await search_handler(error_ref, exc)
                    else:
                        await self.error(error_ref, exc)
            return
        async with aclosing(self.list_documents(year)) as refs:
            async for ref in refs:
                if normalize_search_text(str(ref.get("type") or "")) in wanted:
                    yield ref

    async def _scrape(
        self,
        keys: set[bytes],
        *,
        types: Sequence[str] | None = None,
        output: asyncio.Queue[
            tuple[DocRef, Document, str, str, float] | _StreamDone | _StreamError
        ]
        | None = None,
        workers: int | None = None,
    ) -> None:
        worker_count = self.workers if workers is None else workers
        queue_maxsize = (
            max(256, worker_count * 8) if worker_count > 4 else worker_count * 2
        )
        queue: asyncio.Queue[tuple[DocRef, bytes] | None] = asyncio.Queue(
            maxsize=queue_maxsize
        )
        pending: set[bytes] = set()
        started = time.perf_counter()

        async def produce() -> None:
            put_wait = 0.0
            # One queue for all years, so workers never wait at a year boundary.
            for year in [None] if self.yearless else self.years:
                try:
                    async with aclosing(self._iter_year_refs(year, types)) as refs:
                        async for ref in refs:
                            ref = dict(ref)
                            ref.setdefault("year", year)
                            if ref["year"] is None:
                                await self.error(
                                    ref, ValueError("Listing row has no year")
                                )
                                continue
                            if self.yearless and ref["year"] not in self.years:
                                continue
                            raw_title = ref.get("title")
                            if not isinstance(raw_title, str) or not clean_title(
                                raw_title
                            ):
                                await self.error(
                                    ref, ValueError("Listing row has no title")
                                )
                                continue
                            raw_url = ref.get("document_url")
                            if not isinstance(raw_url, str) or not raw_url.strip():
                                await self.error(
                                    ref, ValueError("Listing row has no document_url")
                                )
                                continue
                            ref["title"] = clean_title(raw_title)
                            ref["document_url"] = raw_url.strip()
                            digest = _resume_digest(ref["document_url"], ref["title"])
                            if digest in keys or digest in pending:
                                self._result.skipped += 1
                                continue
                            pending.add(digest)
                            self._result.listed += 1
                            put_started = time.perf_counter()
                            await queue.put((ref, digest))
                            put_wait += time.perf_counter() - put_started
                except Exception as exc:
                    await self.error({"year": year}, exc)
            self._result.listing_seconds = max(
                0.0, time.perf_counter() - started - put_wait
            )
            for _ in range(worker_count):
                await queue.put(None)

        async def consume() -> None:
            while (item := (await queue.get())) is not None:
                ref, digest = item
                ref_url, ref_title = ref["document_url"], ref["title"]
                fetch_started = time.perf_counter()
                try:
                    doc = await self.fetch(dict(ref))
                    if doc is None:
                        raise ValueError("Fetch produced no document")
                    elapsed = time.perf_counter() - fetch_started
                    if output is not None:
                        await output.put((ref, doc, ref_url, ref_title, elapsed))
                        keys.add(digest)
                    else:
                        await self.store.save(doc, ref_url=ref_url, ref_title=ref_title)
                        self._result.docs += 1
                        self._result.fetch_histogram.observe(elapsed)
                        keys.add(digest)
                        del doc
                except Exception as exc:
                    await self.error(ref, exc)
                finally:
                    pending.discard(digest)
                    queue.task_done()

        async with asyncio.TaskGroup() as group:
            group.create_task(produce())
            for _ in range(worker_count):
                group.create_task(consume())

    async def paginate(
        self,
        fetch_page: Callable[[int], Awaitable[list[DocRef]]],
        total_pages: int,
        start: int = 1,
    ) -> AsyncIterator[DocRef]:
        """Fetch pages via a semaphore-bounded sliding window; failed pages are recorded and skipped."""
        if total_pages < start:
            return
        sem = asyncio.Semaphore(self.workers)
        window = self.workers * 2
        next_page = start
        pending: deque[tuple[int, asyncio.Task[list[DocRef]]]] = deque()

        async def _run_page(page: int) -> list[DocRef]:
            async with sem:
                return await fetch_page(page)

        def _fill_window() -> None:
            nonlocal next_page
            while next_page <= total_pages and len(pending) < window:
                page = next_page
                next_page += 1
                pending.append((page, asyncio.create_task(_run_page(page))))

        try:
            _fill_window()
            while pending:
                page, task = pending[0]
                try:
                    refs = await task
                except Exception as exc:
                    pending.popleft()
                    error_ref = {"title": f"listing page {page}"}
                    search_handler = _search_error_handler.get()
                    if search_handler is not None:
                        await search_handler(error_ref, exc)
                    else:
                        await self.error(error_ref, exc)
                    _fill_window()
                    continue
                pending.popleft()
                for ref in refs:
                    yield ref
                _fill_window()
        finally:
            remaining = [task for _, task in pending]
            for task in remaining:
                if not task.done():
                    task.cancel()
            if remaining:
                await asyncio.gather(*remaining, return_exceptions=True)

    async def download(self, url: str) -> tuple[str, bytes, str]:
        response = await self.http.request(url)
        final_url = response.url or url
        sniffed = sniff_extension(response.content)
        declared = detect_extension(response.content_type, response.filename)
        if (
            declared == ".pdf"
            or urlsplit(url).path.lower().endswith(".pdf")
            or urlsplit(final_url).path.lower().endswith(".pdf")
        ) and sniffed != ".pdf":
            raise ValueError(f"Expected PDF from {final_url}")
        ext = sniffed or declared
        markdown = await bytes_to_markdown(
            response.content,
            response._get_header("content-type") or response.content_type,
            final_url,
            self.http,
            self.ocr,
            pdf_executor=self.pdf_executor,
            pdf_workers=self.pdf_workers,
        )
        return (markdown, response.content, ext)

    async def markdown(self, *, html: str, base_url: str | None = None) -> str:
        async def fetch_image(url: str) -> bytes:
            return (
                await self.http.request(url, max_bytes=DEFAULT_MAX_IMAGE_BYTES)
            ).content

        return await html_to_markdown(
            html, base_url or self.base_url, fetch_image, cache=self.image_cache
        )

    async def fetch_pdf(self, ref: DocRef) -> Document:
        url = urljoin(self.base_url, ref.get("_pdf_link") or ref["document_url"])
        markdown, raw, ext = await self.download(url)
        cleaned_ref = {k: v for k, v in ref.items() if not k.startswith("_")}
        return Document(
            **{
                **cleaned_ref,
                "document_url": url,
                "text_markdown": markdown,
                "raw": raw,
                "raw_ext": ext,
            }
        )

    async def fetch_html(
        self, ref: DocRef, html: str, url: str, raw: bytes, raw_ext: str = ".html"
    ) -> Document:
        """Build a Document from page HTML and raw HTTP body bytes."""
        cleaned_ref = {k: v for k, v in ref.items() if not k.startswith("_")}
        return Document(
            **{
                **cleaned_ref,
                "document_url": url,
                "text_markdown": await self.markdown(html=html, base_url=url),
                "raw": raw,
                "raw_ext": raw_ext,
            }
        )
