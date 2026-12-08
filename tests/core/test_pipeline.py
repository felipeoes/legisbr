from __future__ import annotations
import asyncio
from unittest.mock import AsyncMock

from test_store import document

from legisbr.core.http import HttpClient, HttpError
from legisbr.core.scraper import BaseScraper
from legisbr.core.store import Store


class Scraper(BaseScraper):
    name = "TEST"
    base_url = "https://example.org"
    active = 0
    peak = 0

    async def list_documents(self, year):
        if year == 2023:
            raise HttpError(self.base_url, 500, "listing failed")
        for i in range(30):
            yield {"year": year, "document_url": f"listing/{i}", "title": str(i)}

    async def fetch(self, ref):
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0)
        self.active -= 1
        return document(title=ref["title"], year=1989)


async def test_bounded_workers_year_isolation_and_global_resume():
    async with Store(":memory:") as store:
        scraper = Scraper(
            store=store, http=HttpClient(), years=range(2023, 2025), workers=3
        )
        result = await scraper.run()
        assert result.docs == 30 and result.errors == 1
        assert scraper.peak <= 3
        assert len(await store.keys(1989)) == 30
        scraper.fetch = AsyncMock(side_effect=AssertionError("already saved"))
        result = await scraper.run()
        assert result.docs == 0 and result.skipped == 30 and result.errors == 1
        scraper.fetch.assert_not_called()


async def test_cleanup_attempts_every_resource():
    http = HttpClient()
    http.close = AsyncMock(side_effect=RuntimeError("close failed"))
    store = Store(":memory:")
    scraper = Scraper(store=store, http=http, years=range(2024, 2025))
    import pytest

    with pytest.raises(RuntimeError, match="close failed"):
        async with scraper:
            pass
    assert store._connection is None


class TypedScraper(BaseScraper):
    name = "TYPED"
    base_url = "https://example.org"
    types = {"Lei": "lei", "Decreto": "decreto"}

    async def list_type(self, year, name, value):
        if name == "Lei":
            raise HttpError(self.base_url, 500, "type failed")
        yield {"year": year, "type": name, "document_url": value, "title": name}

    async def fetch(self, ref):
        return document(title=ref["title"], year=ref["year"])


async def test_failed_type_does_not_stop_later_types():
    async with Store(":memory:") as store:
        scraper = TypedScraper(store=store, http=HttpClient(), years=range(2024, 2025))
        result = await scraper.run()
        assert result.docs == 1 and result.errors == 1
        assert (
            store.connection.execute("SELECT type FROM errors").fetchone()[0] == "Lei"
        )


async def test_failed_page_is_recorded_and_later_pages_still_listed():
    async with Store(":memory:") as store:
        scraper = Scraper(
            store=store, http=HttpClient(), years=range(2024, 2025), workers=2
        )

        async def page(number):
            if number == 1:
                raise HttpError("page", 503, "failed")
            return [{"document_url": f"page/{number}", "title": str(number)}]

        refs = [ref async for ref in scraper.paginate(page, 3)]
        assert [ref["title"] for ref in refs] == ["2", "3"]
        assert (
            store.connection.execute("SELECT count(*) FROM errors").fetchone()[0] == 1
        )


async def test_paginate_sliding_window_does_not_block_on_slow_page_1():
    async with Store(":memory:") as store:
        scraper = Scraper(
            store=store, http=HttpClient(), years=range(2024, 2025), workers=2
        )
        release_page_1 = asyncio.Event()
        page_3_started = asyncio.Event()
        active = peak = 0

        async def fetch_page(number: int):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                if number == 1:
                    # Must not deadlock: page 3 (workers + 1) must start while page 1 is blocked!
                    await asyncio.wait_for(release_page_1.wait(), timeout=2.0)
                elif number == 3:
                    page_3_started.set()
                    release_page_1.set()
                else:
                    await asyncio.sleep(0.005)
                return [{"document_url": f"page/{number}", "title": str(number)}]
            finally:
                active -= 1

        refs = await asyncio.wait_for(
            _collect_async(scraper.paginate(fetch_page, 5)), 3.0
        )
        assert page_3_started.is_set()
        assert peak == 2
        assert [ref["title"] for ref in refs] == ["1", "2", "3", "4", "5"]

        # Empty page range yields nothing.
        assert [ref async for ref in scraper.paginate(fetch_page, 0)] == []


async def _collect_async(ait):
    return [item async for item in ait]


async def test_paginate_early_stop_cancels_in_flight_tasks_cleanly():
    async with Store(":memory:") as store:
        scraper = Scraper(
            store=store, http=HttpClient(), years=range(2024, 2025), workers=2
        )
        page_2_cancelled = asyncio.Event()
        page_2_started = asyncio.Event()

        async def fetch_page(number: int):
            if number == 1:
                await asyncio.wait_for(page_2_started.wait(), timeout=2.0)
                return [{"document_url": "page/1", "title": "1"}]
            if number == 2:
                page_2_started.set()
                try:
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    page_2_cancelled.set()
                    raise
            if number == 3:
                raise RuntimeError("page 3 failed before break")
            return [{"document_url": f"page/{number}", "title": str(number)}]

        before_tasks = set(asyncio.all_tasks())
        got = []
        gen = scraper.paginate(fetch_page, 6)
        try:
            async for ref in gen:
                got.append(ref["title"])
                break
        finally:
            await gen.aclose()

        assert got == ["1"]
        assert page_2_cancelled.is_set()
        assert not (set(asyncio.all_tasks()) - before_tasks)


async def test_overwrite_rescrapes_without_deleting_rows():
    async with Store(":memory:") as store:
        scraper = Scraper(store=store, http=HttpClient(), years=range(2024, 2025))

        async def fetch(ref):
            return document(title=ref["title"], year=2024)

        scraper.fetch = fetch
        await scraper.run()
        scraper.overwrite = True
        scraper.fetch = AsyncMock(side_effect=RuntimeError("site down"))
        result = await scraper.run()
        assert scraper.fetch.await_count == 30 and result.errors == 30
        assert len(await store.keys()) == 30


async def test_workers_move_to_next_year_while_one_document_is_slow():
    released = asyncio.Event()

    class SlowScraper(Scraper):
        async def list_documents(self, year):
            yield {"year": year, "document_url": f"doc/{year}", "title": str(year)}

        async def fetch(self, ref):
            if ref["year"] == 2023:
                await released.wait()
            released.set()
            return document(title=ref["title"], year=ref["year"])

    async with Store(":memory:") as store:
        scraper = SlowScraper(
            store=store, http=HttpClient(), years=range(2023, 2025), workers=2
        )
        result = await asyncio.wait_for(scraper.run(), 2)
        assert result.docs == 2


async def test_yearless_row_without_year_is_an_error():
    class YearlessScraper(Scraper):
        yearless = True

        async def list_documents(self, year):
            yield {"year": None, "document_url": "doc/none", "title": "no year"}
            yield {"year": 2024, "document_url": "doc/2024", "title": "2024"}

    async with Store(":memory:") as store:
        scraper = YearlessScraper(
            store=store, http=HttpClient(), years=range(2024, 2025)
        )
        result = await scraper.run()
        assert result.docs == 1 and result.errors == 1


async def test_listing_titles_are_whitespace_normalized_for_keys_and_documents():
    class SpacedScraper(Scraper):
        async def list_documents(self, year):
            yield {
                "year": year,
                "document_url": "doc/1",
                "title": "LEI N.º\n  15.215,\xa0\xa0 DE 05.09.12",
            }

        async def fetch(self, ref):
            return document(title=ref["title"], year=ref["year"])

    async with Store(":memory:") as store:
        scraper = SpacedScraper(store=store, http=HttpClient(), years=range(2024, 2025))
        assert (await scraper.run()).docs == 1
        assert await store.keys() == {("doc/1", "LEI N.º 15.215, DE 05.09.12")}


async def test_recorded_error_keeps_the_chained_cause():
    class CauseScraper(Scraper):
        async def list_documents(self, year):
            yield {"year": year, "document_url": "doc/1", "title": "1"}

        async def fetch(self, ref):
            try:
                raise TimeoutError("model timed out")
            except TimeoutError as exc:
                raise ValueError("PDF OCR failed") from exc

    async with Store(":memory:") as store:
        await CauseScraper(
            store=store, http=HttpClient(), years=range(2024, 2025)
        ).run()
        (message,) = store.connection.execute("SELECT message FROM errors").fetchone()
        assert message == "PDF OCR failed (caused by TimeoutError: model timed out)"


async def test_run_records_performance_stats():
    import json

    class Flaky(Scraper):
        async def fetch(self, ref):
            if ref["title"] == "0":
                raise ValueError("broken")
            return await super().fetch(ref)

    async with Store(":memory:") as store:
        scraper = Flaky(
            store=store, http=HttpClient(), years=range(2024, 2025), workers=3
        )
        result = await scraper.run()
        (raw,) = store.connection.execute("SELECT stats FROM runs").fetchone()
    stats = json.loads(raw)
    assert result.listed == 30 and stats["listed"] == 30
    assert (stats["docs"], stats["errors"], stats["workers"]) == (29, 1, 3)
    assert 0 <= stats["listing_seconds"] <= stats["seconds"]
    assert stats["fetch_p50"] <= stats["fetch_p95"] <= stats["fetch_max"]
    assert stats["http"] == {"requests": 0, "retries": 0, "bytes": 0}


async def test_stream_early_break_with_full_queue_does_not_deadlock():
    from legisbr.core.ocr import usage_scope

    class FloodScraper(BaseScraper):
        name = "FLOOD"
        base_url = "https://example.org"

        async def list_documents(self, year):
            for i in range(50):
                yield {"year": year, "document_url": f"doc/{i}", "title": f"Lei {i}"}

        async def fetch(self, ref):
            return document(title=ref["title"], year=ref["year"])

    scraper = FloodScraper(http=HttpClient(), years=range(2024, 2025), workers=2)
    assert usage_scope.get() == "global"

    async def _run():
        async with scraper.stream() as docs:
            # Let background tasks completely fill `output` (maxsize=4) and block on put().
            await asyncio.sleep(0.05)
            first = await anext(docs)
            assert first.title.startswith("Lei ")
            # Break immediately while output is still full / workers blocked on output.put().

    await asyncio.wait_for(_run(), timeout=2.0)
    assert usage_scope.get() == "global"


async def test_stream_always_resets_usage_scope_and_finishes_run_on_bg_exception():
    from legisbr.core.ocr import usage_scope
    from legisbr.core.sink import NullSink

    finished: list[int] = []

    class TrackingSink(NullSink):
        async def finish_run(self, run_id, docs, errors, usage, stats=None):
            finished.append(run_id)

    class BoomScraper(BaseScraper):
        name = "BOOM"
        base_url = "https://example.org"

        async def setup(self):
            raise RuntimeError("boom in background")

        async def list_documents(self, year):
            if False:
                yield {}

    import pytest

    scraper = BoomScraper(
        store=TrackingSink(), http=HttpClient(), years=range(2024, 2025), workers=1
    )
    assert usage_scope.get() == "global"
    with pytest.raises(RuntimeError, match="boom in background"):
        async with scraper.stream() as docs:
            async for _ in docs:
                pass
    assert finished == [0]
    assert usage_scope.get() == "global"

    # Even if the consumer raises a different exception after bg_task failed,
    # finish_run and usage_scope.reset must still execute.
    finished.clear()
    with pytest.raises(KeyError):
        async with scraper.stream() as docs:
            await asyncio.sleep(0.02)
            raise KeyError("consumer error")
    assert finished == [0]
    assert usage_scope.get() == "global"


async def test_stream_limit_bounds_effective_workers():
    active = 0
    peak = 0

    class ManyWorkersScraper(BaseScraper):
        name = "MANY"
        base_url = "https://example.org"

        async def list_documents(self, year):
            for i in range(20):
                yield {"year": year, "document_url": f"doc/{i}", "title": f"Lei {i}"}

        async def fetch(self, ref):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1
            return document(title=ref["title"], year=ref["year"])

    scraper = ManyWorkersScraper(http=HttpClient(), years=range(2024, 2025), workers=20)
    async with scraper.stream(limit=1) as docs:
        got = [d async for d in docs]
    assert len(got) == 1
    assert peak == 1


async def test_fetch_pdf_and_fetch_html_strip_underscore_keys():
    from legisbr.core.http import Response

    http = HttpClient()
    http.request = AsyncMock(
        return_value=Response(
            "https://example.org/a.html",
            200,
            {"content-type": "text/html; charset=utf-8"},
            b"<html><body><h1>Lei 1</h1><p>"
            + b"Art. 1o Texto oficial valido da norma. " * 4
            + b"</p></body></html>",
        )
    )
    scraper = Scraper(http=http, years=range(2024, 2025))
    ref = {
        "year": 2024,
        "title": "Lei 1",
        "type": "Lei",
        "situation": "Vigente",
        "document_url": "https://example.org/detail/1",
        "_pdf_link": "https://example.org/a.html",
        "_html_link": "https://example.org/h.html",
        "custom_field": "kept",
    }
    doc_pdf = await scraper.fetch_pdf(ref)
    assert not hasattr(doc_pdf, "_pdf_link")
    assert not hasattr(doc_pdf, "_html_link")
    assert doc_pdf.model_extra == {"custom_field": "kept"}

    doc_html = await scraper.fetch_html(
        ref,
        "<h1>Lei 1</h1><p>" + "Art. 1º Texto oficial válido da norma. " * 4 + "</p>",
        "https://example.org/h.html",
        b"<html></html>",
    )
    assert not hasattr(doc_html, "_pdf_link")
    assert not hasattr(doc_html, "_html_link")
    assert doc_html.model_extra == {"custom_field": "kept"}


async def test_search_refs_non_native_type_scans_all_types_and_cancels_paginate_on_limit():
    from legisbr.core.query import Query, SearchCapabilities

    page_2_cancelled = asyncio.Event()
    page_2_started = asyncio.Event()

    class BucketTypedScraper(BaseScraper):
        name = "BUCKETS"
        base_url = "https://example.org"
        types = {"Legislativo": "leg", "Executivo": "exec"}
        capabilities = SearchCapabilities(native_year=True, native_type=False)

        async def list_type(self, year, name, value):
            from contextlib import aclosing

            async def fetch_page(page: int):
                if page == 1:
                    await asyncio.wait_for(page_2_started.wait(), timeout=2.0)
                    return [
                        {
                            "year": year,
                            "type": "Lei" if value == "leg" else "Decreto",
                            "title": f"{value} {page}",
                            "document_url": f"https://example.org/{value}/{page}",
                        }
                    ]
                page_2_started.set()
                try:
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    page_2_cancelled.set()
                    raise
                return []

            async with aclosing(self.paginate(fetch_page, 4)) as refs:
                async for ref in refs:
                    yield ref

    scraper = BucketTypedScraper(http=HttpClient(), years=range(2024, 2025), workers=2)
    before_tasks = set(asyncio.all_tasks())
    found = [
        ref async for ref in scraper.search_refs(Query(years=2024, type="Lei", limit=1))
    ]
    assert len(found) == 1
    assert found[0]["type"] == "Lei"
    assert page_2_cancelled.is_set()
    assert not (set(asyncio.all_tasks()) - before_tasks)


async def test_search_refs_routes_paginate_errors_to_on_error_without_touching_store():
    from legisbr.core.query import Query

    class PaginatedScraper(BaseScraper):
        name = "PAG"
        base_url = "https://example.org"

        async def list_documents(self, year):
            async def fetch_page(page: int):
                if page == 1:
                    raise HttpError("https://example.org/p1", 503, "down")
                return [
                    {
                        "year": year,
                        "type": "Lei",
                        "title": f"Lei {page}",
                        "document_url": f"https://example.org/p{page}",
                    }
                ]

            async for ref in self.paginate(fetch_page, 2):
                yield ref

    seen_errors: list[tuple[dict, Exception]] = []
    async with Store(":memory:") as store:
        scraper = PaginatedScraper(
            store=store, http=HttpClient(), years=range(2024, 2025), workers=2
        )
        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2024),
                on_error=lambda r, e: seen_errors.append((r, e)),
            )
        ]
        assert [r["title"] for r in refs] == ["Lei 2"]
        assert len(seen_errors) == 1
        assert isinstance(seen_errors[0][1], HttpError)
        assert (
            store.connection.execute("SELECT count(*) FROM errors").fetchone()[0] == 0
        )


async def test_error_handles_empty_exception_message_and_no_double_logging_with_null_sink(
    caplog,
):
    import logging

    scraper = Scraper(http=HttpClient(), years=range(2024, 2025))
    with caplog.at_level(logging.ERROR):
        await scraper.error(
            {"title": "Lei 1", "document_url": "https://x.test/1"}, TimeoutError()
        )
    error_records = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(error_records) == 1
    assert "TimeoutError" in error_records[0].getMessage()


async def test_scrape_validates_missing_title_and_document_url_per_row():
    class MalformedRowScraper(Scraper):
        async def list_documents(self, year):
            yield {"year": year, "document_url": "doc/no-title"}
            yield {"year": year, "title": "   ", "document_url": "doc/blank-title"}
            yield {"year": year, "title": "No URL"}
            yield {"year": year, "title": "Valid", "document_url": "doc/valid"}

        async def fetch(self, ref):
            return document(title=ref["title"], year=ref["year"])

    async with Store(":memory:") as store:
        scraper = MalformedRowScraper(
            store=store, http=HttpClient(), years=range(2024, 2025)
        )
        result = await scraper.run()
        assert result.docs == 1
        assert result.errors == 3


async def test_download_checks_pdf_url_path_with_query_and_lowercase_content_type(
    monkeypatch,
):
    import pytest

    from legisbr.core.http import Response

    http = HttpClient()
    http.request = AsyncMock(
        return_value=Response(
            "https://example.org/norma.pdf?download=1",
            200,
            {"content-type": "text/html; charset=iso-8859-1"},
            b"<html>not a pdf</html>",
        )
    )
    scraper = Scraper(http=http, years=range(2024, 2025))
    with pytest.raises(ValueError, match="Expected PDF"):
        await scraper.download("https://example.org/norma.pdf?download=1")

    captured: dict[str, str] = {}

    async def fake_bytes_to_markdown(data, content_type, url, http, ocr=None, **kw):
        captured["content_type"] = content_type
        return "# Lei\n\n" + "Art. 1º Texto da norma estadual. " * 4

    monkeypatch.setattr(
        "legisbr.core.scraper.bytes_to_markdown", fake_bytes_to_markdown
    )
    http.request = AsyncMock(
        return_value=Response(
            "https://example.org/norma.html",
            200,
            {"content-type": "text/html; charset=iso-8859-1"},
            b"<html>ok</html>",
        )
    )
    await scraper.download("https://example.org/norma.html")
    assert captured["content_type"] == "text/html; charset=iso-8859-1"


async def test_run_and_stream_assign_unique_ocr_usage_scopes_across_null_sink_runs():
    from legisbr.core.ocr import usage_scope

    seen_in_fetch: list[str] = []
    queried_scopes: list[str] = []

    class FakeOCR:
        def usage_for(self, scope: str) -> dict:
            queried_scopes.append(scope)
            return {}

    class ScopeScraper(BaseScraper):
        name = "SCOPE_TEST"
        base_url = "https://example.org"

        async def list_documents(self, year):
            yield {
                "year": year,
                "type": "Lei",
                "title": f"Lei 1/{year}",
                "document_url": f"https://example.org/{year}/1",
            }

        async def fetch(self, ref):
            seen_in_fetch.append(usage_scope.get())
            return document(title=ref["title"], year=ref["year"])

    ocr = FakeOCR()
    scraper = ScopeScraper(http=HttpClient(), years=range(2024, 2025), ocr=ocr)  # type: ignore[arg-type]
    await scraper.run()
    await scraper.run()
    async with scraper.stream() as docs:
        _ = [d async for d in docs]
    async with scraper.stream() as docs:
        _ = [d async for d in docs]

    assert len(seen_in_fetch) == 4
    assert seen_in_fetch == queried_scopes
    assert len(set(seen_in_fetch)) == 4
    assert usage_scope.get() == "global"
