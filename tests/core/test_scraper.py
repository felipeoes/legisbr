"""Unit tests for BaseScraper queue sizing, listing_seconds, digest caching, and run(types=...)."""

from __future__ import annotations

import asyncio

import pytest
from test_store import document

import legisbr.core.scraper as scraper_mod
from legisbr.core.http import HttpClient
from legisbr.core.scraper import BaseScraper
from legisbr.core.store import Store


class _SimpleScraper(BaseScraper):
    name = "SIMPLE"
    base_url = "https://example.org"

    def __init__(self, *, count: int = 5, fetch_delay: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.count = count
        self.fetch_delay = fetch_delay

    async def list_documents(self, year):
        for i in range(self.count):
            yield {
                "year": year,
                "type": "Lei",
                "title": f"Lei {i}/{year}",
                "document_url": f"https://example.org/{year}/{i}",
            }

    async def fetch(self, ref):
        if self.fetch_delay > 0:
            await asyncio.sleep(self.fetch_delay)
        return document(
            title=ref["title"],
            year=ref["year"],
            document_url=ref["document_url"],
        )


@pytest.mark.parametrize(
    ("workers", "expected_maxsize"),
    [
        (1, 2),
        (4, 8),
        (5, 256),
        (16, 256),
        (64, 512),
    ],
)
async def test_scrape_queue_maxsize_scales_only_above_low_memory_threshold(
    monkeypatch, workers, expected_maxsize
):
    seen_maxsizes: list[int] = []
    real_queue = asyncio.Queue

    class SpyQueue(real_queue):
        def __init__(self, maxsize: int = 0):
            seen_maxsizes.append(maxsize)
            super().__init__(maxsize=maxsize)

    monkeypatch.setattr(scraper_mod.asyncio, "Queue", SpyQueue)
    scraper = _SimpleScraper(
        http=HttpClient(), years=range(2024, 2025), workers=workers, count=1
    )
    result = await scraper.run()
    assert result.docs == 1
    assert seen_maxsizes == [expected_maxsize]


async def test_listing_seconds_excludes_queue_backpressure_wait():
    # workers=1 => queue maxsize=2; 12 refs with 0.05s fetch => ~0.6s total,
    # while listing itself is instantaneous (sub-millisecond).
    scraper = _SimpleScraper(
        http=HttpClient(),
        years=range(2024, 2025),
        workers=1,
        count=12,
        fetch_delay=0.05,
    )
    result = await scraper.run()
    assert result.docs == 12
    assert result.seconds >= 0.5
    assert result.listing_seconds < 0.25


async def test_resume_digest_computed_once_per_ref(monkeypatch):
    calls: list[tuple[str, str]] = []
    real_digest = scraper_mod._resume_digest

    def spy_digest(url: str, title: str) -> bytes:
        calls.append((url, title))
        return real_digest(url, title)

    monkeypatch.setattr(scraper_mod, "_resume_digest", spy_digest)
    async with Store(":memory:", save_raw=False) as store:
        scraper = _SimpleScraper(
            store=store, http=HttpClient(), years=range(2024, 2025), workers=4, count=5
        )
        result = await scraper.run()
    assert result.docs == 5
    assert len(calls) == 5


async def test_base_scraper_run_forwards_types_filter():
    listed_types: list[str] = []

    class TypedScraper(BaseScraper):
        name = "TYPED_RUN"
        base_url = "https://example.org"
        types = {"Lei": "lei", "Decreto": "dec", "Portaria": "port"}

        async def list_type(self, year, name, value):
            listed_types.append(name)
            yield {
                "year": year,
                "type": name,
                "title": f"{name} 1/{year}",
                "document_url": f"https://example.org/{value}/{year}/1",
            }

        async def fetch(self, ref):
            return document(
                title=ref["title"],
                year=ref["year"],
                type=ref["type"],
                document_url=ref["document_url"],
            )

    async with Store(":memory:", save_raw=False) as store:
        scraper = TypedScraper(
            store=store, http=HttpClient(), years=range(2024, 2025), workers=2
        )
        res = await scraper.run(types=["Decreto"])
        assert res.docs == 1
        assert listed_types == ["Decreto"]

        # Bare string raises TypeError.
        with pytest.raises(TypeError):
            await scraper.run(types="Lei")  # type: ignore[arg-type]

        # Empty types list lists nothing.
        listed_types.clear()
        res_empty = await scraper.run(types=[])
        assert res_empty.docs == 0
        assert listed_types == []


async def test_parallel_types_runs_concurrently_and_isolates_errors():
    assert BaseScraper.parallel_types is False

    active = 0
    max_active = 0
    started_types: set[str] = set()

    class ParallelTypedScraper(BaseScraper):
        name = "PARALLEL_TYPED"
        base_url = "https://example.org"
        parallel_types = True
        types = {"Lei": "lei", "Decreto": "dec", "Portaria": "port", "Broken": "bad"}

        async def list_type(self, year, name, value):
            nonlocal active, max_active
            started_types.add(name)
            active += 1
            max_active = max(max_active, active)
            try:
                await asyncio.sleep(0.03)
                if name == "Broken":
                    raise RuntimeError("listing failed")
                yield {
                    "year": year,
                    "type": name,
                    "title": f"{name} 1/{year}",
                    "document_url": f"https://example.org/{value}/{year}/1",
                }
            finally:
                active -= 1

        async def fetch(self, ref):
            return document(
                title=ref["title"],
                year=ref["year"],
                type=ref["type"],
                document_url=ref["document_url"],
            )

    # Full run() uses list_documents() parallel path.
    async with Store(":memory:", save_raw=False) as store:
        scraper = ParallelTypedScraper(
            store=store, http=HttpClient(), years=range(2024, 2025), workers=4
        )
        res = await scraper.run()
        assert res.docs == 3
        assert res.errors == 1
        assert max_active >= 2
        assert started_types == {"Lei", "Decreto", "Portaria", "Broken"}

    # Filtered run(types=[...]) with >1 type uses _iter_year_refs() parallel path.
    active = 0
    max_active = 0
    started_types.clear()
    async with Store(":memory:", save_raw=False) as store:
        scraper = ParallelTypedScraper(
            store=store, http=HttpClient(), years=range(2024, 2025), workers=4
        )
        res = await scraper.run(types=["Lei", "Decreto", "Broken"])
        assert res.docs == 2
        assert res.errors == 1
        assert max_active >= 2
        assert started_types == {"Lei", "Decreto", "Broken"}


async def test_parallel_types_clean_cancellation_on_early_aclose():
    from contextlib import aclosing

    closed: set[str] = set()
    all_started = asyncio.Event()
    started: set[str] = set()

    class BlockingParallelScraper(BaseScraper):
        name = "BLOCKING_PARALLEL"
        base_url = "https://example.org"
        parallel_types = True
        types = {"A": 1, "B": 2, "C": 3}

        async def list_type(self, year, name, value):
            started.add(name)
            if len(started) == len(self.types):
                all_started.set()
            try:
                yield {
                    "year": year,
                    "type": name,
                    "title": f"{name} 1/{year}",
                    "document_url": f"https://example.org/{value}/{year}/1",
                }
                await asyncio.Event().wait()
            finally:
                closed.add(name)

        async def fetch(self, ref):
            return document(
                title=ref["title"],
                year=ref["year"],
                type=ref["type"],
                document_url=ref["document_url"],
            )

    scraper = BlockingParallelScraper(
        http=HttpClient(), years=range(2024, 2025), workers=2
    )
    got: list[dict] = []
    async with aclosing(scraper.list_documents(2024)) as gen:
        first = await anext(gen)
        got.append(first)
        await asyncio.wait_for(all_started.wait(), timeout=2.0)
    assert len(got) == 1
    assert closed == {"A", "B", "C"}

    # Early aclose() also terminates cleanly when producers fill the bounded queue.
    closed.clear()

    class FloodParallelScraper(BaseScraper):
        name = "FLOOD_PARALLEL"
        base_url = "https://example.org"
        parallel_types = True
        types = {"A": 1, "B": 2}

        async def list_type(self, year, name, value):
            try:
                for i in range(500):
                    yield {
                        "year": year,
                        "type": name,
                        "title": f"{name} {i}/{year}",
                        "document_url": f"https://example.org/{value}/{year}/{i}",
                    }
            finally:
                closed.add(name)

        async def fetch(self, ref):
            return document(
                title=ref["title"],
                year=ref["year"],
                type=ref["type"],
                document_url=ref["document_url"],
            )

    flood = FloodParallelScraper(http=HttpClient(), years=range(2024, 2025), workers=1)
    gen2 = flood.list_documents(2024)
    _ = await anext(gen2)
    await asyncio.wait_for(gen2.aclose(), timeout=2.0)
    assert closed == {"A", "B"}


async def test_parallel_types_routes_errors_to_search_error_handler_without_touching_store():
    from legisbr.core.query import Query

    class ParallelSearchScraper(BaseScraper):
        name = "PARALLEL_SEARCH"
        base_url = "https://example.org"
        parallel_types = True
        types = {"Good": "good", "Broken": "broken"}

        async def list_documents(self, year):
            # Delegate to BaseScraper.list_documents() so search_refs() takes the
            # list_documents() branch and exercises _list_types_parallel().
            async for ref in super().list_documents(year):
                yield ref

        async def list_type(self, year, name, value):
            if name == "Broken":
                raise RuntimeError("broken type listing")
            yield {
                "year": year,
                "type": name,
                "title": f"{name} 1/{year}",
                "document_url": f"https://example.org/{value}/{year}/1",
            }

        async def fetch(self, ref):
            return document(
                title=ref["title"],
                year=ref["year"],
                type=ref["type"],
                document_url=ref["document_url"],
            )

    recorded_errors: list[tuple[dict, Exception]] = []

    async with Store(":memory:", save_raw=False) as store:
        scraper = ParallelSearchScraper(
            store=store, http=HttpClient(), years=range(2024, 2025), workers=2
        )
        found = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2024),
                on_error=lambda err_ref, exc: recorded_errors.append((err_ref, exc)),
            )
        ]
        assert len(found) == 1
        assert found[0]["title"] == "Good 1/2024"
        assert len(recorded_errors) == 1
        assert recorded_errors[0][0] == {"year": 2024, "type": "Broken"}
        assert "broken type listing" in str(recorded_errors[0][1])
        # Search errors must NOT touch scraper._result.errors or SQLite errors table.
        assert scraper._result.errors == 0
        assert (
            store.connection.execute("SELECT COUNT(*) FROM errors").fetchone()[0] == 0
        )


async def test_base_scraper_stream_rejects_str_types_and_bool_limit():
    scraper = _SimpleScraper(http=HttpClient(), years=range(2024, 2025), workers=1)
    with pytest.raises(TypeError, match="types"):
        async with scraper.stream(types="Lei"):  # type: ignore[arg-type]
            pass
    for bad_limit in (True, False, -1):
        with pytest.raises(ValueError, match="limit"):
            async with scraper.stream(limit=bad_limit):  # type: ignore[arg-type]
                pass


def test_split_query_number_and_norm_ref_raw_payload_empty_document_url():
    from legisbr.core.query import NormRef, split_query_number

    assert split_query_number("42/2021") == ("42", "2021")
    assert split_query_number("0014.133/2021") == ("14133", "2021")
    assert split_query_number(14133) == ("14133", None)
    assert split_query_number("42/") == ("42", None)

    ref = NormRef.from_raw(
        "sp",
        {
            "title": "Lei 1",
            "document_url": "",
            "url": "https://www.al.sp.gov.br/norma/1",
        },
    )
    assert ref.url == "https://www.al.sp.gov.br/norma/1"
    assert ref.raw_payload()["document_url"] == "https://www.al.sp.gov.br/norma/1"


async def test_base_scraper_markdown_passes_default_max_image_bytes():
    from legisbr.core.http import Response
    from legisbr.core.images import DEFAULT_MAX_IMAGE_BYTES

    seen_calls: list[tuple[str, dict]] = []
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"A" * 200

    async def fake_request(url: str, *args, **kwargs):
        seen_calls.append((url, dict(kwargs)))
        return Response(url, 200, {"Content-Type": "image/png"}, png_bytes)

    http = HttpClient()
    http.request = fake_request  # type: ignore[method-assign]
    scraper = _SimpleScraper(http=http, years=range(2024, 2025), workers=1)

    md = await scraper.markdown(
        html='<p>Art. 1º Texto da lei.</p><img src="/brasao.png" alt="Brasao">',
        base_url="https://example.org/normas/1.html",
    )

    assert len(seen_calls) == 1
    assert seen_calls[0][0] == "https://example.org/brasao.png"
    assert seen_calls[0][1]["max_bytes"] == DEFAULT_MAX_IMAGE_BYTES
    assert "data:image/png;base64," in md
