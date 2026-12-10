"""Tests for PEP 789-safe BaseScraper.stream() and the public AsyncClient / sync helpers."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from test_store import document

import legisbr
from legisbr.client import AsyncClient
from legisbr.core.http import HttpClient, Response
from legisbr.core.query import NormRef, SearchCapabilities, UnsupportedQueryError
from legisbr.core.scraper import BaseScraper
from legisbr.core.sink import ErrorRecord, NullSink
from legisbr.core.store import Store
from legisbr.registry import ScraperSpec, get_spec


def _make_fake_spec(
    scraper_cls: type[BaseScraper],
    *,
    code: str = "fake",
    name: str = "FAKE",
    rps: float = 10,
    workers: int = 8,
    insecure_tls: bool = False,
    needs_ocr: bool = False,
    capabilities: SearchCapabilities = SearchCapabilities(native_year=True),
) -> ScraperSpec:
    return ScraperSpec(
        name=name,
        cls_name=scraper_cls.__name__,
        cls_path=f"{scraper_cls.__module__}:{scraper_cls.__name__}",
        code=code,
        scope="state",
        aliases=(code,),
        start_year=2024,
        rps=rps,
        workers=workers,
        insecure_tls=insecure_tls,
        needs_ocr=needs_ocr,
        capabilities=capabilities,
        _cls=scraper_cls,
    )


class _StreamingDummyScraper(BaseScraper):
    name = "STREAM_DUMMY"
    base_url = "https://example.org"
    types = {"Lei": "lei", "Decreto": "dec"}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.setup_calls = 0
        self.fetch_calls = 0

    async def setup(self) -> None:
        self.setup_calls += 1

    async def list_type(self, year, name, value):
        for i in range(10):
            yield {
                "year": year,
                "type": name,
                "title": f"{name} nº {i}/{year}",
                "summary": f"Ementa {i}",
                "document_url": f"https://example.org/{value}/{year}/{i}",
            }

    async def fetch(self, ref):
        self.fetch_calls += 1
        await asyncio.sleep(0)
        return document(
            title=ref["title"],
            year=ref["year"],
            type=ref["type"],
            document_url=ref["document_url"],
            raw=b"<html>raw body</html>",
            raw_ext=".html",
        )


async def test_stream_zero_disk_and_early_break_cancels_background_tasks():
    started_fetches = 0
    cancelled_fetches = 0

    class SlowInfiniteScraper(BaseScraper):
        name = "SLOW"
        base_url = "https://example.org"

        async def list_documents(self, year):
            for i in range(100):
                yield {
                    "year": year,
                    "type": "Lei",
                    "title": f"Lei {i}",
                    "document_url": f"https://example.org/{i}",
                }
                await asyncio.sleep(0)

        async def fetch(self, ref):
            nonlocal started_fetches, cancelled_fetches
            started_fetches += 1
            try:
                await asyncio.sleep(0.01)
                return document(title=ref["title"], year=ref["year"])
            except asyncio.CancelledError:
                cancelled_fetches += 1
                raise

    before_tasks = set(asyncio.all_tasks())
    scraper = SlowInfiniteScraper(http=HttpClient(), years=range(2024, 2025), workers=4)
    assert isinstance(scraper.store, NullSink)

    seen = []
    async with scraper.stream() as docs:
        async for doc in docs:
            seen.append(doc.title)
            if len(seen) == 3:
                break

    after_tasks = set(asyncio.all_tasks()) - before_tasks
    assert len(seen) == 3
    assert not after_tasks, f"Leaked background tasks: {after_tasks}"
    assert started_fetches >= 3


async def test_stream_propagates_caller_cancellation_and_pipeline_exceptions():
    class BlockingScraper(BaseScraper):
        name = "BLOCK"
        base_url = "https://example.org"

        async def list_documents(self, year):
            await asyncio.sleep(10)
            if False:
                yield {}

        async def fetch(self, ref):
            return document()

    before_tasks = set(asyncio.all_tasks())

    async def run_stream():
        scraper = BlockingScraper(http=HttpClient(), years=range(2024, 2025), workers=2)
        async with scraper.stream() as docs:
            async for _ in docs:
                pass

    task = asyncio.create_task(run_stream())
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not (set(asyncio.all_tasks()) - before_tasks)

    # Fatal setup() exception propagates cleanly out of stream()
    class BrokenSetupScraper(BaseScraper):
        name = "BROKEN_SETUP"
        base_url = "https://example.org"

        async def setup(self) -> None:
            raise RuntimeError("setup exploded")

        async def list_documents(self, year):
            if False:
                yield {}

    scraper = BrokenSetupScraper(http=HttpClient(), years=range(2024, 2025), workers=2)
    with pytest.raises(RuntimeError, match="setup exploded"):
        async with scraper.stream() as docs:
            async for _ in docs:
                pass


async def test_stream_limit_and_store_persistence(tmp_path: Path):
    db = tmp_path / "test" / "documents.db"
    async with Store(db, save_raw=False) as store:
        scraper = _StreamingDummyScraper(
            store=store, http=HttpClient(), years=range(2024, 2025), workers=3
        )
        got = []
        async with scraper.stream(types=["Lei"], limit=4) as docs:
            async for doc in docs:
                got.append(doc)
        assert len(got) == 4
        assert all(doc.type == "Lei" for doc in got)
        assert len(await store.keys()) == 4

        # Zero limit yields nothing immediately.
        async with scraper.stream(limit=0) as docs:
            assert [doc async for doc in docs] == []


async def test_stream_deduplicates_ref_buffered_in_output():
    """Duplicate refs emitted while doc 1 sits buffered in output must not be re-fetched."""
    first_fetched = asyncio.Event()
    emit_duplicate = asyncio.Event()
    fetch_counts: dict[str, int] = {}

    class DuplicateEmittingScraper(BaseScraper):
        name = "DUP_STREAM"
        base_url = "https://example.org"

        async def list_documents(self, year):
            dup_ref = {
                "year": year,
                "type": "Lei",
                "title": "Lei nº 1/2024",
                "document_url": "https://example.org/lei/1",
            }
            yield dup_ref
            # Wait until worker finished fetching dup_ref, placed it into `output`,
            # and cleared `pending` while the consumer has NOT pulled from `output` yet.
            await emit_duplicate.wait()
            yield dict(dup_ref)
            yield {
                "year": year,
                "type": "Lei",
                "title": "Lei nº 2/2024",
                "document_url": "https://example.org/lei/2",
            }

        async def fetch(self, ref):
            url = ref["document_url"]
            fetch_counts[url] = fetch_counts.get(url, 0) + 1
            if url.endswith("/1"):
                first_fetched.set()
            return document(
                title=ref["title"],
                year=ref["year"],
                type=ref["type"],
                document_url=url,
            )

    scraper = DuplicateEmittingScraper(
        http=HttpClient(), years=range(2024, 2025), workers=1
    )
    async with scraper.stream() as docs:
        # Let worker fetch ref 1, put it into output, and run finally: pending.discard().
        await asyncio.wait_for(first_fetched.wait(), timeout=2)
        for _ in range(5):
            await asyncio.sleep(0)
        # Emit duplicate ref 1 + ref 2 before consumer reads anything from `docs`.
        emit_duplicate.set()
        got = [doc async for doc in docs]

    assert [d.title for d in got] == ["Lei nº 1/2024", "Lei nº 2/2024"]
    assert fetch_counts == {
        "https://example.org/lei/1": 1,
        "https://example.org/lei/2": 1,
    }
    assert scraper._result.skipped == 1


async def test_client_scrape_null_sink_on_error_and_low_memory(
    tmp_path: Path, monkeypatch
):
    class FlakyScraper(_StreamingDummyScraper):
        async def fetch(self, ref):
            if ref["title"].endswith("0/2024"):
                raise ValueError("broken norm")
            return await super().fetch(ref)

    fake_spec = _make_fake_spec(FlakyScraper, code="flaky", name="FLAKY", workers=16)
    monkeypatch.setattr("legisbr.client.get_spec", lambda name: fake_spec)

    errors: list[ErrorRecord] = []

    async def on_error(err: ErrorRecord) -> None:
        errors.append(err)

    missing_log = tmp_path / "no_logs_created"
    monkeypatch.setenv("LOG_DIR", str(missing_log))
    before_env = dict(os.environ)

    async with AsyncClient(low_memory=True, on_error=on_error) as client:
        assert client.workers == 4
        assert client.pdf_executor == "thread"
        assert client.pdf_workers == 1
        assert client.image_cache_mb == 2
        assert client._ocr_concurrency == 2
        assert client._ocr_dpi == 120

        # Zero-disk streaming with low_memory=True drops doc.raw
        docs_out = []
        async with client.scrape("flaky", years=2024, types=["Lei"], limit=3) as docs:
            async for doc in docs:
                docs_out.append(doc)
        assert len(docs_out) == 3
        assert all(doc.raw is None for doc in docs_out)
        assert len(errors) == 1
        assert isinstance(errors[0], ErrorRecord)
        assert "broken norm" in errors[0].message

        # With Store(save_raw=True), Store.save_raw is the single source of truth (raw preserved).
        db = tmp_path / "saved" / "documents.db"
        store = Store(db, save_raw=True)
        async with client.scrape(
            "flaky", years=2024, types=["Lei"], limit=2, store=store
        ) as docs:
            saved_docs = [doc async for doc in docs]
        assert len(saved_docs) == 2
        assert all(doc.raw is not None for doc in saved_docs)
        # Store was unopened when passed -> AsyncClient closed it after scrape().
        assert store._connection is None

    assert not missing_log.exists()
    assert dict(os.environ) == before_env


async def test_client_per_source_http_isolation_rps_clamping_and_tls():
    async with AsyncClient(rps=50) as client:
        pr = get_spec("pr")  # rps=0.3, insecure_tls=False
        ba = get_spec("ba")  # rps=4, insecure_tls=False, legacy_tls_ciphers=True
        ac = get_spec("ac")  # rps=10, insecure_tls=True
        sp = get_spec("sp")  # rps=35, insecure_tls=False

        http_pr = client._get_http_client(pr)
        http_ba = client._get_http_client(ba)
        http_ac = client._get_http_client(ac)
        http_sp = client._get_http_client(sp)

        # Distinct HttpClient per source.
        assert len({id(http_pr), id(http_ba), id(http_ac), id(http_sp)}) == 4
        # rps=50 is clamped to spec.rps when force_rps=False.
        assert http_pr.limiter.requests_per_second == pytest.approx(0.3)
        assert http_ba.limiter.requests_per_second == pytest.approx(4.0)
        assert http_sp.limiter.requests_per_second == pytest.approx(35.0)
        # Per-spec insecure_tls & legacy_tls_ciphers wired cleanly.
        assert http_ac.verify_ssl is False
        assert http_ac.legacy_tls_ciphers is False
        assert http_ba.verify_ssl is True
        assert http_ba.legacy_tls_ciphers is True
        assert http_sp.verify_ssl is True
        assert http_sp.legacy_tls_ciphers is False
        assert http_pr.verify_ssl is True

    # force_rps=True and explicit verify_ssl=True override defaults.
    async with AsyncClient(rps=50, force_rps=True, verify_ssl=True) as client:
        http_ac = client._get_http_client(get_spec("ac"))
        http_ba = client._get_http_client(get_spec("ba"))
        assert http_ac.verify_ssl is True
        assert http_ba.limiter.requests_per_second == pytest.approx(50.0)
        assert http_ba.verify_ssl is True
        assert http_ba.legacy_tls_ciphers is True


async def test_client_caches_setup_across_fetch_ref_list_refs_and_search_refs(
    monkeypatch,
):
    setup_counter = 0

    class StatefulScraper(_StreamingDummyScraper):
        capabilities = SearchCapabilities(
            native_year=True, native_type=True, native_number=True
        )

        async def setup(self) -> None:
            nonlocal setup_counter
            setup_counter += 1
            await super().setup()

    fake_spec = _make_fake_spec(
        StatefulScraper,
        code="stateful",
        name="STATEFUL",
        capabilities=StatefulScraper.capabilities,
    )
    monkeypatch.setattr("legisbr.client.get_spec", lambda name: fake_spec)

    async with AsyncClient() as client:
        refs = [
            ref async for ref in client.list_refs("stateful", years=2024, types=["Lei"])
        ]
        assert len(refs) == 10
        assert all(isinstance(r, NormRef) for r in refs)
        assert setup_counter == 1

        # Repeated fetch / fetch_ref calls reuse the cached set-up scraper (setup NOT re-run!).
        d1 = await client.fetch(refs[0])
        d2 = await client.fetch_ref("stateful", refs[1])
        d3 = await refs[2].afetch()
        assert [d1.title, d2.title, d3.title] == [
            "Lei nº 0/2024",
            "Lei nº 1/2024",
            "Lei nº 2/2024",
        ]
        assert setup_counter == 1

        # search_refs and search delegate cleanly with limit and typed NormRef
        found = [
            ref
            async for ref in client.search_refs(
                "stateful", years=2024, type="Lei", number="5", limit=2
            )
        ]
        assert len(found) == 1 and found[0].title == "Lei nº 5/2024"

        results = await client.search(
            "stateful", year=2024, type="Lei", number=5, limit=2
        )
        assert len(results) == 1 and results.one().title == "Lei nº 5/2024"


async def test_client_search_refs_strict_native_rejects_ce_without_setup(monkeypatch):
    setup_spy = AsyncMock()
    monkeypatch.setattr("legisbr.scrapers.states.ce.CearaAleceScraper.setup", setup_spy)
    async with AsyncClient() as client:
        with pytest.raises(UnsupportedQueryError):
            [
                ref
                async for ref in client.search_refs(
                    "ce", years=2024, number="123", strict_native=True
                )
            ]
    setup_spy.assert_not_awaited()


async def test_client_search_refs_runs_df_setup_and_skips_sapl_and_heavy_fetch_setup(
    monkeypatch,
):
    from legisbr.scrapers.states.df import DFSinjScraper
    from legisbr.scrapers.states.pb import ParaibaAlpbScraper

    df_setup = AsyncMock()
    df_fetch_page = AsyncMock(
        return_value=(
            [
                {
                    "title": "Lei nº 7.400/2024",
                    "type": "Lei",
                    "situation": "Vigente",
                    "document_url": "https://www.sinj.df.gov.br/sinj/Norma/1",
                }
            ],
            1,
        )
    )
    monkeypatch.setattr(DFSinjScraper, "setup", df_setup)
    monkeypatch.setattr(DFSinjScraper, "_fetch_search_page", df_fetch_page)

    pb_setup = AsyncMock()
    monkeypatch.setattr(ParaibaAlpbScraper, "setup", pb_setup)

    heavy_setup = AsyncMock()

    class HeavySetupScraper(_StreamingDummyScraper):
        capabilities = SearchCapabilities(native_year=False, heavy_setup=True)

        async def setup(self) -> None:
            await heavy_setup()

    heavy_spec = _make_fake_spec(
        HeavySetupScraper,
        code="heavy",
        name="HEAVY",
        capabilities=HeavySetupScraper.capabilities,
    )

    async with AsyncClient() as client:
        # DF relies on BaseScraper.search_refs -> list_documents, so setup() MUST run.
        df_refs = [
            ref
            async for ref in client.search_refs(
                "df", years=2024, strict_native=True, limit=5
            )
        ]
        assert len(df_refs) == 1
        assert df_refs[0].title == "Lei nº 7.400/2024"
        df_setup.assert_awaited_once()

        # Subsequent search_refs reuses cached setup.
        _ = [ref async for ref in client.search_refs("df", years=2024, limit=5)]
        df_setup.assert_awaited_once()

        # SAPL overrides search_refs() directly, so setup() (assuntonorma) is skipped
        # even for non-native queries (strict_native=False).
        pb_http = client._get_http_client(get_spec("pb"))
        pb_http.request = AsyncMock(
            return_value=Response(
                "https://sapl.al.pb.leg.br/api/norma/normajuridica/",
                200,
                {"Content-Type": "application/json"},
                b'{"pagination": {"total_pages": 1}, "results": []}',
            )
        )
        pb_refs = [
            ref
            async for ref in client.search_refs(
                "pb", years=2024, situation="Revogada", strict_native=False, limit=5
            )
        ]
        assert pb_refs == []
        pb_setup.assert_not_awaited()

        # fetch_ref skips heavy_setup sources.
        with monkeypatch.context() as mp:
            mp.setattr("legisbr.client.get_spec", lambda name: heavy_spec)
            doc = await client.fetch_ref(
                "heavy",
                {
                    "year": 2024,
                    "type": "Lei Ordinária",
                    "title": "Lei Heavy 1/2024",
                    "document_url": "https://example.org/heavy/lei.htm",
                },
            )
        assert doc.title == "Lei Heavy 1/2024"
        heavy_setup.assert_not_awaited()


def test_top_level_convenience_scrape_search_and_get(monkeypatch):
    fake_spec = _make_fake_spec(_StreamingDummyScraper, code="conv", name="CONV")
    monkeypatch.setattr("legisbr.client.get_spec", lambda name: fake_spec)

    with legisbr.scrape("conv", year=2024, types=["Decreto"], limit=2) as docs:
        got = list(docs)
    assert len(got) == 2 and all(d.type == "Decreto" for d in got)

    results = legisbr.search("conv", year=2024, type="Lei", limit=3)
    assert len(results) == 3
    assert all(isinstance(r, NormRef) and r.type == "Lei" for r in results)

    law = legisbr.get("conv", year=2024, type="Lei", number=4)
    assert law.title == "Lei nº 4/2024"


async def test_client_closes_per_source_http_clients():
    client = AsyncClient()
    async with client:
        http_sp = client._get_http_client(get_spec("sp"))
        http_sp.close = AsyncMock()
    http_sp.close.assert_awaited_once()
    assert not client._http_clients
    assert len(client.sources()) == 30


async def test_scraper_forwards_pdf_executor_and_workers_to_bytes_to_markdown(
    monkeypatch,
):
    captured: dict = {}

    async def fake_bytes_to_markdown(
        data,
        content_type,
        url,
        http,
        ocr=None,
        *,
        pdf_executor="auto",
        pdf_workers=None,
    ):
        captured["pdf_executor"] = pdf_executor
        captured["pdf_workers"] = pdf_workers
        return "# Lei\n\n" + "Art. 1º Texto da norma estadual. " * 4

    monkeypatch.setattr(
        "legisbr.core.scraper.bytes_to_markdown", fake_bytes_to_markdown
    )
    http = HttpClient()
    http.request = AsyncMock(
        return_value=Response(
            "https://example.org/a.pdf",
            200,
            {"Content-Type": "application/pdf"},
            b"%PDF-1.4\n...",
        )
    )
    scraper = _StreamingDummyScraper(
        http=http,
        years=range(2024, 2025),
        pdf_executor="thread",
        pdf_workers=1,
    )
    await scraper.download("https://example.org/a.pdf")
    assert captured == {"pdf_executor": "thread", "pdf_workers": 1}


async def test_client_defers_ocr_construction_until_fetch_or_scrape(monkeypatch):
    created_ocr: list[dict] = []

    class FakeAgent:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

    class FakeOCR:
        def __init__(self, models, **kwargs):
            created_ocr.append({"models": models, **kwargs})
            self.agent = FakeAgent()

        def usage_for(self, scope):
            return {}

    fake_spec = _make_fake_spec(
        _StreamingDummyScraper,
        code="ocrsrc",
        name="OCRSRC",
        needs_ocr=True,
        capabilities=SearchCapabilities(native_year=True, native_type=True),
    )
    monkeypatch.setattr("legisbr.client.get_spec", lambda name: fake_spec)
    monkeypatch.setattr("legisbr.client.OCR", FakeOCR)

    async with AsyncClient(ocr="anthropic:claude-haiku-5-5") as client:
        # Metadata-only list_refs() and search_refs() must NEVER construct OCR.
        refs = [
            ref async for ref in client.list_refs("ocrsrc", years=2024, types=["Lei"])
        ]
        assert len(refs) == 10
        assert created_ocr == []
        assert client._scrapers["ocrsrc"].ocr is None

        found = [
            ref
            async for ref in client.search_refs(
                "ocrsrc", years=2024, type="Lei", limit=2
            )
        ]
        assert len(found) == 2
        assert created_ocr == []
        assert client._scrapers["ocrsrc"].ocr is None

        # Only fetch() / fetch_ref() triggers OCR construction and attaches it to cached scraper.
        doc1 = await client.fetch(found[0])
        assert doc1.title == found[0].title
        assert len(created_ocr) == 1
        assert created_ocr[0]["models"] == "anthropic:claude-haiku-5-5"
        assert isinstance(client._scrapers["ocrsrc"].ocr, FakeOCR)

        # Subsequent fetch_ref() reuses the same OCR instance.
        await client.fetch_ref("ocrsrc", found[1])
        assert len(created_ocr) == 1

    # Fresh AsyncClient calling scrape() constructs OCR once.
    created_ocr.clear()
    async with AsyncClient(ocr="anthropic:claude-haiku-5-5") as client:
        async with client.scrape("ocrsrc", years=2024, types=["Lei"], limit=1) as docs:
            got = [doc async for doc in docs]
        assert len(got) == 1
        assert len(created_ocr) == 1


async def test_client_forwards_ssrf_hooks_to_http_client():
    seen_urls: list[str] = []

    def validator(url: str) -> None:
        seen_urls.append(url)

    async with AsyncClient(url_validator=validator, block_private_ips=True) as client:
        http = client._get_http_client(get_spec("sp"))
        assert http.url_validator is validator
        assert http.block_private_ips is True


async def test_concurrent_get_scraper_with_ocr_does_not_overwrite_setup_scraper(
    monkeypatch,
):
    setup_instances: list[int] = []
    fetch_instances: list[int] = []

    class ColdOcrScraper(_StreamingDummyScraper):
        async def setup(self) -> None:
            setup_instances.append(id(self))
            self.ready = True

        async def fetch(self, ref):
            assert getattr(self, "ready", False) is True
            fetch_instances.append(id(self))
            return await super().fetch(ref)

    class SlowAgent:
        async def __aenter__(self):
            await asyncio.sleep(0.02)
            return self

        async def __aexit__(self, *exc):
            return None

    class SlowOCR:
        def __init__(self, models, **kwargs):
            self.agent = SlowAgent()

        def usage_for(self, scope):
            return {}

    fake_spec = _make_fake_spec(
        ColdOcrScraper, code="coldocr", name="COLDOCR", needs_ocr=True
    )
    monkeypatch.setattr("legisbr.client.get_spec", lambda name: fake_spec)
    monkeypatch.setattr("legisbr.client.OCR", SlowOCR)

    refs = [
        NormRef.from_raw(
            "coldocr",
            {
                "year": 2024,
                "type": "Lei",
                "title": f"Lei nº {i}/2024",
                "document_url": f"https://example.org/lei/{i}",
            },
        )
        for i in range(4)
    ]
    async with AsyncClient(ocr="openai:gpt-4.1-mini") as client:
        docs = await client.fetch_many(refs, concurrency=4)
    assert len(docs) == 4
    assert len(setup_instances) == 1
    assert set(fetch_instances) == set(setup_instances)


async def test_async_client_lifecycle_enter_race_close_guards_and_external_ocr(
    monkeypatch,
):
    enter_count = 0
    exit_count = 0

    class CountingAgent:
        def __init__(self, *, fail_enter: bool = False):
            self.fail_enter = fail_enter

        async def __aenter__(self):
            nonlocal enter_count
            await asyncio.sleep(0.01)
            enter_count += 1
            if self.fail_enter:
                raise RuntimeError("agent enter failed")
            return self

        async def __aexit__(self, *exc):
            nonlocal exit_count
            exit_count += 1
            return None

    class DummyExternalOCR:
        def __init__(self, *, fail_enter: bool = False):
            self.agent = CountingAgent(fail_enter=fail_enter)

        def usage_for(self, scope):
            return {}

    # 1. Failed __aenter__ keeps _entered=False.
    failing_client = AsyncClient(ocr=DummyExternalOCR(fail_enter=True))
    with pytest.raises(RuntimeError, match="agent enter failed"):
        await failing_client.__aenter__()
    assert failing_client._entered is False

    # 2. Concurrent __aenter__ enters ocr.agent only once.
    enter_count = 0
    exit_count = 0
    ext_ocr = DummyExternalOCR()
    client = AsyncClient(ocr=ext_ocr)
    await asyncio.gather(client.__aenter__(), client.__aenter__())
    assert enter_count == 1
    assert client._entered is True

    fake_spec = _make_fake_spec(
        _StreamingDummyScraper, code="life", name="LIFE", needs_ocr=True
    )
    monkeypatch.setattr("legisbr.client.get_spec", lambda name: fake_spec)

    # Search while live, then close (with failing http.close() to verify finally cleanup).
    results = await client.search("life", year=2024, type="Lei", limit=1)
    http = client._get_http_client(fake_spec)
    http.close = AsyncMock(side_effect=RuntimeError("http close boom"))
    with pytest.raises(RuntimeError, match="http close boom"):
        await client.close()

    assert client._closed is True
    assert client._entered is False
    assert exit_count == 1  # stack.aclose() still ran in finally!
    assert client._ocr is ext_ocr  # non-owned external OCR preserved

    # Closed AsyncClient rejects all public I/O methods and re-entering.
    with pytest.raises(RuntimeError, match="Client is closed"):
        await client.__aenter__()
    with pytest.raises(RuntimeError, match="Client is closed"):
        await client.search("life", year=2024)
    with pytest.raises(RuntimeError, match="Client is closed"):
        await client.get("life", year=2024)
    with pytest.raises(RuntimeError, match="Client is closed"):
        await client.fetch_ref("life", results[0])
    with pytest.raises(RuntimeError, match="Client is closed"):
        await client.fetch_many([])
    with pytest.raises(RuntimeError, match="Client is closed"):
        await client.run("life", year=2024)
    with pytest.raises(RuntimeError, match="Client is closed"):
        async with client.scrape("life", year=2024) as _:
            pass
    with pytest.raises(RuntimeError, match="Client is closed"):
        [r async for r in client.list_refs("life", year=2024)]
    with pytest.raises(RuntimeError, match="Client is closed"):
        [r async for r in client.search_refs("life", year=2024)]

    # Fallback afetch() after close must NOT re-enter the external OCR instance!
    exit_before = exit_count
    enter_before = enter_count
    fetched = await results[0].afetch()
    assert fetched.title == results[0].title
    assert enter_count == enter_before
    assert exit_count == exit_before

    # Owned lazy OCR IS reset to None on close().
    class OwnedOCR:
        def __init__(self, models, **kwargs):
            self.agent = CountingAgent()

        def usage_for(self, scope):
            return {}

    monkeypatch.setattr("legisbr.client.OCR", OwnedOCR)
    owned_client = AsyncClient(ocr="openai:gpt-4.1-mini")
    async with owned_client:
        await owned_client.fetch_ref("life", results[0])
        assert owned_client._ocr is not None
    assert owned_client._ocr is None


async def test_custom_document_sink_not_double_entered_and_run_error_parity(
    monkeypatch,
):
    class CustomSink:
        def __init__(self) -> None:
            self.enters = 0
            self.exits = 0
            self.saved = 0
            self.errors: list[ErrorRecord] = []

        async def __aenter__(self):
            self.enters += 1
            return self

        async def __aexit__(self, *exc):
            self.exits += 1
            return None

        async def iter_keys(self):
            if False:
                yield ("", "")

        async def save(self, doc, *, ref_url="", ref_title=""):
            self.saved += 1

        async def record_error(self, error: ErrorRecord):
            self.errors.append(error)

        async def start_run(self, scraper: str) -> int:
            return 1

        async def finish_run(self, run_id, docs, errors, llm_usage=None, stats=None):
            return None

    fake_spec = _make_fake_spec(_StreamingDummyScraper, code="sinktest", name="SINK")
    monkeypatch.setattr("legisbr.client.get_spec", lambda name: fake_spec)

    sink = CustomSink()
    async with AsyncClient() as client:
        async with client.scrape("sinktest", year=2024, limit=2, store=sink) as docs:
            got = [d async for d in docs]
        assert len(got) == 2
        res = await client.run("sinktest", year=2024, limit=2, store=sink)
        assert res.docs == 2
    assert sink.enters == 0
    assert sink.exits == 0
    assert sink.saved == 4

    # run() with types/limit catches fatal setup() errors into RunResult (matching scraper.run()),
    # while scrape() still propagates them.
    class FailingSetupScraper(_StreamingDummyScraper):
        async def setup(self) -> None:
            raise RuntimeError("setup boom")

    fail_spec = _make_fake_spec(FailingSetupScraper, code="failrun", name="FAILRUN")
    monkeypatch.setattr("legisbr.client.get_spec", lambda name: fail_spec)

    async with AsyncClient() as client:
        err_sink = CustomSink()
        r_plain = await client.run("failrun", year=2024, store=err_sink)
        assert r_plain.errors == 1
        r_limit = await client.run("failrun", year=2024, limit=2, store=err_sink)
        assert r_limit.errors == 1
        r_types = await client.run("failrun", year=2024, types=["Lei"], store=err_sink)
        assert r_types.errors == 1
        assert len(err_sink.errors) == 3

        with pytest.raises(RuntimeError, match="setup boom"):
            async with client.scrape("failrun", year=2024, limit=2) as docs:
                [d async for d in docs]

        # Eager limit validation.
        with pytest.raises(ValueError, match="limit"):
            async with client.scrape("failrun", year=2024, limit=-1) as _:
                pass
        with pytest.raises(ValueError, match="limit"):
            async with client.scrape("failrun", year=2024, limit=True) as _:  # type: ignore[arg-type]
                pass
        with pytest.raises(ValueError, match="limit"):
            await client.run("failrun", year=2024, limit=-1)
        with pytest.raises(ValueError, match="limit"):
            await client.run("failrun", year=2024, limit=True)  # type: ignore[arg-type]


async def test_list_refs_and_search_refs_edge_cases(monkeypatch):
    setup_calls = 0

    class MessyTitleScraper(_StreamingDummyScraper):
        async def setup(self) -> None:
            nonlocal setup_calls
            setup_calls += 1

        async def list_type(self, year, name, value):
            yield {
                "year": year,
                "type": name,
                "title": f"{name}\n  nº\t1/{year}  ",
                "document_url": f"https://example.org/{value}/{year}/1",
            }

    fake_spec = _make_fake_spec(
        MessyTitleScraper,
        code="messy",
        name="MESSY",
        capabilities=SearchCapabilities(native_year=True, native_type=True),
    )
    monkeypatch.setattr("legisbr.client.get_spec", lambda name: fake_spec)

    async with AsyncClient() as client:
        # types="Lei" (bare str) must raise TypeError.
        with pytest.raises(TypeError):
            [r async for r in client.list_refs("messy", year=2024, types="Lei")]  # type: ignore[arg-type]

        # types=[] must yield 0 refs (not all types!).
        empty_refs = [r async for r in client.list_refs("messy", year=2024, types=[])]
        assert empty_refs == []

        # search_refs(limit=0) short-circuits before setup(), after strict_native check.
        with pytest.raises(UnsupportedQueryError):
            [
                r
                async for r in client.search_refs(
                    "messy", year=2024, text="foo", limit=0, strict_native=True
                )
            ]
        assert setup_calls == 0
        zero = [
            r
            async for r in client.search_refs(
                "messy", year=2024, type="Lei", limit=0, strict_native=True
            )
        ]
        assert zero == []
        assert setup_calls == 0

        # list_refs cleans internal whitespace/newlines in titles.
        cleaned = [r async for r in client.list_refs("messy", year=2024, types=["Lei"])]
        assert len(cleaned) == 1
        assert cleaned[0].title == "Lei nº 1/2024"
        assert cleaned[0].raw_payload()["title"] == "Lei nº 1/2024"


async def test_client_owned_pdf_runner_lifecycle(monkeypatch):
    from legisbr.core.pdf import PdfRunner, active_pdf_runner

    seen_runners: list[PdfRunner | None] = []
    shutdown_calls: list[bool] = []
    orig_shutdown = PdfRunner.shutdown

    def spy_shutdown(self, *, wait: bool = False) -> None:
        shutdown_calls.append(wait)
        orig_shutdown(self, wait=wait)

    monkeypatch.setattr(PdfRunner, "shutdown", spy_shutdown)

    class PdfContextScraper(_StreamingDummyScraper):
        async def fetch(self, ref):
            seen_runners.append(active_pdf_runner.get())
            return await super().fetch(ref)

    fake_spec = _make_fake_spec(PdfContextScraper, code="pdfctx", name="PDFCTX")
    monkeypatch.setattr("legisbr.client.get_spec", lambda name: fake_spec)

    client = AsyncClient(pdf_executor="thread", pdf_workers=1)
    async with client:
        # Metadata-only calls do not allocate PdfRunner.
        refs = [r async for r in client.list_refs("pdfctx", year=2024, types=["Lei"])]
        assert client._pdf_runner is None

        # fetch_ref allocates and binds owned PdfRunner.
        await client.fetch_ref("pdfctx", refs[0])
        runner = client._pdf_runner
        assert isinstance(runner, PdfRunner)
        assert seen_runners == [runner]
        assert active_pdf_runner.get() is None

        # scrape and run reuse the same owned PdfRunner.
        async with client.scrape("pdfctx", year=2024, types=["Lei"], limit=1) as docs:
            _ = [d async for d in docs]
        after_scrape = len(seen_runners)
        assert after_scrape >= 2
        await client.run("pdfctx", year=2024, types=["Lei"], limit=1)
        assert len(seen_runners) > after_scrape
        assert all(r is runner for r in seen_runners)
        assert active_pdf_runner.get() is None

    # close() shut down the owned PdfRunner and cleared reference.
    assert client._pdf_runner is None
    assert len(shutdown_calls) == 1


async def test_fetch_many_semaphore_order_does_not_starve_fast_source(monkeypatch):
    slow_release = asyncio.Event()
    fast_done = asyncio.Event()

    class SlowSourceScraper(BaseScraper):
        name = "SLOW_SRC"
        base_url = "https://slow.example"

        async def fetch(self, ref):
            await slow_release.wait()
            return document(title=ref["title"], year=2024)

    class FastSourceScraper(BaseScraper):
        name = "FAST_SRC"
        base_url = "https://fast.example"

        async def fetch(self, ref):
            fast_done.set()
            return document(title=ref["title"], year=2024)

    slow_spec = _make_fake_spec(
        SlowSourceScraper, code="slow", name="SLOW_SRC", workers=1
    )
    fast_spec = _make_fake_spec(
        FastSourceScraper, code="fast", name="FAST_SRC", workers=4
    )
    specs = {"slow": slow_spec, "fast": fast_spec}
    monkeypatch.setattr("legisbr.client.get_spec", lambda name: specs[str(name)])

    refs = [
        NormRef.from_raw(
            "slow", {"title": "Slow 1", "document_url": "https://slow.example/1"}
        ),
        NormRef.from_raw(
            "slow", {"title": "Slow 2", "document_url": "https://slow.example/2"}
        ),
        NormRef.from_raw(
            "fast", {"title": "Fast 1", "document_url": "https://fast.example/1"}
        ),
    ]

    async with AsyncClient() as client:
        task = asyncio.create_task(client.fetch_many(refs, concurrency=2))
        # Fast source MUST complete while Slow 1 is still blocked and Slow 2 is queued on slow's s_sem!
        await asyncio.wait_for(fast_done.wait(), timeout=1.0)
        slow_release.set()
        docs = await asyncio.wait_for(task, timeout=2.0)
        assert [d.title for d in docs] == ["Slow 1", "Slow 2", "Fast 1"]


async def test_async_client_get_blank_number_uses_limit_one(monkeypatch):
    seen_limits: list[int | None] = []

    fake_spec = _make_fake_spec(
        _StreamingDummyScraper, code="blanknum", name="BLANKNUM"
    )
    monkeypatch.setattr("legisbr.client.get_spec", lambda name: fake_spec)

    async with AsyncClient() as client:
        orig_search = client.search

        async def spy_search(*args, **kwargs):
            seen_limits.append(kwargs.get("limit"))
            return await orig_search(*args, **kwargs)

        monkeypatch.setattr(client, "search", spy_search)
        doc = await client.get("blanknum", year=2024, number="   ")
        assert doc.year == 2024
        assert seen_limits == [1]


async def test_async_client_ocr_dpi_default_low_memory_thread_ocr_and_aclosing(
    monkeypatch,
):
    import io
    from contextlib import aclosing

    import pypdf
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.models.function import FunctionModel

    from legisbr.core import pdf as pdf_mod
    from legisbr.core.ocr import OCR

    # Default AsyncClient._ocr_dpi matches OCR's 120 DPI default (same as low_memory).
    assert AsyncClient()._ocr_dpi == 120
    assert AsyncClient(low_memory=True)._ocr_dpi == 120

    # 1. Early break / aclose on list_refs() (both list_type and list_documents) and
    # search_refs() deterministically runs inner generator finally blocks immediately.
    closed: list[str] = []

    class ClosingTypedScraper(BaseScraper):
        name = "CLOSING_TYPED"
        base_url = "https://closing.example"
        types = {"Lei": "lei"}

        async def list_type(self, year, name, value):
            try:
                for i in range(10):
                    yield {
                        "year": year,
                        "type": name,
                        "title": f"Lei {i}",
                        "document_url": f"https://closing.example/{i}",
                    }
            finally:
                closed.append("list_type")

        async def fetch(self, ref):
            return document(
                title=ref["title"],
                year=ref["year"],
                document_url=ref["document_url"],
            )

    class ClosingDocsScraper(BaseScraper):
        name = "CLOSING_DOCS"
        base_url = "https://closing.example"

        async def list_documents(self, year):
            try:
                for i in range(10):
                    yield {
                        "year": year,
                        "type": "Lei",
                        "title": f"Doc {i}",
                        "document_url": f"https://closing.example/d/{i}",
                    }
            finally:
                closed.append("list_documents")

        async def search_refs(self, query, *, strict_native=False, on_error=None):
            try:
                for i in range(10):
                    yield {
                        "year": 2024,
                        "type": "Lei",
                        "title": f"Search {i}",
                        "document_url": f"https://closing.example/s/{i}",
                    }
            finally:
                closed.append("search_refs")

        async def fetch(self, ref):
            return document(
                title=ref["title"],
                year=ref["year"],
                document_url=ref["document_url"],
            )

    typed_spec = _make_fake_spec(
        ClosingTypedScraper, code="cltyped", name="CLOSING_TYPED"
    )
    docs_spec = _make_fake_spec(ClosingDocsScraper, code="cldocs", name="CLOSING_DOCS")

    # 2. AsyncClient(low_memory=True) with OCR must NEVER spawn ProcessPoolExecutor.
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=595, height=842)
    buf = io.BytesIO()
    writer.write(buf)
    sample_pdf = buf.getvalue()

    class LowMemOcrScraper(BaseScraper):
        name = "LOWMEM_OCR"
        base_url = "https://ocr.example"

        async def fetch(self, ref):
            assert self.ocr is not None
            md = await self.ocr.pdf(sample_pdf)
            return document(
                year=2024,
                title=ref["title"],
                document_url=ref["document_url"],
                text_markdown=md,
            )

    ocr_spec = _make_fake_spec(
        LowMemOcrScraper, code="lmocr", name="LOWMEM_OCR", needs_ocr=True
    )
    specs = {"cltyped": typed_spec, "cldocs": docs_spec, "lmocr": ocr_spec}
    monkeypatch.setattr("legisbr.client.get_spec", lambda name: specs[str(name)])

    async def real_run_pdf_task(
        function, *args, executor="auto", max_workers=None, **kwargs
    ):
        runner = pdf_mod._resolve_runner(executor, max_workers)
        return await runner.run(function, *args, **kwargs)

    def fail_process_pool(*args, **kwargs):
        raise AssertionError(
            "ProcessPoolExecutor must not be spawned under low_memory=True"
        )

    monkeypatch.setattr(pdf_mod, "run_pdf_task", real_run_pdf_task)
    monkeypatch.setattr(pdf_mod, "ProcessPoolExecutor", fail_process_pool)

    ocr = OCR("test", batch_size=1, concurrency=2)

    async def respond(messages, info):
        return ModelResponse(
            parts=[TextPart("Art. 1º Texto OCR em cliente low_memory sem processos.")]
        )

    with ocr.agent.override(model=FunctionModel(respond)):
        async with AsyncClient(low_memory=True, ocr=ocr) as client:
            async with aclosing(client.list_refs("cltyped", year=2024)) as gen:
                first = await anext(gen)
                assert first.title == "Lei 0"
            assert closed == ["list_type"]

            async with aclosing(client.list_refs("cldocs", year=2024)) as gen:
                first = await anext(gen)
                assert first.title == "Doc 0"
            assert closed == ["list_type", "list_documents"]

            async with aclosing(client.search_refs("cldocs", year=2024)) as gen:
                first = await anext(gen)
                assert first.title == "Search 0"
            assert closed == ["list_type", "list_documents", "search_refs"]

            doc = await client.fetch_ref(
                "lmocr",
                {"title": "Lei OCR", "document_url": "https://ocr.example/1.pdf"},
            )
            assert "low_memory" in doc.text_markdown
            assert doc.raw is None


async def test_async_client_close_marks_closed_before_await_preventing_leaks(
    monkeypatch,
):
    """#31: Concurrent operations during AsyncClient.close() must fail immediately and leak nothing."""
    from legisbr.registry import get_spec

    client = AsyncClient(ocr="openai:gpt-4.1-mini")
    spec_ac = get_spec("ac")
    spec_sp = get_spec("sp")
    http_ac = client._get_http_client(spec_ac)

    entered_close = asyncio.Event()
    allow_finish = asyncio.Event()
    real_close = http_ac.close

    async def slow_close() -> None:
        entered_close.set()
        await allow_finish.wait()
        await real_close()

    http_ac.close = slow_close  # type: ignore[method-assign]
    close_task = asyncio.create_task(client.close())
    await entered_close.wait()

    # Client is already marked closed while awaiting http_ac.close().
    assert client._closed is True
    with pytest.raises(RuntimeError, match="Client is closed"):
        client._get_http_client(spec_sp)
    with pytest.raises(RuntimeError, match="Client is closed"):
        client._ensure_pdf_runner()
    with pytest.raises(RuntimeError, match="Client is closed"):
        await client._ensure_ocr(spec_sp)
    with pytest.raises(RuntimeError, match="Client is closed"):
        await client.__aenter__()

    allow_finish.set()
    await close_task
    assert client._http_clients == {}
    assert client._pdf_runner is None
    assert client._ocr is None


async def test_async_client_run_with_types_uses_scraper_run_and_survives_save_error(
    monkeypatch,
):
    """#32: AsyncClient.run(..., types=[...], limit=None) delegates to scraper.run(types=types)."""
    from contextlib import asynccontextmanager

    stream_called = False
    run_types_seen: list[object] = []

    class ThreeDocsScraper(BaseScraper):
        name = "THREE_DOCS"
        base_url = "https://example.org"
        types = {"Lei": 1, "Decreto": 2}
        capabilities = SearchCapabilities(native_year=True, native_type=True)

        async def list_type(self, year, name, value):
            for i in range(1, 4):
                yield {
                    "year": year,
                    "type": name,
                    "title": f"{name} nº {i}/{year}",
                    "document_url": f"https://example.org/{name.lower()}/{i}",
                }

        async def fetch(self, ref):
            return document(
                year=ref["year"],
                type=ref["type"],
                title=ref["title"],
                document_url=ref["document_url"],
            )

        async def run(self, *, types=None):
            run_types_seen.append(types)
            return await super().run(types=types)

        @asynccontextmanager
        async def stream(self, **kwargs):
            nonlocal stream_called
            stream_called = True
            async with super().stream(**kwargs) as docs:
                yield docs

    class FailFirstSaveSink:
        def __init__(self) -> None:
            self.saved: list[str] = []
            self.errors: list[ErrorRecord] = []
            self.calls = 0

        async def iter_keys(self):
            if False:
                yield ("", "")

        async def save(self, doc, *, ref_url="", ref_title=""):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("save boom on first doc")
            self.saved.append(doc.title)

        async def record_error(self, error: ErrorRecord):
            self.errors.append(error)

        async def start_run(self, scraper: str) -> int:
            return 1

        async def finish_run(self, run_id, docs, errors, llm_usage=None, stats=None):
            return None

    fake_spec = _make_fake_spec(
        ThreeDocsScraper,
        code="threedocs",
        name="THREE_DOCS",
        workers=1,
        capabilities=ThreeDocsScraper.capabilities,
    )
    monkeypatch.setattr("legisbr.client.get_spec", lambda name: fake_spec)

    sink = FailFirstSaveSink()
    async with AsyncClient(workers=1) as client:
        result = await client.run("threedocs", year=2024, types=["Lei"], store=sink)

    assert stream_called is False
    assert run_types_seen == [["Lei"]]
    assert result.docs == 2
    assert result.errors == 1
    assert len(sink.saved) == 2
    assert all(title.startswith("Lei ") for title in sink.saved)
    assert len(sink.errors) == 1
    assert sink.errors[0].url == "https://example.org/lei/1"


def test_close_sync_client_resources_on_loop_thread_tracks_shutdown_task():
    """#46: Loop-thread shutdown task is retained in _SHUTDOWN_TASKS until completion."""
    from legisbr import client as client_mod
    from legisbr._sync import _LoopThread

    lt = _LoopThread(name="legisbr-sync-shutdown-task")
    ac = AsyncClient()
    observed_tracked = False
    entered_close = asyncio.Event()
    orig_close = ac.close

    async def tracked_close() -> None:
        nonlocal observed_tracked
        observed_tracked = bool(client_mod._SHUTDOWN_TASKS)
        entered_close.set()
        await orig_close()

    ac.close = tracked_close  # type: ignore[method-assign]

    async def trigger_on_loop() -> None:
        client_mod._close_sync_client_resources(ac, lt)
        await entered_close.wait()

    lt.submit(trigger_on_loop())
    thread = lt._thread
    if thread is not None:
        thread.join(timeout=2.0)
    assert thread is None or not thread.is_alive()
    assert observed_tracked is True
    assert not client_mod._SHUTDOWN_TASKS


async def test_client_forwards_and_validates_max_response_bytes():
    from legisbr.client import Client

    async with AsyncClient() as default_client:
        assert default_client.max_response_bytes is None
        assert (
            default_client._get_http_client(get_spec("sp")).max_response_bytes is None
        )

    limit = 64 * 1024 * 1024
    async with AsyncClient(max_response_bytes=limit) as capped_client:
        assert capped_client.max_response_bytes == limit
        assert capped_client._init_kwargs["max_response_bytes"] == limit
        http = capped_client._get_http_client(get_spec("sp"))
        assert http.max_response_bytes == limit

    with Client(max_response_bytes=limit) as sync_client:
        assert sync_client.max_response_bytes == limit
        assert sync_client._init_kwargs["max_response_bytes"] == limit
        http = sync_client._async_client._get_http_client(get_spec("sp"))
        assert http.max_response_bytes == limit

    for bad in (0, -10, True, False, 1.5):
        with pytest.raises(ValueError, match="max_response_bytes"):
            AsyncClient(max_response_bytes=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_response_bytes"):
            Client(max_response_bytes=bad)  # type: ignore[arg-type]


async def test_client_get_and_fetch_ref_pb_skip_assuntonorma():
    """#25: AsyncClient.get(Source.PB, ...) and fetch_ref must not hit /api/norma/assuntonorma/."""
    import json

    from legisbr import Source

    doc_url = (
        "https://sapl3.al.pb.leg.br/media/sapl/public/normajuridica/2024/1/lei_123.html"
    )
    html_body = (
        "<html><body><h1>Lei Ordinária nº 123/2024</h1>"
        "<p>Art. 1º Dispõe sobre a transparência administrativa no Estado da Paraíba "
        "e dá outras providências correlatas.</p></body></html>"
    ).encode()
    search_payload = json.dumps(
        {
            "pagination": {"total_pages": 1},
            "results": [
                {
                    "id": 123,
                    "numero": "123",
                    "ano": 2024,
                    "tipo": 2,
                    "__str__": "Lei Ordinária nº 123/2024",
                    "ementa": "Dispõe sobre transparência administrativa.",
                    "assuntos": [1, 2],
                    "data": "2024-03-15",
                    "texto_integral": doc_url,
                }
            ],
        }
    ).encode()

    # 1. AsyncClient.get(Source.PB, ...) runs native search_refs + fetch_ref without assuntonorma.
    get_urls: list[str] = []

    async def fake_pb_request(url: str, *args, **kwargs) -> Response:
        if "assuntonorma" in url:
            raise AssertionError(f"Unexpected assuntonorma request: {url}")
        get_urls.append(url)
        if "/api/norma/normajuridica/" in url:
            return Response(
                url, 200, {"Content-Type": "application/json"}, search_payload
            )
        if url == doc_url:
            return Response(url, 200, {"Content-Type": "text/html"}, html_body)
        raise AssertionError(f"Unexpected PB URL: {url}")

    async with AsyncClient() as client:
        pb_http = client._get_http_client(get_spec(Source.PB))
        pb_http.request = fake_pb_request  # type: ignore[method-assign]
        doc = await client.get(Source.PB, year=2024, number=123)
        assert doc.title == "Lei Ordinária nº 123/2024"
        assert "Art. 1º" in doc.text_markdown
        assert any("/api/norma/normajuridica/" in u for u in get_urls)
        assert doc_url in get_urls
        assert not any("assuntonorma" in u for u in get_urls)

    # 2. Direct AsyncClient.fetch_ref(Source.PB, ...) on a fresh client also skips assuntonorma.
    fetch_urls: list[str] = []

    async def fake_pb_fetch_request(url: str, *args, **kwargs) -> Response:
        if "assuntonorma" in url:
            raise AssertionError(f"Unexpected assuntonorma request: {url}")
        fetch_urls.append(url)
        if url == doc_url:
            return Response(url, 200, {"Content-Type": "text/html"}, html_body)
        raise AssertionError(f"Unexpected PB URL: {url}")

    async with AsyncClient() as client:
        pb_http = client._get_http_client(get_spec(Source.PB))
        pb_http.request = fake_pb_fetch_request  # type: ignore[method-assign]
        doc2 = await client.fetch_ref(
            Source.PB,
            {
                "year": 2024,
                "type": "Lei Ordinária",
                "title": "Lei Ordinária nº 123/2024",
                "situation": "Não consta revogação expressa",
                "document_url": doc_url,
                "_pdf_link": doc_url,
            },
        )
        assert doc2.title == "Lei Ordinária nº 123/2024"
        assert "Art. 1º" in doc2.text_markdown
        assert fetch_urls == [doc_url]


async def test_client_per_source_url_validator_mapping_and_arg_validation():
    """#28 + validation: per-source url_validator mapping isolates HttpClients and rejects bad args."""
    from legisbr.client import Client
    from legisbr.registry import Source

    def fed_val(url: str) -> None:
        return None

    def sp_val(url: str) -> None:
        return None

    async with AsyncClient(
        url_validator={Source.FEDERAL: fed_val, Source.SP: sp_val}
    ) as client:
        assert (
            client._get_http_client(get_spec(Source.FEDERAL)).url_validator is fed_val
        )
        assert client._get_http_client(get_spec(Source.SP)).url_validator is sp_val
        with pytest.raises(ValueError, match="No URL validator configured"):
            client._get_http_client(get_spec(Source.AC))

    with Client(url_validator={Source.SP: sp_val}) as sync_client:
        assert sync_client.url_validator == {Source.SP: sp_val}
        assert (
            sync_client._async_client._get_http_client(
                get_spec(Source.SP)
            ).url_validator
            is sp_val
        )

    for bad_rps in (float("nan"), float("inf"), float("-inf"), 0, -1, True):
        with pytest.raises(ValueError, match="rps"):
            AsyncClient(rps=bad_rps)  # type: ignore[arg-type]
    for bad_workers in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="workers"):
            AsyncClient(workers=bad_workers)  # type: ignore[arg-type]
    for bad_cache in (0, -2, True, 2.5):
        with pytest.raises(ValueError, match="image_cache_mb"):
            AsyncClient(image_cache_mb=bad_cache)  # type: ignore[arg-type]
    for bad_pdf_workers in (-1, True, 1.5):
        with pytest.raises(ValueError, match="pdf_workers"):
            AsyncClient(pdf_workers=bad_pdf_workers)  # type: ignore[arg-type]
    # pdf_workers=0 is explicitly valid (thread mode).
    assert AsyncClient(pdf_workers=0).pdf_workers == 0

    async with AsyncClient() as client:
        with pytest.raises(ValueError, match="concurrency"):
            await client.fetch_many([], concurrency=1.5)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="limit"):
            await client.run("sp", year=2024, limit=1.5)  # type: ignore[arg-type]


async def test_get_scraper_close_race_and_setup_visibility(monkeypatch):
    """#30: _get_scraper rejects closed client after setup(), closes http, and never caches un-setup scraper."""
    entered_setup = asyncio.Event()
    finish_setup = asyncio.Event()
    setup_done_flag = False
    http_closed = 0

    class SlowSetupScraper(BaseScraper):
        name = "SLOW_SETUP"
        base_url = "https://example.org"

        async def setup(self) -> None:
            nonlocal setup_done_flag
            entered_setup.set()
            await finish_setup.wait()
            setup_done_flag = True

        async def list_documents(self, year):
            if False:
                yield {}

    spec = _make_fake_spec(SlowSetupScraper, code="slowsetup", name="SLOW_SETUP")

    # 1. Closing client while setup() is awaiting raises RuntimeError and leaves caches empty.
    client = AsyncClient()
    http = client._get_http_client(spec)
    real_http_close = http.close

    async def spy_http_close() -> None:
        nonlocal http_closed
        http_closed += 1
        await real_http_close()

    http.close = spy_http_close  # type: ignore[method-assign]
    task = asyncio.create_task(client._get_scraper(spec, ensure_setup=True))
    await entered_setup.wait()
    await client.close()
    finish_setup.set()
    with pytest.raises(RuntimeError, match="Client is closed"):
        await task
    assert client._scrapers == {}
    assert client._setup_done == set()
    assert http_closed >= 2  # once in client.close(), once in _get_scraper cleanup

    # 2. Concurrent ensure_setup=False waits until ensure_setup=True finishes (no un-setup leak).
    entered_setup.clear()
    finish_setup.clear()
    setup_done_flag = False
    async with AsyncClient() as client2:
        t_setup = asyncio.create_task(client2._get_scraper(spec, ensure_setup=True))
        await entered_setup.wait()
        assert spec.code not in client2._scrapers
        t_nosetup = asyncio.create_task(client2._get_scraper(spec, ensure_setup=False))
        await asyncio.sleep(0.01)
        assert not t_nosetup.done()
        finish_setup.set()
        s1, s2 = await asyncio.gather(t_setup, t_nosetup)
        assert s1 is s2
        assert setup_done_flag is True

    # 3. Failed setup() does not leave a broken scraper cached.
    class FlakySetupScraper(BaseScraper):
        name = "FLAKY_SETUP"
        base_url = "https://example.org"
        attempts = 0

        async def setup(self) -> None:
            FlakySetupScraper.attempts += 1
            if FlakySetupScraper.attempts == 1:
                raise RuntimeError("transient setup error")

    flaky_spec = _make_fake_spec(FlakySetupScraper, code="flakys", name="FLAKY_SETUP")
    async with AsyncClient() as client3:
        with pytest.raises(RuntimeError, match="transient setup error"):
            await client3._get_scraper(flaky_spec, ensure_setup=True)
        assert flaky_spec.code not in client3._scrapers
        s_ok = await client3._get_scraper(flaky_spec, ensure_setup=True)
        assert isinstance(s_ok, FlakySetupScraper)
        assert FlakySetupScraper.attempts == 2


async def test_list_refs_scopes_yearless_scraper_and_routes_custom_iter_year_refs(
    monkeypatch,
):
    """#34 & #40: list_refs narrows yearless scraper years without mutating cache and uses _iter_year_refs."""
    seen_yearless_ranges: list[range] = []
    seen_yearless_cur_years: list[int | None] = []

    class YearlessScopedScraper(BaseScraper):
        name = "YEARLESS_SCOPED"
        base_url = "https://example.org"
        yearless = True

        async def list_documents(self, year: int | None):
            seen_yearless_ranges.append(self.years)
            seen_yearless_cur_years.append(year)
            for yr in (2022, 2024):
                yield {
                    "year": yr,
                    "type": "Portaria",
                    "title": f"Portaria {yr}",
                    "document_url": f"https://example.org/{yr}",
                }

    yearless_spec = ScraperSpec(
        name="YEARLESS_SCOPED",
        cls_name="YearlessScopedScraper",
        cls_path=f"{YearlessScopedScraper.__module__}:YearlessScopedScraper",
        code="yls",
        scope="environment",
        aliases=("yls",),
        start_year=2020,
        _cls=YearlessScopedScraper,
    )

    custom_iter_calls: list[tuple[int | None, object]] = []

    class CustomIterYearRefsScraper(BaseScraper):
        name = "CUSTOM_ITER"
        base_url = "https://example.org"
        types = {"Lei": 1, "Decreto": 2}

        async def list_documents(self, year: int | None):
            raise AssertionError(
                "list_documents must be bypassed by custom _iter_year_refs"
            )
            yield {}  # pragma: no cover

        async def _iter_year_refs(self, year: int | None, types):
            custom_iter_calls.append((year, types))
            yield {
                "year": year,
                "type": "Lei",
                "title": f"Lei Narrowed/{year}",
                "document_url": f"https://example.org/lei/{year}",
            }

    custom_spec = _make_fake_spec(
        CustomIterYearRefsScraper,
        code="citer",
        name="CUSTOM_ITER",
        capabilities=SearchCapabilities(native_year=True, native_type=True),
    )
    specs = {"yls": yearless_spec, "citer": custom_spec}
    monkeypatch.setattr("legisbr.client.get_spec", lambda name: specs[str(name)])

    async with AsyncClient() as client:
        # #34: Narrowed yearless list_refs builds a year-scoped scraper with years=range(2024, 2025).
        narrowed = [r async for r in client.list_refs("yls", year=2024)]
        assert [r.year for r in narrowed] == [2024]
        assert seen_yearless_ranges == [range(2024, 2025)]
        assert seen_yearless_cur_years == [None]
        assert "yls" not in client._scrapers  # cached scraper untouched

        # Un-narrowed call uses spec.years and caches normally.
        full = [r async for r in client.list_refs("yls")]
        assert [r.year for r in full] == [2022, 2024]
        assert seen_yearless_ranges[-1] == yearless_spec.years
        assert "yls" in client._scrapers

        # #40: Custom _iter_year_refs is invoked even when list_documents is overridden.
        typed_refs = [
            r async for r in client.list_refs("citer", year=2024, types=["Lei"])
        ]
        assert len(typed_refs) == 1
        assert typed_refs[0].title == "Lei Narrowed/2024"
        assert custom_iter_calls == [(2024, ["Lei"])]


async def test_fetch_ref_copies_url_when_document_url_blank_and_run_limit_preserves_stream_errors(
    monkeypatch,
):
    """#29 (client) & #8: blank document_url falls back to url; run(limit=N) preserves per-doc stream errors."""
    from contextlib import asynccontextmanager

    seen_urls: list[str] = []

    class BlankUrlAndBoundedRunScraper(BaseScraper):
        name = "BOUNDED"
        base_url = "https://example.org"

        async def fetch(self, ref):
            seen_urls.append(ref["document_url"])
            return document(
                year=2024,
                type="Lei",
                title=ref.get("title", "Lei 1/2024"),
                document_url=ref["document_url"],
            )

        @asynccontextmanager
        async def stream(
            self, *, types=None, limit=None, drop_raw=False, run_setup=True
        ):
            self._result = legisbr.RunResult()
            self._run_id = await self.store.start_run(self.name)
            try:

                async def _docs():
                    # Simulate per-doc save error handled inside BaseScraper.stream() (#8)
                    # followed by 2 successful docs.
                    await self.error(
                        {
                            "year": 2024,
                            "type": "Lei",
                            "title": "Lei 1/2024",
                            "document_url": "https://example.org/lei/1",
                        },
                        RuntimeError("save boom on first doc"),
                    )
                    for idx in (2, 3):
                        d = document(
                            year=2024,
                            type="Lei",
                            title=f"Lei {idx}/2024",
                            document_url=f"https://example.org/lei/{idx}",
                        )
                        await self.store.save(
                            d, ref_url=d.document_url, ref_title=d.title
                        )
                        self._result.docs += 1
                        yield d
                        if limit is not None and self._result.docs >= limit:
                            return

                yield _docs()
            finally:
                await self.store.finish_run(
                    self._run_id, self._result.docs, self._result.errors, {}, {}
                )

    class RecordingSink:
        def __init__(self) -> None:
            self.saved: list[str] = []
            self.errors: list[ErrorRecord] = []

        async def iter_keys(self):
            if False:
                yield ("", "")

        async def save(self, doc, *, ref_url="", ref_title=""):
            self.saved.append(doc.title)

        async def record_error(self, error: ErrorRecord):
            self.errors.append(error)

        async def start_run(self, scraper: str) -> int:
            return 1

        async def finish_run(self, run_id, docs, errors, llm_usage=None, stats=None):
            return None

    fake_spec = _make_fake_spec(
        BlankUrlAndBoundedRunScraper, code="bounded", name="BOUNDED"
    )
    monkeypatch.setattr("legisbr.client.get_spec", lambda name: fake_spec)

    async with AsyncClient() as client:
        # #29: empty/whitespace document_url falls back to stripped url.
        doc = await client.fetch_ref(
            "bounded",
            {
                "document_url": "   ",
                "url": "  https://example.org/lei/99  ",
                "title": "Lei 99/2024",
            },
        )
        assert doc.document_url == "https://example.org/lei/99"
        assert seen_urls == ["https://example.org/lei/99"]

        # #8: AsyncClient.run(limit=2) preserves full ErrorRecord metadata and finishes remaining docs.
        sink = RecordingSink()
        res = await client.run("bounded", year=2024, limit=2, store=sink)
        assert res.docs == 2
        assert res.errors == 1
        assert sink.saved == ["Lei 2/2024", "Lei 3/2024"]
        assert len(sink.errors) == 1
        assert sink.errors[0].url == "https://example.org/lei/1"
        assert sink.errors[0].title == "Lei 1/2024"
