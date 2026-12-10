"""Unit tests for the ``legisbr`` CLI (list, run, search, query, index, export, import-json, stats, mcp)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from dataclasses import replace
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from test_store import document

from legisbr import cli
from legisbr.core.scraper import BaseScraper
from legisbr.core.store import Store
from legisbr.registry import SCRAPERS, ScraperSpec, Source
from legisbr.settings import Settings


def test_selection_aliases_and_unknown_names():
    assert cli.select_scrapers(["PB"])[0].name == "PARAIBA"
    assert cli.select_scrapers(["federal"])[0].name == "LEGISLACAO_FEDERAL"
    assert cli.select_scrapers(["camara"])[0].name == "LEGISLACAO_FEDERAL"
    assert len(cli.select_scrapers(["federal", "Camara"])) == 1
    assert len(cli.select_scrapers(["Conama", "CONAMASCRAPER"])) == 1
    with pytest.raises(ValueError, match="Unknown"):
        cli.select_scrapers(["misspelled"])
    assert len(SCRAPERS) == 30


def test_registry_years_and_bahia_rate():
    bahia = cli.select_scrapers(["BA"])[0]
    assert 0 < bahia.rps <= 5
    assert bahia.years.start == 1891 and bahia.years.stop == datetime.now().year + 1


def test_parana_stays_under_its_block_and_lists_without_session_state():
    parana = cli.select_scrapers(["PR"])[0]
    assert parana.rps * 60 < 20
    assert parana.pause_on_403 >= 30 * 60
    assert parana.disable_cookies
    assert parana.workers >= 20


def test_parse_years_range():
    assert cli.parse_years_range("2020:2024") == range(2020, 2025)
    assert cli.parse_years_range("2024") == range(2024, 2025)
    with pytest.raises(ValueError, match="start > end"):
        cli.parse_years_range("2025:2020")
    with pytest.raises(ValueError, match="START:END"):
        cli.parse_years_range("2020:2022:2024")


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["run"],
        ["run", "--all", "-s", "AC"],
        ["run", "-s", "AC", "--year", "2024", "--years", "2020:2024"],
    ],
)
def test_cli_requires_valid_selection_and_flags(argv):
    with pytest.raises(SystemExit) as exc:
        cli.parse_args(argv)
    assert exc.value.code == 2


def test_list_markdown_and_json_and_lazy_imports(capsys):
    assert cli.main(["list"]) == 0
    md_out = capsys.readouterr().out
    assert md_out.startswith("| Code | Name |")
    assert "| federal | LEGISLACAO_FEDERAL |" in md_out
    assert "| Camara |" in md_out
    assert "| ac | ACRE |" in md_out

    assert cli.main(["list", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 30
    codes = {row["code"] for row in payload}
    assert {"federal", "conama", "icmbio", "sp", "ac", "ba", "pr"} <= codes
    assert "camara" not in codes

    # Fresh subprocess verifies `legisbr list` never imports heavy libraries.
    code = (
        "import sys, time; from legisbr.cli import main; "
        "t = time.perf_counter(); rc = main(['list']); dt = (time.perf_counter() - t) * 1000; "
        "assert rc == 0; "
        "forbidden = ('aiohttp', 'bs4', 'pydantic', 'pypdfium2', 'PIL', 'pypdf', 'pyarrow', 'mcp'); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Heavy modules imported: {loaded}'; "
        "print(f'OK {dt:.1f}ms')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
    assert "OK " in proc.stdout

    # python -m legisbr list works end-to-end.
    mod_proc = subprocess.run(
        [sys.executable, "-m", "legisbr", "list", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert len(json.loads(mod_proc.stdout)) == 30


@pytest.mark.parametrize("failed", [False, True])
async def test_exit_code_reflects_scraper_failure(monkeypatch, failed):
    monkeypatch.setattr(cli, "run_scraper", AsyncMock(return_value=not failed))
    assert await cli.async_main(
        ["run", "-s", "AC"], settings=Settings(llm_model="")
    ) == int(failed)


async def test_run_flags_no_raw_fts_low_memory_and_years_range(tmp_path, monkeypatch):
    observed: dict = {}

    class SpyScraper(BaseScraper):
        name = "SPY"
        base_url = "https://example.org"

        async def list_documents(self, year):
            yield {
                "year": year,
                "type": "Lei",
                "title": f"Lei 1/{year}",
                "document_url": f"https://example.org/{year}/1",
            }

        async def fetch(self, ref):
            observed["years"] = self.years
            observed["workers"] = self.workers
            observed["pdf_executor"] = self.pdf_executor
            observed["pdf_workers"] = self.pdf_workers
            observed["save_raw"] = self.store.save_raw
            observed["fts"] = self.store.fts
            observed["low_memory"] = self.store.low_memory
            return document(
                title=ref["title"],
                year=ref["year"],
                raw=b"<html>body</html>",
                raw_ext=".html",
            )

    spec = ScraperSpec(
        name="SPY",
        cls_name="SpyScraper",
        cls_path="tests.test_cli:SpyScraper",
        code="spy",
        scope="state",
        aliases=("spy",),
        start_year=2020,
        workers=16,
        _cls=SpyScraper,
    )
    monkeypatch.setattr(cli, "SCRAPERS", [spec])
    cfg = Settings(llm_model="", save_dir=tmp_path)
    rc = await cli.async_main(
        [
            "run",
            "-s",
            "spy",
            "--years",
            "2023:2024",
            "--no-raw",
            "--fts",
            "--low-memory",
            "--pdf-executor",
            "process",
        ],
        settings=cfg,
    )
    assert rc == 0
    assert observed == {
        "years": range(2023, 2025),
        "workers": 4,
        "pdf_executor": "thread",  # low-memory forces thread mode
        "pdf_workers": 1,
        "save_raw": False,
        "fts": True,
        "low_memory": True,
    }
    db = spec.database_path(tmp_path)
    async with Store(db) as store:
        assert len(await store.keys()) == 2
        hits = await store.search("administracao")
        assert len(hits) == 2
    # --no-raw skipped writing any raw HTML files on disk
    assert not list((db.parent).rglob("*.html"))


async def test_cleanup_failure_sets_exit_one(tmp_path, monkeypatch):
    class BrokenCleanup(BaseScraper):
        name = "BROKEN"
        base_url = "https://example.org"

        async def list_documents(self, year):
            if False:
                yield {}

        async def __aexit__(self, *exc):
            await super().__aexit__(*exc)
            raise RuntimeError("cleanup failed")

    spec = ScraperSpec(
        name="BROKEN",
        cls_name="BrokenCleanup",
        cls_path="tests.test_cli:BrokenCleanup",
        code="bad",
        scope="state",
        aliases=("bad",),
        start_year=2024,
        _cls=BrokenCleanup,
    )
    monkeypatch.setattr(cli, "SCRAPERS", [spec])
    cfg = Settings(llm_model="", save_dir=tmp_path, log_dir=tmp_path / "logs")
    assert await cli.async_main(["run", "-s", "bad"], settings=cfg) == 1
    assert (tmp_path / "logs" / "BROKEN.log").exists()


async def test_import_and_export_jsonl_and_parquet_single_file(tmp_path, monkeypatch):
    import pyarrow.parquet as pq

    spec = SCRAPERS[3]
    cfg = Settings(save_dir=tmp_path)
    database = spec.database_path(tmp_path)
    source = database.parent / "2024/data.json"
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps([document().model_dump()]), encoding="utf-8")
    monkeypatch.setattr(cli, "SCRAPERS", [spec])

    assert await cli.async_main(["import-json", "-s", "AC"], settings=cfg) == 0

    out_jsonl = tmp_path / "export_jsonl"
    assert (
        await cli.async_main(
            ["export", "-s", "AC", "--out", str(out_jsonl)], settings=cfg
        )
        == 0
    )
    assert (
        json.loads((out_jsonl / "2024/data.jsonl").read_text(encoding="utf-8"))["title"]
        == document().title
    )

    out_pq = tmp_path / "export_pq"
    assert (
        await cli.async_main(
            [
                "export",
                "-s",
                "AC",
                "--format",
                "parquet",
                "--single-file",
                "--out",
                str(out_pq),
            ],
            settings=cfg,
        )
        == 0
    )
    table = pq.read_table(out_pq / "data.parquet")
    assert table.num_rows == 1
    assert table.column("title").to_pylist() == [document().title]

    assert source.exists()
    source.write_text(
        json.dumps([{**document().model_dump(), "situation": ""}]), encoding="utf-8"
    )
    assert await cli.async_main(["import-json", "-s", "AC"], settings=cfg) == 1


class FakeProcess:
    def __init__(self, code: int | None) -> None:
        self.code, self.returncode = code, None
        self.stopped = asyncio.Event()

    async def wait(self) -> int:
        if self.code is None:
            await self.stopped.wait()
            return -15
        self.returncode = self.code
        return self.code

    def terminate(self) -> None:
        self.returncode = -15
        self.stopped.set()


def _three_specs():
    return [
        replace(SCRAPERS[3], needs_ocr=True),
        replace(SCRAPERS[4], needs_ocr=True),
        replace(SCRAPERS[5], needs_ocr=False),
    ]


async def test_several_scrapers_run_in_child_processes_via_module(
    tmp_path, monkeypatch
):
    specs = _three_specs()
    calls = []

    async def spawn(*argv, env):
        calls.append((argv, env))
        return FakeProcess(1 if specs[1].name in argv else 0)

    monkeypatch.setattr(cli, "SCRAPERS", specs)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    cfg = Settings(save_dir=tmp_path, llm_concurrency=8)
    code = await cli.async_main(
        [
            "run",
            "--all",
            "--year",
            "2012",
            "--overwrite",
            "--no-raw",
            "--fts",
            "--low-memory",
            "--pdf-executor",
            "thread",
        ],
        settings=cfg,
    )
    assert code == 1
    assert sorted(argv[argv.index("-s") + 1] for argv, _ in calls) == sorted(
        spec.name for spec in specs
    )
    specs_by_name = {spec.name: spec for spec in specs}
    for argv, env in calls:
        assert argv[:4] == (sys.executable, "-m", "legisbr", "run")
        assert "--no-raw" in argv and "--fts" in argv and "--low-memory" in argv
        assert "--pdf-executor" in argv and "thread" in argv
        spec = specs_by_name[argv[argv.index("-s") + 1]]
        if spec.needs_ocr:
            assert env["LLM_CONCURRENCY"] == "4"
        else:
            assert env.get("LLM_CONCURRENCY") == cli.os.environ.get("LLM_CONCURRENCY")
        if spec.uses_pdf:
            assert int(env["PDF_WORKERS"]) >= 1
        else:
            assert env["PDF_WORKERS"] == "0"


async def test_cancelled_runner_terminates_its_children(tmp_path, monkeypatch):
    processes = []

    async def spawn(*argv, env):
        processes.append(FakeProcess(None))
        return processes[-1]

    monkeypatch.setattr(cli, "SCRAPERS", _three_specs())
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    cfg = Settings(save_dir=tmp_path)
    task = asyncio.create_task(
        cli.async_main(["run", "--all", "--jobs", "2"], settings=cfg)
    )
    while len(processes) < 2:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(processes) == 2
    assert all(process.returncode == -15 for process in processes)


async def test_stats_command_prints_latest_run_per_archive(
    tmp_path, monkeypatch, capsys
):
    spec = SCRAPERS[3]
    cfg = Settings(save_dir=tmp_path)
    async with Store(spec.database_path(tmp_path)) as store:
        old = await store.start_run(spec.name)
        await store.finish_run(old, 1, 0, {}, {"seconds": 1.0, "docs": 1})
        run = await store.start_run(spec.name)
        stats = {
            "seconds": 90.0,
            "listed": 166,
            "docs": 166,
            "docs_per_minute": 110.7,
            "fetch_p50": 0.4,
            "http": {"requests": 400, "retries": 2, "bytes": 5_000_000},
        }
        await store.finish_run(run, 166, 0, {"m": {"requests": 3}}, stats)
    monkeypatch.setattr(cli, "SCRAPERS", [spec])
    assert await cli.async_main(["stats"], settings=cfg) == 0
    out = capsys.readouterr().out
    assert out.startswith("| Scraper |")
    row = next(line for line in out.splitlines() if spec.name in line)
    assert (
        "| 166 |" in row and "| 90 |" in row and "| 110.7 |" in row and "| 4.8 |" in row
    )


async def test_index_and_query_commands_over_real_fts5_archive(tmp_path, capsys):
    sp_db = tmp_path / "SAO_PAULO" / "documents.db"
    async with Store(sp_db, save_raw=False, fts=False, source="SAO_PAULO") as store:
        await store.save(
            document(
                title="Lei Estadual nº 17.890/2024",
                year=2024,
                summary="Dispõe sobre licenciamento ambiental simplificado.",
                text_markdown="Art. 1º Fica instituída a política de licenciamento ambiental e saneamento básico estadual.",
                document_url="https://www.al.sp.gov.br/norma/17890",
            )
        )

    cfg = Settings(save_dir=tmp_path)
    assert (
        await cli.async_main(
            ["index", "-s", "SP", "--data-dir", str(tmp_path)], settings=cfg
        )
        == 0
    )
    assert "SAO_PAULO: indexed 1 documents" in capsys.readouterr().out

    # Query via alias `-s SP` and Portuguese diacritic-insensitive query
    assert (
        await cli.async_main(
            [
                "query",
                "saneamento basico",
                "--data-dir",
                str(tmp_path),
                "-s",
                "SP",
                "--json",
            ],
            settings=cfg,
        )
        == 0
    )
    hits = json.loads(capsys.readouterr().out)
    assert len(hits) == 1
    assert hits[0]["source"] == "SAO_PAULO"
    assert "17.890" in hits[0]["title"]

    # Markdown output path
    assert (
        await cli.async_main(
            ["query", "licenciamento", "--data-dir", str(tmp_path)], settings=cfg
        )
        == 0
    )
    assert "SAO_PAULO" in capsys.readouterr().out


async def test_search_command_with_and_without_fetch(monkeypatch, capsys):
    from legisbr.core.query import NormRef, Query, SearchResults

    fake_ref = NormRef.from_raw(
        Source.FEDERAL,
        {
            "year": 2021,
            "type": "Lei Ordinária",
            "title": "Lei nº 14.133/2021",
            "summary": "Lei de Licitações e Contratos Administrativos.",
            "situation": "Não consta revogação expressa",
            "document_url": "https://www2.camara.leg.br/legin/fed/lei/2021/lei-14133.html",
        },
    )
    fake_doc = document(
        year=2021,
        type="Lei Ordinária",
        title="Lei nº 14.133/2021",
        summary="Lei de Licitações.",
        text_markdown="# Lei nº 14.133/2021\n\nArt. 1º Esta Lei estabelece normas gerais de licitação e contratação.",
        document_url=fake_ref.url,
    )

    created_clients: list[FakeAsyncClient] = []

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.fetch_many_calls: list[list[NormRef]] = []
            created_clients.append(self)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

        async def search(self, source, **kwargs):
            return SearchResults(source=source, query=Query(), items=(fake_ref,))

        async def fetch_many(self, refs, *, concurrency=None):
            self.fetch_many_calls.append(list(refs))
            return [fake_doc]

    created_ocrs: list[FakeOCR] = []

    class FakeOCR:
        def __init__(self, models, **kwargs):
            self.models = models
            self.kwargs = kwargs
            created_ocrs.append(self)

    monkeypatch.setattr("legisbr.client.AsyncClient", FakeAsyncClient)
    monkeypatch.setattr("legisbr.core.ocr.OCR", FakeOCR)
    cfg = Settings(
        llm_model="anthropic:claude-haiku-5-5",
        llm_batch_size=3,
        llm_concurrency=4,
        llm_pdf_input=True,
        pdf_workers=6,
    )

    assert (
        await cli.async_main(
            [
                "search",
                "-s",
                "federal",
                "--year",
                "2021",
                "--number",
                "14133",
                "--strict-native",
                "--format",
                "json",
            ],
            settings=cfg,
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert len(out) == 1 and out[0]["title"] == "Lei nº 14.133/2021"
    assert out[0]["source"] == "federal"
    # Metadata-only search never passes an OCR model to AsyncClient, and forwards pdf_workers.
    assert created_clients[-1].kwargs["ocr"] is None
    assert created_clients[-1].kwargs["pdf_workers"] == 6
    assert created_ocrs == []

    # Portal alias `-s Camara` (needs_ocr=False) works cleanly and skips OCR construction (#30).
    assert (
        await cli.async_main(
            ["search", "-s", "Camara", "--year", "2021", "--fetch"], settings=cfg
        )
        == 0
    )
    md = capsys.readouterr().out
    assert "# Lei nº 14.133/2021" in md
    assert "normas gerais de licitação" in md
    assert created_ocrs == []
    assert created_clients[-1].kwargs["ocr"] is None
    assert created_clients[-1].kwargs["pdf_workers"] == 6
    assert len(created_clients[-1].fetch_many_calls) == 1

    # OCR-capable source (`-s sp`, needs_ocr=True) constructs OCR with all .env settings on non-empty results.
    assert (
        await cli.async_main(
            ["search", "-s", "sp", "--year", "2021", "--fetch"], settings=cfg
        )
        == 0
    )
    _ = capsys.readouterr().out
    assert len(created_ocrs) == 1
    assert created_ocrs[0].models == "anthropic:claude-haiku-5-5"
    assert created_ocrs[0].kwargs == {
        "batch_size": 3,
        "concurrency": 4,
        "pdf_input": True,
    }
    assert created_clients[-1].kwargs["ocr"] is created_ocrs[0]
    assert created_clients[-1].kwargs["pdf_workers"] == 6
    assert len(created_clients[-1].fetch_many_calls) == 1

    # OCR-capable source with empty search results must NOT construct OCR (#30).
    created_ocrs.clear()

    class EmptySearchClient(FakeAsyncClient):
        async def search(self, source, **kwargs):
            return SearchResults(source=source, query=Query(), items=())

    monkeypatch.setattr("legisbr.client.AsyncClient", EmptySearchClient)
    assert (
        await cli.async_main(
            ["search", "-s", "sp", "--year", "2021", "--fetch"], settings=cfg
        )
        == 0
    )
    assert "No matching documents found." in capsys.readouterr().out
    assert created_ocrs == []

    # Non-OCR source succeeds even when OCR.__init__ would raise (e.g., missing API key / extra).
    monkeypatch.setattr("legisbr.client.AsyncClient", FakeAsyncClient)

    def _boom_ocr(*args, **kwargs):
        raise RuntimeError("OPENAI_API_KEY missing")

    monkeypatch.setattr("legisbr.core.ocr.OCR", _boom_ocr)
    assert (
        await cli.async_main(
            ["search", "-s", "federal", "--year", "2021", "--fetch"], settings=cfg
        )
        == 0
    )
    assert "# Lei nº 14.133/2021" in capsys.readouterr().out


def test_load_settings_exports_dotenv_provider_keys_and_respects_save_dir(
    tmp_path, monkeypatch
):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "LLM_MODEL=anthropic:claude-haiku-5-5",
                "ANTHROPIC_API_KEY=sk-ant-from-dotenv",
                "OPENAI_API_KEY=sk-openai-from-dotenv",
                f"STATE_LEGISLATION_SAVE_DIR={tmp_path / 'dotenv_states'}",
                f"SPECIFIC_LEGISLATION_SAVE_DIR={tmp_path / 'dotenv_specific'}",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for key in (
        "LLM_MODEL",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "SAVE_DIR",
        "STATE_LEGISLATION_SAVE_DIR",
        "SPECIFIC_LEGISLATION_SAVE_DIR",
    ):
        monkeypatch.setenv(key, "")
        cli.os.environ.pop(key, None)

    override_dir = tmp_path / "cli_override"
    monkeypatch.setenv("SAVE_DIR", str(override_dir))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-from-shell")

    cfg = cli.load_settings()

    assert cfg.llm_model == "anthropic:claude-haiku-5-5"
    assert cfg.save_dir == override_dir
    assert cfg.state_legislation_save_dir is None
    assert cfg.specific_legislation_save_dir is None
    # Provider key from .env exported for pydantic_ai; existing shell key preserved.
    assert cli.os.environ["ANTHROPIC_API_KEY"] == "sk-ant-from-dotenv"
    assert cli.os.environ["OPENAI_API_KEY"] == "sk-openai-from-shell"
    # Scoped dirs from .env did NOT leak into os.environ when SAVE_DIR was explicitly set.
    assert "STATE_LEGISLATION_SAVE_DIR" not in cli.os.environ
    assert "SPECIFIC_LEGISLATION_SAVE_DIR" not in cli.os.environ
    # Both run (`_database_for`) and query (`cfg.save_dir`) resolve inside override_dir.
    conama = cli.select_scrapers(["CONAMA"])[0]
    assert cli._database_for(conama, cfg) == override_dir / "CONAMA" / "documents.db"


def test_mcp_serve_command_wires_to_run_mcp_server(tmp_path, monkeypatch):
    spy = MagicMock()
    monkeypatch.setattr("legisbr.mcp_server.run_mcp_server", spy)
    cfg = Settings(save_dir=tmp_path)
    rc = cli.main(
        [
            "mcp",
            "serve",
            "--data-dir",
            str(tmp_path),
            "--allow-live-fetch",
            "--transport",
            "streamable-http",
            "--host",
            "0.0.0.0",
            "--port",
            "9000",
        ],
        settings=cfg,
    )
    assert rc == 0
    spy.assert_called_once_with(
        tmp_path,
        allow_live_fetch=True,
        transport="streamable-http",
        host="0.0.0.0",
        port=9000,
    )


async def test_run_forwards_settings_pdf_workers_when_not_low_memory(
    tmp_path, monkeypatch
):
    observed: dict = {}

    class SpyScraper(BaseScraper):
        name = "SPY_WORKERS"
        base_url = "https://example.org"

        async def list_documents(self, year):
            yield {
                "year": year,
                "type": "Lei",
                "title": f"Lei 1/{year}",
                "document_url": f"https://example.org/{year}/1",
            }

        async def fetch(self, ref):
            observed["pdf_workers"] = self.pdf_workers
            observed["pdf_executor"] = self.pdf_executor
            return document(title=ref["title"], year=ref["year"])

    spec = ScraperSpec(
        name="SPY_WORKERS",
        cls_name="SpyScraper",
        cls_path="tests.test_cli:SpyScraper",
        code="spyw",
        scope="state",
        aliases=("spyw",),
        start_year=2024,
        _cls=SpyScraper,
    )
    monkeypatch.setattr(cli, "SCRAPERS", [spec])
    cfg = Settings(llm_model="", save_dir=tmp_path, pdf_workers=6)
    rc = await cli.async_main(["run", "-s", "spyw", "--year", "2024"], settings=cfg)
    assert rc == 0
    assert observed == {"pdf_workers": 6, "pdf_executor": "auto"}


async def test_stats_command_is_readonly_on_ro_mount(tmp_path, monkeypatch, capsys):
    import os

    spec = SCRAPERS[3]  # ACRE
    cfg = Settings(save_dir=tmp_path)
    db = spec.database_path(tmp_path)
    async with Store(db, source=spec.name) as store:
        run = await store.start_run(spec.name)
        await store.finish_run(run, 5, 0, {}, {"seconds": 12.0, "docs": 5})

    monkeypatch.setattr(cli, "SCRAPERS", [spec])
    # Fail immediately if print_stats attempts to open a read-write Store.
    monkeypatch.setattr(
        Store,
        "_open",
        lambda self: (_ for _ in ()).throw(
            AssertionError("Store._open must not be called")
        ),
    )

    for child in db.parent.iterdir():
        os.chmod(child, 0o444)
    os.chmod(db.parent, 0o555)
    try:
        assert await cli.async_main(["stats"], settings=cfg) == 0
    finally:
        os.chmod(db.parent, 0o755)
        for child in db.parent.iterdir():
            os.chmod(child, 0o644)

    out = capsys.readouterr().out
    assert spec.name in out and "| 5 |" in out


async def test_export_command_readonly_and_parquet_file_paths(tmp_path, monkeypatch):
    import os
    import pyarrow.parquet as pq

    ac_spec = cli.select_scrapers(["AC"])[0]
    sp_spec = cli.select_scrapers(["SP"])[0]
    cfg = Settings(save_dir=tmp_path)

    for spec in (ac_spec, sp_spec):
        async with Store(spec.database_path(tmp_path), source=spec.name) as store:
            await store.save(document(title=f"Lei {spec.name}"))

    monkeypatch.setattr(cli, "SCRAPERS", [ac_spec, sp_spec])
    monkeypatch.setattr(
        Store,
        "_open",
        lambda self: (_ for _ in ()).throw(
            AssertionError("Store._open must not be called")
        ),
    )

    ac_dir = ac_spec.database_path(tmp_path).parent
    for child in ac_dir.iterdir():
        os.chmod(child, 0o444)
    os.chmod(ac_dir, 0o555)
    try:
        # Single scraper with .parquet path works on a read-only mount even without --single-file.
        out_file = tmp_path / "exports" / "acre.parquet"
        assert (
            await cli.async_main(
                ["export", "-s", "AC", "--out", str(out_file)], settings=cfg
            )
            == 0
        )
        assert out_file.is_file()
        assert pq.read_table(out_file).num_rows == 1

        # Explicit conflicting format fails cleanly without creating a bogus directory.
        conflict = tmp_path / "exports" / "conflict.parquet"
        assert (
            await cli.async_main(
                ["export", "-s", "AC", "--format", "jsonl", "--out", str(conflict)],
                settings=cfg,
            )
            == 1
        )
        assert not conflict.exists()

        # Multiple scrapers with a single-file suffix fails cleanly.
        multi_bad = tmp_path / "exports" / "multi.parquet"
        assert (
            await cli.async_main(
                ["export", "-s", "AC", "SP", "--out", str(multi_bad)], settings=cfg
            )
            == 1
        )
        assert not multi_bad.exists()

        # Multiple scrapers into a directory exports each into its own subdir.
        multi_dir = tmp_path / "exports" / "multi_dir"
        assert (
            await cli.async_main(
                [
                    "export",
                    "-s",
                    "AC",
                    "SP",
                    "--format",
                    "parquet",
                    "--single-file",
                    "--out",
                    str(multi_dir),
                ],
                settings=cfg,
            )
            == 0
        )
        assert pq.read_table(multi_dir / "ACRE" / "data.parquet").num_rows == 1
        assert pq.read_table(multi_dir / "SAO_PAULO" / "data.parquet").num_rows == 1
    finally:
        os.chmod(ac_dir, 0o755)
        for child in ac_dir.iterdir():
            os.chmod(child, 0o644)


async def test_run_in_processes_jobs_zero_years_validation_pdf_workers_and_log_files(
    tmp_path, monkeypatch
):
    specs = _three_specs()
    calls: list[tuple[tuple[str, ...], dict[str, str]]] = []

    async def spawn(*argv, env):
        calls.append((argv, env))
        return FakeProcess(0)

    monkeypatch.setattr(cli, "SCRAPERS", specs)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    cfg = Settings(save_dir=tmp_path)

    # --jobs 0 must fail before spawning any child.
    assert await cli.async_main(["run", "--all", "--jobs", "0"], settings=cfg) == 1
    assert calls == []

    # Invalid --years (reversed or empty) must fail eagerly before spawning any child.
    assert (
        await cli.async_main(["run", "--all", "--years", "2025:2020"], settings=cfg)
        == 1
    )
    assert await cli.async_main(["run", "--all", "--years", ""], settings=cfg) == 1
    assert calls == []

    # Explicit PDF_WORKERS=0 must be preserved as "0" (not overwritten to >= 1),
    # --years is forwarded, and --log-file produces distinct per-scraper paths.
    monkeypatch.setenv("PDF_WORKERS", "0")
    log_path = tmp_path / "logs" / "batch.log"
    rc = await cli.async_main(
        ["run", "--all", "--years", "2023:2024", "--log-file", str(log_path)],
        settings=cfg,
    )
    assert rc == 0
    assert len(calls) == len(specs)
    seen_logs: set[str] = set()
    for argv, env in calls:
        assert env["PDF_WORKERS"] == "0"
        assert "--years" in argv and argv[argv.index("--years") + 1] == "2023:2024"
        assert "--log-file" in argv
        child_log = argv[argv.index("--log-file") + 1]
        seen_logs.add(child_log)
        spec_name = argv[argv.index("-s") + 1]
        assert child_log == str(tmp_path / "logs" / f"batch.{spec_name}.log")
    assert len(seen_logs) == len(specs)

    # Explicit PDF_WORKERS=1 is capped for PDF scrapers and 0 for HTML-only scrapers.
    calls.clear()
    monkeypatch.setenv("PDF_WORKERS", "1")
    specs_by_name = {spec.name: spec for spec in specs}
    assert await cli.async_main(["run", "--all", "--jobs", "2"], settings=cfg) == 0
    for argv, env in calls:
        spec = specs_by_name[argv[argv.index("-s") + 1]]
        assert env["PDF_WORKERS"] == ("1" if spec.uses_pdf else "0")


async def test_cancelled_runner_kills_stubborn_children_after_timeout(
    tmp_path, monkeypatch
):
    class StubbornProcess:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self.terminated = False
            self.killed = False
            self._dead = asyncio.Event()

        async def wait(self) -> int:
            await self._dead.wait()
            assert self.returncode is not None
            return self.returncode

        def terminate(self) -> None:
            # Ignores SIGTERM!
            self.terminated = True

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9
            self._dead.set()

    processes: list[StubbornProcess] = []

    async def spawn(*argv, env):
        proc = StubbornProcess()
        processes.append(proc)
        return proc

    monkeypatch.setattr(cli, "SCRAPERS", _three_specs())
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(cli, "_CHILD_TERMINATE_TIMEOUT", 0.05)

    task = asyncio.create_task(
        cli.async_main(
            ["run", "--all", "--jobs", "2"], settings=Settings(save_dir=tmp_path)
        )
    )
    while len(processes) < 2:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(processes) == 2
    assert all(p.terminated and p.killed and p.returncode == -9 for p in processes)


async def test_query_command_closes_index_and_uses_all_configured_save_dirs(
    tmp_path, monkeypatch, capsys
):
    from legisbr.core.archive import AsyncArchiveIndex

    fed_dir = tmp_path / "fed"
    state_dir = tmp_path / "states"
    spec_dir = tmp_path / "specific"

    async with Store(
        fed_dir / "LEGISLACAO_FEDERAL" / "documents.db",
        fts=True,
        source="LEGISLACAO_FEDERAL",
    ) as fed:
        await fed.save(
            document(
                title="Lei Federal Ambiental",
                document_url="https://camara.leg.br/1",
                text_markdown="Art. 1º Estabelece a política de proteção ambiental federal.",
            )
        )
    async with Store(
        state_dir / "SAO_PAULO" / "documents.db", fts=True, source="SAO_PAULO"
    ) as sp:
        await sp.save(
            document(
                title="Lei Paulista Ambiental",
                document_url="https://al.sp.gov.br/1",
                text_markdown="Art. 1º Estabelece a política de proteção ambiental paulista.",
            )
        )
    async with Store(
        spec_dir / "CONAMA" / "documents.db", fts=True, source="CONAMA"
    ) as conama:
        await conama.save(
            document(
                title="Resolução CONAMA Ambiental",
                document_url="https://conama.mma.gov.br/1",
                text_markdown="Art. 1º Estabelece a política de proteção ambiental CONAMA.",
            )
        )

    closed_count = 0
    real_aclose = AsyncArchiveIndex.aclose

    async def spy_aclose(self):
        nonlocal closed_count
        closed_count += 1
        return await real_aclose(self)

    monkeypatch.setattr(AsyncArchiveIndex, "aclose", spy_aclose)

    cfg = Settings(
        save_dir=fed_dir,
        state_legislation_save_dir=state_dir,
        specific_legislation_save_dir=spec_dir,
    )
    assert await cli.async_main(["query", "ambiental", "--json"], settings=cfg) == 0
    hits = json.loads(capsys.readouterr().out)
    assert {h["source"] for h in hits} == {
        "LEGISLACAO_FEDERAL",
        "SAO_PAULO",
        "CONAMA",
    }
    assert closed_count == 1


def test_main_parses_args_only_once(monkeypatch):
    real_parse_args = cli.parse_args
    parse_calls = 0

    def spy_parse_args(argv=None):
        nonlocal parse_calls
        parse_calls += 1
        return real_parse_args(argv)

    monkeypatch.setattr(cli, "parse_args", spy_parse_args)
    monkeypatch.setattr(cli, "run_scraper", AsyncMock(return_value=True))
    assert cli.main(["run", "-s", "AC"], settings=Settings(llm_model="")) == 0
    assert parse_calls == 1


def test_configure_logging_writes_debug_and_info_to_log_file_without_verbose(tmp_path):
    import logging

    log_path = tmp_path / "logs" / "run.log"
    root = logging.getLogger("legisbr")
    file_handler = cli._configure_logging(verbose=False, log_file=log_path)
    assert file_handler is not None
    try:
        assert root.level == logging.DEBUG
        stream_handlers = [
            h
            for h in root.handlers
            if isinstance(h, logging.StreamHandler)
            and not isinstance(h, logging.FileHandler)
        ]
        assert stream_handlers
        assert all(h.level == logging.WARNING for h in stream_handlers)

        child_logger = logging.getLogger("legisbr.test_log_capture")
        child_logger.debug("debug-event-123")
        child_logger.info("info-event-456")
        child_logger.warning("warn-event-789")
        file_handler.flush()
    finally:
        root.removeHandler(file_handler)
        file_handler.close()

    content = log_path.read_text(encoding="utf-8")
    assert "debug-event-123" in content
    assert "info-event-456" in content
    assert "warn-event-789" in content


async def test_run_scraper_caps_direct_ip_workers_for_needs_proxy_specs(
    tmp_path, monkeypatch
):
    seen_workers: list[int] = []
    seen_tls: list[tuple[bool, bool]] = []

    class ProxySpyScraper(BaseScraper):
        name = "PROXY_SPY"
        base_url = "https://example.org"

        async def list_documents(self, year):
            seen_workers.append(self.workers)
            seen_tls.append((self.http.verify_ssl, self.http.legacy_tls_ciphers))
            if False:
                yield {}

        async def fetch(self, ref):
            return document()

    spec = ScraperSpec(
        name="PROXY_SPY",
        cls_name="ProxySpyScraper",
        cls_path="tests.test_cli:ProxySpyScraper",
        code="pspy",
        scope="state",
        aliases=("pspy",),
        start_year=2024,
        rps=0.3,
        workers=64,
        needs_proxy=True,
        legacy_tls_ciphers=True,
        _cls=ProxySpyScraper,
    )
    monkeypatch.setattr(cli, "SCRAPERS", [spec])

    # Without proxy config, workers is capped to min(workers, 16) = 16.
    cfg_direct = Settings(llm_model="", save_dir=tmp_path)
    assert (
        await cli.async_main(
            ["run", "-s", "pspy", "--year", "2024"], settings=cfg_direct
        )
        == 0
    )
    assert seen_workers == [16]
    assert seen_tls == [(True, True)]

    # With proxy config present, full 64 workers are preserved.
    proxy_file = tmp_path / "proxies.txt"
    proxy_file.write_text("http://a:1\n", encoding="utf-8")
    cfg_proxied = Settings(llm_model="", save_dir=tmp_path, proxy_file_path=proxy_file)
    assert (
        await cli.async_main(
            ["run", "-s", "pspy", "--year", "2024"], settings=cfg_proxied
        )
        == 0
    )
    assert seen_workers == [16, 64]
    assert seen_tls == [(True, True), (True, True)]


async def test_run_in_processes_scales_pdf_workers_by_pdf_specs_only(
    tmp_path, monkeypatch
):
    html_specs = [
        replace(SCRAPERS[3], name=f"HTML_{i}", uses_pdf=False) for i in range(4)
    ]
    pdf_spec = replace(SCRAPERS[4], name="PDF_ONLY", uses_pdf=True)
    specs = [*html_specs, pdf_spec]
    calls: list[tuple[tuple[str, ...], dict[str, str]]] = []

    async def spawn(*argv, env):
        calls.append((argv, env))
        return FakeProcess(0)

    monkeypatch.delenv("PDF_WORKERS", raising=False)
    monkeypatch.setattr(cli, "SCRAPERS", specs)
    monkeypatch.setattr(cli.os, "cpu_count", lambda: 4)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)

    cfg = Settings(save_dir=tmp_path)
    # 5 specs total (jobs=4), only 1 uses_pdf => pdf_jobs=1 => scaled_pdf_workers=min(8, 2*4//1)=8.
    assert await cli.async_main(["run", "--all", "--jobs", "4"], settings=cfg) == 0
    env_by_name = {argv[argv.index("-s") + 1]: env for argv, env in calls}
    assert env_by_name["PDF_ONLY"]["PDF_WORKERS"] == "8"
    for html_spec in html_specs:
        assert env_by_name[html_spec.name]["PDF_WORKERS"] == "0"

    # All HTML-only specs (pdf_jobs=0): every child gets PDF_WORKERS="0".
    calls.clear()
    monkeypatch.setattr(cli, "SCRAPERS", html_specs)
    assert await cli.async_main(["run", "--all", "--jobs", "2"], settings=cfg) == 0
    assert all(env["PDF_WORKERS"] == "0" for _, env in calls)


async def test_run_types_flag_filters_single_scraper_and_propagates_to_children(
    tmp_path, monkeypatch
):
    listed: list[str] = []

    class TypedSpyScraper(BaseScraper):
        name = "TYPED_SPY"
        base_url = "https://example.org"
        types = {"Lei": "lei", "Decreto": "dec", "Portaria": "port"}

        async def list_type(self, year, name, value):
            listed.append(name)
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

    spec1 = ScraperSpec(
        name="TYPED_SPY",
        cls_name="TypedSpyScraper",
        cls_path="tests.test_cli:TypedSpyScraper",
        code="tspy",
        scope="state",
        aliases=("tspy",),
        start_year=2024,
        _cls=TypedSpyScraper,
    )
    monkeypatch.setattr(cli, "SCRAPERS", [spec1])
    cfg = Settings(llm_model="", save_dir=tmp_path)

    rc = await cli.async_main(
        ["run", "-s", "tspy", "--year", "2024", "--types", "Decreto", "Portaria"],
        settings=cfg,
    )
    assert rc == 0
    assert listed == ["Decreto", "Portaria"]

    # Multi-scraper mode forwards --types to each child process.
    spec2 = replace(spec1, name="TYPED_SPY_2", code="tspy2", aliases=("tspy2",))
    monkeypatch.setattr(cli, "SCRAPERS", [spec1, spec2])
    spawned_argvs: list[tuple[str, ...]] = []

    async def spawn(*argv, env):
        spawned_argvs.append(argv)
        return FakeProcess(0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    rc_multi = await cli.async_main(
        ["run", "--all", "--year", "2024", "--types", "Lei", "Lei Complementar"],
        settings=cfg,
    )
    assert rc_multi == 0
    assert len(spawned_argvs) == 2
    for argv in spawned_argvs:
        idx = argv.index("--types")
        assert argv[idx + 1 : idx + 3] == ("Lei", "Lei Complementar")


async def test_run_in_processes_scales_llm_concurrency_across_ocr_specs(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("LLM_CONCURRENCY", raising=False)
    ocr_specs = [
        ScraperSpec(
            name=f"OCR_{i}",
            cls_name="Dummy",
            cls_path="legisbr.scrapers.states.pb:ParaibaAlpbScraper",
            code=f"o{i}",
            scope="state",
            aliases=(f"o{i}",),
            start_year=2024,
            uses_pdf=True,
            needs_ocr=True,
        )
        for i in range(4)
    ]
    plain_spec = ScraperSpec(
        name="PLAIN",
        cls_name="Dummy",
        cls_path="legisbr.scrapers.states.ac:AcreLegisScraper",
        code="pl",
        scope="state",
        aliases=("pl",),
        start_year=2024,
        uses_pdf=False,
        needs_ocr=False,
    )
    monkeypatch.setattr(cli, "SCRAPERS", [*ocr_specs, plain_spec])
    calls: list[tuple[tuple[str, ...], dict[str, str]]] = []

    async def spawn(*argv, env):
        calls.append((argv, dict(env)))
        return FakeProcess(0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    cfg = Settings(llm_model="", save_dir=tmp_path)
    assert await cli.async_main(["run", "--all", "--jobs", "5"], settings=cfg) == 0
    env_by_name = {argv[argv.index("-s") + 1]: env for argv, env in calls}
    # Divisor is capped at 2 so 4+ OCR specs keep 24 // 2 = 12 slots each;
    # non-OCR child remains untouched.
    for spec in ocr_specs:
        assert env_by_name[spec.name]["LLM_CONCURRENCY"] == "12"
    assert "LLM_CONCURRENCY" not in env_by_name["PLAIN"]

    # Explicit low LLM_CONCURRENCY (e.g. 2) must NEVER be raised up to 4!
    calls.clear()
    cfg_low = Settings(llm_model="", save_dir=tmp_path, llm_concurrency=2)
    assert await cli.async_main(["run", "--all", "--jobs", "5"], settings=cfg_low) == 0
    env_by_name_low = {argv[argv.index("-s") + 1]: env for argv, env in calls}
    for spec in ocr_specs:
        assert env_by_name_low[spec.name]["LLM_CONCURRENCY"] == "2"
    assert "LLM_CONCURRENCY" not in env_by_name_low["PLAIN"]


async def test_run_scraper_binds_active_pdf_runner_for_direct_ocr_without_process_pool(
    tmp_path, monkeypatch
):
    import io

    import pypdf
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.models.function import FunctionModel

    from legisbr.core import pdf as pdf_mod
    from legisbr.core.ocr import OCR

    async def real_run_pdf_task(
        function, *args, executor="auto", max_workers=None, **kwargs
    ):
        runner = pdf_mod._resolve_runner(executor, max_workers)
        return await runner.run(function, *args, **kwargs)

    def fail_process_pool(*args, **kwargs):
        raise AssertionError("ProcessPoolExecutor must not be spawned in thread mode")

    monkeypatch.setattr(pdf_mod, "run_pdf_task", real_run_pdf_task)
    monkeypatch.setattr(pdf_mod, "ProcessPoolExecutor", fail_process_pool)

    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=595, height=842)
    buf = io.BytesIO()
    writer.write(buf)
    sample_pdf = buf.getvalue()

    seen_runners: list[pdf_mod.PdfRunner | None] = []

    class DirectOcrScraper(BaseScraper):
        name = "DIRECT_OCR"
        base_url = "https://example.org"

        async def list_documents(self, year):
            yield {
                "year": year,
                "type": "Lei",
                "title": f"Lei {year}",
                "document_url": f"https://example.org/{year}/1.pdf",
            }

        async def fetch(self, ref):
            seen_runners.append(pdf_mod.active_pdf_runner.get())
            assert self.ocr is not None
            md = await self.ocr.pdf(sample_pdf)
            return document(
                year=ref["year"],
                title=ref["title"],
                document_url=ref["document_url"],
                text_markdown=md,
            )

    spec = ScraperSpec(
        name="DIRECT_OCR",
        cls_name="DirectOcrScraper",
        cls_path="tests.test_cli:DirectOcrScraper",
        code="docr",
        scope="state",
        aliases=("docr",),
        start_year=2024,
        uses_pdf=True,
        needs_ocr=True,
        _cls=DirectOcrScraper,
    )
    ocr = OCR("test", batch_size=1, concurrency=2)

    async def respond(messages, info):
        return ModelResponse(
            parts=[TextPart("Art. 1º Norma transcrita diretamente em modo thread.")]
        )

    cfg = Settings(llm_model="", save_dir=tmp_path, pdf_workers=4)
    with ocr.agent.override(model=FunctionModel(respond)):
        for flag_argv in (
            ["run", "-s", "docr", "--year", "2024", "--low-memory"],
            [
                "run",
                "-s",
                "docr",
                "--year",
                "2024",
                "--pdf-executor",
                "thread",
                "--overwrite",
            ],
        ):
            args = cli.parse_args(flag_argv)
            ok = await cli.run_scraper(spec, args, ocr, settings=cfg)
            assert ok is True
            assert pdf_mod.active_pdf_runner.get() is None

    assert len(seen_runners) == 2
    assert all(r is not None and r.executor_mode == "thread" for r in seen_runners)


def test_mcp_serve_configures_stderr_logging_discovers_scoped_dirs_and_handles_sigint(
    tmp_path, monkeypatch
):
    """#29: mcp serve configures stderr logging (emitting non-loopback warnings), discovers
    STATE/SPECIFIC save dirs when --data-dir is omitted, and exits 130 on KeyboardInterrupt."""
    import subprocess
    import sys

    # 1. Subprocess check without pytest caplog: non-loopback warning MUST appear on stderr.
    probe = (
        "from unittest.mock import MagicMock\n"
        "from pathlib import Path\n"
        "import legisbr.cli as cli\n"
        "import legisbr.mcp_server as mcp_mod\n"
        "class Dummy:\n"
        "    def run(self, **kw): pass\n"
        "mcp_mod._load_mcp_server_class = lambda: (Dummy, 2)\n"
        "mcp_mod.create_mcp_server = lambda *a, **kw: Dummy()\n"
        "rc = cli.main(['mcp', 'serve', '--data-dir', str(Path('.')), "
        "'--transport', 'streamable-http', '--host', '0.0.0.0', '--allow-live-fetch'])\n"
        "assert rc == 0\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert "0.0.0.0" in proc.stderr
    assert "unauthenticated MCP streamable-http server" in proc.stderr
    assert proc.stdout == ""

    # 2. Multi-root discovery when --data-dir is omitted and scoped dirs are configured.
    base_dir = tmp_path / "base"
    states_dir = tmp_path / "states"
    env_dir = tmp_path / "env"
    for p in (
        base_dir / "LEGISLACAO_FEDERAL" / "documents.db",
        states_dir / "ACRE" / "documents.db",
        env_dir / "CONAMA" / "documents.db",
    ):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")

    spy = MagicMock()
    monkeypatch.setattr("legisbr.mcp_server.run_mcp_server", spy)
    cfg = Settings(
        save_dir=base_dir,
        state_legislation_save_dir=states_dir,
        specific_legislation_save_dir=env_dir,
    )
    rc = cli.main(["mcp", "serve"], settings=cfg)
    assert rc == 0
    spy.assert_called_once_with(
        None,
        allow_live_fetch=False,
        transport="stdio",
        host="127.0.0.1",
        port=8000,
        databases={
            "LEGISLACAO_FEDERAL": base_dir / "LEGISLACAO_FEDERAL" / "documents.db",
            "ACRE": states_dir / "ACRE" / "documents.db",
            "CONAMA": env_dir / "CONAMA" / "documents.db",
        },
    )

    # 3. KeyboardInterrupt during mcp serve returns exit code 130.
    monkeypatch.setattr(
        "legisbr.mcp_server.run_mcp_server",
        MagicMock(side_effect=KeyboardInterrupt()),
    )
    assert cli.main(["mcp", "serve", "--data-dir", str(tmp_path)], settings=cfg) == 130


async def test_cancelled_runner_ignores_process_lookup_error_on_exited_children(
    tmp_path, monkeypatch
):
    """#33: ProcessLookupError on terminate()/kill() when a child exits concurrently does not escape."""

    class AlreadyGoneOnTerminateProcess:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self.terminate_called = False
            self._ready = asyncio.Event()

        async def wait(self) -> int:
            await self._ready.wait()
            self.returncode = 130
            return 130

        def terminate(self) -> None:
            self.terminate_called = True
            self._ready.set()
            raise ProcessLookupError("process already exited")

        def kill(self) -> None:
            raise AssertionError("kill() should not be needed")

    class GoneRightBeforeKillProcess:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self.kill_called = False
            self._ready = asyncio.Event()

        async def wait(self) -> int:
            await self._ready.wait()
            self.returncode = 130
            return 130

        def terminate(self) -> None:
            return None

        def kill(self) -> None:
            self.kill_called = True
            self._ready.set()
            raise ProcessLookupError("exited just as timeout fired")

    spawned: list[AlreadyGoneOnTerminateProcess | GoneRightBeforeKillProcess] = []
    factories = iter([AlreadyGoneOnTerminateProcess, GoneRightBeforeKillProcess])

    async def spawn(*argv, env):
        proc = next(factories)()
        spawned.append(proc)
        return proc

    monkeypatch.setattr(cli, "SCRAPERS", _three_specs()[:2])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(cli, "_CHILD_TERMINATE_TIMEOUT", 0.02)

    task = asyncio.create_task(
        cli.async_main(
            ["run", "--all", "--jobs", "2"], settings=Settings(save_dir=tmp_path)
        )
    )
    while len(spawned) < 2:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert spawned[0].terminate_called is True
    assert spawned[1].kill_called is True


async def test_cli_single_scraper_jobs_validation_low_memory_ocr_cap_and_polish(
    tmp_path, monkeypatch
):
    """#35 + polish: single-scraper --jobs < 1 fails; --low-memory never raises LLM_CONCURRENCY=1 -> 2."""
    # 1. select_scrapers strips leading/trailing whitespace.
    assert [s.name for s in cli.select_scrapers(["  PB  ", " federal "])] == [
        "LEGISLACAO_FEDERAL",
        "PARAIBA",
    ]

    # 2. Single scraper rejects --jobs 0 / --jobs -2 before running scraper.
    run_spy = AsyncMock(return_value=True)
    monkeypatch.setattr(cli, "run_scraper", run_spy)
    cfg = Settings(llm_model="", save_dir=tmp_path)
    assert await cli.async_main(["run", "-s", "AC", "--jobs", "0"], settings=cfg) == 1
    assert await cli.async_main(["run", "-s", "AC", "--jobs", "-2"], settings=cfg) == 1
    run_spy.assert_not_awaited()

    # 3. --low-memory caps OCR concurrency at min(cfg.llm_concurrency, 2), never raising 1 -> 2.
    seen_ocr_concurrency: list[int] = []

    class FakeAgent:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

    class SpyOCR:
        def __init__(self, models, **kwargs):
            seen_ocr_concurrency.append(kwargs["concurrency"])
            self.agent = FakeAgent()

    monkeypatch.setattr("legisbr.core.ocr.OCR", SpyOCR)
    assert (
        await cli.async_main(
            ["run", "-s", "SP", "--low-memory"],
            settings=Settings(
                llm_model="openai:gpt-4.1-mini", llm_concurrency=1, save_dir=tmp_path
            ),
        )
        == 0
    )
    assert (
        await cli.async_main(
            ["run", "-s", "SP", "--low-memory"],
            settings=Settings(
                llm_model="openai:gpt-4.1-mini", llm_concurrency=24, save_dir=tmp_path
            ),
        )
        == 0
    )
    assert seen_ocr_concurrency == [1, 2]

    # 4. _discover_archive_target deduplicates equivalent resolved paths.
    data_dir = tmp_path / "legis"
    data_dir.mkdir()
    same_dir_alt = tmp_path / "sub" / ".." / "legis"
    cfg_same = Settings(
        save_dir=data_dir,
        state_legislation_save_dir=same_dir_alt,
        specific_legislation_save_dir=data_dir,
    )
    resolved_dir, databases = cli._discover_archive_target(cfg_same, None)
    assert resolved_dir == data_dir
    assert databases is None

    # 5. async_main refuses synchronous `mcp serve` cleanly instead of nesting event loops.
    with pytest.raises(RuntimeError, match="Use legisbr.cli.main"):
        await cli.async_main(["mcp", "serve"], settings=cfg)
