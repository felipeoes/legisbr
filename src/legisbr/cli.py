"""Command-line interface for scraping, searching, indexing, exporting, and serving Brazilian legislation."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from contextlib import AsyncExitStack
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from legisbr.registry import SCRAPERS, ScraperSpec
from legisbr.settings import Settings, export_dotenv

logger = logging.getLogger(__name__)
_CHILD_TERMINATE_TIMEOUT = 5.0


def load_settings() -> Settings:
    """Load CLI settings from environment and optional local .env file."""
    env_file = Path(".env")
    settings = Settings.from_env(env_file=env_file)
    export_dotenv(env_file)
    return settings


def parse_years_range(raw: str) -> range:
    """Parse an inclusive ``START:END`` year range (or single year ``YYYY``)."""
    parts = [p.strip() for p in raw.split(":")]
    if len(parts) == 1:
        year = int(parts[0])
        return range(year, year + 1)
    if len(parts) == 2:
        start, end = int(parts[0]), int(parts[1])
        if start > end:
            raise ValueError(f"Invalid --years range {raw!r}: start > end")
        return range(start, end + 1)
    raise ValueError(f"Invalid --years range {raw!r}: expected START:END")


def _resolve_years(
    year: int | None, years_str: str | None, default: range | None = None
) -> range | None:
    if year is not None:
        return range(year, year + 1)
    if years_str is not None:
        return parse_years_range(years_str)
    return default


def _configure_logging(
    *, verbose: bool, log_file: Path | None = None
) -> logging.Handler | None:
    stream_level = logging.DEBUG if verbose else logging.WARNING
    root = logging.getLogger("legisbr")
    root.setLevel(logging.DEBUG if (verbose or log_file) else logging.WARNING)
    if not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in root.handlers
    ):
        stream = logging.StreamHandler(sys.stderr)
        stream.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        root.addHandler(stream)
    for handler in root.handlers:
        if isinstance(handler, logging.StreamHandler) and not isinstance(
            handler, logging.FileHandler
        ):
            handler.setLevel(stream_level)
    if log_file is None:
        return None
    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, encoding="utf-8", errors="replace")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root.addHandler(file_handler)
    return file_handler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="legisbr", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    # list
    list_cmd = commands.add_parser("list", help="List all 30 sources and capabilities")
    list_cmd.add_argument("--json", action="store_true", help="Output JSON array")

    # run
    run = commands.add_parser("run", help="Scrape legislation into SQLite archives")
    select = run.add_mutually_exclusive_group(required=True)
    select.add_argument("-s", "--scrapers", nargs="+")
    select.add_argument("--all", action="store_true")
    year_group = run.add_mutually_exclusive_group()
    year_group.add_argument("--year", type=int, help="Scrape a single year")
    year_group.add_argument(
        "--years", type=str, help="Inclusive year range START:END (e.g. 2020:2024)"
    )
    run.add_argument(
        "--types",
        nargs="+",
        help="Restrict scraping to specific norm types",
    )
    run.add_argument("--overwrite", action="store_true")
    run.add_argument(
        "--no-raw",
        action="store_true",
        help="Skip saving raw HTML/PDF files (80-95%% disk savings)",
    )
    run.add_argument(
        "--fts",
        action="store_true",
        help="Maintain SQLite FTS5 full-text index while scraping",
    )
    run.add_argument(
        "--low-memory",
        action="store_true",
        help="Low-memory preset (workers<=4, thread PDF, 2 MB image cache)",
    )
    run.add_argument(
        "--pdf-executor",
        choices=("auto", "process", "thread"),
        default="auto",
        help="PDF extraction executor mode",
    )
    run.add_argument("-v", "--verbose", action="store_true")
    run.add_argument("--log-file", type=Path, help="Optional path for a run log file")
    run.add_argument(
        "--jobs",
        type=int,
        help="Scraper processes at once when several are selected (default: all, up to CPU count)",
    )

    # search (live on-demand)
    search = commands.add_parser(
        "search", help="Live on-demand norm search against an official portal"
    )
    search.add_argument("-s", "--source", required=True, help="Source code or alias")
    search_years = search.add_mutually_exclusive_group()
    search_years.add_argument("--year", type=int)
    search_years.add_argument("--years", type=str, help="Inclusive range START:END")
    search.add_argument("--number", type=str)
    search.add_argument("--type", type=str)
    search.add_argument("--text", type=str)
    search.add_argument("--situation", type=str)
    search.add_argument("--limit", type=int, default=10)
    search.add_argument(
        "--strict-native",
        action="store_true",
        help="Refuse client-side full scans when portal lacks native filter support",
    )
    search.add_argument(
        "--fetch",
        action="store_true",
        help="Also fetch and convert full Markdown text for matched refs",
    )
    search.add_argument("--format", choices=("markdown", "json"), default="markdown")

    # query (local FTS5)
    query = commands.add_parser(
        "query", help="Full-text BM25 search across local SQLite FTS5 archives"
    )
    query.add_argument("query", help="FTS5 search query")
    query.add_argument("--data-dir", type=Path, help="Archive root directory")
    query.add_argument("-s", "--sources", nargs="+", help="Restrict to sources")
    query.add_argument("--year", type=int)
    query.add_argument("--type", type=str, dest="doc_type")
    query.add_argument("--limit", type=int, default=20)
    query.add_argument("--json", action="store_true", help="Output JSON array")

    # index (FTS5 builder)
    index_cmd = commands.add_parser(
        "index", help="Build or rebuild SQLite FTS5 indexes on existing archives"
    )
    idx_select = index_cmd.add_mutually_exclusive_group(required=True)
    idx_select.add_argument("-s", "--scrapers", nargs="+")
    idx_select.add_argument("--all", action="store_true")
    index_cmd.add_argument("--data-dir", type=Path, help="Archive root directory")

    # export
    export = commands.add_parser(
        "export", help="Stream SQLite documents to Parquet, JSONL, or JSON"
    )
    export.add_argument("-s", "--scrapers", nargs="+", required=True)
    export.add_argument(
        "--format",
        choices=("parquet", "jsonl", "json"),
        default=None,
        help="Output format (default: inferred from --out extension, else jsonl)",
    )
    export.add_argument(
        "--single-file",
        action="store_true",
        help=(
            "Write a single combined file (data.parquet, data.jsonl, or data.json) "
            "instead of per-year shards"
        ),
    )
    export.add_argument("--out", type=Path)

    # import-json
    import_json = commands.add_parser(
        "import-json", help="Import data.json and JSON shards without deleting inputs"
    )
    import_json.add_argument("-s", "--scrapers", nargs="+", required=True)

    # stats
    stats = commands.add_parser(
        "stats", help="Markdown table of each archive's last run"
    )
    stats.add_argument("-s", "--scrapers", nargs="+")

    # mcp serve
    mcp_cmd = commands.add_parser("mcp", help="Model Context Protocol server")
    mcp_sub = mcp_cmd.add_subparsers(dest="mcp_command", required=True)
    serve = mcp_sub.add_parser("serve", help="Run the legisbr MCP server")
    serve.add_argument("--data-dir", type=Path, help="Archive root directory")
    serve.add_argument(
        "--allow-live-fetch",
        action="store_true",
        help="Enable live_search_norms and live_fetch_norm tools",
    )
    serve.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
    )
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    return parser.parse_args(argv)


def select_scrapers(names: list[str] | None) -> list[ScraperSpec]:
    if names is None:
        return SCRAPERS
    requested = {name.strip().lower() for name in names}
    unknown = requested - set().union(*(spec.names for spec in SCRAPERS))
    if unknown:
        raise ValueError(f"Unknown scrapers: {', '.join(sorted(unknown))}")
    return [spec for spec in SCRAPERS if spec.names & requested]


def _database_for(
    spec: ScraperSpec, settings: Settings, *, data_dir: Path | None = None
) -> Path:
    if data_dir is not None:
        return spec.database_path(data_dir)
    return spec.database_path(
        settings.save_dir,
        state_dir=settings.state_legislation_save_dir,
        specific_dir=settings.specific_legislation_save_dir,
    )


def _format_capabilities(spec: ScraperSpec) -> str:
    caps = spec.capabilities
    if caps.fast_catalog:
        return "fast-catalog"
    if caps.heavy_setup:
        return "heavy-setup"
    flags: list[str] = []
    if caps.native_year:
        flags.append("year")
    if caps.native_type:
        flags.append("type")
    if caps.native_number:
        flags.append("num")
    if caps.native_text:
        flags.append("text")
    if caps.native_situation:
        flags.append("sit")
    if caps.direct_id:
        flags.append("id")
    return ",".join(flags) if flags else "none"


def _run_list(as_json: bool) -> int:
    current_year = datetime.now().year
    if as_json:
        import json

        payload = [
            {
                **asdict(spec.info()),
                "aliases": list(spec.aliases),
                "capabilities": asdict(spec.capabilities),
            }
            for spec in SCRAPERS
        ]
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    headers = (
        "Code",
        "Name",
        "Scope",
        "Years",
        "PDF",
        "OCR",
        "TLS",
        "Search",
        "Aliases",
    )
    print("| " + " | ".join(headers) + " |")
    print("|" + "---|" * len(headers))
    for spec in SCRAPERS:
        cells = (
            spec.code,
            spec.name,
            spec.scope,
            f"{spec.start_year}–{current_year}",
            "yes" if spec.uses_pdf else "no",
            "yes" if spec.needs_ocr else "no",
            "insecure" if spec.insecure_tls else "strict",
            _format_capabilities(spec),
            ", ".join(spec.aliases) or "–",
        )
        print("| " + " | ".join(cells) + " |")
    return 0


async def run_scraper(
    spec: ScraperSpec,
    args: argparse.Namespace,
    ocr: Any | None,
    settings: Settings | None = None,
) -> bool:
    from legisbr.core.http import HttpClient
    from legisbr.core.images import ImageCache
    from legisbr.core.pdf import _resolve_runner, active_pdf_runner, shutdown_pdf_pool
    from legisbr.core.proxy import ProxyService
    from legisbr.core.store import Store

    cfg = settings or load_settings()
    name = spec.name
    try:
        low_memory = bool(getattr(args, "low_memory", False))
        workers = min(spec.workers, 4) if low_memory else spec.workers
        pdf_executor = "thread" if low_memory else getattr(args, "pdf_executor", "auto")
        pdf_workers = 1 if low_memory else cfg.pdf_workers
        cache_mb = 2 if low_memory else 16
        proxy_config = cfg.build_proxy_config() if spec.needs_proxy else None
        if spec.needs_proxy and proxy_config is None:
            workers = min(workers, 16)
        http = HttpClient(
            rps=spec.rps,
            max_retries=spec.max_retries,
            pause_on_403=spec.pause_on_403,
            disable_cookies=spec.disable_cookies,
            verify_ssl=not spec.insecure_tls,
            legacy_tls_ciphers=spec.legacy_tls_ciphers,
            max_connections=max(100, workers),
            max_connections_per_host=max(16, workers),
            proxy_service=ProxyService(proxy_config) if proxy_config else None,
            image_cache=ImageCache(max_bytes=cache_mb * 1024 * 1024),
        )
        years = _resolve_years(
            getattr(args, "year", None),
            getattr(args, "years", None),
            default=spec.years,
        )
        assert years is not None
        store = Store(
            _database_for(spec, cfg),
            save_raw=not bool(getattr(args, "no_raw", False)),
            fts=bool(getattr(args, "fts", False)),
            source=spec.name,
            low_memory=low_memory,
        )
        scraper = spec.load_cls()(
            store=store,
            http=http,
            ocr=ocr if spec.needs_ocr else None,
            years=years,
            workers=workers,
            overwrite=bool(getattr(args, "overwrite", False)),
            pdf_executor=pdf_executor,
            pdf_workers=pdf_workers,
        )
        runner = _resolve_runner(pdf_executor, pdf_workers)
        pdf_token = active_pdf_runner.set(runner)
        try:
            async with scraper:
                result = await scraper.run(types=getattr(args, "types", None))
                total = sum(row["documents"] for row in await store.summary())
        finally:
            active_pdf_runner.reset(pdf_token)
        print(
            f"{name}: {result.docs} saved, {result.skipped} skipped, {result.errors} errors; {total} total"
        )
        return result.errors == 0
    except Exception:
        logger.exception(f"{name} failed")
        return False
    finally:
        shutdown_pdf_pool()


async def run_in_processes(
    specs: list[ScraperSpec],
    args: argparse.Namespace,
    *,
    settings: Settings | None = None,
) -> int:
    """One process per scraper, so CPU-bound parsing in one never stalls the others."""
    import asyncio

    jobs = min(len(specs), os.cpu_count() or 1) if args.jobs is None else args.jobs
    if jobs < 1:
        raise ValueError("--jobs must be positive")
    # Validate --year / --years eagerly before spawning child processes.
    _resolve_years(
        getattr(args, "year", None),
        getattr(args, "years", None),
        default=None,
    )
    pdf_jobs = min(jobs, sum(1 for spec in specs if spec.uses_pdf))
    if pdf_jobs > 0:
        scaled_pdf_workers = max(1, min(8, 2 * (os.cpu_count() or 1) // pdf_jobs))
        raw_existing_pdf = os.environ.get("PDF_WORKERS")
        if raw_existing_pdf is not None and raw_existing_pdf.strip() != "":
            existing_pdf = int(raw_existing_pdf)
            pdf_workers = (
                0 if existing_pdf <= 0 else min(existing_pdf, scaled_pdf_workers)
            )
        else:
            pdf_workers = scaled_pdf_workers
    else:
        pdf_workers = 0
    ocr_jobs = min(jobs, sum(1 for spec in specs if spec.needs_ocr))
    scaled_llm_concurrency: int | None = None
    if ocr_jobs > 1:
        raw_existing_llm = os.environ.get("LLM_CONCURRENCY")
        base_llm = (
            int(raw_existing_llm)
            if raw_existing_llm is not None and raw_existing_llm.strip() != ""
            else (
                settings.llm_concurrency
                if settings is not None
                else Settings().llm_concurrency
            )
        )
        # Most needs_ocr scrapers make 0–5 LLM calls per year; dividing by all
        # ocr_jobs (up to 17) crushed heavy OCR runs like RO/ES/SE/DF down to 4
        # slots for their entire runtime. Cap the divisor at 2 so two concurrent
        # heavy OCR scrapers share base_llm cleanly without starving singletons,
        # while never raising an explicit low base_llm (1–3) above its configured cap.
        scaled_llm_concurrency = max(
            1, min(base_llm, max(4, base_llm // min(ocr_jobs, 2)))
        )
    extra = [
        *(("--year", str(args.year)) if args.year is not None else ()),
        *(
            ("--years", str(args.years))
            if getattr(args, "years", None) is not None
            else ()
        ),
        *(("--types", *args.types) if getattr(args, "types", None) else ()),
        *(("--overwrite",) if args.overwrite else ()),
        *(("--no-raw",) if getattr(args, "no_raw", False) else ()),
        *(("--fts",) if getattr(args, "fts", False) else ()),
        *(("--low-memory",) if getattr(args, "low_memory", False) else ()),
        *(
            ("--pdf-executor", args.pdf_executor)
            if getattr(args, "pdf_executor", "auto") != "auto"
            else ()
        ),
        *(("--verbose",) if args.verbose else ()),
    ]
    base_log_file: Path | None = getattr(args, "log_file", None)
    gate = asyncio.Semaphore(jobs)

    async def child(spec: ScraperSpec) -> int:
        child_extra = list(extra)
        if base_log_file is not None:
            child_log = base_log_file.with_name(
                f"{base_log_file.stem}.{spec.name}{base_log_file.suffix}"
            )
            child_extra.extend(("--log-file", str(child_log)))
        child_env = {
            **os.environ,
            "PDF_WORKERS": str(pdf_workers if spec.uses_pdf else 0),
        }
        if spec.needs_ocr and scaled_llm_concurrency is not None:
            child_env["LLM_CONCURRENCY"] = str(scaled_llm_concurrency)
        async with gate:
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "legisbr",
                "run",
                "-s",
                spec.name,
                *child_extra,
                env=child_env,
            )
            try:
                return await process.wait()
            finally:
                if process.returncode is None:
                    try:
                        process.terminate()
                    except ProcessLookupError:
                        pass
                    try:
                        await asyncio.wait_for(
                            process.wait(), timeout=_CHILD_TERMINATE_TIMEOUT
                        )
                    except TimeoutError:
                        if process.returncode is None:
                            try:
                                process.kill()
                            except ProcessLookupError:
                                pass
                        await process.wait()

    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(child(spec)) for spec in specs]
    return int(any(task.result() for task in tasks))


_STATS_COLUMNS = (
    "Scraper",
    "Years",
    "Listed",
    "Docs",
    "Errors",
    "Seconds",
    "Listing s",
    "Docs/min",
    "Fetch p50 s",
    "Fetch p95 s",
    "Fetch max s",
    "HTTP req",
    "Retries",
    "MB",
    "LLM req",
)


def _read_last_run_readonly(database: Path) -> tuple[str, str] | None:
    from legisbr.core.archive import _open_readonly
    from legisbr.core.store import _has_table

    conn, _ = _open_readonly(database)
    try:
        if not _has_table(conn, "runs"):
            return None
        row = conn.execute(
            "SELECT llm_usage, stats FROM runs "
            "WHERE finished_at IS NOT NULL ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        return (str(row["llm_usage"] or "{}"), str(row["stats"] or "{}"))
    finally:
        conn.close()


async def print_stats(specs: list[ScraperSpec], settings: Settings) -> None:
    import asyncio
    import json

    print("| " + " | ".join(_STATS_COLUMNS) + " |")
    print("|" + "---|" * len(_STATS_COLUMNS))
    for spec in specs:
        database = _database_for(spec, settings)
        if not database.is_file():
            continue
        row = await asyncio.to_thread(_read_last_run_readonly, database)
        if row is None:
            continue
        raw_llm_usage, raw_stats = row
        stats = json.loads(raw_stats)
        http = stats.get("http", {})
        llm = sum(
            usage.get("requests", 0) for usage in json.loads(raw_llm_usage).values()
        )
        cells = [
            spec.name,
            stats.get("years"),
            stats.get("listed"),
            stats.get("docs"),
            stats.get("errors"),
            stats.get("seconds"),
            stats.get("listing_seconds"),
            stats.get("docs_per_minute"),
            stats.get("fetch_p50"),
            stats.get("fetch_p95"),
            stats.get("fetch_max"),
            http.get("requests"),
            http.get("retries"),
            round(http["bytes"] / 2**20, 1) if "bytes" in http else None,
            llm,
        ]
        cells[5:7] = [f"{v:.0f}" if v is not None else None for v in cells[5:7]]
        print("| " + " | ".join("–" if c is None else str(c) for c in cells) + " |")


async def _run_search(args: argparse.Namespace, cfg: Settings) -> int:
    import json

    from legisbr.client import AsyncClient
    from legisbr.registry import get_spec

    spec = get_spec(args.source)
    years = _resolve_years(args.year, args.years, default=None)
    items: list[dict[str, Any]] = []
    client_kwargs: dict[str, Any] = {
        "proxy_file": cfg.proxy_file_path,
        "proxy_endpoint": cfg.proxy_endpoint,
        "pdf_workers": cfg.pdf_workers,
    }
    need_ocr_fetch = bool(args.fetch and cfg.llm_model and spec.needs_ocr)
    async with AsyncClient(ocr=None, **client_kwargs) as client:
        results = await client.search(
            args.source,
            years=years,
            number=args.number,
            type=args.type,
            text=args.text,
            situation=args.situation,
            limit=args.limit,
            strict_native=args.strict_native,
        )
        if args.fetch and not need_ocr_fetch:
            docs = await client.fetch_many(results) if results else []
            items = [doc.model_dump(exclude={"raw", "raw_ext"}) for doc in docs]
        elif not args.fetch:
            items = results.to_dicts()
    if need_ocr_fetch and results:
        from legisbr.core.ocr import OCR

        ocr = OCR(
            cfg.llm_model,
            batch_size=cfg.llm_batch_size,
            concurrency=cfg.llm_concurrency,
            pdf_input=cfg.llm_pdf_input,
        )
        async with AsyncClient(ocr=ocr, **client_kwargs) as fetch_client:
            docs = await fetch_client.fetch_many(results)
        items = [doc.model_dump(exclude={"raw", "raw_ext"}) for doc in docs]

    if args.format == "json":
        print(json.dumps(items, ensure_ascii=False, indent=2))
        return 0

    if not items:
        print("No matching documents found.")
        return 0
    if args.fetch:
        blocks = []
        for item in items:
            header = f"# {item.get('title', '')}\n\n"
            meta = (
                f"- **Year:** {item.get('year')} | **Type:** {item.get('type')} | "
                f"**Situation:** {item.get('situation')}\n"
                f"- **URL:** {item.get('document_url')}\n\n"
            )
            blocks.append(header + meta + str(item.get("text_markdown", "")))
        print("\n\n---\n\n".join(blocks))
    else:
        for idx, item in enumerate(items, 1):
            summary = f" — {item['summary']}" if item.get("summary") else ""
            url = item.get("url") or item.get("document_url", "")
            print(
                f"{idx}. **{item.get('title', '')}** ({item.get('year', '?')}, "
                f"{item.get('type', '')}){summary}\n   {url}"
            )
    return 0


def _discover_archive_target(
    cfg: Settings, data_dir: Path | None
) -> tuple[Path | None, dict[str, Path] | None]:
    from legisbr.core.archive import _source_name_for

    if data_dir is not None:
        return data_dir, None
    roots: list[Path] = [cfg.save_dir]
    seen_resolved: set[Path] = {cfg.save_dir.resolve()}
    for extra_root in (
        cfg.state_legislation_save_dir,
        cfg.specific_legislation_save_dir,
    ):
        if extra_root is not None:
            resolved_extra = extra_root.resolve()
            if resolved_extra not in seen_resolved:
                seen_resolved.add(resolved_extra)
                roots.append(extra_root)
    if len(roots) == 1:
        return roots[0], None
    databases: dict[str, Path] = {}
    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            databases[_source_name_for(root)] = root
            continue
        direct_db = root / "documents.db"
        if direct_db.is_file():
            databases[_source_name_for(direct_db)] = direct_db
        for db_path in sorted(root.glob("*/documents.db")):
            if db_path.is_file():
                databases[_source_name_for(db_path)] = db_path
    return None, databases


def _open_archive_index(cfg: Settings, data_dir: Path | None) -> Any:
    from legisbr.core.archive import AsyncArchiveIndex

    resolved_dir, databases = _discover_archive_target(cfg, data_dir)
    if databases is None:
        return AsyncArchiveIndex(resolved_dir)
    return AsyncArchiveIndex(databases=databases)


async def _run_query(args: argparse.Namespace, cfg: Settings) -> int:
    import json

    async with _open_archive_index(cfg, args.data_dir) as index:
        hits = await index.query(
            args.query,
            sources=args.sources,
            year=args.year,
            doc_type=args.doc_type,
            limit=args.limit,
        )
    if args.json:
        print(json.dumps([asdict(hit) for hit in hits], ensure_ascii=False, indent=2))
        return 0
    if not hits:
        print("No matches found.")
        return 0
    for idx, hit in enumerate(hits, 1):
        print(
            f"{idx}. [{hit.source} #{hit.id}] **{hit.title}** ({hit.year}, {hit.type})\n"
            f"   {hit.document_url}\n"
            f"   > {hit.snippet}"
        )
    return 0


async def _run_index(args: argparse.Namespace, cfg: Settings) -> int:
    from legisbr.core.store import Store

    specs = select_scrapers(None if args.all else args.scrapers)
    failed = False
    for spec in specs:
        database = _database_for(spec, cfg, data_dir=args.data_dir)
        if not database.exists():
            if args.all:
                continue
            logger.error(f"{spec.name}: archive not found at {database}")
            failed = True
            continue
        try:
            async with Store(database, source=spec.name) as store:
                count = await store.rebuild_fts()
            print(f"{spec.name}: indexed {count} documents")
        except Exception:
            logger.exception(f"{spec.name}: index failed")
            failed = True
    return int(failed)


def _run_mcp_serve(args: argparse.Namespace, cfg: Settings) -> int:
    from legisbr.mcp_server import run_mcp_server

    _configure_logging(verbose=False)
    data_dir, databases = _discover_archive_target(cfg, args.data_dir)
    kwargs: dict[str, Any] = {
        "allow_live_fetch": args.allow_live_fetch,
        "transport": args.transport,
        "host": args.host,
        "port": args.port,
    }
    if databases is not None:
        kwargs["databases"] = databases
    run_mcp_server(data_dir, **kwargs)
    return 0


async def _async_main_args(
    args: argparse.Namespace, *, settings: Settings | None = None
) -> int:
    if args.command == "list":
        return _run_list(as_json=args.json)

    cfg = settings or load_settings()
    if args.command == "mcp" and args.mcp_command == "serve":
        raise RuntimeError(
            "Use legisbr.cli.main() for 'mcp serve'; cannot run synchronous MCP "
            "server inside an active asyncio event loop"
        )

    file_handler: logging.Handler | None = None
    try:
        if args.command == "search":
            _configure_logging(verbose=False)
            return await _run_search(args, cfg)
        if args.command == "query":
            _configure_logging(verbose=False)
            return await _run_query(args, cfg)
        if args.command == "index":
            _configure_logging(verbose=False)
            return await _run_index(args, cfg)

        specs = select_scrapers(None if getattr(args, "all", False) else args.scrapers)
        log_file: Path | None = getattr(args, "log_file", None)
        if (
            log_file is None
            and args.command == "run"
            and len(specs) == 1
            and cfg.log_dir is not None
        ):
            log_file = cfg.log_dir / f"{specs[0].name}.log"
        file_handler = _configure_logging(
            verbose=getattr(args, "verbose", False), log_file=log_file
        )
        if args.command == "stats":
            await print_stats(specs, cfg)
            return 0
        if args.command == "run":
            if args.jobs is not None and args.jobs < 1:
                raise ValueError("--jobs must be positive")
            if len(specs) > 1:
                return await run_in_processes(specs, args, settings=cfg)
            from legisbr.core.ocr import OCR

            async with AsyncExitStack() as stack:
                ocr = None
                if cfg.llm_model and any(spec.needs_ocr for spec in specs):
                    low_memory = bool(getattr(args, "low_memory", False))
                    ocr = OCR(
                        cfg.llm_model,
                        batch_size=cfg.llm_batch_size,
                        concurrency=(
                            max(1, min(cfg.llm_concurrency, 2))
                            if low_memory
                            else cfg.llm_concurrency
                        ),
                        pdf_input=cfg.llm_pdf_input,
                        dpi=120,
                    )
                    await stack.enter_async_context(ocr.agent)
                ok = await run_scraper(specs[0], args, ocr, cfg)
            return 0 if ok else 1

        if args.command == "export":
            import asyncio

            from legisbr.core.store import (
                _EXPORT_SUFFIX_TO_FMT,
                _export_archive_with_count,
            )

            if (
                args.out is not None
                and len(specs) > 1
                and args.out.suffix.lower() in _EXPORT_SUFFIX_TO_FMT
            ):
                raise ValueError(
                    "Cannot export multiple scrapers to a single file path; "
                    "pass a directory to --out"
                )
            failed = False
            for spec in specs:
                try:
                    database = _database_for(spec, cfg)
                    if not database.is_file():
                        raise FileNotFoundError(database)
                    out = args.out or database.parent / "export"
                    if args.out and len(specs) > 1:
                        out = out / spec.name
                    _, count = await asyncio.to_thread(
                        _export_archive_with_count,
                        database,
                        out,
                        fmt=args.format,
                        single_file=True if args.single_file else None,
                        default_source=spec.name,
                    )
                    print(f"{spec.name}: {count} documents export")
                except Exception:
                    logger.exception(f"{spec.name}: export failed")
                    failed = True
            return int(failed)

        from legisbr.core.store import Store

        failed = False
        for spec in specs:
            try:
                database = _database_for(spec, cfg)
                async with Store(database, source=spec.name) as store:
                    count, rejected = await store.import_json(database.parent)
                    if rejected:
                        failed = True
                        print(
                            f"{spec.name}: {rejected} invalid rows rejected (see errors table)"
                        )
                print(f"{spec.name}: {count} documents import-json")
            except Exception:
                logger.exception(f"{spec.name}: import-json failed")
                failed = True
        return int(failed)
    except Exception:
        logger.exception("Command failed")
        return 1
    finally:
        if file_handler is not None:
            logging.getLogger("legisbr").removeHandler(file_handler)
            file_handler.close()


async def async_main(
    argv: list[str] | None = None, *, settings: Settings | None = None
) -> int:
    return await _async_main_args(parse_args(argv), settings=settings)


def main(argv: list[str] | None = None, *, settings: Settings | None = None) -> int:
    """Synchronous CLI entrypoint returning a process exit code."""
    args = parse_args(argv)
    if args.command == "list":
        return _run_list(as_json=args.json)
    if args.command == "mcp" and args.mcp_command == "serve":
        try:
            return _run_mcp_serve(args, settings or load_settings())
        except KeyboardInterrupt:
            return 130
    import asyncio

    try:
        return asyncio.run(_async_main_args(args, settings=settings))
    except KeyboardInterrupt:
        return 130


def entrypoint() -> None:
    """Console script target for ``legisbr`` and ``python -m legisbr``."""
    raise SystemExit(main())
