from __future__ import annotations
import json
import logging
import sqlite3
import tracemalloc

import pytest

from legisbr.core.document import Document
from legisbr.core.sink import DocumentSink, ErrorRecord, NullSink
from legisbr.core.store import Store


def document(**kwargs) -> Document:
    return Document(
        **{
            "year": 2024,
            "title": "Lei 1",
            "type": "Lei",
            "situation": "Vigente",
            "document_url": "https://example.org/1",
            "text_markdown": "Art. 1º Esta lei estabelece as disposições para a administração pública.",
            **kwargs,
        }
    )


async def test_long_titles_and_stable_listing_identity(tmp_path):
    async with Store(tmp_path / "documents.db") as store:
        for suffix in ("one", "two"):
            await store.save(
                document(title="a" * 300 + suffix, raw=suffix.encode(), raw_ext=".pdf"),
                ref_url="listing",
                ref_title=suffix,
            )
        assert await store.keys() == {("listing", "one"), ("listing", "two")}
        assert len(list((tmp_path / "2024/docs").glob("*.pdf"))) == 2
        for fmt in ("json", "jsonl"):
            assert await store.export(tmp_path / "export", fmt) == 2
            text = (tmp_path / f"export/2024/data.{fmt}").read_text(encoding="utf-8")
            rows = (
                json.loads(text)
                if fmt == "json"
                else [json.loads(line) for line in text.splitlines()]
            )
            assert {row["document_url"] for row in rows} == {"https://example.org/1"}
            assert all("raw" not in row for row in rows)


async def test_underscore_listing_fields_are_not_stored(tmp_path):
    async with Store(tmp_path / "documents.db") as store:
        await store.save(document(_pdf_link="https://example.org/1.pdf", number="1"))
        await store.export(tmp_path / "export")
        row = json.loads(
            (tmp_path / "export/2024/data.jsonl").read_text(encoding="utf-8")
        )
        assert row["number"] == "1" and "_pdf_link" not in row


async def test_failed_insert_preserves_existing_row_and_file(tmp_path):
    async with Store(tmp_path / "documents.db") as store:
        await store.save(document(raw=b"old", raw_ext=".pdf"))
        store.connection.execute(
            "CREATE TRIGGER fail BEFORE INSERT ON documents BEGIN SELECT RAISE(ABORT, 'crash'); END"
        )
        with pytest.raises(sqlite3.IntegrityError):
            await store.save(document(raw=b"new", raw_ext=".pdf"))
        row = store.connection.execute("SELECT file_path FROM documents").fetchone()
        assert (tmp_path / row[0]).read_bytes() == b"old"
        assert len(await store.keys()) == 1


async def test_summary_does_not_load_bodies(tmp_path):
    async with Store(tmp_path / "documents.db") as store:
        body = "x" * (1024 * 1024)
        for i in range(100):
            await store.save(document(title=str(i), text_markdown=body))
        tracemalloc.start()
        summary = await store.summary()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert summary[0]["documents"] == 100
        assert peak < 1024 * 1024


async def test_import_fails_loudly_without_deleting_inputs(tmp_path):
    source = tmp_path / "2024/data.json"
    source.parent.mkdir()
    source.write_text("[broken", encoding="utf-8")
    async with Store(tmp_path / "documents.db") as store:
        with pytest.raises(json.JSONDecodeError):
            await store.import_json(tmp_path)
        assert source.read_text(encoding="utf-8") == "[broken"
        source.write_text(
            json.dumps([document(file_path="old.pdf").model_dump()]), encoding="utf-8"
        )
        assert await store.import_json(tmp_path) == (1, 0)
        assert (
            store.connection.execute("SELECT file_path FROM documents").fetchone()[0]
            == "old.pdf"
        )


async def test_export_import_round_trip_keeps_listing_keys(tmp_path):
    async with Store(tmp_path / "a/documents.db") as store:
        await store.save(document(), ref_url="listing", ref_title="Listing title")
        await store.export(tmp_path / "archive", "json")
    async with Store(tmp_path / "b/documents.db") as store:
        assert await store.import_json(tmp_path / "archive") == (1, 0)
        assert await store.keys() == {("listing", "Listing title")}
        extra = store.connection.execute("SELECT extra FROM documents").fetchone()[0]
        assert json.loads(extra) == {}


async def test_import_records_invalid_rows_and_rejects_non_list(tmp_path):
    source = tmp_path / "2024/data.json"
    source.parent.mkdir()
    rows = [document().model_dump(), {**document(title="Lei 2").model_dump()}]
    rows[1]["situation"] = ""
    source.write_text(json.dumps(rows), encoding="utf-8")
    async with Store(tmp_path / "documents.db") as store:
        assert await store.import_json(tmp_path) == (1, 1)
        assert len(await store.keys()) == 1
        title, message = store.connection.execute(
            "SELECT title, message FROM errors"
        ).fetchone()
        assert title == "Lei 2" and "situation" in message

        source.write_text(json.dumps({"documents": rows}), encoding="utf-8")
        with pytest.raises(ValueError, match="JSON array"):
            await store.import_json(tmp_path)


async def test_error_runs(tmp_path):
    async with Store(tmp_path / "documents.db") as store:
        run = await store.start_run("TEST")
        await store.record_error(run_id=run, message="failed", year=2024)
        await store.finish_run(run, 1, 1, {"test": {"requests": 1}})
        assert store.connection.execute("SELECT errors FROM runs").fetchone()[0] == 1


@pytest.mark.parametrize(
    "field", ["title", "type", "situation", "document_url", "text_markdown"]
)
def test_document_validates_required_text(field):
    with pytest.raises(ValueError):
        document(**{field: " "})


async def test_cancelled_context_entry_closes_open_connection():
    import asyncio

    store = Store(":memory:")
    original_open = store.open

    async def interrupted_open():
        await original_open()
        raise asyncio.CancelledError

    store.open = interrupted_open
    with pytest.raises(asyncio.CancelledError):
        async with store:
            pass
    assert store._connection is None


def test_document_normalizes_title_whitespace_and_null_summary():
    doc = document(title="Ato\n      n° 4.307/2012", summary=None)
    assert doc.title == "Ato n° 4.307/2012" and doc.summary == ""


async def test_import_normalizes_ref_title_like_listing_keys(tmp_path):
    (tmp_path / "2024").mkdir()
    row = document().model_dump() | {"ref_url": "listing", "ref_title": "Lei\n   1"}
    (tmp_path / "2024/data.json").write_text(json.dumps([row]), encoding="utf-8")
    async with Store(tmp_path / "documents.db") as store:
        assert await store.import_json(tmp_path) == (1, 0)
        assert await store.keys() == {("listing", "Lei 1")}


def _raw_files(root):
    return sorted(p.read_bytes() for p in root.glob("*/docs/*") if p.is_file())


async def test_raw_file_path_is_relative_so_archives_can_move(tmp_path):
    async with Store(tmp_path / "documents.db") as store:
        await store.save(document(raw=b"pdf", raw_ext=".pdf"))
        (path,) = store.connection.execute("SELECT file_path FROM documents").fetchone()
    assert path.startswith("2024/docs/") and path.endswith(".pdf")
    assert (tmp_path / path).read_bytes() == b"pdf"


async def test_replacing_a_document_removes_its_old_raw_file(tmp_path):
    async with Store(tmp_path / "documents.db") as store:
        await store.save(document(raw=b"old", raw_ext=".pdf"))
        await store.save(document(raw=b"new", raw_ext=".html", year=2025))
        await store.save(document(raw=b"other", raw_ext=".pdf"), ref_title="Lei 2")
    assert _raw_files(tmp_path) == [b"new", b"other"]


async def test_failed_insert_removes_the_new_orphan_raw_file(tmp_path):
    async with Store(tmp_path / "documents.db") as store:
        await store.save(document(raw=b"old", raw_ext=".pdf"))
        store.connection.execute(
            "CREATE TRIGGER fail BEFORE INSERT ON documents BEGIN SELECT RAISE(ABORT, 'crash'); END"
        )
        with pytest.raises(sqlite3.IntegrityError):
            await store.save(document(raw=b"new", raw_ext=".pdf"))
    assert _raw_files(tmp_path) == [b"old"]


async def test_replace_never_deletes_files_the_store_did_not_write(tmp_path):
    foreign = tmp_path / "2024" / "external.pdf"
    foreign.parent.mkdir()
    foreign.write_bytes(b"external")
    async with Store(tmp_path / "documents.db") as store:
        await store.save(document(), file_path=str(foreign))
        await store.save(document(raw=b"new", raw_ext=".pdf"))
    assert foreign.read_bytes() == b"external"


async def test_runs_keep_stats(tmp_path):
    db = tmp_path / "documents.db"
    async with Store(db) as store:
        run = await store.start_run("TEST")
        await store.finish_run(run, 1, 0, {}, {"seconds": 2.5})
        (stats,) = store.connection.execute("SELECT stats FROM runs").fetchone()
    assert json.loads(stats) == {"seconds": 2.5}


async def test_memory_store_save_raw_false_and_true():
    async with Store(":memory:", save_raw=True) as strict_store:
        with pytest.raises(ValueError, match="filesystem store"):
            await strict_store.save(document(raw=b"pdf-bytes", raw_ext=".pdf"))

    async with Store(":memory:", save_raw=False) as mem_store:
        await mem_store.save(document(raw=b"pdf-bytes", raw_ext=".pdf"))
        assert await mem_store.keys() == {("https://example.org/1", "Lei 1")}
        doc = await mem_store.get_by_url("https://example.org/1")
        assert doc is not None and doc["file_path"] is None


async def test_filesystem_store_save_raw_false_writes_no_raw_files(tmp_path):
    async with Store(tmp_path / "documents.db", save_raw=False) as store:
        await store.save(document(raw=b"pdf-bytes", raw_ext=".pdf"))
        doc = await store.get_document(1)
        assert doc is not None and doc["file_path"] is None
    assert _raw_files(tmp_path) == []


async def test_low_memory_and_default_cache_pragmas(tmp_path):
    async with Store(tmp_path / "default.db") as store:
        (cache_size,) = store.connection.execute("PRAGMA cache_size").fetchone()
        assert cache_size == -16000
        (busy_timeout,) = store.connection.execute("PRAGMA busy_timeout").fetchone()
        assert busy_timeout == 5000
    async with Store(tmp_path / "low.db", low_memory=True) as store:
        (cache_size,) = store.connection.execute("PRAGMA cache_size").fetchone()
        assert cache_size == -4000
        (busy_timeout,) = store.connection.execute("PRAGMA busy_timeout").fetchone()
        assert busy_timeout == 5000


async def test_save_raw_false_skips_pre_insert_file_path_select(tmp_path):
    async with Store(tmp_path / "no_raw.db", save_raw=False) as store:
        seen_sql: list[str] = []
        store.connection.set_trace_callback(seen_sql.append)
        await store.save(document(title="Lei 1", raw=b"pdf-bytes", raw_ext=".pdf"))
        store.connection.set_trace_callback(None)
        assert not any("SELECT file_path FROM documents" in sql for sql in seen_sql)

    async with Store(tmp_path / "with_raw.db", save_raw=True) as store:
        seen_sql_raw: list[str] = []
        store.connection.set_trace_callback(seen_sql_raw.append)
        await store.save(document(title="Lei 1", raw=b"pdf-bytes", raw_ext=".pdf"))
        store.connection.set_trace_callback(None)
        assert any("SELECT file_path FROM documents" in sql for sql in seen_sql_raw)


async def test_iter_keys_streams_in_batches_and_filters_year(tmp_path):
    async with Store(tmp_path / "documents.db") as store:
        for i in range(7):
            year = 2023 if i < 3 else 2024
            await store.save(
                document(
                    year=year,
                    title=f"Lei {i}",
                    document_url=f"https://example.org/{i}",
                )
            )
        all_keys = [key async for key in store.iter_keys(batch_size=2)]
        assert len(all_keys) == 7
        assert set(all_keys) == await store.keys()

        keys_2023 = [key async for key in store.iter_keys(year=2023, batch_size=2)]
        assert set(keys_2023) == await store.keys(year=2023)
        assert len(keys_2023) == 3


async def test_document_sink_protocol_error_record_and_null_sink(caplog):
    store = Store(":memory:", save_raw=False)
    null_sink = NullSink()
    assert isinstance(store, DocumentSink)
    assert isinstance(null_sink, DocumentSink)

    async with store:
        run_id = await store.start_run("TEST")
        err = ErrorRecord(
            message="boom",
            run_id=run_id,
            year=2024,
            type="Lei",
            situation="Vigente",
            title="Lei 1",
            url="https://example.org/1",
        )
        await store.record_error(err)
        row = store.connection.execute(
            "SELECT run_id, year, type, situation, title, url, message FROM errors"
        ).fetchone()
        assert dict(row) == {
            "run_id": run_id,
            "year": 2024,
            "type": "Lei",
            "situation": "Vigente",
            "title": "Lei 1",
            "url": "https://example.org/1",
            "message": "boom",
        }

    # NullSink logs when no on_error callback is given.
    with caplog.at_level(logging.ERROR, logger="legisbr.core.sink"):
        async with null_sink:
            run_id = await null_sink.start_run("TEST")
            assert run_id == 0
            assert [k async for k in null_sink.iter_keys()] == []
            await null_sink.save(document())
            await null_sink.record_error(
                ErrorRecord(message="logged err", title="Lei 9", url="https://x.test/9")
            )
            await null_sink.finish_run(run_id, 1, 1, {})
    assert "logged err" in caplog.text

    # NullSink supports both sync and async on_error callbacks.
    sync_seen: list[ErrorRecord] = []
    async_seen: list[ErrorRecord] = []

    async def on_err_async(record: ErrorRecord) -> None:
        async_seen.append(record)

    sync_sink = NullSink(on_error=sync_seen.append)
    async_sink = NullSink(on_error=on_err_async)
    sample_err = ErrorRecord(message="cb err")
    await sync_sink.record_error(sample_err)
    await async_sink.record_error(sample_err)
    assert sync_seen == [sample_err]
    assert async_seen == [sample_err]


async def test_json_and_jsonl_export_fall_back_to_store_source_when_empty(tmp_path):
    db_path = tmp_path / "ACRE" / "documents.db"
    async with Store(db_path, source="ACRE") as store:
        await store.save(document(title="Lei 1"))
        # Simulate a row where the per-row source column is empty.
        with store.connection:
            store.connection.execute("UPDATE documents SET source = ''")
        for fmt in ("json", "jsonl"):
            out_dir = tmp_path / f"out_{fmt}"
            assert await store.export(out_dir, fmt=fmt, single_file=True) == 1
            text = (out_dir / f"data.{fmt}").read_text(encoding="utf-8")
            rows = (
                json.loads(text)
                if fmt == "json"
                else [json.loads(line) for line in text.splitlines()]
            )
            assert rows[0]["source"] == "ACRE"


async def test_import_json_handles_non_dict_invalid_scalars_raw_fields_ref_title_and_empty_source(
    tmp_path,
):
    data_dir = tmp_path / "2024"
    data_dir.mkdir()
    valid_row = {
        **document(title="Lei Valida 1", file_path="existing.pdf").model_dump(),
        "raw": "aGVsbG8=",
        "raw_ext": ".bin",
        "ref_title": 12345,
        "ref_url": ["not-a-string-url"],
        "source": "",
    }
    bad_scalar_row = {
        "year": True,
        "type": ["Lei"],
        "situation": {"status": "bad"},
        "title": ["Lista como titulo"],
        "document_url": ["https://example.org/bad"],
        "text_markdown": "",
    }
    rows = [123, None, ["nested"], bad_scalar_row, valid_row]
    (data_dir / "data.json").write_text(json.dumps(rows), encoding="utf-8")

    async with Store(tmp_path / "documents.db", source="ACRE") as store:
        imported, rejected = await store.import_json(tmp_path)
        assert (imported, rejected) == (1, 4)
        assert await store.keys() == {("https://example.org/1", "Lei Valida 1")}

        doc = await store.get_document(1)
        assert doc is not None
        assert doc["source"] == "ACRE"
        assert doc["file_path"] == "existing.pdf"
        assert _raw_files(tmp_path) == []

        errors = store.connection.execute(
            "SELECT year, type, situation, title, url, message FROM errors"
        ).fetchall()
        assert len(errors) == 4
        # The validation error row must coerce bool year -> NULL and list/dict -> str.
        bad_err = next(e for e in errors if e["title"] == "['Lista como titulo']")
        assert bad_err["year"] is None
        assert bad_err["type"] == "['Lei']"
        assert bad_err["situation"] == "{'status': 'bad'}"
        assert bad_err["url"] == "['https://example.org/bad']"


async def test_export_json_handles_empty_extra_column(tmp_path):
    async with Store(tmp_path / "documents.db", source="ACRE") as store:
        await store.save(document(title="Lei 1"))
        with store.connection:
            store.connection.execute("UPDATE documents SET extra = ''")
        for fmt in ("json", "jsonl"):
            out_dir = tmp_path / f"empty_extra_{fmt}"
            assert await store.export(out_dir, fmt=fmt, single_file=True) == 1
            text = (out_dir / f"data.{fmt}").read_text(encoding="utf-8")
            rows = (
                json.loads(text)
                if fmt == "json"
                else [json.loads(line) for line in text.splitlines()]
            )
            assert len(rows) == 1 and rows[0]["title"] == "Lei 1"


def test_store_dead_export_wrappers_removed():
    assert not hasattr(Store, "_export_json_target")
    assert not hasattr(Store, "_export_parquet")


async def test_export_archive_readonly_open_store_suffix_conflict_and_data_dir(
    tmp_path, monkeypatch
):
    from legisbr.core import archive as archive_mod
    from legisbr.core.store import export_archive
    from legisbr.registry import Source

    custom_dir = tmp_path / "custom_data"
    sp_db = custom_dir / "SAO_PAULO" / "documents.db"
    real_open_readonly = archive_mod._open_readonly
    opened_paths: list[str] = []

    def spy_open_readonly(path):
        opened_paths.append(str(path))
        return real_open_readonly(path)

    monkeypatch.setattr(archive_mod, "_open_readonly", spy_open_readonly)

    async with Store(sp_db, source="SAO_PAULO") as store:
        await store.save(document(title="Lei SP 1"))

        # Even when Store is open on disk, export_archive must open a separate read-only connection.
        out_jsonl = export_archive(store, tmp_path / "from_open_store.jsonl")
        assert out_jsonl == tmp_path / "from_open_store.jsonl"
        assert str(sp_db) in opened_paths
        lines = out_jsonl.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1 and json.loads(lines[0])["source"] == "SAO_PAULO"

    # In-memory open Store still exports cleanly by borrowing its connection.
    async with Store(":memory:", save_raw=False, source="MEM") as mem_store:
        await mem_store.save(document(title="Lei Mem"))
        mem_out = export_archive(mem_store, tmp_path / "mem.jsonl")
        assert json.loads(mem_out.read_text(encoding="utf-8"))["title"] == "Lei Mem"

    # Explicit fmt conflicting with out suffix must raise ValueError without creating bogus dirs.
    bad_path = tmp_path / "wrong.parquet"
    with pytest.raises(ValueError, match="suffix"):
        export_archive(sp_db, bad_path, fmt="jsonl")
    assert not bad_path.exists()

    with pytest.raises(ValueError, match="suffix"):
        export_archive(sp_db, tmp_path / "wrong.jsonl", fmt="parquet")

    # Source + custom data_dir resolves archive under custom_dir.
    by_source = export_archive(
        Source.SP, tmp_path / "by_source.jsonl", data_dir=custom_dir
    )
    assert by_source == tmp_path / "by_source.jsonl"
    assert json.loads(by_source.read_text(encoding="utf-8"))["title"] == "Lei SP 1"
