"""Tests for SQLite schema initialization, UPSERT/VACUUM stability, FTS5, Parquet, and ArchiveIndex."""

from __future__ import annotations

import builtins
import json
import os
import sqlite3
import sys
import tracemalloc
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from legisbr.core.archive import ArchiveIndex
from legisbr.core.document import Document
from legisbr.core.store import SearchHit, Store, strip_data_uri_images


def make_doc(**kwargs) -> Document:
    defaults = {
        "year": 2024,
        "title": "Lei Ordinária nº 1/2024",
        "type": "Lei",
        "situation": "Vigente",
        "summary": "Dispõe sobre normas administrativas.",
        "document_url": "https://example.org/lei/1",
        "text_markdown": (
            "Art. 1º Esta lei estabelece as disposições gerais sobre a "
            "Constituição estadual e a administração pública."
        ),
    }
    defaults.update(kwargs)
    return Document(**defaults)


async def test_fresh_store_initializes_schema_meta_and_indexes(tmp_path):
    db_path = tmp_path / "documents.db"
    async with Store(db_path, source="ACRE") as store:
        meta = dict(store.connection.execute("SELECT key, value FROM meta").fetchall())
        assert meta["schema_version"] == "2"
        assert meta["fts_enabled"] == "0"

        cols = {
            row[1] for row in store.connection.execute("PRAGMA table_info(documents)")
        }
        assert {"id", "source", "ref_url", "ref_title", "scraped_at"} <= cols
        indexes = {
            row[1] for row in store.connection.execute("PRAGMA index_list(documents)")
        }
        assert "documents_year" in indexes
        assert "documents_type" in indexes

        await store.save(
            make_doc(title="Lei nº 10/2020", year=2020),
            ref_url="https://example.org/list/1",
            ref_title="Lei 10",
        )
        doc1 = await store.get_document(1)
        assert doc1 is not None and doc1["source"] == "ACRE"

    # Re-opening must be idempotent and keep the assigned integer ID.
    async with Store(db_path) as store:
        assert await store.keys() == {("https://example.org/list/1", "Lei 10")}
        reopened = await store.get_document(1)
        assert reopened is not None and reopened["title"] == "Lei nº 10/2020"


async def test_upsert_keeps_stable_id_across_updates_vacuum_and_fts_has_zero_stale_hits(
    tmp_path,
):
    db_path = tmp_path / "documents.db"
    async with Store(db_path, fts=True, source="AC") as store:
        await store.save(
            make_doc(
                title="Lei nº 100/2024",
                text_markdown=(
                    "Art. 1º Regulamenta a piscicultura amazônica com regras "
                    "claras para cooperativas locais."
                ),
            ),
            ref_url="https://example.org/list/100",
            ref_title="Lei 100",
        )
        await store.save(
            make_doc(
                title="Lei nº 200/2024",
                document_url="https://example.org/lei/200",
                text_markdown=(
                    "Art. 1º Institui a política estadual de mobilidade urbana "
                    "e transporte coletivo."
                ),
            ),
            ref_url="https://example.org/list/200",
            ref_title="Lei 200",
        )
        first_id = store.connection.execute(
            "SELECT id FROM documents WHERE ref_title='Lei 100'"
        ).fetchone()[0]
        second_id = store.connection.execute(
            "SELECT id FROM documents WHERE ref_title='Lei 200'"
        ).fetchone()[0]

        # Delete a row to create a gap before VACUUM, and verify id stays stable.
        with store.connection:
            store.connection.execute("DELETE FROM documents WHERE id = ?", (first_id,))
            store.connection.execute(
                "DELETE FROM documents_fts WHERE rowid = ?", (first_id,)
            )
        store.connection.execute("VACUUM")
        after_vacuum_id = store.connection.execute(
            "SELECT id FROM documents WHERE ref_title='Lei 200'"
        ).fetchone()[0]
        assert after_vacuum_id == second_id

        # Replace Lei 200 with completely different content: id must stay identical
        # and old terms must vanish completely from FTS5.
        await store.save(
            make_doc(
                title="Lei nº 200/2024",
                document_url="https://example.org/lei/200",
                text_markdown=(
                    "Art. 1º Dispõe exclusivamente sobre reflorestamento de "
                    "nascentes e proteção de biomas."
                ),
            ),
            ref_url="https://example.org/list/200",
            ref_title="Lei 200",
        )
        after_update_id = store.connection.execute(
            "SELECT id FROM documents WHERE ref_title='Lei 200'"
        ).fetchone()[0]
        assert after_update_id == second_id

        assert await store.search("mobilidade") == []
        new_hits = await store.search("reflorestamento")
        assert len(new_hits) == 1
        assert new_hits[0].id == second_id
        assert new_hits[0].source == "AC"

    # Reopen with default fts=False: meta.fts_enabled='1' must still maintain FTS!
    async with Store(db_path) as store:
        await store.save(
            make_doc(
                title="Lei nº 200/2024",
                document_url="https://example.org/lei/200",
                text_markdown=(
                    "Art. 1º Disciplina a telemedicina pública em hospitais "
                    "regionais do interior."
                ),
            ),
            ref_url="https://example.org/list/200",
            ref_title="Lei 200",
        )
        assert await store.search("reflorestamento") == []
        hits = await store.search("telemedicina")
        assert len(hits) == 1 and hits[0].id == second_id
        assert hits[0].source == "AC"


def test_strip_data_uri_images_helper():
    raw = (
        "Art. 1º Texto inicial.\n"
        "![Brasão](data:image/png;base64,iVBORw0KGgoAAAANSUNIQUEBASE64TOKEN==)\n"
        "![Foto externa](https://example.org/foto.png)\n"
        "Art. 2º Texto final."
    )
    stripped = strip_data_uri_images(raw)
    assert "UNIQUEBASE64TOKEN" not in stripped
    assert "data:image/" not in stripped
    assert "![Foto externa](https://example.org/foto.png)" in stripped
    assert "Art. 1º Texto inicial." in stripped
    assert "Art. 2º Texto final." in stripped

    plain = "Art. 1º Sem imagens embutidas."
    assert strip_data_uri_images(plain) is plain


async def test_fts5_strips_base64_images_matches_diacritics_filters_and_rebuild(
    tmp_path,
):
    db_path = tmp_path / "documents.db"
    # Populate without FTS first, then run rebuild_fts().
    async with Store(db_path, source="SP") as store:
        await store.save(
            make_doc(
                year=2023,
                title="Emenda à Constituição Estadual nº 50/2023",
                type="Emenda Constitucional",
                situation="Vigente",
                summary="Altera dispositivos sobre educação e saúde.",
                document_url="https://example.org/sp/50",
                text_markdown=(
                    "Art. 1º Fica assegurada a proteção à Constituição e à saúde.\n\n"
                    "![Brasão](data:image/png;base64,XYZSECRETBASE64BLOB987654321)\n\n"
                    "Art. 2º A administração pública observará a transparência."
                ),
            ),
            ref_url="https://example.org/sp/50",
            ref_title="Emenda 50",
        )
        await store.save(
            make_doc(
                year=2024,
                title="Decreto nº 123/2024",
                type="Decreto",
                situation="Revogada",
                summary="Regulamenta ações de meio-ambiente.",
                document_url="https://example.org/sp/123",
                text_markdown=(
                    "Art. 1º Estabelece diretrizes sobre meio-ambiente e "
                    "licenciamento florestal no território estadual."
                ),
            ),
            ref_url="https://example.org/sp/123",
            ref_title="Decreto 123",
        )

        with pytest.raises(RuntimeError, match="FTS5 index is not built"):
            await store.search("constituicao")

        indexed = await store.rebuild_fts()
        assert indexed == 2
        meta = dict(store.connection.execute("SELECT key, value FROM meta").fetchall())
        assert meta["fts_enabled"] == "1"

        # Base64 data URI tokens must NOT be indexed.
        assert await store.search("XYZSECRETBASE64BLOB987654321") == []
        assert await store.search("base64") == []

        # Portuguese diacritic-insensitive search: "constituicao" -> "Constituição".
        hits = await store.search("constituicao")
        assert len(hits) == 1
        hit = hits[0]
        assert isinstance(hit, SearchHit)
        assert hit.source == "SP"
        assert hit.year == 2023
        assert hit.type == "Emenda Constitucional"
        assert "[" in hit.snippet and "]" in hit.snippet
        assert "XYZSECRETBASE64BLOB" not in hit.snippet

        # "saude" matches "saúde", "administracao" matches "administração".
        assert len(await store.search("saude")) == 1
        assert len(await store.search("administracao")) == 1

        # Filters work cleanly.
        assert await store.search("constituicao", year=2024) == []
        assert len(await store.search("constituicao", year=2023)) == 1
        assert len(await store.search("meio-ambiente", type="Decreto")) == 1
        assert await store.search("meio-ambiente", situation="Vigente") == []
        assert len(await store.search("meio-ambiente", situation="Revogada")) == 1

        # Natural query with punctuation/slashes falls back safely to quoted FTS terms.
        punct_hits = await store.search("Decreto nº 123/2024")
        assert len(punct_hits) == 1 and punct_hits[0].year == 2024


async def test_fts5_search_does_not_load_full_bodies(tmp_path):
    async with Store(tmp_path / "documents.db", fts=True) as store:
        padding = "norma estadual vigente " * 40000  # ~920 KB per doc
        for i in range(12):
            await store.save(
                make_doc(
                    title=f"Lei nº {i}/2024",
                    document_url=f"https://example.org/{i}",
                    text_markdown=f"Art. 1º Termo único constitucionalidade. {padding}",
                )
            )
        tracemalloc.start()
        hits = await store.search("constitucionalidade", limit=10)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert len(hits) == 10
        assert peak < 1024 * 1024


async def test_fts5_unavailable_raises_clear_runtime_error(monkeypatch, tmp_path):
    from legisbr.core import store as store_mod

    def fake_check(_conn):
        raise RuntimeError(
            "SQLite FTS5 extension is not enabled in this Python build; "
            "full-text search is unavailable."
        )

    monkeypatch.setattr(store_mod, "_check_fts5_available", fake_check)
    with pytest.raises(RuntimeError, match="FTS5"):
        async with Store(tmp_path / "documents.db", fts=True):
            pass


async def test_parquet_export_fixed_schema_zstd_heterogeneous_extra(tmp_path):
    db_path = tmp_path / "documents.db"
    async with Store(db_path, source="MG") as store:
        docs = [
            (
                make_doc(
                    year=2023,
                    title="Lei 1/2023",
                    document_url="https://example.org/2023/1",
                    raw=b"pdf-1",
                    raw_ext=".pdf",
                    numero=1,
                    tags=["fiscal", "orcamento"],
                    nullable_field=None,
                ),
                "list/2023/1",
                "Lei 1/2023",
            ),
            (
                make_doc(
                    year=2023,
                    title="Lei 2/2023",
                    document_url="https://example.org/2023/2",
                    nested={"autor": "Executivo", "processo": 42},
                    nullable_field="now-a-string",
                ),
                "list/2023/2",
                "Lei 2/2023",
            ),
            (
                make_doc(
                    year=2024,
                    title="Decreto 3/2024",
                    type="Decreto",
                    document_url="https://example.org/2024/3",
                    portal_id="abc-999",
                    active=True,
                ),
                "list/2024/3",
                "Decreto 3/2024",
            ),
            (
                make_doc(
                    year=2024,
                    title="Decreto 4/2024",
                    type="Decreto",
                    document_url="https://example.org/2024/4",
                ),
                "list/2024/4",
                "Decreto 4/2024",
            ),
        ]
        for doc, ref_url, ref_title in docs:
            await store.save(doc, ref_url=ref_url, ref_title=ref_title)

        # 1. Per-year Parquet export with small batch_size=1 to force multi-batch streaming.
        per_year_dir = tmp_path / "parquet_years"
        count = await store.export(
            per_year_dir, fmt="parquet", single_file=False, batch_size=1
        )
        assert count == 4

        t2023 = pq.read_table(per_year_dir / "2023/data.parquet")
        t2024 = pq.read_table(per_year_dir / "2024/data.parquet")
        assert t2023.num_rows == 2
        assert t2024.num_rows == 2
        assert t2023.schema == t2024.schema

        expected_types = {
            "id": pa.int64(),
            "source": pa.string(),
            "ref_url": pa.string(),
            "ref_title": pa.string(),
            "document_url": pa.string(),
            "title": pa.string(),
            "year": pa.int32(),
            "type": pa.string(),
            "situation": pa.string(),
            "summary": pa.string(),
            "text_markdown": pa.string(),
            "file_path": pa.string(),
            "extra_json": pa.string(),
        }
        assert {field.name: field.type for field in t2023.schema} == expected_types

        # Verify ZSTD compression.
        pf = pq.ParquetFile(per_year_dir / "2023/data.parquet")
        assert pf.metadata.row_group(0).column(0).compression == "ZSTD"

        # 2. single_file=True into a directory -> data.parquet
        single_dir = tmp_path / "parquet_single"
        assert (
            await store.export(
                single_dir, fmt="parquet", single_file=True, batch_size=2
            )
            == 4
        )
        table = pq.read_table(single_dir / "data.parquet")
        assert table.num_rows == 4
        rows = table.to_pylist()
        assert [r["year"] for r in rows] == [2023, 2023, 2024, 2024]
        assert all(r["source"] == "MG" for r in rows)
        assert rows[0]["file_path"] is not None and rows[0]["file_path"].endswith(
            ".pdf"
        )
        assert rows[1]["file_path"] is None
        assert json.loads(rows[0]["extra_json"]) == {
            "numero": 1,
            "tags": ["fiscal", "orcamento"],
            "nullable_field": None,
        }
        assert json.loads(rows[1]["extra_json"]) == {
            "nested": {"autor": "Executivo", "processo": 42},
            "nullable_field": "now-a-string",
        }
        assert json.loads(rows[2]["extra_json"]) == {
            "portal_id": "abc-999",
            "active": True,
        }
        assert json.loads(rows[3]["extra_json"]) == {}

        # 3. single_file=True with explicit .parquet path
        explicit_file = tmp_path / "custom" / "corpus.parquet"
        assert (
            await store.export(
                explicit_file, fmt="parquet", single_file=True, batch_size=2
            )
            == 4
        )
        assert pq.read_table(explicit_file).num_rows == 4


async def test_parquet_export_missing_pyarrow_gives_install_hint(monkeypatch, tmp_path):
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "pyarrow" or name.startswith("pyarrow."):
            raise ImportError("No module named 'pyarrow'")
        return real_import(name, globals, locals, fromlist, level)

    for mod in [
        m for m in list(sys.modules) if m == "pyarrow" or m.startswith("pyarrow.")
    ]:
        monkeypatch.delitem(sys.modules, mod, raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)

    async with Store(tmp_path / "documents.db") as store:
        await store.save(make_doc())
        with pytest.raises(ImportError, match=r"pip install 'legisbr\[parquet\]'"):
            await store.export(tmp_path / "out", fmt="parquet")


async def test_archive_index_multi_source_query_stats_and_readonly_immutable_fallback(
    tmp_path,
):
    data_dir = tmp_path / "archives"

    # Build 3 archives: AC (indexed), SP (indexed), RJ (unindexed).
    async with Store(data_dir / "ACRE" / "documents.db", fts=True, source="ACRE") as ac:
        run_id = await ac.start_run("ACRE")
        await ac.save(
            make_doc(
                year=2023,
                title="Lei Estadual de Proteção Ambiental",
                type="Lei",
                document_url="https://ac.gov.br/lei/1",
                text_markdown=(
                    "Art. 1º Institui o fundo estadual de proteção ambiental "
                    "e conservação da floresta amazônica."
                ),
            )
        )
        await ac.finish_run(run_id, 1, 0, {}, {"seconds": 1.5})

    async with Store(
        data_dir / "SAO_PAULO" / "documents.db", fts=True, source="SAO_PAULO"
    ) as sp:
        await sp.save(
            make_doc(
                year=2024,
                title="Lei Ambiental Paulista",
                type="Lei",
                document_url="https://sp.gov.br/lei/2",
                text_markdown=(
                    "Art. 1º Política ambiental paulista sobre proteção ambiental, "
                    "saneamento ambiental e licenciamento ambiental."
                ),
            )
        )
        await sp.save(
            make_doc(
                year=2024,
                title="Decreto Tributário Paulista",
                type="Decreto",
                document_url="https://sp.gov.br/dec/3",
                text_markdown=(
                    "Art. 1º Regulamenta alíquotas de imposto estadual sobre "
                    "operações de circulação de mercadorias."
                ),
            )
        )

    async with Store(data_dir / "RIO" / "documents.db", fts=False, source="RIO") as rj:
        await rj.save(
            make_doc(
                year=2022,
                title="Lei do Rio sem FTS",
                document_url="https://rj.gov.br/lei/1",
            )
        )

    with ArchiveIndex(data_dir) as index:
        sources = index.sources()
        assert [s["source"] for s in sources] == ["ACRE", "RIO", "SAO_PAULO"]
        by_name = {s["source"]: s for s in sources}
        assert (
            by_name["ACRE"]["fts_enabled"] is True and by_name["ACRE"]["documents"] == 1
        )
        assert (
            by_name["RIO"]["fts_enabled"] is False and by_name["RIO"]["documents"] == 1
        )
        assert by_name["SAO_PAULO"]["documents"] == 2

        # Cross-jurisdiction query merges BM25 hits and skips unindexed RIO cleanly.
        hits = index.query("ambiental")
        assert len(hits) == 2
        assert {h.source for h in hits} == {"ACRE", "SAO_PAULO"}
        assert hits[0].rank <= hits[1].rank

        # Source / alias / year / doc_type filters.
        ac_only = index.query("ambiental", sources=["acre"])
        assert len(ac_only) == 1 and ac_only[0].source == "ACRE"
        sp_alias = index.query("ambiental", sources=["SP"])
        assert len(sp_alias) == 1 and sp_alias[0].source == "SAO_PAULO"
        assert len(index.query("ambiental", year=2024)) == 1
        assert len(index.query("tributario", doc_type="Decreto")) == 1
        assert index.query("tributario", doc_type="Lei") == []

        # get() by source (canonical or alias) + id.
        sp_id = hits[0].id if hits[0].source == "SAO_PAULO" else hits[1].id
        doc = index.get("sao_paulo", sp_id)
        assert doc is not None and "ambiental" in doc["text_markdown"].lower()
        doc_by_alias = index.get("SP", sp_id)
        assert doc_by_alias is not None and doc_by_alias["id"] == sp_id
        assert index.get("NONEXISTENT", 1) is None

        # stats() across archives.
        stats = index.stats()
        stats_by_name = {s["source"]: s for s in stats}
        assert stats_by_name["ACRE"]["last_run"]["docs"] == 1
        assert stats_by_name["SAO_PAULO"]["by_year"] == [{"year": 2024, "documents": 2}]

    # Explicit database paths support.
    explicit = ArchiveIndex(databases=[data_dir / "ACRE" / "documents.db"])
    assert [s["source"] for s in explicit.sources()] == ["ACRE"]

    # Simulate a read-only mount (chmod 0555 dir + 0444 files) on a clean WAL archive:
    # mode=ro fails trying to create/write -shm, and ArchiveIndex falls back to immutable=1.
    ro_dir = tmp_path / "ro_mount" / "ACRE"
    ro_db = ro_dir / "documents.db"
    async with Store(ro_db, fts=True, source="ACRE") as ro_store:
        await ro_store.save(
            make_doc(
                year=2023,
                title="Lei Estadual de Proteção Ambiental",
                type="Lei",
                document_url="https://ac.gov.br/lei/1",
                text_markdown=(
                    "Art. 1º Institui o fundo estadual de proteção ambiental "
                    "e conservação da floresta amazônica."
                ),
            )
        )

    for child in ro_dir.iterdir():
        os.chmod(child, 0o444)
    os.chmod(ro_dir, 0o555)
    try:
        ro_index = ArchiveIndex(ro_dir.parent)
        ro_sources = ro_index.sources()
        assert len(ro_sources) == 1
        assert ro_sources[0]["documents"] == 1
        if hasattr(os, "geteuid") and os.geteuid() != 0:
            assert ro_sources[0]["immutable"] is True
        ro_hits = ro_index.query("floresta")
        assert len(ro_hits) == 1 and ro_hits[0].source == "ACRE"
        ro_doc = ro_index.get("ACRE", ro_hits[0].id)
        assert ro_doc is not None and "amazônica" in ro_doc["text_markdown"]
        ro_stats = ro_index.stats()
        assert ro_stats[0]["documents"] == 1
    finally:
        os.chmod(ro_dir, 0o755)
        for child in ro_dir.iterdir():
            os.chmod(child, 0o644)


async def test_archive_index_immutable_fallback_on_operational_error(
    monkeypatch, tmp_path
):
    from legisbr.core import archive as archive_mod

    db_path = tmp_path / "ACRE" / "documents.db"
    async with Store(db_path, fts=True, source="ACRE") as store:
        await store.save(
            make_doc(
                title="Lei de Recursos Hídricos",
                text_markdown="Art. 1º Protege bacias hidrográficas e mananciais.",
            )
        )

    seen_uris: list[str] = []
    real_connect = sqlite3.connect

    def fake_connect(database, *args, **kwargs):
        seen_uris.append(str(database))
        if isinstance(database, str) and "mode=ro" in database:
            raise sqlite3.OperationalError("attempt to write a readonly database")
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(archive_mod.sqlite3, "connect", fake_connect)

    index = ArchiveIndex(databases={"ACRE": db_path})
    hits = index.query("hidrograficas")
    assert len(hits) == 1 and hits[0].source == "ACRE"
    assert any("mode=ro" in uri for uri in seen_uris)
    assert any("immutable=1" in uri for uri in seen_uris)


@pytest.mark.parametrize(
    ("error_msg", "error_code"),
    [
        ("database is locked", sqlite3.SQLITE_BUSY),
        ("database table is locked", sqlite3.SQLITE_LOCKED),
        ("database is locked", None),
    ],
    ids=["sqlite-busy", "sqlite-locked", "busy-message-only"],
)
async def test_archive_index_busy_or_locked_never_falls_back_to_immutable(
    monkeypatch, tmp_path, error_msg, error_code
):
    from legisbr.core import archive as archive_mod

    db_path = tmp_path / "ACRE" / "documents.db"
    async with Store(db_path, fts=True, source="ACRE") as store:
        await store.save(make_doc(title="Lei Concorrente"))

    seen_calls: list[tuple[str, dict]] = []

    def busy_connect(database, *args, **kwargs):
        seen_calls.append((str(database), dict(kwargs)))
        exc = sqlite3.OperationalError(error_msg)
        if error_code is not None:
            exc.sqlite_errorcode = error_code  # type: ignore[attr-defined]
        raise exc

    monkeypatch.setattr(archive_mod.sqlite3, "connect", busy_connect)

    index = ArchiveIndex(databases={"ACRE": db_path})
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        index.query("administracao")

    assert len(seen_calls) == 1
    uri, kwargs = seen_calls[0]
    assert uri.startswith("file:///")
    assert "mode=ro" in uri
    assert "immutable=1" not in uri
    assert kwargs.get("timeout") == 5.0


async def test_archive_index_cache_invalidation_on_external_modification_and_close(
    tmp_path,
):
    import gc

    db_path = tmp_path / "ACRE" / "documents.db"
    async with Store(db_path, fts=False, source="ACRE") as store:
        await store.save(
            make_doc(
                title="Lei Inicial",
                document_url="https://ac.gov.br/lei/1",
                text_markdown=(
                    "Art. 1º Norma estadual inicial sem índice textual de busca "
                    "construído na base de dados."
                ),
            )
        )

    index = ArchiveIndex(tmp_path)
    resolved = db_path.resolve()
    # First access caches the connection with has_fts=False.
    assert index.query("florestal") == []
    assert resolved in index._conn_cache
    first_entry = index._conn_cache[resolved]
    first_conn = first_entry.conn
    assert first_entry.has_fts is False

    # Repeated query reuses the exact same cached connection.
    assert index.query("florestal") == []
    assert index._conn_cache[resolved] is first_entry

    # External writer adds a document and builds FTS5 -> invalidates cached entry!
    async with Store(db_path, fts=True, source="ACRE") as store:
        await store.save(
            make_doc(
                title="Lei Florestal Nova",
                document_url="https://ac.gov.br/lei/2",
                text_markdown=(
                    "Art. 1º Estabelece diretrizes de proteção florestal e manejo "
                    "sustentável no território estadual."
                ),
            )
        )

    hits = index.query("florestal")
    assert len(hits) == 1
    assert hits[0].title == "Lei Florestal Nova"
    second_entry = index._conn_cache[resolved]
    assert second_entry is not first_entry
    assert second_entry.conn is not first_conn
    assert second_entry.has_fts is True
    # Old invalidated connection must already be closed.
    with pytest.raises(sqlite3.ProgrammingError):
        first_conn.execute("SELECT 1")

    # Explicit close() releases and closes all cached connections cleanly.
    index.close()
    assert index._conn_cache == {}
    with pytest.raises(sqlite3.ProgrammingError):
        second_entry.conn.execute("SELECT 1")

    # weakref.finalize cleans up even when close() is not called explicitly.
    temp_index = ArchiveIndex(tmp_path)
    assert len(temp_index.query("florestal")) == 1
    leaked_conn = temp_index._conn_cache[resolved].conn
    del temp_index
    gc.collect()
    with pytest.raises(sqlite3.ProgrammingError):
        leaked_conn.execute("SELECT 1")


async def test_archive_index_parallel_multi_archive_bm25_parity_and_thread_safety(
    tmp_path,
):
    from concurrent.futures import ThreadPoolExecutor

    data_dir = tmp_path / "multi"
    # Build 12 archives (> max_workers=8) to exercise parallel ThreadPoolExecutor fan-out.
    for i in range(12):
        name = f"ESTADO_{i:02d}"
        async with Store(data_dir / name / "documents.db", fts=True, source=name) as s:
            for j in range(3):
                repeats = "ambiental " * ((i + j) % 5 + 1)
                await s.save(
                    make_doc(
                        year=2020 + (i % 4),
                        title=f"Lei {i}-{j} Ambiental",
                        document_url=f"https://example.org/{i}/{j}",
                        text_markdown=(
                            f"Art. 1º Estabelece a política pública {repeats}"
                            f"aplicável no território do estado {i}."
                        ),
                    )
                )

    with ArchiveIndex(data_dir) as parallel_idx:
        parallel_hits = parallel_idx.query("ambiental", limit=15)
        parallel_sources = parallel_idx.sources()
        parallel_stats = parallel_idx.stats()
        assert len(parallel_idx._conn_cache) == 12

        # Exact RRF ranking parity against single-archive sequential queries.
        per_archive_parts: list[list[SearchHit]] = []
        for i in range(12):
            name = f"ESTADO_{i:02d}"
            with ArchiveIndex(databases={name: data_dir / name / "documents.db"}) as si:
                per_archive_parts.append(si.query("ambiental", limit=15))
        from dataclasses import replace as dc_replace

        scored: list[tuple[float, float, str, int, SearchHit]] = []
        for part in per_archive_parts:
            for pos, hit in enumerate(part, start=1):
                rrf_rank = -1.0 / (60.0 + pos)
                scored.append(
                    (
                        rrf_rank,
                        hit.rank,
                        hit.source,
                        hit.id,
                        dc_replace(hit, rank=rrf_rank),
                    )
                )
        scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        expected = [item[4] for item in scored[:15]]

        assert parallel_hits == expected
        assert all(
            parallel_hits[i].rank <= parallel_hits[i + 1].rank
            for i in range(len(parallel_hits) - 1)
        )
        assert [s["source"] for s in parallel_sources] == [
            f"ESTADO_{i:02d}" for i in range(12)
        ]
        assert [s["source"] for s in parallel_stats] == [
            f"ESTADO_{i:02d}" for i in range(12)
        ]
        assert all(s["documents"] == 3 for s in parallel_sources)

        # Reusable ThreadPoolExecutor is created once and reused across calls.
        pool_after_first = parallel_idx._state.pool
        assert pool_after_first is not None

        # Concurrent multi-threaded callers sharing the same ArchiveIndex must stay safe & exact.
        with ThreadPoolExecutor(max_workers=6) as callers:
            futures = [
                callers.submit(parallel_idx.query, "ambiental", limit=15)
                for _ in range(12)
            ]
            for fut in futures:
                assert fut.result() == expected
        assert parallel_idx._state.pool is pool_after_first

    # Exiting context manager closed all 12 cached connections and shut down the pool.
    assert parallel_idx._conn_cache == {}
    assert parallel_idx._state.pool is None


async def test_rebuild_fts_is_atomic_on_mid_rebuild_failure(tmp_path, monkeypatch):
    from legisbr.core import store as store_mod

    db_path = tmp_path / "documents.db"
    async with Store(db_path, fts=True, source="AC") as store:
        await store.save(
            make_doc(
                title="Lei Piscicultura",
                document_url="https://example.org/1",
                text_markdown="Art. 1º Regulamenta a piscicultura cooperativa local.",
            )
        )
        await store.save(
            make_doc(
                title="Lei Reflorestamento",
                document_url="https://example.org/2",
                text_markdown="Art. 1º Institui programa de reflorestamento nativo.",
            )
        )
        assert len(await store.search("piscicultura")) == 1
        assert len(await store.search("reflorestamento")) == 1

        real_strip = store_mod.strip_data_uri_images

        # Case 1: Fail on first document before any INSERT into new documents_fts.
        def fail_first(text: str) -> str:
            raise RuntimeError("boom on first doc")

        monkeypatch.setattr(store_mod, "strip_data_uri_images", fail_first)
        with pytest.raises(RuntimeError, match="boom on first doc"):
            await store.rebuild_fts()
        monkeypatch.setattr(store_mod, "strip_data_uri_images", real_strip)

        # Previous FTS5 table and both rows must remain intact!
        assert len(await store.search("piscicultura")) == 1
        assert len(await store.search("reflorestamento")) == 1

        # Case 2: Fail on second batch after first batch INSERT has executed.
        calls = 0

        def fail_second(text: str) -> str:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("boom on second batch")
            return real_strip(text)

        monkeypatch.setattr(store_mod, "_FTS_BATCH_SIZE", 1)
        monkeypatch.setattr(store_mod, "strip_data_uri_images", fail_second)
        with pytest.raises(RuntimeError, match="boom on second batch"):
            await store.rebuild_fts()
        monkeypatch.setattr(store_mod, "strip_data_uri_images", real_strip)

        assert len(await store.search("piscicultura")) == 1
        assert len(await store.search("reflorestamento")) == 1


async def test_search_connection_strips_nul_and_skips_quote_retry_on_busy_or_missing_table(
    tmp_path,
):
    from legisbr.core.store import _search_connection

    db_path = tmp_path / "documents.db"
    async with Store(db_path, fts=True, source="SP") as store:
        await store.save(
            make_doc(
                title="Decreto nº 123/2024",
                text_markdown=(
                    "Art. 1º Protege a Constituição e o saneamento básico no estado."
                ),
            )
        )

        # NUL-only returns empty list; embedded NUL is stripped cleanly.
        assert await store.search("\x00") == []
        assert await store.search(" \x00 \t ") == []
        hits = await store.search("constit\x00uicao")
        assert len(hits) == 1

        # Genuine syntax / unknown column error falls back to quoted terms.
        assert len(await store.search("Decreto nº 123/2024")) == 1
        assert await store.search("unknowncol:saneamento") == []

    # Busy / locked / missing table errors MUST NOT retry with quoted FTS terms.
    for msg, code in (
        ("database is locked", sqlite3.SQLITE_BUSY),
        ("database table is locked", sqlite3.SQLITE_LOCKED),
        ("disk I/O error", sqlite3.SQLITE_IOERR),
        ("no such table: documents_fts", None),
    ):
        attempts = 0

        class FailingConn:
            def execute(self, sql, params=()):
                nonlocal attempts
                attempts += 1
                exc = sqlite3.OperationalError(msg)
                if code is not None:
                    exc.sqlite_errorcode = code  # type: ignore[attr-defined]
                raise exc

        with pytest.raises(sqlite3.OperationalError, match=msg):
            _search_connection(
                FailingConn(),  # type: ignore[arg-type]
                "Decreto 123/2024",
                check_fts=False,
            )
        assert attempts == 1


async def test_parquet_export_byte_cap_splits_row_groups_keeping_string_schema(
    tmp_path, monkeypatch
):
    from legisbr.core import store as store_mod

    db_path = tmp_path / "documents.db"
    async with Store(db_path, source="MG") as store:
        bodies = [f"Art. 1º Doc {i} " + ("a" * 500) for i in range(4)] + [
            # Single document exceeding the cap itself must still flush as a 1-row group.
            "Art. 1º Oversized " + ("b" * 2000)
        ]
        for idx, body in enumerate(bodies):
            await store.save(
                make_doc(
                    title=f"Lei {idx}",
                    document_url=f"https://example.org/{idx}",
                    text_markdown=body,
                )
            )

        monkeypatch.setattr(store_mod, "_PARQUET_MAX_BATCH_BYTES", 1100)
        out_file = tmp_path / "capped.parquet"
        count = await store.export(
            out_file, fmt="parquet", single_file=True, batch_size=1000
        )
        assert count == 5

        pf = pq.ParquetFile(out_file)
        assert pf.num_row_groups >= 3
        table = pf.read()
        assert table.num_rows == 5
        assert table.schema.field("text_markdown").type == pa.string()
        assert table.column("text_markdown").to_pylist() == bodies


async def test_archive_index_close_race_prevents_leaked_connection(
    tmp_path, monkeypatch
):
    import threading
    from legisbr.core import archive as archive_mod

    db_path = tmp_path / "ACRE" / "documents.db"
    async with Store(db_path, fts=True, source="ACRE") as store:
        await store.save(make_doc(title="Lei Concorrente"))

    entered_open = threading.Event()
    allow_return = threading.Event()
    real_open = archive_mod._open_readonly
    opened_conns: list[sqlite3.Connection] = []

    def slow_open(path):
        conn, immutable = real_open(path)
        opened_conns.append(conn)
        entered_open.set()
        allow_return.wait(timeout=5.0)
        return conn, immutable

    monkeypatch.setattr(archive_mod, "_open_readonly", slow_open)

    index = ArchiveIndex(tmp_path)
    errors: list[BaseException] = []

    def worker():
        try:
            index.query("administracao")
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=worker)
    t.start()
    assert entered_open.wait(timeout=5.0)
    index.close()
    allow_return.set()
    t.join(timeout=5.0)

    assert len(errors) == 1 and isinstance(errors[0], RuntimeError)
    assert "closed" in str(errors[0]).lower()
    assert index._conn_cache == {}
    assert len(opened_conns) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        opened_conns[0].execute("SELECT 1")

    with pytest.raises(RuntimeError, match="closed"):
        index.query("administracao")


async def test_archive_index_inode_swap_wal_warning_and_missing_fts_retry(
    tmp_path, monkeypatch, caplog
):
    import logging

    from legisbr.core import archive as archive_mod

    db_path = tmp_path / "ACRE" / "documents.db"
    async with Store(db_path, fts=True, source="ACRE") as store:
        await store.save(
            make_doc(
                title="Lei Original",
                document_url="https://ac.gov.br/1",
                text_markdown=(
                    "Art. 1º Termo alfa exclusivo do arquivo original estadual."
                ),
            )
        )

    # Create a second DB at a different inode with identical size and identical mtime_ns.
    alt_db = tmp_path / "ACRE" / "replacement.db"
    async with Store(alt_db, fts=True, source="ACRE") as alt_store:
        await alt_store.save(
            make_doc(
                title="Lei Trocada!",
                document_url="https://ac.gov.br/1",
                text_markdown=(
                    "Art. 1º Termo beta exclusivo do arquivo trocado! estadual."
                ),
            )
        )

    sig = archive_mod._db_signature(db_path.resolve())
    assert sig is not None and len(sig) == 5
    assert sig[0] == os.stat(db_path).st_ino

    with ArchiveIndex(tmp_path) as index:
        assert len(index.query("alfa")) == 1
        assert index.query("beta") == []

        resolved = db_path.resolve()
        if sys.platform == "win32":
            # Windows disallows os.replace() over a file held open by SQLite; verify
            # inode-only signature invalidation via a monkeypatched st_ino bump instead.
            orig_entry = index._conn_cache[resolved]
            real_stat = archive_mod.os.stat

            class _BumpedInoStat:
                def __init__(self, wrapped: os.stat_result) -> None:
                    self._wrapped = wrapped
                    self.st_ino = wrapped.st_ino + 1

                def __getattr__(self, name: str):
                    return getattr(self._wrapped, name)

            with monkeypatch.context() as mp:

                def bumped_ino_stat(path, *args, **kwargs):
                    st = real_stat(path, *args, **kwargs)
                    if isinstance(path, (str, os.PathLike)) and Path(path) == resolved:
                        return _BumpedInoStat(st)
                    return st

                mp.setattr(archive_mod.os, "stat", bumped_ino_stat)
                bumped_sig = archive_mod._db_signature(resolved)
                assert bumped_sig is not None
                assert bumped_sig[0] != orig_entry.signature[0]
                assert bumped_sig[1:] == orig_entry.signature[1:]
                assert len(index.query("alfa")) == 1
                assert index._conn_cache[resolved] is not orig_entry
                assert orig_entry.closed is True
            active_term = "alfa"
        else:
            orig_st = os.stat(db_path)
            os.replace(alt_db, db_path)
            # Force identical mtime_ns (and verify size matches) so only st_ino differs!
            os.utime(db_path, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
            assert os.stat(db_path).st_mtime_ns == orig_st.st_mtime_ns
            assert os.stat(db_path).st_size == orig_st.st_size
            assert os.stat(db_path).st_ino != orig_st.st_ino

            assert len(index.query("beta")) == 1
            assert index.query("alfa") == []
            active_term = "beta"

        # Cached entry encountering `no such table: documents_fts` invalidates and retries once.
        cached_entry = index._conn_cache[resolved]
        assert cached_entry.has_fts is True
        # Drop documents_fts directly via a separate connection, then fake signature equality
        # so the cached handle is attempted first and hits OperationalError: no such table.
        raw_conn = sqlite3.connect(db_path)
        try:
            raw_conn.execute("DROP TABLE documents_fts")
            raw_conn.commit()
        finally:
            raw_conn.close()
        new_sig = archive_mod._db_signature(resolved)
        assert new_sig is not None
        cached_entry.signature = new_sig
        assert index.query(active_term) == []
        assert index._conn_cache[resolved].has_fts is False

    # Falling back to immutable=1 while a non-empty -wal exists must emit a WARNING.
    wal_file = db_path.with_name("documents.db-wal")
    wal_file.write_bytes(b"non-empty-wal-bytes")
    real_connect = sqlite3.connect

    def ro_fails_connect(database, *args, **kwargs):
        if isinstance(database, str) and "mode=ro" in database:
            raise sqlite3.OperationalError("attempt to write a readonly database")
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(archive_mod.sqlite3, "connect", ro_fails_connect)
    with caplog.at_level(logging.WARNING, logger="legisbr.core.archive"):
        conn, is_immutable = archive_mod._open_readonly(db_path)
        conn.close()
    assert is_immutable is True
    assert "immutable=1" in caplog.text and "wal" in caplog.text.lower()


async def test_archive_index_single_string_source_direct_dir_and_unfinished_run_stats(
    tmp_path,
):
    from legisbr.registry import Source

    data_dir = tmp_path / "archives"
    sp_dir = data_dir / "SAO_PAULO"
    async with Store(sp_dir / "documents.db", fts=True, source="SAO_PAULO") as sp:
        run_done = await sp.start_run("SAO_PAULO")
        await sp.save(
            make_doc(
                year=2024,
                title="Lei Paulista Ambiental",
                text_markdown=(
                    "Art. 1º Estabelece normas gerais de proteção ambiental paulista."
                ),
            )
        )
        await sp.finish_run(run_done, 1, 0, {}, {"seconds": 2.0})
        # Start an unfinished run that must be ignored by stats().
        await sp.start_run("SAO_PAULO")

    with ArchiveIndex(data_dir) as index:
        # Passing a single string or Source enum must NOT iterate characters.
        hits_str = index.query("ambiental", sources="SP")
        hits_enum = index.query("ambiental", sources=Source.SP)
        assert len(hits_str) == 1 and hits_str[0].source == "SAO_PAULO"
        assert len(hits_enum) == 1 and hits_enum[0].source == "SAO_PAULO"

        stats = index.stats()
        assert len(stats) == 1
        assert stats[0]["last_run"] is not None
        assert stats[0]["last_run"]["id"] == run_done
        assert stats[0]["last_run"]["finished_at"] is not None

    # Direct single-archive directory containing documents.db is discovered cleanly.
    with ArchiveIndex(sp_dir) as direct_index:
        assert [s["source"] for s in direct_index.sources()] == ["SAO_PAULO"]
        assert len(direct_index.query("ambiental")) == 1


async def test_archive_index_rrf_surfaces_small_specialized_archive_alongside_large(
    tmp_path,
):
    data_dir = tmp_path / "multi_scale"

    # Large Federal archive: 30 docs, 10 match "ambiental" (high IDF, strong negative BM25).
    async with Store(
        data_dir / "LEGISLACAO_FEDERAL" / "documents.db",
        fts=True,
        source="LEGISLACAO_FEDERAL",
    ) as fed:
        for i in range(30):
            if i < 10:
                body = f"Art. 1º Norma federal {i} sobre licenciamento ambiental e fiscalização ambiental."
            else:
                body = f"Art. 1º Norma federal {i} sobre orçamento tributário e previdência social."
            await fed.save(
                make_doc(
                    title=f"Lei Federal {i}",
                    document_url=f"https://camara.leg.br/{i}",
                    text_markdown=body,
                )
            )

    # Small specialized CONAMA archive: ALL 5 docs mention "ambiental" -> IDF clamped to ~1e-6!
    async with Store(
        data_dir / "CONAMA" / "documents.db", fts=True, source="CONAMA"
    ) as conama:
        for i in range(5):
            await conama.save(
                make_doc(
                    title=f"Resolução CONAMA {i}",
                    document_url=f"https://conama.mma.gov.br/{i}",
                    text_markdown=(
                        f"Art. 1º Estabelece diretriz ambiental específica de número {i}."
                    ),
                )
            )

    with ArchiveIndex(data_dir) as index:
        # Single-archive query preserves raw SQLite BM25 (tiny magnitude near -1e-6 for CONAMA).
        conama_single = index.query("ambiental", sources="CONAMA", limit=5)
        assert len(conama_single) == 5
        assert conama_single[0].rank > -0.01  # raw BM25 (not RRF -1/61 ≈ -0.01639)

        # Multi-archive query uses RRF so CONAMA surfaces alongside LEGISLACAO_FEDERAL!
        merged = index.query("ambiental", limit=6)
        assert len(merged) == 6
        sources_in_top_6 = {h.source for h in merged}
        assert sources_in_top_6 == {"CONAMA", "LEGISLACAO_FEDERAL"}
        assert all(merged[i].rank <= merged[i + 1].rank for i in range(len(merged) - 1))


async def test_fts5_near_comma_and_deep_parentheses_fall_back_cleanly(tmp_path):
    db_path = tmp_path / "documents.db"
    async with Store(db_path, fts=True, source="SP") as store:
        await store.save(
            make_doc(
                title="Lei Ambiental 1",
                text_markdown=(
                    "Art. 1º Regulamenta o licenciamento ambiental e saneamento básico."
                ),
            )
        )

        # NEAR with comma between terms raises "expected integer, got ..." in FTS5;
        # fallback quoting must prevent an uncaught OperationalError.
        assert await store.search("NEAR(licenciamento, ambiental)") == []

        # Deeply nested parentheses raise "fts5: parser stack overflow";
        # fallback quoting must execute cleanly and still match the token.
        nested = "(" * 120 + "licenciamento" + ")" * 120
        hits = await store.search(nested)
        assert len(hits) == 1 and hits[0].title == "Lei Ambiental 1"


def test_open_readonly_closes_connection_on_database_error(tmp_path, monkeypatch):
    from legisbr.core import archive as archive_mod

    corrupt = tmp_path / "documents.db"
    corrupt.write_bytes(b"not a valid sqlite database header")

    opened: list[sqlite3.Connection] = []
    real_connect = sqlite3.connect

    def spy_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(archive_mod.sqlite3, "connect", spy_connect)
    with pytest.raises(sqlite3.DatabaseError):
        archive_mod._open_readonly(corrupt)

    assert len(opened) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        opened[0].execute("SELECT 1")


async def test_archive_index_relative_paths_and_special_uri_characters(
    tmp_path, monkeypatch
):
    # 1. Relative ".", "..", and "documents.db" resolve the enclosing archive directory name.
    sp_dir = tmp_path / "SAO_PAULO"
    async with Store(sp_dir / "documents.db", fts=True, source="SAO_PAULO") as store:
        await store.save(
            make_doc(
                title="Lei Paulista Ambiental",
                text_markdown="Art. 1º Política estadual de proteção ambiental paulista.",
            )
        )

    monkeypatch.chdir(sp_dir)
    with ArchiveIndex(".") as idx:
        assert [s["source"] for s in idx.sources()] == ["SAO_PAULO"]
        assert len(idx.query("ambiental", sources="SP")) == 1
        assert idx.get("SP", 1) is not None

    with ArchiveIndex(databases=["documents.db"]) as idx_db:
        assert [s["source"] for s in idx_db.sources()] == ["SAO_PAULO"]
        assert idx_db.get("SP", 1) is not None

    sub = sp_dir / "2024"
    sub.mkdir()
    monkeypatch.chdir(sub)
    with ArchiveIndex("..") as idx_parent:
        assert [s["source"] for s in idx_parent.sources()] == ["SAO_PAULO"]
        assert len(idx_parent.query("ambiental", sources="SP")) == 1

    # 2. Paths with SQLite URI special characters (?, #, %, spaces, Unicode) open cleanly.
    special_names = ["dir with spaces", "a%20b", "a%b", "são paulo"]
    if sys.platform != "win32":
        special_names.extend(["a?b", "a#b"])
    for dirname in special_names:
        archive_root = tmp_path / dirname
        db = archive_root / "ACRE" / "documents.db"
        async with Store(db, fts=True, source="ACRE") as store:
            await store.save(
                make_doc(
                    title=f"Lei {dirname}",
                    text_markdown=(
                        f"Art. 1º Norma estadual sobre biodiversidade em {dirname}."
                    ),
                )
            )
        with ArchiveIndex(archive_root) as idx_special:
            assert [s["source"] for s in idx_special.sources()] == ["ACRE"]
            hits = idx_special.query("biodiversidade")
            assert len(hits) == 1 and hits[0].source == "ACRE"
            doc = idx_special.get("AC", hits[0].id)
            assert doc is not None and doc["title"] == f"Lei {dirname}"


async def test_export_uses_year_ref_index_and_legacy_fallback_preserves_order(
    tmp_path, monkeypatch
):
    from legisbr.core import store as store_mod

    db_path = tmp_path / "documents.db"
    # Insert rows intentionally out of (year, ref_url, ref_title) order.
    unsorted_rows = [
        (2024, "https://example.org/b", "Lei B"),
        (2023, "https://example.org/z", "Lei Z"),
        (2024, "https://example.org/a", "Lei A2"),
        (2024, "https://example.org/a", "Lei A1"),
        (2023, "https://example.org/a", "Lei A0"),
    ]
    expected_order = sorted(unsorted_rows)

    async with Store(db_path, source="SP") as store:
        for year, url, title in unsorted_rows:
            await store.save(
                make_doc(year=year, title=title, document_url=url),
                ref_url=url,
                ref_title=title,
            )

        indexes = {
            row[1] for row in store.connection.execute("PRAGMA index_list(documents)")
        }
        assert "documents_year_ref" in indexes

        # Indexed DB must have zero TEMP B-TREE for both all-years and single-year export.
        for sql, params in (
            (
                "EXPLAIN QUERY PLAN SELECT ref_url, ref_title, text_markdown "
                "FROM documents ORDER BY year, ref_url, ref_title",
                (),
            ),
            (
                "EXPLAIN QUERY PLAN SELECT ref_url, ref_title, text_markdown "
                "FROM documents WHERE year=? ORDER BY ref_url, ref_title",
                (2024,),
            ),
        ):
            plan = " ".join(
                str(r[3]) for r in store.connection.execute(sql, params).fetchall()
            )
            assert "TEMP B-TREE" not in plan

        # Indexed export order check (JSONL + Parquet).
        indexed_jsonl = tmp_path / "indexed.jsonl"
        assert await store.export(indexed_jsonl, fmt="jsonl", single_file=True) == 5
        indexed_rows = [
            json.loads(line)
            for line in indexed_jsonl.read_text(encoding="utf-8").splitlines()
        ]
        assert [
            (r["year"], r["ref_url"], r["ref_title"]) for r in indexed_rows
        ] == expected_order

        # Drop documents_year_ref to simulate a legacy/read-only DB lacking the index,
        # and force small chunking to exercise multi-chunk primary-key hydration.
        with store.connection:
            store.connection.execute("DROP INDEX documents_year_ref")
        assert store_mod._has_year_ref_index(store.connection) is False
        monkeypatch.setattr(store_mod, "_EXPORT_ID_CHUNK_SIZE", 2)

        for fmt in ("json", "jsonl"):
            out_file = tmp_path / f"legacy_all.{fmt}"
            assert await store.export(out_file, fmt=fmt, single_file=True) == 5
            text = out_file.read_text(encoding="utf-8")
            rows = (
                json.loads(text)
                if fmt == "json"
                else [json.loads(line) for line in text.splitlines()]
            )
            assert [
                (r["year"], r["ref_url"], r["ref_title"]) for r in rows
            ] == expected_order
            assert all("_export_row_id" not in r for r in rows)

        legacy_pq = tmp_path / "legacy_all.parquet"
        assert await store.export(legacy_pq, fmt="parquet", single_file=True) == 5
        pq_rows = pq.read_table(legacy_pq).to_pylist()
        assert [
            (r["year"], r["ref_url"], r["ref_title"]) for r in pq_rows
        ] == expected_order

        # Single-year filtered legacy export also preserves deterministic order.
        legacy_2024 = tmp_path / "legacy_2024.jsonl"
        assert (
            await store.export(legacy_2024, fmt="jsonl", single_file=True, year=2024)
            == 3
        )
        rows_2024 = [
            json.loads(line)
            for line in legacy_2024.read_text(encoding="utf-8").splitlines()
        ]
        assert [(r["year"], r["ref_url"], r["ref_title"]) for r in rows_2024] == [
            row for row in expected_order if row[0] == 2024
        ]


async def test_strip_data_uri_images_handles_brackets_in_alt_text_and_is_linear(
    tmp_path,
):
    import time

    samples = [
        "Antes ![Brasão [SP]](data:image/png;base64,BRACKETBASE64TOKEN1==) Depois",
        "Antes ![[Figura 1]](data:image/jpeg;base64,BRACKETBASE64TOKEN2==) Depois",
        r"Antes ![Alt \] Escaped](data:image/gif;base64,BRACKETBASE64TOKEN3==) Depois",
    ]
    for raw in samples:
        stripped = strip_data_uri_images(raw)
        assert "data:image/" not in stripped
        assert "BRACKETBASE64TOKEN" not in stripped
        assert stripped == "Antes Depois"

    # Adversarial unclosed brackets must execute linearly without catastrophic backtracking.
    adversarial = "![" + "[" * 20_000 + "a" * 20_000 + "data:image/"
    t0 = time.perf_counter()
    assert strip_data_uri_images(adversarial) == adversarial
    assert time.perf_counter() - t0 < 0.2

    # End-to-end FTS5 verification: bracketed alt-text base64 blob is never indexed.
    async with Store(tmp_path / "documents.db", fts=True, source="SP") as store:
        await store.save(
            make_doc(
                title="Lei com Brasão",
                text_markdown=(
                    "Art. 1º Estabelece regras sobre saneamento estadual.\n\n"
                    "![Brasão [SP]](data:image/png;base64,SECRETBRACKETBLOB999==)\n\n"
                    "Art. 2º Disposições finais."
                ),
            )
        )
        assert await store.search("SECRETBRACKETBLOB999") == []
        assert len(await store.search("saneamento")) == 1
