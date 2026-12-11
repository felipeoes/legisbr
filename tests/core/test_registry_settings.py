"""Unit tests for lazy registry, PEP 562 package exports, Settings, and zero side effects."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import legisbr
from legisbr.core.http import HttpClient
from legisbr.core.query import SearchCapabilities
from legisbr.core.scraper import BaseScraper
from legisbr.core.store import Store
from legisbr.registry import SCRAPERS, Source, SourceInfo, get_spec, sources
from legisbr.settings import Settings, export_dotenv


def test_all_30_sources_resolve_cleanly_and_match_classes():
    assert len(SCRAPERS) == 30
    assert len(Source) == 30
    assert {spec.code for spec in SCRAPERS} == set(Source)
    assert all(isinstance(spec.code, Source) for spec in SCRAPERS)

    all_infos = sources()
    assert len(all_infos) == 30
    assert all(isinstance(info, SourceInfo) for info in all_infos)
    assert all(isinstance(info.code, Source) for info in all_infos)
    assert {spec.code for spec in SCRAPERS if spec.insecure_tls} == {Source.AC}
    assert {spec.code for spec in SCRAPERS if spec.legacy_tls_ciphers} == {Source.BA}
    rs_spec = get_spec(Source.RS)
    assert rs_spec.workers == 10
    assert rs_spec.rps == 25
    assert rs_spec.disable_cookies is True

    seen_names: set[str] = set()
    for spec in SCRAPERS:
        # Pairwise disjoint lookup names across all 30 sources
        overlap = seen_names & spec.names
        assert not overlap, f"Duplicate names for {spec.name}: {overlap}"
        seen_names |= spec.names

        assert get_spec(spec.code) is spec
        for alias in spec.names:
            assert get_spec(alias) is spec

        cls = spec.load_cls()
        assert cls is spec.cls
        assert cls.name == spec.name
        assert cls.__name__ == spec.cls_name
        assert cls.capabilities == spec.capabilities


def test_source_enum_federal_canonical_and_camara_alias():
    assert legisbr.Source is Source
    assert Source.FEDERAL == "federal"
    assert str(Source.FEDERAL) == "federal"
    assert json.dumps({"code": Source.FEDERAL}) == '{"code": "federal"}'

    federal = get_spec(Source.FEDERAL)
    assert federal is get_spec("federal")
    assert federal is get_spec("camara")
    assert federal is get_spec("Camara")
    assert federal is get_spec("LEGISLACAO_FEDERAL")
    assert federal.code is Source.FEDERAL
    assert "Camara" in federal.aliases
    assert federal.info().code is Source.FEDERAL


def test_database_path_routes_by_scope(tmp_path: Path):
    federal = get_spec(Source.FEDERAL)
    conama = get_spec(Source.CONAMA)
    acre = get_spec(Source.AC)

    base = tmp_path / "base"
    states = tmp_path / "states"
    env = tmp_path / "env"

    assert federal.database_path(base, state_dir=states, specific_dir=env) == (
        base / "LEGISLACAO_FEDERAL" / "documents.db"
    )
    assert conama.database_path(base, state_dir=states, specific_dir=env) == (
        env / "CONAMA" / "documents.db"
    )
    assert acre.database_path(base, state_dir=states, specific_dir=env) == (
        states / "ACRE" / "documents.db"
    )
    assert acre.database_path(base) == base / "ACRE" / "documents.db"


def test_import_legisbr_and_sources_is_lazy_without_heavy_imports():
    code = (
        "import sys, threading, legisbr; "
        "assert legisbr.Source.PI == 'pi'; "
        "assert legisbr.Source.FEDERAL == 'federal'; "
        "infos = legisbr.sources(); "
        "assert len(infos) == 30; "
        "assert threading.active_count() == 1; "
        "forbidden = ('aiohttp', 'bs4', 'pydantic', 'pypdfium2', 'PIL', 'pypdf', 'pydantic_ai', 'pyarrow', 'mcp'); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "scrapers = [m for m in sys.modules if m.startswith('legisbr.scrapers')]; "
        "assert not loaded, f'Heavy modules loaded: {loaded}'; "
        "assert not scrapers, f'Scraper modules loaded: {scrapers}'"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)


def test_pep562_lazy_exports():
    assert legisbr.Source is Source
    assert legisbr.Store is Store
    assert legisbr.Settings is Settings
    assert legisbr.Client is not legisbr.AsyncClient
    assert legisbr.ArchiveIndex is not legisbr.AsyncArchiveIndex
    with pytest.raises(AttributeError):
        getattr(legisbr, "NotARealExport")

    # PEP 562 __dir__() exposes every export in __all__ without loading heavy deps.
    code = (
        "import sys, legisbr; "
        "names = dir(legisbr); "
        "missing = [n for n in legisbr.__all__ if n not in names]; "
        "assert not missing, f'Missing from dir(legisbr): {missing}'; "
        "forbidden = ('aiohttp', 'bs4', 'pydantic', 'pypdfium2', 'PIL', 'pypdf', 'pydantic_ai', 'pyarrow', 'mcp'); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'dir(legisbr) loaded heavy modules: {loaded}'"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)


def test_registry_mt_no_ocr_and_sc_alias():
    mt = get_spec(Source.MT)
    assert mt.needs_ocr is False
    sc = get_spec(Source.SC)
    assert "SantaCatarina" in sc.aliases
    assert get_spec("SantaCatarina") is sc


def test_registry_tuned_portal_settings():
    expected = {
        Source.FEDERAL: (100, 48, 6, False),
        Source.AL: (60, 64, 3, False),
        Source.BA: (4, 4, 7, False),
        Source.CE: (40, 32, 6, False),
        Source.DF: (100, 48, 6, True),
        Source.ES: (50, 48, 6, True),
        Source.GO: (100, 48, 6, False),
        Source.MS: (50, 48, 6, False),
        Source.MT: (1.8, 4, 6, False),
        Source.MG: (30, 24, 6, False),
        Source.PA: (15, 6, 6, False),
        Source.PB: (10, 16, 6, False),
        Source.PE: (80, 64, 3, True),
        Source.RJ: (45, 32, 3, False),
        Source.RS: (25, 10, 6, True),
        Source.RO: (20, 32, 6, False),
        Source.SC: (25, 24, 6, False),
        Source.SP: (35, 32, 6, False),
        Source.SE: (25, 16, 6, False),
    }
    for code, (rps, workers, max_retries, disable_cookies) in expected.items():
        spec = get_spec(code)
        assert spec.rps == rps, f"{code}: rps"
        assert spec.workers == workers, f"{code}: workers"
        assert spec.max_retries == max_retries, f"{code}: max_retries"
        assert spec.disable_cookies is disable_cookies, f"{code}: disable_cookies"
    assert get_spec(Source.BA).insecure_tls is False
    assert get_spec(Source.BA).legacy_tls_ciphers is True
    icmbio = get_spec(Source.ICMBIO)
    assert icmbio.start_year == 2011
    assert icmbio.uses_pdf is True
    assert icmbio.needs_ocr is True
    assert get_spec(Source.ES).start_year == 1947
    assert get_spec(Source.MT).start_year == 1979
    pr = get_spec(Source.PR)
    assert pr.start_year == 1947
    assert pr.uses_pdf is True
    assert pr.needs_ocr is True
    assert pr.rps == 0.3
    assert pr.pause_on_403 == 35 * 60
    assert pr.disable_cookies is True
    assert pr.workers == 64
    assert pr.needs_proxy is True
    assert pr.max_retries == 4
    assert get_spec(Source.AL).capabilities == SearchCapabilities(
        native_year=True, native_type=True, native_number=True
    )
    assert get_spec(Source.AP).capabilities == SearchCapabilities(
        native_year=False, native_type=True
    )
    assert get_spec(Source.CE).capabilities == SearchCapabilities(
        native_year=True, native_type=True
    )
    assert get_spec(Source.ES).capabilities == SearchCapabilities(
        native_year=True,
        native_type=True,
        native_number=True,
        native_situation=True,
        native_text=True,
    )
    assert pr.capabilities == SearchCapabilities(
        native_year=True,
        native_type=True,
        native_number=True,
        native_text=True,
        direct_id=True,
    )
    assert get_spec(Source.PE).capabilities == SearchCapabilities(
        native_year=True, native_type=True
    )
    assert get_spec(Source.SE).capabilities == SearchCapabilities(
        native_year=True, native_type=True, native_number=True
    )
    assert Settings().llm_concurrency == 24


async def test_base_scraper_aenter_creates_no_log_dir(tmp_path: Path, monkeypatch):
    missing_log_dir = tmp_path / "should_not_exist"
    monkeypatch.setenv("LOG_DIR", str(missing_log_dir))

    class DummyScraper(BaseScraper):
        name = "DUMMY"
        base_url = "https://example.org"

    scraper = DummyScraper(
        store=Store(":memory:"), http=HttpClient(), years=range(2024, 2025)
    )
    async with scraper:
        pass
    assert not missing_log_dir.exists()


def test_settings_from_env_reads_env_file_without_mutating_os_environ(
    tmp_path: Path, monkeypatch
):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# comment line",
                'LLM_MODEL="openai:gpt-4.1-mini"',
                "LLM_PDF_INPUT=true",
                "LLM_BATCH_SIZE=7",
                "LLM_CONCURRENCY=4",
                "PDF_WORKERS=3",
                f"SAVE_DIR={tmp_path / 'out'}",
                f"LOG_DIR={tmp_path / 'logs'}",
                "PROXY_FILE_PATH=proxies.txt",
                "export LEGISBR_TEST_ONLY_VAR=from_file",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("LEGISBR_TEST_ONLY_VAR", raising=False)
    before = dict(os.environ)

    settings = Settings.from_env(
        env_file=env_file,
        environ={"LLM_BATCH_SIZE": "12"},  # env takes precedence over file
    )

    assert dict(os.environ) == before
    assert "LEGISBR_TEST_ONLY_VAR" not in os.environ
    assert settings.llm_model == "openai:gpt-4.1-mini"
    assert settings.llm_pdf_input is True
    assert settings.llm_batch_size == 12
    assert settings.llm_concurrency == 4
    assert settings.pdf_workers == 3
    assert settings.save_dir == tmp_path / "out"
    assert settings.log_dir == tmp_path / "logs"
    assert settings.build_proxy_config() == {"file_path": "proxies.txt"}


def test_settings_from_env_explicit_save_dir_overrides_dotenv_scoped_dirs(
    tmp_path: Path,
):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                f"SAVE_DIR={tmp_path / 'default'}",
                f"STATE_LEGISLATION_SAVE_DIR={tmp_path / 'states'}",
                f"SPECIFIC_LEGISLATION_SAVE_DIR={tmp_path / 'specific'}",
            ]
        ),
        encoding="utf-8",
    )

    # Without SAVE_DIR in environ, .env scoped dirs still apply.
    from_dotenv = Settings.from_env(env_file=env_file, environ={})
    assert from_dotenv.save_dir == tmp_path / "default"
    assert from_dotenv.state_legislation_save_dir == tmp_path / "states"
    assert from_dotenv.specific_legislation_save_dir == tmp_path / "specific"

    # Explicit SAVE_DIR in environ suppresses .env's STATE_* / SPECIFIC_* overrides.
    override_dir = tmp_path / "override"
    overridden = Settings.from_env(
        env_file=env_file, environ={"SAVE_DIR": str(override_dir)}
    )
    assert overridden.save_dir == override_dir
    assert overridden.state_legislation_save_dir is None
    assert overridden.specific_legislation_save_dir is None

    # Explicit STATE_LEGISLATION_SAVE_DIR in environ alongside SAVE_DIR is still honored.
    explicit_state = tmp_path / "explicit_states"
    both = Settings.from_env(
        env_file=env_file,
        environ={
            "SAVE_DIR": str(override_dir),
            "STATE_LEGISLATION_SAVE_DIR": str(explicit_state),
        },
    )
    assert both.save_dir == override_dir
    assert both.state_legislation_save_dir == explicit_state
    assert both.specific_legislation_save_dir is None


def test_export_dotenv_exports_missing_keys_and_respects_existing_env(
    tmp_path: Path, monkeypatch
):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "LEGISBR_PROVIDER_A=from_dotenv_a",
                "LEGISBR_PROVIDER_B=from_dotenv_b",
                f"SAVE_DIR={tmp_path / 'dotenv_save'}",
                f"STATE_LEGISLATION_SAVE_DIR={tmp_path / 'dotenv_states'}",
                f"SPECIFIC_LEGISLATION_SAVE_DIR={tmp_path / 'dotenv_specific'}",
            ]
        ),
        encoding="utf-8",
    )

    # Track keys with monkeypatch so teardown cleans up everything added.
    for key in (
        "LEGISBR_PROVIDER_A",
        "LEGISBR_PROVIDER_B",
        "SAVE_DIR",
        "STATE_LEGISLATION_SAVE_DIR",
        "SPECIFIC_LEGISLATION_SAVE_DIR",
    ):
        monkeypatch.setenv(key, "")
        os.environ.pop(key, None)

    monkeypatch.setenv("LEGISBR_PROVIDER_B", "from_shell_b")
    monkeypatch.setenv("SAVE_DIR", str(tmp_path / "shell_save"))

    export_dotenv(env_file)

    assert os.environ["LEGISBR_PROVIDER_A"] == "from_dotenv_a"
    assert os.environ["LEGISBR_PROVIDER_B"] == "from_shell_b"
    assert os.environ["SAVE_DIR"] == str(tmp_path / "shell_save")
    # Scoped dirs from .env are not exported when SAVE_DIR was already explicitly set.
    assert "STATE_LEGISLATION_SAVE_DIR" not in os.environ
    assert "SPECIFIC_LEGISLATION_SAVE_DIR" not in os.environ

    # Without SAVE_DIR in os.environ, .env's SAVE_DIR and scoped dirs are all exported.
    os.environ.pop("SAVE_DIR", None)
    export_dotenv(env_file)
    assert os.environ["SAVE_DIR"] == str(tmp_path / "dotenv_save")
    assert os.environ["STATE_LEGISLATION_SAVE_DIR"] == str(tmp_path / "dotenv_states")
    assert os.environ["SPECIFIC_LEGISLATION_SAVE_DIR"] == str(
        tmp_path / "dotenv_specific"
    )


def test_settings_dotenv_bom_export_tab_comments_empty_ints_and_repr_redaction(
    tmp_path: Path,
):
    env_file = tmp_path / ".env"
    env_file.write_bytes(
        b"\xef\xbb\xbf"
        + "\n".join(
            [
                'LLM_MODEL="openai:gpt-4.1#v1" # trailing comment',
                "export\tLLM_PDF_INPUT=  TRUE  # inline comment",
                "LLM_BATCH_SIZE=   # empty after comment",
                'LLM_CONCURRENCY=""',
                "PDF_WORKERS=   ",
                "PROXY_FILE_PATH='path/with#hash/proxies.txt' # comment",
                "PROXY_ENDPOINT=https://user:s3cr3t@proxy.example/list#frag # end",
                f"SAVE_DIR={tmp_path / 'out'} # save path",
            ]
        ).encode("utf-8")
    )

    settings = Settings.from_env(env_file=env_file, environ={})
    assert settings.llm_model == "openai:gpt-4.1#v1"
    assert settings.llm_pdf_input is True
    assert settings.llm_batch_size == 5
    assert settings.llm_concurrency == 24
    assert settings.pdf_workers == min(8, os.cpu_count() or 1)
    assert settings.proxy_file_path == "path/with#hash/proxies.txt"
    assert settings.proxy_endpoint == "https://user:s3cr3t@proxy.example/list#frag"
    assert settings.save_dir == tmp_path / "out"

    # Empty/whitespace int env overrides fall back cleanly instead of ValueError.
    env_override = Settings.from_env(
        environ={
            "LLM_BATCH_SIZE": "",
            "LLM_CONCURRENCY": "  ",
            "PDF_WORKERS": "\t",
            "LLM_PDF_INPUT": " yes ",
        }
    )
    assert env_override.llm_batch_size == 5
    assert env_override.llm_concurrency == 24
    assert env_override.pdf_workers == min(8, os.cpu_count() or 1)
    assert env_override.llm_pdf_input is True

    # proxy_endpoint must not leak credentials via repr().
    rendered = repr(settings)
    assert "s3cr3t" not in rendered
    assert "proxy.example" not in rendered


def test_settings_dotenv_unescapes_double_quoted_quotes_and_backslashes(tmp_path: Path):
    """#45: Double-quoted escapes (\\\" and \\\\) unescape cleanly while single quotes stay literal."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                r'PROXY_ENDPOINT="http://user:p\"ss@proxy.example/list" # comment',
                r'SAVE_DIR="C:\\data\\legis"',
                r'LOG_DIR="C:\Users\alice\logs"',
                r"""PROXY_FILE_PATH='literal\"quote\\slash'""",
            ]
        ),
        encoding="utf-8",
    )

    settings = Settings.from_env(env_file=env_file, environ={})
    assert settings.proxy_endpoint == 'http://user:p"ss@proxy.example/list'
    assert settings.save_dir == Path(r"C:\data\legis")
    assert settings.log_dir == Path(r"C:\Users\alice\logs")
    assert settings.proxy_file_path == r"literal\"quote\\slash"


def test_settings_from_env_and_export_dotenv_strip_whitespace_env_vars(
    tmp_path: Path, monkeypatch
):
    """#35: Whitespace-only string/path env vars fall back to defaults instead of bogus paths/models."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                f"SAVE_DIR={tmp_path / 'from_dotenv'}",
                f"STATE_LEGISLATION_SAVE_DIR={tmp_path / 'dotenv_states'}",
                f"SPECIFIC_LEGISLATION_SAVE_DIR={tmp_path / 'dotenv_specific'}",
            ]
        ),
        encoding="utf-8",
    )

    # Whitespace-only env values are treated as unset, and whitespace SAVE_DIR does not
    # suppress .env's scoped save-dir defaults.
    cfg = Settings.from_env(
        env_file=env_file,
        environ={
            "LLM_MODEL": "   ",
            "SAVE_DIR": "   ",
            "LOG_DIR": "\t",
            "PROXY_FILE_PATH": "  ",
            "PROXY_ENDPOINT": " \t ",
        },
    )
    assert cfg.llm_model == ""
    assert cfg.save_dir == Path("outputs/legislation")
    assert cfg.state_legislation_save_dir == tmp_path / "dotenv_states"
    assert cfg.specific_legislation_save_dir == tmp_path / "dotenv_specific"
    assert cfg.log_dir is None
    assert cfg.proxy_file_path is None
    assert cfg.proxy_endpoint is None

    # Padded valid values are stripped cleanly.
    padded = Settings.from_env(
        environ={
            "LLM_MODEL": "  openai:gpt-4.1-mini  ",
            "SAVE_DIR": f"  {tmp_path / 'padded'}  ",
            "STATE_LEGISLATION_SAVE_DIR": "   ",
            "SPECIFIC_LEGISLATION_SAVE_DIR": "\t",
            "LOG_DIR": f" {tmp_path / 'logs'} ",
            "PROXY_FILE_PATH": " proxies.txt ",
            "PROXY_ENDPOINT": " https://proxy.example/list ",
        }
    )
    assert padded.llm_model == "openai:gpt-4.1-mini"
    assert padded.save_dir == tmp_path / "padded"
    assert padded.state_legislation_save_dir is None
    assert padded.specific_legislation_save_dir is None
    assert padded.log_dir == tmp_path / "logs"
    assert padded.proxy_file_path == "proxies.txt"
    assert padded.proxy_endpoint == "https://proxy.example/list"

    # export_dotenv does not treat whitespace-only SAVE_DIR as an explicit override.
    for key in (
        "SAVE_DIR",
        "STATE_LEGISLATION_SAVE_DIR",
        "SPECIFIC_LEGISLATION_SAVE_DIR",
    ):
        monkeypatch.setenv(key, "")
        os.environ.pop(key, None)
    monkeypatch.setenv("SAVE_DIR", "   ")
    export_dotenv(env_file)
    assert os.environ["STATE_LEGISLATION_SAVE_DIR"] == str(tmp_path / "dotenv_states")
    assert os.environ["SPECIFIC_LEGISLATION_SAVE_DIR"] == str(
        tmp_path / "dotenv_specific"
    )
