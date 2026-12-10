"""Runtime settings loaded explicitly from environment variables or a .env file."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

_SAVE_DIR_OVERRIDE_KEYS = frozenset(
    {"STATE_LEGISLATION_SAVE_DIR", "SPECIFIC_LEGISLATION_SAVE_DIR"}
)
_EXPORT_PREFIX_RE = re.compile(r"^export[ \t]+")
_UNQUOTED_COMMENT_RE = re.compile(r"(?:^|[ \t]+)#")


def _parse_env_value(val: str) -> str:
    val = val.strip()
    if not val:
        return ""
    quote = val[0]
    if quote in {'"', "'"}:
        idx = 1
        end = len(val)
        chars: list[str] = []
        while idx < end:
            ch = val[idx]
            if quote == '"' and ch == "\\" and idx + 1 < end:
                nxt = val[idx + 1]
                if nxt in {'"', "\\"}:
                    chars.append(nxt)
                else:
                    chars.append(ch)
                    chars.append(nxt)
                idx += 2
                continue
            if ch == quote:
                rest = val[idx + 1 :].strip()
                if not rest or rest.startswith("#"):
                    return "".join(chars)
                break
            chars.append(ch)
            idx += 1
        return val
    return _UNQUOTED_COMMENT_RE.split(val, maxsplit=1)[0].strip()


def _parse_env_file(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE lines from *path* without mutating ``os.environ``."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        line = _EXPORT_PREFIX_RE.sub("", line).strip()
        key, val = line.split("=", 1)
        key = key.strip()
        if key:
            values[key] = _parse_env_value(val)
    return values


def _str_env(merged: Mapping[str, str], key: str) -> str:
    raw = merged.get(key)
    return raw.strip() if raw is not None else ""


def _int_env(merged: Mapping[str, str], key: str, default: int) -> int:
    raw = merged.get(key)
    if raw is None:
        return default
    stripped = raw.strip()
    return int(stripped) if stripped else default


def export_dotenv(env_file: Path) -> None:
    """Export entries from *env_file* into ``os.environ`` via ``setdefault``.

    Existing environment variables always take precedence. If ``SAVE_DIR`` is
    already explicitly set in ``os.environ``, ``STATE_LEGISLATION_SAVE_DIR`` and
    ``SPECIFIC_LEGISLATION_SAVE_DIR`` from *env_file* are skipped so explicit
    ``SAVE_DIR`` overrides stay consistent across child processes too.

    Intended strictly for CLI entry points; library code should use
    :meth:`Settings.from_env`, which never mutates ``os.environ``.
    """
    has_explicit_save_dir = bool(_str_env(os.environ, "SAVE_DIR"))
    for key, value in _parse_env_file(env_file).items():
        if has_explicit_save_dir and key in _SAVE_DIR_OVERRIDE_KEYS:
            continue
        os.environ.setdefault(key, value)


@dataclass(frozen=True)
class Settings:
    """Explicit runtime configuration for CLI and library entry points."""

    llm_model: str = ""
    llm_pdf_input: bool = False
    llm_batch_size: int = 5
    llm_concurrency: int = 24
    pdf_workers: int = 0
    save_dir: Path = Path("outputs/legislation")
    state_legislation_save_dir: Path | None = None
    specific_legislation_save_dir: Path | None = None
    log_dir: Path | None = None
    proxy_file_path: str | None = None
    proxy_endpoint: str | None = field(default=None, repr=False)

    @classmethod
    def from_env(
        cls,
        *,
        env_file: Path | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> Settings:
        """Load settings from *environ* (default ``os.environ``) and optional *env_file*.

        Environment variables take precedence over *env_file*. If ``SAVE_DIR`` is
        explicitly set in *environ*, scoped save-dir defaults from *env_file*
        (``STATE_LEGISLATION_SAVE_DIR`` / ``SPECIFIC_LEGISLATION_SAVE_DIR``) are
        ignored unless also set in *environ*. Never mutates ``os.environ``.
        """
        env_map = os.environ if environ is None else environ
        file_map = _parse_env_file(env_file) if env_file is not None else {}
        merged: dict[str, str] = {**file_map, **env_map}

        pdf_workers = _int_env(merged, "PDF_WORKERS", min(8, os.cpu_count() or 1))
        scoped_source = env_map if _str_env(env_map, "SAVE_DIR") else merged
        raw_state = _str_env(scoped_source, "STATE_LEGISLATION_SAVE_DIR")
        raw_specific = _str_env(scoped_source, "SPECIFIC_LEGISLATION_SAVE_DIR")
        raw_log_dir = _str_env(merged, "LOG_DIR")
        raw_save_dir = _str_env(merged, "SAVE_DIR")
        return cls(
            llm_model=_str_env(merged, "LLM_MODEL"),
            llm_pdf_input=_str_env(merged, "LLM_PDF_INPUT").lower()
            in {"1", "true", "yes"},
            llm_batch_size=_int_env(merged, "LLM_BATCH_SIZE", 5),
            llm_concurrency=_int_env(merged, "LLM_CONCURRENCY", 24),
            pdf_workers=pdf_workers,
            save_dir=Path(raw_save_dir or "outputs/legislation"),
            state_legislation_save_dir=Path(raw_state) if raw_state else None,
            specific_legislation_save_dir=Path(raw_specific) if raw_specific else None,
            log_dir=Path(raw_log_dir) if raw_log_dir else None,
            proxy_file_path=_str_env(merged, "PROXY_FILE_PATH") or None,
            proxy_endpoint=_str_env(merged, "PROXY_ENDPOINT") or None,
        )

    def build_proxy_config(self) -> dict[str, str] | None:
        """Build proxy config dict from settings, or return None."""
        if not (self.proxy_file_path or self.proxy_endpoint):
            return None
        config: dict[str, str] = {}
        if self.proxy_file_path:
            config["file_path"] = self.proxy_file_path
        if self.proxy_endpoint:
            config["endpoint"] = self.proxy_endpoint
        return config
