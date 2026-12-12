"""Shared stdlib-only Markdown cleaning and validation helpers.

Kept free of third-party imports so ``pdf.py`` ``spawn`` worker subprocesses
start fast without importing ``bs4``, ``lxml``, or ``html_to_markdown``.
"""

from __future__ import annotations

import re
import string

__all__ = [
    "_C1_RE",
    "_LINKED_IMAGE_RE",
    "_MULTI_BLANK_RE",
    "_NON_IMAGE_LINK_RE",
    "_SERVER_ERROR_PATTERNS",
    "_from_cp1252",
    "clean_markdown_core",
    "clean_md_tag",
    "valid_markdown_core",
]

_SERVER_ERROR_PATTERNS: tuple[str, ...] = (
    "the requested url was not found on this server",
    "was not found on this server",
    "file or directory not found",
    "failed to open stream",
    "http request failed",
    "service unavailable",
    "doesn't work properly without javascript enabled",
    "object reference not set to an instance of an object",
)

_C1_RE = re.compile(r"[\x80-\x9f]")
_LINKED_IMAGE_RE = re.compile(r"\[(!\[[^\]]*\]\([^)]*\))\]\([^)]*\)")
_NON_IMAGE_LINK_RE = re.compile(r"(?<!!)\[([^\[\]]*)\]\([^)]*\)")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(`{3,})[^`]*$")
_FENCE_CLOSE_RE = re.compile(r"^[ \t]{0,3}(`{3,})[ \t]*$")
_PUNCT_SPACE_TRANS = str.maketrans("", "", string.punctuation + string.whitespace)


def _from_cp1252(match: re.Match[str]) -> str:
    return bytes([ord(match.group())]).decode("cp1252", errors="ignore")


def _strip_empty_code_fences(text: str) -> str:
    """Remove matched fenced code blocks whose interior is empty or whitespace-only."""
    if "```" not in text:
        return text
    lines = text.splitlines()
    out: list[str] = []
    block: list[str] = []
    fence_len = 0
    removed = False
    for line in lines:
        if fence_len == 0:
            open_match = _FENCE_OPEN_RE.match(line)
            if open_match:
                fence_len = len(open_match.group(1))
                block = [line]
            else:
                out.append(line)
        else:
            block.append(line)
            close_match = _FENCE_CLOSE_RE.match(line)
            if close_match and len(close_match.group(1)) >= fence_len:
                if any(inner.strip() for inner in block[1:-1]):
                    out.extend(block)
                else:
                    removed = True
                block = []
                fence_len = 0
    if block:
        out.extend(block)
    if not removed:
        return text
    return _MULTI_BLANK_RE.sub("\n\n", "\n".join(out)).strip()


def clean_md_tag(md_content: str) -> str:
    """Strip surrounding ```markdown / ```md code fences."""
    md_content = md_content.strip()
    stripped_open = False
    if md_content.startswith("```markdown"):
        md_content = md_content.removeprefix("```markdown").strip()
        stripped_open = True
    elif md_content.startswith("```md"):
        md_content = md_content.removeprefix("```md").strip()
        stripped_open = True
    if md_content.endswith("```") and (
        stripped_open or md_content.count("```") % 2 == 1
    ):
        md_content = md_content.removesuffix("```").strip()
    return md_content


def clean_markdown_core(text: str, *, collapse_blank_lines: bool = False) -> str:
    """Clean fences, cp1252 C1 controls, NBSP/soft-hyphens, and non-image links."""
    text = clean_md_tag(text)
    # Sources that decode cp1252 as Latin-1 leave C1 controls for dashes and quotes.
    text = _C1_RE.sub(_from_cp1252, text)
    text = text.replace("\u00a0", " ").replace("\u00ad", "")
    text = _strip_empty_code_fences(text)
    if "](" in text:
        if "![" in text:
            text = _LINKED_IMAGE_RE.sub(r"\1", text)
        text = _NON_IMAGE_LINK_RE.sub(r"\1", text)
    if collapse_blank_lines:
        text = _MULTI_BLANK_RE.sub("\n\n", text)
    return text.strip()


def valid_markdown_core(text: str | None, min_length: int = 50) -> tuple[bool, str]:
    """Validate markdown text against empty/punctuation-only/error-page heuristics."""
    if not text:
        return (False, "text_markdown is None or empty")
    stripped = text.strip()
    if not stripped:
        return (False, "text_markdown is empty after strip")
    if not stripped.translate(_PUNCT_SPACE_TRANS):
        return (False, "text_markdown contains only punctuation/whitespace")
    lower = stripped.lower()
    for pattern in _SERVER_ERROR_PATTERNS:
        if pattern in lower:
            return (False, f"text_markdown contains server error: {pattern}")
    if len(stripped) < min_length:
        return (
            False,
            f"text_markdown too short ({len(stripped)} < {min_length} chars)",
        )
    return (True, "")
