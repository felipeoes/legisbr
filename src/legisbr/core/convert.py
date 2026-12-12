"""Content detection, cleaning, and conversion with explicit dependencies."""

from __future__ import annotations

import asyncio
import html as html_lib
import io
import re
import struct
import zipfile
import zlib
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bs4 import BeautifulSoup, Comment, NavigableString, Tag
from html_to_markdown import ConversionOptions, PreprocessingOptions
from html_to_markdown import convert as html_to_md

from legisbr.core._markdown import (
    clean_markdown_core,
    clean_md_tag,
    valid_markdown_core,
)
from legisbr.core.http import HttpClient, Response
from legisbr.core.images import (
    DEFAULT_MAX_IMAGE_BYTES,
    ImageCache,
    _detect_image_mime,
    inline_images_in_html,
)
from legisbr.core.pdf import PdfExecutor, pdf_to_markdown

if TYPE_CHECKING:
    from legisbr.core.ocr import OCR

__all__ = [
    "bytes_to_markdown",
    "calc_pages",
    "clean_markdown",
    "clean_md_tag",
    "clean_norm_soup",
    "detect_extension",
    "doc_bytes_to_markdown",
    "html_to_markdown",
    "infer_type_by_prefix",
    "infer_type_from_title",
    "is_pdf",
    "normalize_type",
    "pdf_to_markdown",
    "remove_summary_element",
    "remove_summary_from_markdown",
    "sniff_extension",
    "strip_html_chrome",
    "valid_markdown",
    "wrap_html",
]


_DISCLAIMER_RE = re.compile(
    "(Est[ea]\\s+(texto|conte[uú]do)|Ess[ea]\\s+texto)\\s+n[aã]o\\s+substitui",
    re.IGNORECASE,
)
_BOILERPLATE_TAGS = frozenset({"p", "span", "div"})
_BOILERPLATE_OPERATIVE_RE = re.compile(r"\b(?:art\.?|artigo)\s*\d", re.IGNORECASE)
_CLEAN_NORM_EMPTY_TAGS = ["h1", "h2", "h3", "h4", "h5", "h6", "div", "span", "b", "pre"]
_CLEAN_NORM_EMPTY_TAGS_SET = frozenset(_CLEAN_NORM_EMPTY_TAGS)
_MAIN_STRING_TYPES = Tag.MAIN_CONTENT_STRING_TYPES


def is_pdf(body: bytes, content_type: str = "") -> bool:
    """Check if content is a PDF based on content type or magic bytes."""
    return "pdf" in content_type.lower() or b"%PDF-" in body[:1024]


def _is_image_bytes(raw: bytes) -> bool:
    """Return True if *raw* starts with a strict raster image magic sequence."""
    mime = _detect_image_mime(raw)
    return mime is not None and mime != "image/svg+xml"


def detect_extension(content_type: str, filename: str | None = None) -> str:
    """Determine file extension from content type or filename."""
    if filename:
        ext = Path(filename).suffix
        # Store rejects odd suffixes (".pdf?x=1", "."), so only trust plain ones.
        if re.fullmatch("\\.[A-Za-z0-9]{1,8}", ext):
            return ext.lower()
    ct = (content_type or "").lower()
    if "pdf" in ct:
        return ".pdf"
    if "html" in ct:
        return ".html"
    if "officedocument.wordprocessing" in ct:
        return ".docx"
    if "msword" in ct:
        return ".doc"
    if "xml" in ct:
        return ".xml"
    if "rtf" in ct:
        return ".rtf"
    if "plain" in ct:
        return ".txt"
    return ".bin"


def sniff_extension(content: bytes) -> str | None:
    """Extension from the bytes themselves; servers often mislabel files."""
    if b"%PDF-" in content[:1024]:
        return ".pdf"
    if content.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                names = set(archive.namelist())
                if "word/document.xml" in names:
                    return ".docx"
                if "xl/workbook.xml" in names:
                    return ".xlsx"
                if "content.xml" in names and "META-INF/manifest.xml" in names:
                    return ".odt"
                if "mimetype" in names:
                    try:
                        with archive.open("mimetype") as fp:
                            mime_head = fp.read(128)
                    except (
                        zipfile.BadZipFile,
                        zipfile.LargeZipFile,
                        RuntimeError,
                        NotImplementedError,
                        EOFError,
                        zlib.error,
                    ):
                        mime_head = b""
                    if b"opendocument.text" in mime_head:
                        return ".odt"
                return ".zip"
        except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, zlib.error):
            return None
    if content.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):  # OLE2: Word 97 .doc
        return ".doc"
    head = (
        content[:1024]
        .lstrip(b" \t\r\n")
        .removeprefix(b"\xef\xbb\xbf")
        .lstrip(b" \t\r\n")
        .lower()
    )
    if head.startswith((b"<!doctype html", b"<html")):
        return ".html"
    if head.startswith(b"<?xml") and (b"<html" in head or b"<!doctype html" in head):
        return ".html"
    return None


def wrap_html(content: str) -> str:
    """Wrap HTML fragment in ``<html><body>`` tags for conversion."""
    return f"<html><body>{content}</body></html>"


_LINE_THROUGH_RE = re.compile(
    r"text-decoration(?:-[a-z]+)?\s*:\s*[^;]*\bline-through\b", re.IGNORECASE
)
_LINE_THROUGH_DECL_RE = re.compile(
    r"text-decoration(?:-[a-z]+)?\s*:\s*[^;]*\bline-through\b[^;]*;?", re.IGNORECASE
)
_STRIKETHROUGH_HINT_RE = re.compile(r"<(?:s|del|strike)\b|line-through", re.IGNORECASE)
_STRIKE_TAGS = frozenset({"s", "del", "strike"})
_BLOCK_STRIKE_TAGS = frozenset(
    {
        "p",
        "div",
        "li",
        "td",
        "th",
        "dt",
        "dd",
        "caption",
        "blockquote",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
    }
)
_TABLE_LIST_CONTAINERS = frozenset(
    {"table", "thead", "tbody", "tfoot", "tr", "ul", "ol", "dl"}
)
_STRUCTURAL_STRIKE_TAGS = (
    _BLOCK_STRIKE_TAGS
    | _TABLE_LIST_CONTAINERS
    | frozenset(
        {
            "section",
            "article",
            "main",
            "header",
            "footer",
            "aside",
            "nav",
            "form",
            "figure",
            "figcaption",
        }
    )
)
_ORDINAL_ONLY_RE = re.compile(r"^[ºª°]+$")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,;:])")
_OPERATIVE_CLAUSE_START_RE = re.compile(
    r"^(?:art(?:igo|\.)?\s*\d|§|par[aá]grafo\b|[ivxlcdm]+\s*[-–—])",
    re.IGNORECASE,
)
_PRE_BLOCK_RE = re.compile(r"(<pre\b[^>]*>)(.*?)(</pre>)", re.IGNORECASE | re.DOTALL)
_PRE_NEWLINE_SENTINEL = "\ue000LEGISBR_PRE_NL\ue000"
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_PRE_INNER_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_QUAD_TILDE_RE = re.compile(r"(?<!~)~~~~(?!~)")
_STRIKE_TOKEN_RE = re.compile(r"<(/?)(?:s|del|strike)\b[^>]*>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]*>")
_ORDINAL_CHARS = frozenset("ºª°")
_THREAD_OFFLOAD_THRESHOLD = 65_536
_HTML_TO_MD_OPTIONS = ConversionOptions(
    heading_style="atx",
    strip_tags=["script", "style", "svg"],
    extract_metadata=False,
    # ASP.NET/JSF/Domino pages wrap the whole law in a <form>.
    preprocessing=PreprocessingOptions(remove_forms=False),
    hidden_content="all",
    strip_newlines=True,
)


def clean_markdown(text: str, replace: list[tuple[str, str]] | None = None) -> str:
    """Clean markdown text by removing links and applying custom replacements."""
    text = clean_markdown_core(text)
    # Collapse adjacent strikethrough boundaries (e.g. ``<span><s>a</s></span><s>b</s>``
    # or stripped ``[~~a~~](url)~~b~~``) so CommonMark ``~~~~`` fences never appear.
    if "~~~~" in text:
        text = _QUAD_TILDE_RE.sub("", text)
    if replace:
        for find, replacement in replace:
            text = re.sub(find, replacement, text)
    return text.strip()


def strip_html_chrome(
    soup: BeautifulSoup | Tag, extra_selectors: list[dict] | None = None
) -> BeautifulSoup | Tag:
    """Remove standard chrome tags (script, style, nav, header, footer, aside) from soup.

    Optionally remove elements matching *extra_selectors* (each a dict of
    ``find_all`` kwargs, e.g. ``{"class_": "rodapeTexto"}``).
    """
    for el in soup.find_all(["script", "style", "nav", "header", "footer", "aside"]):
        el.decompose()
    if extra_selectors:
        for selector in extra_selectors:
            for el in soup.find_all(True, **selector):
                el.decompose()
    return soup


def calc_pages(total: int, per_page: int) -> int:
    """Number of pages needed for *total* items at *per_page* each."""
    if total <= 0 or per_page <= 0:
        return 0
    return (total + per_page - 1) // per_page


def _remove_unwanted_tags(soup: BeautifulSoup | Tag, tag_names: list[str]) -> None:
    """Decompose all occurrences of the given tag names (img, style, script, etc.)."""
    if tag_names:
        for tag in soup.find_all(tag_names):
            tag.decompose()


def _bounded_text(tag: Tag, limit: int) -> str | None:
    """Return ``tag.get_text(strip=True)`` if shorter than *limit*, else ``None``."""
    parts: list[str] = []
    total = 0
    for piece in tag._all_strings(strip=True):
        total += len(piece)
        if total >= limit:
            return None
        parts.append(piece)
    return "".join(parts)


def _has_text_or_img(tag: Tag) -> bool:
    """Return True if *tag* contains any non-empty visible text or ``<img>`` descendant."""
    stack: list[Any] = list(tag.contents)
    while stack:
        node = stack.pop()
        if isinstance(node, Tag):
            if node.name == "img":
                return True
            if node.contents:
                stack.extend(node.contents)
        elif type(node) in _MAIN_STRING_TYPES and node.strip():
            return True
    return False


def _has_img_descendant(tag: Tag) -> bool:
    """Return True if *tag* contains any ``<img>`` descendant."""
    stack: list[Tag] = [child for child in tag.contents if isinstance(child, Tag)]
    while stack:
        node = stack.pop()
        if node.name == "img":
            return True
        if node.contents:
            for child in node.contents:
                if isinstance(child, Tag):
                    stack.append(child)
    return False


def _is_empty_or_ordinal_only(tag: Tag) -> bool:
    """Return True if *tag* has only ordinal markers (``º``/``ª``/``°``) or is empty without ``<img>``."""
    saw_text = False
    for piece in tag._all_strings(strip=True):
        saw_text = True
        for ch in piece:
            if ch not in _ORDINAL_CHARS:
                return False
    if saw_text:
        return True
    return not _has_img_descendant(tag)


def _strip_boilerplate(
    soup: BeautifulSoup | Tag, *, raw_html: str | None = None
) -> None:
    """Remove disclaimer paragraphs common in Brazilian legislation pages."""
    if raw_html is not None and "substitui" not in raw_html.lower():
        return
    matching_nodes = [node for node in soup.strings if "substitui" in node.lower()]
    if not matching_nodes:
        return
    candidates_with_depth: list[tuple[int, int, Tag]] = []
    seen: set[int] = set()
    order = 0
    for node in matching_nodes:
        ancestors: list[Tag] = []
        cur = node.parent
        while cur is not None and cur is not soup:
            if isinstance(cur, Tag):
                ancestors.append(cur)
            cur = cur.parent
        total_depth = len(ancestors)
        # Collect innermost-first so inner disclaimer tags decompose before any
        # enclosing norm container is checked.
        for idx, ancestor in enumerate(ancestors):
            if ancestor.name in _BOILERPLATE_TAGS:
                key = id(ancestor)
                if key not in seen:
                    seen.add(key)
                    candidates_with_depth.append((total_depth - idx, order, ancestor))
                    order += 1
    candidates_with_depth.sort(key=lambda item: (-item[0], item[1]))
    for _, _, tag in candidates_with_depth:
        if tag.decomposed:
            continue
        txt = _bounded_text(tag, 300)
        if txt is None:
            continue
        if _OPERATIVE_CLAUSE_START_RE.match(txt) or _BOILERPLATE_OPERATIVE_RE.search(
            txt
        ):
            continue
        if _DISCLAIMER_RE.search(txt):
            tag.decompose()


def _clean_links(soup: BeautifulSoup | Tag) -> None:
    """Remove empty anchor tags and unwrap anchors that contain text."""
    for tag in list(soup.find_all("a")):
        if tag.decomposed:
            continue
        if not _has_text_or_img(tag):
            tag.decompose()
        else:
            tag.unwrap()


def _unwrap_font_tags(soup: BeautifulSoup | Tag) -> None:
    """Unwrap ``<font>`` tags, keeping their inner content."""
    for tag in list(soup.find_all("font")):
        if not tag.decomposed:
            tag.unwrap()


def _remove_empty_elements(soup: BeautifulSoup | Tag) -> None:
    """Remove empty heading, div, span, and bold tags in a single O(N) bottom-up pass."""
    tags: list[Tag] = []
    stack: list[Tag] = [child for child in soup.contents if isinstance(child, Tag)]
    while stack:
        node = stack.pop()
        tags.append(node)
        if node.contents:
            for child in node.contents:
                if isinstance(child, Tag):
                    stack.append(child)
    if not tags:
        return
    non_empty: set[int] = set()
    for tag in reversed(tags):
        if tag.name == "img":
            non_empty.add(id(tag))
            continue
        has_content = False
        for child in tag.contents:
            if isinstance(child, Tag):
                if id(child) in non_empty:
                    has_content = True
                    break
            elif type(child) in _MAIN_STRING_TYPES and child.strip():
                has_content = True
                break
        if has_content:
            non_empty.add(id(tag))
        elif tag.name in _CLEAN_NORM_EMPTY_TAGS_SET:
            tag.decompose()


def _strip_line_through_style(tag: Tag) -> None:
    """Remove the ``line-through`` declaration from an element's ``style`` attribute."""
    style = tag.get("style")
    if not isinstance(style, str):
        return
    cleaned = _LINE_THROUGH_DECL_RE.sub("", style).strip()
    if cleaned:
        tag["style"] = cleaned
    else:
        del tag["style"]


def _wrap_children_in_strike(tag: Tag) -> None:
    """Wrap *tag*'s direct contents in an ``<s>`` element, preserving the outer block."""
    strike = Tag(name="s")
    for child in list(tag.contents):
        strike.append(child.extract())
    tag.append(strike)


def _has_visible_text(nodes: list[Any]) -> bool:
    for node in nodes:
        if isinstance(node, Comment):
            continue
        if isinstance(node, NavigableString):
            if str(node).strip():
                return True
        elif isinstance(node, Tag) and node.get_text(strip=True):
            return True
    return False


def _wrap_inline_run_in_strike(nodes: list[Any]) -> None:
    if not nodes or not _has_visible_text(nodes):
        return
    strike = Tag(name="s")
    nodes[0].insert_before(strike)
    for node in nodes:
        strike.append(node.extract())


def _apply_strikethrough(tag: Tag) -> None:
    """Apply ``<s>`` safely without wrapping tables/lists or dropping mixed direct text."""
    _strip_line_through_style(tag)
    if tag.name in _STRIKE_TAGS or tag.find_parent(_STRIKE_TAGS):
        return
    if not tag.get_text(strip=True):
        return

    if tag.name in _TABLE_LIST_CONTAINERS:
        for child in list(tag.children):
            if isinstance(child, Tag):
                _apply_strikethrough(child)
        return

    has_structural = tag.find(_STRUCTURAL_STRIKE_TAGS) is not None
    if tag.name in _STRUCTURAL_STRIKE_TAGS and not has_structural:
        _wrap_children_in_strike(tag)
        return

    if has_structural:
        inline_run: list[Any] = []
        for child in list(tag.contents):
            is_structural_child = isinstance(child, Tag) and (
                child.name in _STRUCTURAL_STRIKE_TAGS
                or child.find(_STRUCTURAL_STRIKE_TAGS) is not None
            )
            if is_structural_child:
                _wrap_inline_run_in_strike(inline_run)
                inline_run.clear()
                _apply_strikethrough(child)
            else:
                inline_run.append(child)
        _wrap_inline_run_in_strike(inline_run)
        return

    if tag.name in {"span", "font"}:
        tag.name = "s"
    else:
        tag.wrap(Tag(name="s"))


def _normalize_strikethrough_soup(
    soup: BeautifulSoup | Tag, *, raw_html: str | None = None
) -> None:
    """Normalize CSS line-through, nested strikethroughs, and ordinal-only ``<s>`` tags."""
    if raw_html is not None and not _STRIKETHROUGH_HINT_RE.search(raw_html):
        return

    # Single upfront document-order pass to skip all 4 walks on non-revoked norms.
    styled_tags: list[Tag] = []
    strike_tags: list[Tag] = []
    stack: list[Tag] = [
        child for child in reversed(soup.contents) if isinstance(child, Tag)
    ]
    while stack:
        node = stack.pop()
        if node.name in _STRIKE_TAGS:
            strike_tags.append(node)
        style = node.attrs.get("style")
        if (
            isinstance(style, str)
            and "line-through" in style.lower()
            and _LINE_THROUGH_RE.search(style)
        ):
            styled_tags.append(node)
        if node.contents:
            for child in reversed(node.contents):
                if isinstance(child, Tag):
                    stack.append(child)

    if not styled_tags and not strike_tags:
        return

    # 1. Convert CSS text-decoration: line-through elements into <s>.
    if styled_tags:
        for tag in styled_tags:
            if tag.decomposed:
                continue
            _apply_strikethrough(tag)
        strike_tags = list(soup.find_all(_STRIKE_TAGS))

    # 2. Collapse nested <s>/<del>/<strike> tags so revoked norms never emit ``~~~~`` fences.
    remaining: list[Tag] = []
    for tag in strike_tags:
        if tag.decomposed or tag.parent is None:
            continue
        if tag.find_parent(_STRIKE_TAGS):
            tag.unwrap()
        else:
            remaining.append(tag)

    # 3. Unwrap ordinal-only <s>º</s> / <s>ª</s> / <s>°</s> Word/Tika artifacts
    #    and empty/whitespace-only strike tags (e.g. ``<s><span><o:p></o:p></span></s>``).
    survivors: list[Tag] = []
    for tag in remaining:
        if tag.decomposed or tag.parent is None:
            continue
        if _is_empty_or_ordinal_only(tag):
            tag.unwrap()
        else:
            survivors.append(tag)

    # 4. Merge adjacent sibling <s>/<del>/<strike> tags so ``<s>a</s><s>b</s>``
    #    never emits CommonMark ``~~~~`` fenced code blocks.
    for tag in survivors:
        if tag.decomposed or tag.parent is None:
            continue
        while True:
            sib = tag.next_sibling
            if isinstance(sib, Tag) and sib.name in _STRIKE_TAGS:
                for child in list(sib.contents):
                    tag.append(child.extract())
                sib.decompose()
                continue
            break


def _clean_attributes(soup: BeautifulSoup | Tag) -> None:
    """Strip inline ``style`` attributes from all remaining tags."""
    stack: list[Tag] = [child for child in soup.contents if isinstance(child, Tag)]
    while stack:
        node = stack.pop()
        if "style" in node.attrs:
            del node.attrs["style"]
        if node.contents:
            for child in node.contents:
                if isinstance(child, Tag):
                    stack.append(child)


def clean_norm_soup(
    soup: BeautifulSoup | Tag,
    *,
    remove_disclaimers: bool = True,
    unwrap_links: bool = True,
    remove_images: bool = False,
    remove_empty_tags: bool = True,
    unwrap_fonts: bool = False,
    strip_styles: bool = False,
    remove_style_tags: bool = False,
    remove_script_tags: bool = False,
    raw_html: str | None = None,
) -> BeautifulSoup | Tag:
    """Content-level cleaning for norm text HTML.

    Complements ``strip_html_chrome()`` (structural cleanup) with
    content-level artifact removal common to Brazilian legislation pages.
    All options are independently toggleable.
    """
    tags_to_remove: list[str] = []
    if remove_images:
        tags_to_remove.append("img")
    if remove_style_tags:
        tags_to_remove.append("style")
    if remove_script_tags:
        tags_to_remove.append("script")
    _remove_unwanted_tags(soup, tags_to_remove)
    if remove_disclaimers:
        _strip_boilerplate(soup, raw_html=raw_html)
    if unwrap_links:
        _clean_links(soup)
    if unwrap_fonts:
        _unwrap_font_tags(soup)
    _normalize_strikethrough_soup(soup, raw_html=raw_html)
    if remove_empty_tags:
        _remove_empty_elements(soup)
    if strip_styles:
        _clean_attributes(soup)
    return soup


def infer_type_from_title(title: str, types: dict | list) -> str | None:
    """Return the first type whose name appears at the start of *title*."""
    type_names = list(types.keys()) if isinstance(types, dict) else list(types)
    for name in sorted(type_names, key=len, reverse=True):
        if title.lower().startswith(name.lower()):
            return name
    return None


def valid_markdown(text_markdown: str | None, min_length: int = 50) -> tuple[bool, str]:
    """Validate markdown text using common patterns found across all scrapers."""
    return valid_markdown_core(text_markdown, min_length=min_length)


def _needs_strikethrough_normalization(html: str) -> bool:
    """Return True only when *html* actually requires BS4 strikethrough normalization."""
    if not _STRIKETHROUGH_HINT_RE.search(html):
        return False
    if "line-through" in html.lower():
        return True
    depth = 0
    open_end = -1
    prev_close_end = -1
    for match in _STRIKE_TOKEN_RE.finditer(html):
        is_close = bool(match.group(1))
        if not is_close:
            if depth > 0 or match.start() == prev_close_end:
                return True
            if match.group(0).rstrip().endswith("/>"):
                return True
            depth = 1
            open_end = match.end()
        else:
            if depth == 0:
                return True
            depth = 0
            inner = html[open_end : match.start()]
            if "<!--" in inner:
                return True
            txt = _HTML_TAG_RE.sub("", inner)
            if "&" in txt:
                txt = html_lib.unescape(txt)
            txt = txt.strip()
            if _ORDINAL_ONLY_RE.fullmatch(txt):
                return True
            if not txt and "<img" not in inner.lower():
                return True
            prev_close_end = match.end()
    return depth != 0


def _is_empty_pre_inner(inner: str) -> bool:
    """Return True if *inner* HTML of a ``<pre>`` has no visible text or ``<img>``."""
    if "<img" in inner.lower():
        return False
    text = _HTML_COMMENT_RE.sub("", inner) if "<!--" in inner else inner
    text = _PRE_INNER_TAG_RE.sub("", text)
    if "&" in text:
        text = html_lib.unescape(text)
    return not text.replace("\u00ad", "").strip()


def _preprocess_pre_block(match: re.Match[str]) -> str:
    inner = match.group(2)
    if _is_empty_pre_inner(inner):
        return ""
    return (
        match.group(1)
        + inner.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\n", _PRE_NEWLINE_SENTINEL)
        + match.group(3)
    )


def _convert_html_to_markdown_sync(
    html: str, *, strikethrough_normalized: bool = False
) -> str:
    if not strikethrough_normalized and _needs_strikethrough_normalization(html):
        soup = BeautifulSoup(html, "lxml")
        _normalize_strikethrough_soup(soup)
        html = str(soup)
    has_pre = "<pre" in html.lower() and bool(_PRE_BLOCK_RE.search(html))
    if has_pre:
        html = _PRE_BLOCK_RE.sub(_preprocess_pre_block, html)
    result = html_to_md(html, _HTML_TO_MD_OPTIONS)
    content = result.content or ""
    if has_pre and _PRE_NEWLINE_SENTINEL in content:
        content = content.replace(_PRE_NEWLINE_SENTINEL, "\n")
    return clean_markdown(content)


async def html_to_markdown(
    html: str,
    base_url: str,
    fetch_image: Callable[[str], Awaitable[bytes | None]],
    *,
    cache: ImageCache | None = None,
    strikethrough_normalized: bool = False,
) -> str:
    html = await inline_images_in_html(html, base_url, fetch_image, cache=cache)
    if len(html) >= _THREAD_OFFLOAD_THRESHOLD:
        return await asyncio.to_thread(
            _convert_html_to_markdown_sync,
            html,
            strikethrough_normalized=strikethrough_normalized,
        )
    return _convert_html_to_markdown_sync(
        html, strikethrough_normalized=strikethrough_normalized
    )


_MAX_DOCX_ENTRIES = 2048
_MAX_DOCX_UNCOMPRESSED_BYTES = 64 * 1024 * 1024


def _validate_docx_archive(
    data: bytes,
    *,
    max_entries: int | None = None,
    max_uncompressed_bytes: int | None = None,
) -> None:
    """Reject oversized, zip-bomb, or corrupt DOCX archives before mammoth reads them."""
    entry_limit = _MAX_DOCX_ENTRIES if max_entries is None else max_entries
    byte_limit = (
        _MAX_DOCX_UNCOMPRESSED_BYTES
        if max_uncompressed_bytes is None
        else max_uncompressed_bytes
    )
    try:
        with zipfile.ZipFile(io.BytesIO(data), "r") as archive:
            infos = archive.infolist()
            if len(infos) > entry_limit:
                raise ValueError(
                    f"DOCX archive exceeds maximum entry count ({len(infos)} > {entry_limit})"
                )
            declared_total = sum(max(0, info.file_size) for info in infos)
            if declared_total > byte_limit:
                raise ValueError(
                    f"DOCX archive uncompressed size ({declared_total} bytes) exceeds limit ({byte_limit} bytes)"
                )
            total_read = 0
            for info in infos:
                if info.is_dir():
                    continue
                with archive.open(info, "r") as fp:
                    while chunk := fp.read(65_536):
                        total_read += len(chunk)
                        if total_read > byte_limit:
                            raise ValueError(
                                f"DOCX archive decompressed size exceeds limit ({byte_limit} bytes)"
                            )
    except ValueError:
        raise
    except (
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        RuntimeError,
        NotImplementedError,
        EOFError,
        zlib.error,
    ) as exc:
        raise ValueError(f"Invalid or corrupt DOCX archive: {exc}") from exc


def _docx_to_html_sync(data: bytes) -> str:
    import mammoth

    _validate_docx_archive(data)
    return mammoth.convert_to_html(io.BytesIO(data)).value


async def bytes_to_markdown(
    data: bytes,
    content_type: str,
    url: str,
    http: HttpClient,
    ocr: OCR | None = None,
    *,
    pdf_executor: PdfExecutor = "auto",
    pdf_workers: int | None = None,
) -> str:
    if is_pdf(data, content_type):
        pdf_offset = data[:1024].find(b"%PDF-")
        if pdf_offset < 0:
            raise ValueError(f"Expected PDF content from {url}")
        if pdf_offset > 0:
            prefix = data[:pdf_offset]
            if not prefix.replace(b"\xef\xbb\xbf", b"").strip():
                data = data[pdf_offset:]
        return await pdf_to_markdown(
            data, ocr, executor=pdf_executor, max_workers=pdf_workers
        )
    if _is_image_bytes(data):
        if ocr is None:
            raise ValueError("Image needs OCR but no OCR model is configured")
        return clean_markdown(await ocr.images([data]))

    async def fetch_image(image_url: str) -> bytes:
        return (
            await http.request(image_url, max_bytes=DEFAULT_MAX_IMAGE_BYTES)
        ).content

    image_cache = getattr(http, "image_cache", None)
    sniffed = sniff_extension(data)
    if sniffed == ".docx":
        html = await asyncio.to_thread(_docx_to_html_sync, data)
        return await html_to_markdown(html, url, fetch_image, cache=image_cache)
    if sniffed == ".doc":
        # OLE2 binary Word 97 (.doc) is opt-in via doc_bytes_to_markdown(); fail explicitly here.
        raise ValueError(f"Legacy Word/Office (OLE2) file is not supported: {url}")
    if sniffed in {".odt", ".xlsx", ".zip"}:
        raise ValueError(f"Unsupported Office/ZIP format ({sniffed}): {url}")
    response = Response(url, 200, {"Content-Type": content_type}, data)
    if sniffed is None and response.content_type == "text/plain":
        text = response.text.replace("\r\n", "\n").replace("\r", "\n")
        return clean_markdown(text)
    return await html_to_markdown(response.text, url, fetch_image, cache=image_cache)


_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_OLE2_MAXREGSECT = 0xFFFFFFFA
_OLE2_ENDOFCHAIN = 0xFFFFFFFE
_OLE2_FREESECT = 0xFFFFFFFF
_OLE2_NOSTREAM = 0xFFFFFFFF
_DOC_CONTROL_RE = re.compile(r"[\x00-\x06\x08\x0e-\x1f]")
_DOC_MULTI_BLANK_RE = re.compile(r"\n{3,}")


def _strip_word_fields(text: str) -> str:
    """Remove Word97 field code instructions (\\x13...\\x14...\\x15), keeping visible results."""
    if "\x13" not in text and "\x14" not in text and "\x15" not in text:
        return text
    out: list[str] = []
    stack: list[bool] = []
    for ch in text:
        if ch == "\x13":
            stack.append(False)
        elif ch == "\x14":
            if stack:
                stack[-1] = True
        elif ch == "\x15":
            if stack:
                stack.pop()
        elif not stack or all(stack):
            out.append(ch)
    return "".join(out)


def _infer_row1_ttp(parts: list[str], pos: int, first_empty: int, last_idx: int) -> int:
    """Resolve Row-1 TTP index when Row 1 has empty cells (trailing or middle)."""
    if first_empty + 1 < last_idx and parts[first_empty + 1] == "":
        run_end = first_empty + 1
        while run_end < last_idx and parts[run_end] == "":
            run_end += 1
        if run_end >= last_idx or "\n" in parts[run_end]:
            return run_end - 1
        next_empty = -1
        scan_limit = min(last_idx, run_end + 64)
        for j in range(run_end, scan_limit):
            if parts[j] == "":
                next_empty = j
                break
            if "\n" in parts[j]:
                break
        if next_empty != -1:
            next_run_end = next_empty + 1
            while next_run_end < last_idx and parts[next_run_end] == "":
                next_run_end += 1
            for cand_next in range(next_empty, next_run_end):
                total = pos + cand_next - 1
                if total % 2 == 0:
                    cand_ttp = total // 2
                    if first_empty <= cand_ttp < run_end:
                        return cand_ttp
        return first_empty

    c0 = first_empty - pos
    if c0 >= 2:
        r2_ttp = first_empty + 1 + c0
        if r2_ttp < last_idx and parts[r2_ttp] == "":
            return first_empty
    scan_limit = min(last_idx, pos + 64)
    for j in range(first_empty + 1, scan_limit):
        if "\n" in parts[j]:
            break
        if parts[j] == "":
            cand_cols = j - pos
            r2_start = j + 1
            r2_ttp = r2_start + cand_cols
            if (
                cand_cols >= 2
                and r2_ttp < last_idx
                and parts[r2_ttp] == ""
                and all(
                    parts[m] != "" and "\n" not in parts[m]
                    for m in range(r2_start, r2_ttp)
                )
            ):
                return j
    return first_empty


def _doc_reconstruct_tables(text: str) -> str:
    """Convert \\x07-delimited Word97 table runs into GFM Markdown tables."""
    if "\x07" not in text:
        return text

    out_lines: list[str] = []
    table_rows: list[list[str]] = []
    expected_cols = 0

    def flush_table() -> None:
        nonlocal expected_cols
        if not table_rows:
            expected_cols = 0
            return
        ncols = max(len(r) for r in table_rows)
        if ncols >= 2:
            if out_lines and out_lines[-1] != "":
                out_lines.append("")
            for idx, row in enumerate(table_rows):
                cells = [" ".join(c.split()).replace("|", "\\|") for c in row] + [
                    ""
                ] * (ncols - len(row))
                out_lines.append("| " + " | ".join(cells) + " |")
                if idx == 0:
                    out_lines.append("| " + " | ".join(["---"] * ncols) + " |")
            out_lines.append("")
        else:
            for row in table_rows:
                cell = " ".join(row[0].split()) if row else ""
                if cell:
                    out_lines.append(cell)
        table_rows.clear()
        expected_cols = 0

    parts = text.split("\x07")
    last_idx = len(parts) - 1
    pos = 0

    while pos < last_idx:
        first = parts[pos]
        if "\n" in first:
            before, after = first.rsplit("\n", 1)
            if table_rows and (before != "" or "\n" in before):
                flush_table()
            if not table_rows:
                out_lines.extend(before.split("\n"))
            first = after

        row: list[str] | None = None
        next_pos = pos

        if expected_cols > 0:
            ttp_idx = pos + expected_cols
            if ttp_idx < last_idx and parts[ttp_idx] == "":
                row = [first, *parts[pos + 1 : ttp_idx]]
                next_pos = ttp_idx + 1

        if row is None:
            ttp_idx = -1
            for j in range(pos + 1, last_idx):
                if parts[j] == "":
                    ttp_idx = j
                    break
            if ttp_idx != -1 and not table_rows:
                ttp_idx = _infer_row1_ttp(parts, pos, ttp_idx, last_idx)
            if ttp_idx != -1:
                candidate = [first, *parts[pos + 1 : ttp_idx]]
                # Guard against a stray \x07 in prose bridging across blank lines or
                # multiple prose paragraphs into a table later in the document.
                if not table_rows and any(
                    "\n\n" in cell or cell.count("\n") > 5 for cell in candidate
                ):
                    next_seg = parts[pos + 1]
                    if "\n" in next_seg:
                        same_line, rest = next_seg.split("\n", 1)
                        combined = " ".join(f"{first} {same_line}".split())
                        if combined:
                            out_lines.append(combined)
                        parts[pos + 1] = rest
                        pos += 1
                        continue
                row = candidate
                next_pos = ttp_idx + 1

        if row is None:
            # Unterminated stray \x07 with no closing TTP (\x07\x07): clean only its line
            # so subsequent prose paragraphs are preserved intact.
            flush_table()
            tail_text = "\x07".join([first, *parts[pos + 1 :]])
            tail_lines = tail_text.split("\n")
            cleaned_first = " ".join(tail_lines[0].replace("\x07", " ").split())
            if cleaned_first:
                out_lines.append(cleaned_first)
            out_lines.extend(tail_lines[1:])
            pos = last_idx + 1
            break

        if not table_rows or len(row) > expected_cols:
            expected_cols = len(row)
        table_rows.append(row)
        pos = next_pos

    if pos == last_idx:
        tail = parts[last_idx]
        if tail:
            flush_table()
            out_lines.extend(tail.split("\n"))
        else:
            flush_table()
    else:
        flush_table()
    return "\n".join(out_lines)


def _ole2_extract_word97_streams(data: bytes) -> tuple[bytes, bytes]:
    """Read root-level ``WordDocument`` and ``1Table``/``0Table`` from an OLE2 CFBF binary."""
    if len(data) < 512 or data[:8] != _OLE2_MAGIC:
        raise ValueError("Invalid OLE2 Compound File header")
    major_version, byte_order, sector_shift, mini_shift = struct.unpack_from(
        "<HHHH", data, 0x1A
    )
    if (
        byte_order != 0xFFFE
        or sector_shift not in (9, 12)
        or mini_shift == 0
        or mini_shift > sector_shift
    ):
        raise ValueError("Unsupported or corrupt OLE2 header parameters")
    sector_size = 1 << sector_shift
    mini_size = 1 << mini_shift
    if len(data) < sector_size:
        raise ValueError("Truncated OLE2 header")
    ints_per_sector = sector_size // 4

    num_fat_sectors, first_dir_sector = struct.unpack_from("<II", data, 0x2C)
    mini_cutoff, first_minifat, num_minifat, first_difat, num_difat = (
        struct.unpack_from("<IIIII", data, 0x38)
    )

    def read_sector(sid: int) -> bytes:
        if sid > _OLE2_MAXREGSECT:
            raise ValueError(f"Invalid OLE2 sector id: {sid:#x}")
        off = (sid + 1) * sector_size
        end = off + sector_size
        if end > len(data):
            raise ValueError("Truncated OLE2 sector")
        return data[off:end]

    max_sectors = max(1, len(data) // sector_size)
    fat_sids: list[int] = []
    seen_fat_sids: set[int] = set()

    def add_fat_sid(sid: int) -> None:
        if sid == _OLE2_FREESECT or sid == _OLE2_ENDOFCHAIN:
            return
        if sid > _OLE2_MAXREGSECT:
            raise ValueError(f"Invalid OLE2 FAT sector id: {sid:#x}")
        if sid in seen_fat_sids:
            raise ValueError(f"Duplicate OLE2 FAT sector id: {sid:#x}")
        if len(fat_sids) >= max_sectors:
            raise ValueError("OLE2 FAT sector count exceeds file size")
        seen_fat_sids.add(sid)
        fat_sids.append(sid)

    for sid in struct.unpack_from("<109I", data, 0x4C):
        add_fat_sid(sid)
    difat_limit = min(num_difat, max_sectors) if num_difat > 0 else max_sectors
    difat_sid = first_difat
    seen_difat: set[int] = set()
    while difat_sid <= _OLE2_MAXREGSECT and len(seen_difat) < difat_limit:
        if difat_sid in seen_difat:
            raise ValueError("Cyclic OLE2 DIFAT chain")
        seen_difat.add(difat_sid)
        entries = struct.unpack(f"<{ints_per_sector}I", read_sector(difat_sid))
        for sid in entries[:-1]:
            add_fat_sid(sid)
        difat_sid = entries[-1]
    if num_fat_sectors > 0:
        if num_fat_sectors > max_sectors:
            raise ValueError("OLE2 FAT sector count exceeds file size")
        fat_sids = fat_sids[:num_fat_sectors]
    if not fat_sids:
        raise ValueError("OLE2 file has no FAT sectors")

    fat: list[int] = []
    for fat_sid in fat_sids:
        fat.extend(struct.unpack(f"<{ints_per_sector}I", read_sector(fat_sid)))

    def read_fat_chain(start_sid: int, size: int | None = None) -> bytes:
        if size == 0:
            return b""
        chunks: list[bytes] = []
        seen: set[int] = set()
        sid = start_sid
        total = 0
        while sid != _OLE2_ENDOFCHAIN:
            if sid > _OLE2_MAXREGSECT or sid >= len(fat):
                raise ValueError(f"Invalid OLE2 FAT chain sector: {sid:#x}")
            if sid in seen:
                raise ValueError("Cyclic OLE2 FAT chain")
            seen.add(sid)
            chunk = read_sector(sid)
            chunks.append(chunk)
            total += len(chunk)
            if size is not None and total >= size:
                break
            sid = fat[sid]
        raw = b"".join(chunks)
        if size is not None:
            if len(raw) < size:
                raise ValueError("Truncated OLE2 stream")
            return raw[:size]
        return raw

    dir_bytes = read_fat_chain(first_dir_sector)
    num_entries = len(dir_bytes) // 128
    if num_entries == 0:
        raise ValueError("Empty OLE2 directory")

    def parse_dir_entry(index: int) -> tuple[str, int, int, int, int, int, int]:
        base = index * 128
        name_len = struct.unpack_from("<H", dir_bytes, base + 0x40)[0]
        raw_name = dir_bytes[base : base + min(name_len, 64)]
        name = raw_name.decode("utf-16le", errors="replace").rstrip("\x00")
        obj_type = dir_bytes[base + 0x42]
        left_sid, right_sid, child_sid = struct.unpack_from(
            "<III", dir_bytes, base + 0x44
        )
        start_sector = struct.unpack_from("<I", dir_bytes, base + 0x74)[0]
        if major_version >= 4:
            size = struct.unpack_from("<Q", dir_bytes, base + 0x78)[0]
        else:
            size = struct.unpack_from("<I", dir_bytes, base + 0x78)[0]
        return name, obj_type, left_sid, right_sid, child_sid, start_sector, size

    root_entry = parse_dir_entry(0)
    if root_entry[1] != 5:
        raise ValueError("Missing OLE2 Root Entry")
    root_child_sid, root_start, root_size = root_entry[4], root_entry[5], root_entry[6]

    # Traverse ONLY direct children of Root Entry's red-black tree (never descend into
    # nested storages like ObjectPool, which embed coat-of-arms WordDocument decoys).
    direct_entries: dict[str, tuple[int, int]] = {}
    if root_child_sid != _OLE2_NOSTREAM:
        stack = [root_child_sid]
        visited_dirs: set[int] = set()
        while stack:
            did = stack.pop()
            if did == _OLE2_NOSTREAM or did in visited_dirs:
                continue
            if did >= num_entries:
                raise ValueError("Corrupt OLE2 directory index")
            visited_dirs.add(did)
            name, obj_type, left_sid, right_sid, _, start_sector, size = (
                parse_dir_entry(did)
            )
            if left_sid != _OLE2_NOSTREAM:
                stack.append(left_sid)
            if right_sid != _OLE2_NOSTREAM:
                stack.append(right_sid)
            if obj_type == 2 and name:
                direct_entries[name] = (start_sector, size)

    direct_by_lower = {k.lower(): v for k, v in direct_entries.items()}
    word_entry = direct_entries.get("WordDocument") or direct_by_lower.get(
        "worddocument"
    )
    if word_entry is None:
        raise ValueError("OLE2 file is missing root WordDocument stream")

    minifat: list[int] | None = None
    mini_stream: bytes | None = None

    def read_stream(start_sector: int, size: int) -> bytes:
        nonlocal minifat, mini_stream
        if size == 0:
            return b""
        if size < mini_cutoff:
            if minifat is None or mini_stream is None:
                if (
                    root_start > _OLE2_MAXREGSECT
                    or first_minifat > _OLE2_MAXREGSECT
                    or num_minifat == 0
                ):
                    raise ValueError("Missing OLE2 MiniFAT or MiniStream")
                minifat_bytes = read_fat_chain(first_minifat, num_minifat * sector_size)
                minifat = list(
                    struct.unpack(f"<{len(minifat_bytes) // 4}I", minifat_bytes)
                )
                mini_stream = read_fat_chain(root_start, root_size)
            chunks: list[bytes] = []
            seen_mini: set[int] = set()
            msid = start_sector
            total = 0
            while msid != _OLE2_ENDOFCHAIN:
                if msid > _OLE2_MAXREGSECT or msid >= len(minifat):
                    raise ValueError(f"Invalid OLE2 MiniFAT sector: {msid:#x}")
                if msid in seen_mini:
                    raise ValueError("Cyclic OLE2 MiniFAT chain")
                seen_mini.add(msid)
                off = msid * mini_size
                if off >= len(mini_stream):
                    raise ValueError("Truncated OLE2 MiniStream")
                chunk = mini_stream[off : off + mini_size]
                chunks.append(chunk)
                total += len(chunk)
                if total >= size:
                    break
                msid = minifat[msid]
            raw = b"".join(chunks)
            if len(raw) < size:
                raise ValueError("Truncated OLE2 mini stream")
            return raw[:size]
        return read_fat_chain(start_sector, size)

    word_doc = read_stream(*word_entry)
    if len(word_doc) < 0x01AA:
        raise ValueError("Truncated Word97 FIB header")
    w_ident = struct.unpack_from("<H", word_doc, 0x0000)[0]
    if w_ident != 0xA5EC:
        raise ValueError(
            f"Unsupported or non-Word97 .doc format (wIdent=0x{w_ident:04x})"
        )
    flags = struct.unpack_from("<H", word_doc, 0x000A)[0]
    if flags & 0x0100:
        raise ValueError("Encrypted Word97 .doc file is not supported")

    table_name = "1Table" if (flags & 0x0200) else "0Table"
    table_entry = direct_entries.get(table_name) or direct_by_lower.get(
        table_name.lower()
    )
    if table_entry is None:
        raise ValueError(f"Missing root {table_name} stream in Word97 .doc")
    table_stream = read_stream(*table_entry)
    return word_doc, table_stream


def doc_bytes_to_markdown(data: bytes) -> str:
    """Extract clean Markdown text and GFM tables from a Word 97–2003 OLE2 ``.doc`` binary."""
    word_doc, table_stream = _ole2_extract_word97_streams(data)
    ccp_text = struct.unpack_from("<I", word_doc, 0x004C)[0]
    max_chars = max(len(word_doc) * 2, 1024)
    if ccp_text > max_chars:
        raise ValueError(
            f"Word97 ccpText ({ccp_text}) exceeds safe maximum ({max_chars})"
        )
    fc_clx, lcb_clx = struct.unpack_from("<II", word_doc, 0x01A2)
    if lcb_clx == 0 or fc_clx + lcb_clx > len(table_stream):
        raise ValueError("Invalid or truncated Word97 CLX piece table")

    clx = table_stream[fc_clx : fc_clx + lcb_clx]
    pos = 0
    while pos < len(clx) and clx[pos] == 0x01:
        if pos + 3 > len(clx):
            raise ValueError("Truncated Word97 CLX Prc record")
        cb_grpprl = struct.unpack_from("<H", clx, pos + 1)[0]
        pos += 3 + cb_grpprl
    if pos + 5 > len(clx) or clx[pos] != 0x02:
        raise ValueError("Missing Word97 CLX Pcdt piece table")
    pcdt_lcb = struct.unpack_from("<I", clx, pos + 1)[0]
    pcdt_start = pos + 5
    if pcdt_lcb < 4 or (pcdt_lcb - 4) % 12 != 0 or pcdt_start + pcdt_lcb > len(clx):
        raise ValueError("Invalid Word97 CLX PlcPcd length")

    if ccp_text == 0:
        return ""

    n_pieces = (pcdt_lcb - 4) // 12
    cps = struct.unpack_from(f"<{n_pieces + 1}I", clx, pcdt_start)
    pcd_base = pcdt_start + 4 * (n_pieces + 1)
    parts: list[str] = []
    extracted_chars = 0
    for i in range(n_pieces):
        cp_start = cps[i]
        cp_end = cps[i + 1]
        if cp_end < cp_start:
            raise ValueError("Invalid Word97 piece character positions")
        if cp_start >= ccp_text:
            break
        if cp_end > ccp_text:
            cp_end = ccp_text
        char_count = cp_end - cp_start
        if char_count == 0:
            continue
        extracted_chars += char_count
        if extracted_chars > max_chars:
            raise ValueError(
                f"Word97 piece table text length ({extracted_chars}) exceeds safe maximum ({max_chars})"
            )
        fc = struct.unpack_from("<I", clx, pcd_base + i * 8 + 2)[0]
        raw_fc = fc & 0x3FFFFFFF
        if fc & 0x40000000:
            byte_offset = raw_fc // 2
            byte_end = byte_offset + char_count
            if byte_end > len(word_doc):
                raise ValueError("Truncated Word97 compressed text piece")
            parts.append(
                word_doc[byte_offset:byte_end].decode("cp1252", errors="replace")
            )
        else:
            byte_offset = raw_fc
            byte_end = byte_offset + char_count * 2
            if byte_end > len(word_doc):
                raise ValueError("Truncated Word97 UTF-16LE text piece")
            parts.append(
                word_doc[byte_offset:byte_end].decode("utf-16le", errors="replace")
            )

    text = _strip_word_fields("".join(parts))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x0c", "\n\n").replace("\x1e", "-")
    text = _DOC_CONTROL_RE.sub("", text)
    text = _doc_reconstruct_tables(text)
    text = text.replace("\x0b", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = _DOC_MULTI_BLANK_RE.sub("\n\n", text)
    return clean_markdown(text)


def normalize_type(
    raw_type: str,
    known_types: dict | list,
    aliases: dict | None = None,
    fallback: str = "",
) -> str:
    cleaned = re.sub("\\s+", " ", str(raw_type or "")).strip()
    if not cleaned:
        return fallback
    lower = cleaned.casefold()
    if aliases and lower in aliases:
        return aliases[lower]
    return next(
        (key for key in known_types if lower == key.casefold()), fallback or cleaned
    )


def remove_summary_from_markdown(md: str, summary: str) -> str:
    """Remove the summary paragraph from text_markdown to avoid duplication.

    The Bahia document body (``field--name-body``) includes the ementa/summary
    as its second paragraph. Since the summary is already stored separately, it
    is stripped here to avoid repeating it verbatim inside ``text_markdown``.
    """
    if not summary:
        return md
    summary_norm = re.sub("\\s+", " ", summary).strip()
    paragraphs = md.split("\n\n")
    filtered = [
        p
        for p in paragraphs
        if re.sub("\\s+", " ", re.sub("[*_`]+", "", p)).strip() != summary_norm
    ]
    if len(filtered) == len(paragraphs):
        return md
    return "\n\n".join(filtered)


def remove_summary_element(container: BeautifulSoup | Tag, summary: str) -> None:
    """Remove the smallest dedicated summary container without deleting operative clauses."""
    normalized = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", " ".join(summary.split())).casefold()
    if not normalized:
        return
    candidates = []
    for tag in container.find_all(["p", "td", "div", "span", "font", "table"]):
        text = _SPACE_BEFORE_PUNCT_RE.sub(
            r"\1", " ".join(tag.get_text(" ", strip=True).split())
        ).casefold()
        if normalized not in text:
            continue
        if len(text) > len(normalized) * 1.25 or len(text) >= 600:
            continue
        if _OPERATIVE_CLAUSE_START_RE.match(text):
            continue
        if "art." in text and "art." not in normalized:
            continue
        candidates.append((len(text), tag))
    if candidates:
        min(candidates, key=lambda item: item[0])[1].decompose()


def infer_type_by_prefix(title: str, types: dict | list) -> str:
    """Match the longest type prefix; mappings supply canonical labels."""
    normalized = " ".join(title.split()).casefold()
    for name in sorted(types, key=len, reverse=True):
        if normalized.startswith(name.casefold()):
            value = types[name] if isinstance(types, dict) else name
            return value if isinstance(value, str) else name
    return ""
