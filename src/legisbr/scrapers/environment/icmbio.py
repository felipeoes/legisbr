from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from contextvars import Token
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote, unquote, urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup, Tag

from legisbr.core.convert import clean_norm_soup, valid_markdown
from legisbr.core.document import DocRef, Document, clean_title
from legisbr.core.http import HttpError
from legisbr.core.query import (
    Query,
    SearchCapabilities,
    UnsupportedQueryError,
    matches_query,
    normalize_number,
    normalize_search_text,
)
from legisbr.core.scraper import BaseScraper, _search_error_handler

logger = logging.getLogger(__name__)

QUERY_URL = "https://wabi-brazil-south-api.analysis.windows.net/public/reports/querydata?synchronous=true"
GOVBR_PORTARIAS_URL = (
    "https://www.gov.br/icmbio/pt-br/acesso-a-informacao/institucional/"
    "legislacao/portarias/portarias-{year}"
)
GOVBR_ARCHIVE_YEARS = range(2011, 2025)
NormKey = tuple[str, str, int]
RESOURCE_KEY = "0d484acd-a8f7-46f0-ad8f-9bfd5486eee3"
MODEL_ID = 10709107
DATASET_ID = "38b8dbf3-82ac-48b0-8572-174917b99a75"
REPORT_ID = "eaa22fb4-6467-401d-8a8e-19d69ef0e490"
VISUAL_ID = "e996abc337e7ea22a270"
PAGE_SIZE = 500
COLUMNS = [
    "condicao",
    "publicacao",
    "instrumento",
    "ementa",
    "link_dou",
    "ato",
    "assunto",
]
TYPES = {
    "Instrução Normativa": "INSTRUÇÕES NORMATIVAS",
    "Portaria": "PORTARIAS",
    "Outros Atos": "OUTROS ATOS",
}
_IN_TITLE_RE = re.compile("^in(?:\\s+[a-zà-ÿ/.-]+)*\\s+\\d+", re.IGNORECASE)
_PORTARIA_TITLE_RE = re.compile("^portari[ae]\\w*", re.IGNORECASE)
_RE_EDITION_PREFIX = re.compile("^do\\d+[a-z]?-\\d{4}-\\d{2}-\\d{2}-")
_MONTHS = (
    "janeiro|fevereiro|marco|abril|maio|junho|julho|agosto|"
    "setembro|outubro|novembro|dezembro|"
    "jan|fev|mar|abr|mai|jun|jul|ago|set|out|nov|dez"
)
_NUM_PAT = r"(?:\d{1,3}(?:\.\d{3})+|\d{1,2}-\d{3}(?!\d)|\d+)"
_DATE_AFTER_NUM_RE = re.compile(rf"^[\s_\-]+de[\s_\-]+(?:{_MONTHS})\b")
_YEAR_RE = re.compile(r"(?:/|\bde[\s_\-]+)(19\d{2}|20\d{2})\b")
_FILE_YEAR_RE = re.compile(
    rf"(?:de[_-]?|[_/-]|(?:{_MONTHS})[_-]?)(19\d{{2}}|20\d{{2}})(?!\d)"
)
_SLASH_NUM_YEAR_RE = re.compile(
    r"^\s*(?P<num>\d+(?:\.\d+)*)\s*/\s*(?P<year>19\d{2}|20\d{2})\s*$"
)
_DATE_CELL_RE = re.compile(
    rf"^(?:portari[ae][a-z]*(?:\s+conjunta)?\s+)?(?:de\s+)?(\d{{1,2}}\s+de\s+(?:{_MONTHS})(?:\s+de\s+\d{{4}})?)$",
    re.IGNORECASE,
)
_ACT_RE = re.compile(
    r"(?:^|[\s/_\-])(?:"
    r"(?P<kind_in>instrucao[\s_\-]+normativa|in(?:[\s_\-]*conjunta)?(?=\b|\d))"
    r"|(?P<kind_res>resolucao)"
    r"|(?P<kind_dec>decreto(?:[\s_\-]*lei)?)"
    r"|(?P<kind_desp>despacho(?:[\s_\-]+decisorio)?)"
    r"|(?P<kind_ec>emenda[\s_\-]+constitucional)"
    r"|(?P<kind_lei>lei)"
    r"|(?P<kind_port>portari[ae][a-z]*|portaraia|port(?=[_\-\s]*\d))"
    r")(?P<qual>[^0-9,]{0,60}?)"
    rf"(?P<num>{_NUM_PAT})"
)
_EXTERNAL_ORGANS = frozenset(
    {
        "mma",
        "ibama",
        "casa",
        "civil",
        "mda",
        "mc",
        "mjsp",
        "secd",
        "secex",
        "gm",
        "rfb",
        "incra",
        "seges",
        "mtur",
        "stn",
        "sof",
    }
)
_KIND_LABELS: dict[str, str] = {
    "portaria": "Portaria",
    "portaria_conjunta": "Portaria Conjunta",
    "portaria_normativa": "Portaria Normativa",
    "portaria_interministerial": "Portaria Interministerial",
    "instrucao_normativa": "Instrução Normativa",
    "instrucao_normativa_conjunta": "Instrução Normativa Conjunta",
    "resolucao": "Resolução",
    "decreto": "Decreto",
    "decreto_lei": "Decreto-Lei",
    "lei": "Lei",
    "despacho": "Despacho",
    "emenda_constitucional": "Emenda Constitucional",
}


@dataclass(frozen=True)
class _GovBrEntry:
    key: NormKey
    url: str
    title: str
    summary: str
    year: int


_RE_DOU_VERIFICACAO = re.compile(
    r"(?:\b\d{1,4}\s+)?Este\s+documento\s+pode\s+ser\s+verificado\s+no\s+endere[çc]o\s+eletr[oô]nico"
    r"\s+(?:\d{1,4}\s+)?https?://(?:www\.)?in\.gov\.br/autenticidade\.html\s*,?\s*pelo\s+c[oó]digo\s+\d+",
    re.IGNORECASE,
)
_RE_DOU_ICP_BRASIL = re.compile(
    r"(?:(?<=^)|(?<=\s))(?:\d{1,4}\s+)?Documento\s+assinado\s+digitalmente\s+conforme\s+MP\s+n[º°o.]?\s*2\.200-2\s+de\s+24/08/2001\s*,?\s*que\s+institui\s+a\s+Infraestrutura\s+de\s+Chaves\s+P[uú]blicas\s+Brasileira\s*[-–]\s*ICP-Brasil\.?",
    re.IGNORECASE,
)
_RE_DOU_ISSN_HEADER = re.compile(
    r"ISSN\s+\d{4}-\d{4}(?:\s+N[º°o.]?\s*\d+\s*,\s*[a-zçãéíóú-]+-feira\s*,\s*\d{1,2}\s+de\s+[a-zçãéíóú]+\s+de\s+\d{4})?",
    re.IGNORECASE,
)
_RE_DOU_SECAO = re.compile(
    r"(?m)^(?:#{1,6}\s+)?Se[çc][aã]o\s+[123](?:\s+(?=(?:\*\*)?(?:PORTARIA|INSTRU[ÇC][ÃA]O|RESOLU[ÇC][ÃA]O|DECRETO|DESPACHO|EXTRATO|EDITAL|ATO)\b)|\s*$)",
    re.IGNORECASE,
)
VALID_SITUATIONS = ["em vigência", "em vigência com alteração", "não consta"]
INVALID_SITUATIONS = ["revogado", "vencido", "sem efeito"]
SITUATIONS = {s: s for s in VALID_SITUATIONS + INVALID_SITUATIONS}


class ICMBioScraper(BaseScraper):
    """Scraper for ICMBio normative acts via PowerBI querydata API and gov.br/icmbio.

    Year start (earliest on source): 2011

    Calls the underlying PowerBI querydata REST API directly and supplements/recovers
    Portarias (2011–2024) from the official ``gov.br/icmbio`` PDF archive.
    """

    name = "ICMBIO"
    yearless = True
    types = TYPES
    situations = SITUATIONS
    base_url = "https://app.powerbi.com/view?r=eyJrIjoiMGQ0ODRhY2QtYThmNy00NmYwLWFkOGYtOWJmZDU0ODZlZWUzIiwidCI6ImMxNGUyYjU2LWM1YmMtNDNiZC1hZDljLTQwOGNmNmNjMzU2MCJ9"
    capabilities = SearchCapabilities(native_year=False)

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._govbr_archives: dict[int, dict[NormKey, _GovBrEntry]] = {}

    @staticmethod
    def _build_query_payload(restart_tokens: list | None = None) -> dict:
        """Build the PowerBI semantic query payload.

        Args:
            restart_tokens: Pagination tokens from a previous response.
                            ``None`` for the first page.
        """
        select = [
            {
                "Column": {
                    "Expression": {"SourceRef": {"Source": "d"}},
                    "Property": col,
                },
                "Name": f"DINFI_atos.{col}",
            }
            for col in COLUMNS
        ]
        window: dict = {"Count": PAGE_SIZE}
        if restart_tokens:
            window["RestartTokens"] = restart_tokens
        return {
            "version": "1.0.0",
            "queries": [
                {
                    "Query": {
                        "Commands": [
                            {
                                "SemanticQueryDataShapeCommand": {
                                    "Query": {
                                        "Version": 2,
                                        "From": [
                                            {
                                                "Name": "d",
                                                "Entity": "DINFI_atos",
                                                "Type": 0,
                                            }
                                        ],
                                        "Select": select,
                                        "OrderBy": [
                                            {
                                                "Direction": 2,
                                                "Expression": {
                                                    "Column": {
                                                        "Expression": {
                                                            "SourceRef": {"Source": "d"}
                                                        },
                                                        "Property": "publicacao",
                                                    }
                                                },
                                            }
                                        ],
                                    },
                                    "Binding": {
                                        "Primary": {
                                            "Groupings": [
                                                {
                                                    "Projections": list(
                                                        range(len(COLUMNS))
                                                    )
                                                }
                                            ]
                                        },
                                        "DataReduction": {
                                            "DataVolume": 3,
                                            "Primary": {"Window": window},
                                        },
                                        "Version": 1,
                                    },
                                }
                            }
                        ]
                    },
                    "ApplicationContext": {
                        "DatasetId": DATASET_ID,
                        "Sources": [{"ReportId": REPORT_ID, "VisualId": VISUAL_ID}],
                    },
                }
            ],
            "modelId": MODEL_ID,
        }

    @staticmethod
    def _parse_dsr_rows(ds: dict) -> list[dict]:
        """Parse the PowerBI DSR (Data Shape Result) into flat row dicts.

        The DSR format uses:
        - ``ValueDicts`` (Dx): per-page 0-based lookup tables for repeated string values.
        - ``S`` (schema): defines column types and which ValueDict to use.
        - ``C`` (cluster): the actual cell values per row.
        - ``R`` (repeat bitmask): bits indicating which columns carry over
          from the previous row.

        Args:
            ds: The DS object from the DSR response.
        """
        ph_rows = ds["PH"][0]["DM0"]
        value_dicts: dict[str, list] = ds.get("ValueDicts", {})
        schema: list[dict] = []
        for row in ph_rows:
            if "S" in row:
                schema = row["S"]
                break
        parsed: list[dict] = []
        prev_values: list = [None] * len(COLUMNS)
        for row in ph_rows:
            c = row.get("C", [])
            r_flag = row.get("R", 0)
            null_flag = row.get("Ø", 0)
            current: list = list(prev_values)
            c_idx = 0
            for i in range(len(COLUMNS)):
                if null_flag & (1 << i):
                    current[i] = None
                elif r_flag & (1 << i):
                    pass
                elif c_idx < len(c):
                    current[i] = c[c_idx]
                    c_idx += 1
            row_dict: dict = {}
            for i, col in enumerate(COLUMNS):
                val = current[i]
                if i < len(schema) and "DN" in schema[i]:
                    dn = schema[i]["DN"]
                    if (
                        dn in value_dicts
                        and not isinstance(val, bool)
                        and isinstance(val, int)
                    ):
                        lookup = value_dicts[dn]
                        if 0 <= val < len(lookup):
                            val = lookup[val]
                        else:
                            val = ""
                if (
                    col == "publicacao"
                    and not isinstance(val, bool)
                    and isinstance(val, (int, float))
                ):
                    try:
                        dt = datetime.fromtimestamp(val / 1000, tz=timezone.utc)
                        val = dt.strftime("%m/%d/%Y")
                    except (OSError, ValueError):
                        pass
                if val is None:
                    val = ""
                row_dict[col] = val
            parsed.append(row_dict)
            prev_values = current
        return parsed

    async def _fetch_page(
        self, restart_tokens: list | None = None
    ) -> tuple[dict | None, list | None, bool]:
        """Fetch a single page of data from the PowerBI querydata API.

        Returns:
            (ds_dict, next_restart_tokens, is_complete)
            ds_dict is the raw DS object for later parsing.
        """
        payload = self._build_query_payload(restart_tokens)
        headers = {
            "X-PowerBI-ResourceKey": RESOURCE_KEY,
            "Content-Type": "application/json;charset=UTF-8",
        }
        response = await self.http.request(
            url=QUERY_URL, method="POST", json=payload, headers=headers, timeout=60
        )
        text = response.text
        try:
            data = json.loads(text)
            dsr = data["results"][0]["result"]["data"]["dsr"]
            ds = dsr["DS"][0]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as e:
            logger.error(f"Unexpected PowerBI response: {e}")
            raise
        is_complete = ds.get("IC", True)
        next_tokens = ds.get("RT") if not is_complete else None
        return (ds, next_tokens, is_complete)

    @staticmethod
    def _classify_type(title: str) -> str:
        """Determine the document type from its title.

        Uses ``instrução normativa`` substring match or a numeric ``IN``
        prefix (e.g. "IN 42, de ...") to identify normative instructions.
        The ``lower.startswith("in ")`` shorthand is intentionally avoided
        because it would match portarias whose titles start with that
        sequence for unrelated reasons.
        """
        lower = " ".join(title.lower().split())
        if "instrução normativa" in lower or _IN_TITLE_RE.match(lower):
            return "Instrução Normativa"
        if _PORTARIA_TITLE_RE.match(lower):
            return "Portaria"
        return "Outros Atos"

    @staticmethod
    def _is_dead_legacy_url(url: str) -> bool:
        """Return True for dead legacy icmbio.gov.br/portal/ URLs (HTTP 403)."""
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        return (
            host == "icmbio.gov.br" or host.endswith(".icmbio.gov.br")
        ) and parts.path.lower().startswith("/portal/")

    @staticmethod
    def _classify_act_kind(match: re.Match[str]) -> str | None:
        qual_words = re.findall(r"[a-z]+", match.group("qual"))
        if qual_words and qual_words[-1] == "de":
            return None
        qual_tokens = set(qual_words)
        if match.group("kind_in"):
            return (
                "instrucao_normativa_conjunta"
                if "conjunta" in match.group("kind_in") or "conjunta" in qual_tokens
                else "instrucao_normativa"
            )
        if match.group("kind_res"):
            return "resolucao"
        if match.group("kind_dec"):
            return "decreto_lei" if "lei" in match.group("kind_dec") else "decreto"
        if match.group("kind_desp"):
            return "despacho"
        if match.group("kind_ec"):
            return "emenda_constitucional"
        if match.group("kind_lei"):
            return "lei"
        port_tok = match.group("kind_port") or ""
        if "conjunta" in qual_tokens or "conjunta" in port_tok:
            return "portaria_conjunta"
        if "interministerial" in qual_tokens:
            return "portaria_interministerial"
        if "normativa" in qual_tokens:
            return "portaria_normativa"
        if qual_tokens & _EXTERNAL_ORGANS:
            return "portaria_externa"
        return "portaria"

    @classmethod
    def _extract_norm_key(
        cls,
        text: str,
        *,
        default_year: int | None = None,
        default_kind: str | None = None,
        is_filename: bool = False,
    ) -> NormKey | None:
        """Extract a strict ``(kind, number, year)`` key from act text or filename."""
        norm = normalize_search_text(text)
        if not norm or norm.startswith(("retificacao", "ret_")):
            return None
        slash_match = _SLASH_NUM_YEAR_RE.match(norm)
        if slash_match and default_kind:
            num = normalize_number(slash_match.group("num"))
            return (default_kind, num, int(slash_match.group("year"))) if num else None
        for match in _ACT_RE.finditer(norm):
            kind = cls._classify_act_kind(match)
            if kind is None:
                continue
            tail = norm[match.end() :]
            if _DATE_AFTER_NUM_RE.match(tail):
                continue
            num = normalize_number(match.group("num"))
            if not num:
                continue
            ym = _YEAR_RE.search(tail) or (
                _FILE_YEAR_RE.search(tail) if is_filename else None
            )
            year = int(ym.group(1)) if ym else default_year
            if year is None:
                continue
            return (kind, num, year)
        return None

    @classmethod
    def _extract_dou_slug_key(
        cls, url: str, *, default_year: int | None = None
    ) -> NormKey | None:
        """Extract a strict ``(kind, number, year)`` key from a DOU article URL slug."""
        path = unquote(urlsplit(url).path).rstrip("/")
        if "/-/" in path:
            slug = path.split("/-/", 1)[1]
        elif "/content/id/" in path:
            slug = path.rsplit("/", 1)[-1]
        else:
            return None
        slug = _RE_EDITION_PREFIX.sub("", slug)
        return cls._extract_norm_key(slug, default_year=default_year)

    @classmethod
    def _build_govbr_title(
        cls, key: NormKey, anchor_text: str, cells: list[str]
    ) -> str:
        kind, number, entry_year = key
        cleaned = anchor_text.rstrip(" -–—:").strip()
        if cleaned and cls._extract_norm_key(cleaned, default_year=entry_year) == key:
            return cleaned
        label = _KIND_LABELS.get(kind, "Portaria")
        for cand in [cleaned, *cells]:
            if not cand:
                continue
            date_match = _DATE_CELL_RE.match(normalize_search_text(cand))
            if date_match:
                # Preserve original casing of the day/month portion when present.
                raw_date = re.sub(
                    r"^(?:portari[ae]\w*(?:\s+conjunta)?\s+)?(?:de\s+)?",
                    "",
                    cand,
                    flags=re.IGNORECASE,
                ).strip()
                suffix = (
                    f"de {raw_date}"
                    if str(entry_year) in raw_date
                    else f"de {raw_date} de {entry_year}"
                )
                return f"{label} nº {number}, {suffix}"
        return f"{label} nº {number}/{entry_year}"

    @staticmethod
    def _extract_govbr_summary(
        anchor_text: str, cells: list[str], block_text: str
    ) -> str:
        if cells:
            anchor_norm = normalize_search_text(anchor_text)
            desc = [
                c
                for c in cells
                if c
                and normalize_search_text(c) != anchor_norm
                and not _SLASH_NUM_YEAR_RE.match(normalize_search_text(c))
                and not _DATE_CELL_RE.match(normalize_search_text(c))
            ]
            return " - ".join(desc)
        if block_text and anchor_text:
            idx = block_text.find(anchor_text)
            if idx != -1:
                tail = block_text[idx + len(anchor_text) :].lstrip(" -–—:").strip()
                return tail
        return ""

    @classmethod
    def _parse_govbr_archive(
        cls, soup: BeautifulSoup, page_url: str, page_year: int
    ) -> dict[NormKey, _GovBrEntry]:
        """Parse live PDF links from a gov.br/icmbio yearly portarias page."""

        def _single_link_parent(tag: Tag, names: tuple[str, ...]) -> Tag | None:
            parent = tag.find_parent(names)
            if parent is None:
                return None
            # Count distinct PDF URLs among non-empty anchors (TinyMCE often leaves
            # empty ghost anchors inside a row); fall back to all anchors if all are empty.
            all_urls: set[str] = set()
            named_urls: set[str] = set()
            for a in parent.find_all("a", href=True):
                href = urljoin(page_url, a["href"].strip())
                if urlsplit(href).path.lower().endswith(".pdf"):
                    all_urls.add(href)
                    if a.get_text(" ", strip=True):
                        named_urls.add(href)
            urls = named_urls or all_urls
            return parent if len(urls) == 1 else None

        grouped: dict[str, tuple[list[str], list[str], str]] = {}
        for anchor in soup.find_all("a", href=True):
            full_url = urljoin(page_url, anchor["href"].strip())
            parts = urlsplit(full_url)
            if parts.scheme not in ("http", "https"):
                continue
            if not parts.path.lower().endswith(".pdf"):
                continue
            if cls._is_dead_legacy_url(full_url):
                continue
            text = " ".join(anchor.get_text(" ").split())
            tr = _single_link_parent(anchor, ("tr",))
            if not text and tr is not None:
                # Skip empty ghost anchors inside rows that already have a labeled PDF link.
                if any(
                    a is not anchor
                    and a.get_text(" ", strip=True)
                    and urlsplit(urljoin(page_url, a["href"].strip()))
                    .path.lower()
                    .endswith(".pdf")
                    for a in tr.find_all("a", href=True)
                ):
                    continue
            if full_url not in grouped:
                cells = (
                    [
                        " ".join(td.get_text(" ").split())
                        for td in tr.find_all(["td", "th"])
                    ]
                    if tr is not None
                    else []
                )
                block = _single_link_parent(anchor, ("p", "li")) if tr is None else None
                block_text = (
                    " ".join(block.get_text(" ").split()) if block is not None else ""
                )
                grouped[full_url] = ([text] if text else [], cells, block_text)
            elif text:
                grouped[full_url][0].append(text)

        entries: dict[NormKey, _GovBrEntry] = {}
        for full_url, (texts, cells, block_text) in grouped.items():
            anchor_text = " ".join(texts)
            fname = unquote(urlsplit(full_url).path.rsplit("/", 1)[-1])
            fname_stem = re.sub(r"\.pdf$", "", fname, flags=re.IGNORECASE)
            anchor_norm = normalize_search_text(anchor_text)
            fname_norm = normalize_search_text(fname_stem)
            ctx_norm = normalize_search_text(
                " ".join([anchor_text, *cells, fname_stem])
            )
            if (
                ctx_norm.startswith("retificacao")
                or anchor_norm.startswith(("retificacao", "anexo"))
                or fname_norm.startswith(("retificacao", "ret_", "anexo"))
            ):
                continue
            default_kind = "portaria_conjunta" if "conjunta" in ctx_norm else "portaria"
            key: NormKey | None = None
            for cell in cells:
                key = cls._extract_norm_key(
                    cell, default_year=page_year, default_kind=default_kind
                )
                if key is not None:
                    break
            if key is None:
                for cand, is_fn in (
                    (anchor_text, False),
                    (fname_stem, True),
                    (" ".join(cells), False),
                ):
                    key = cls._extract_norm_key(
                        cand,
                        default_year=page_year,
                        default_kind=default_kind,
                        is_filename=is_fn,
                    )
                    if key is not None:
                        break
            if key is None:
                continue
            title = cls._build_govbr_title(key, anchor_text, cells)
            summary = cls._extract_govbr_summary(anchor_text, cells, block_text)
            entries.setdefault(
                key,
                _GovBrEntry(
                    key=key,
                    url=full_url,
                    title=title,
                    summary=summary,
                    year=key[2],
                ),
            )
        return entries

    async def _get_govbr_archive(
        self,
        year: int,
        *,
        failed_years: set[int] | None = None,
    ) -> dict[NormKey, _GovBrEntry]:
        """Lazily fetch and cache the gov.br/icmbio portarias archive for *year*."""
        if year not in GOVBR_ARCHIVE_YEARS:
            return {}
        if failed_years is not None and year in failed_years:
            return {}
        cached = self._govbr_archives.get(year)
        if cached is not None:
            return cached
        page_url = GOVBR_PORTARIAS_URL.format(year=year)
        try:
            response = await self.http.request(page_url, timeout=60)
            if response.status == 404:
                self._govbr_archives[year] = {}
                return {}
            entries = self._parse_govbr_archive(response.soup(), page_url, year)
        except Exception as exc:
            if isinstance(exc, HttpError) and exc.status == 404:
                logger.debug(
                    "ICMBIO | gov.br portarias archive returned 404 for year=%s", year
                )
                self._govbr_archives[year] = {}
            else:
                if failed_years is not None:
                    failed_years.add(year)
                error_ref: dict[str, Any] = {"year": year, "document_url": page_url}
                search_handler = _search_error_handler.get()
                if search_handler is not None:
                    await search_handler(error_ref, exc)
                else:
                    await self.error(error_ref, exc)
            return {}
        self._govbr_archives[year] = entries
        return entries

    async def _match_govbr_entry(
        self,
        title: str,
        link_dou: str,
        row_year: int,
        *,
        failed_years: set[int] | None = None,
    ) -> tuple[NormKey | None, _GovBrEntry | None]:
        """Look up a PowerBI row in gov.br/icmbio using strict (kind, number, year)."""
        title_key = self._extract_norm_key(title, default_year=row_year)
        slug_key = (
            self._extract_dou_slug_key(link_dou, default_year=row_year)
            if link_dou
            else None
        )
        candidates: list[NormKey] = []
        # Prefer DOU slug when its kind agrees with the title (recovering title typos like 1118 -> 1-148).
        if slug_key is not None and (title_key is None or slug_key[0] == title_key[0]):
            candidates.append(slug_key)
        if title_key is not None and title_key not in candidates:
            candidates.append(title_key)
        for key in candidates:
            archive = await self._get_govbr_archive(key[2], failed_years=failed_years)
            entry = archive.get(key)
            if entry is not None:
                return (key, entry)
        return (candidates[0] if candidates else None, None)

    @staticmethod
    def _extract_dou_link(row: dict) -> str:
        parts = (row.get("link_dou") or "").split()
        link = parts[0].strip().rstrip(";") if parts else ""
        if (
            not link
            or not link.startswith(("http://", "https://"))
            or "in.gov.br" not in link
        ):
            return ""
        return link

    @staticmethod
    def _parse_row_year(row: dict) -> int | None:
        date_str = str(row.get("publicacao", "")).strip()
        if "/" not in date_str:
            return None
        try:
            year = int(date_str.split("/")[-1])
        except (ValueError, IndexError):
            return None
        return year if 1900 <= year <= 2100 else None

    def _row_to_doc(self, row: dict, *, govbr_url: str | None = None) -> dict | None:
        """Convert a parsed API row into a standardized document dict.

        Recovers empty/invalid ``link_dou`` rows when ``govbr_url`` is supplied,
        or attaches ``_govbr_pdf_url`` as a fallback alongside a valid DOU link.
        """
        link_dou = self._extract_dou_link(row)
        if not link_dou and not govbr_url:
            title = row.get("ato", "<sem título>")
            raw_link = row.get("link_dou", "")
            logger.debug(
                f"ICMBIO | Skipping row without valid DOU link | title={title!r} | link_dou={raw_link!r}"
            )
            return None
        year = self._parse_row_year(row)
        if year is None:
            return None
        title = row.get("ato", "")
        situation = row.get("condicao") or ""
        if not situation or situation in ("(Blank)", "(Em branco)"):
            situation = "não consta"
        doc: dict[str, Any] = {
            "year": year,
            "title": title,
            "summary": row.get("ementa", ""),
            "type": self._classify_type(title),
            "document_url": link_dou or govbr_url,
            "situation": situation.lower().strip(),
            "subject": row.get("assunto", ""),
            "publication_info": row.get("instrumento", ""),
        }
        if link_dou and govbr_url:
            doc["_govbr_pdf_url"] = govbr_url
        return doc

    @staticmethod
    def _clean_dou_pdf_markdown(text: str) -> str:
        """Strip DOU running headers, authenticity footers, and ICP-Brasil boilerplate."""
        cleaned = _RE_DOU_VERIFICACAO.sub(" ", text)
        cleaned = _RE_DOU_ICP_BRASIL.sub("\n\n", cleaned)
        cleaned = _RE_DOU_ISSN_HEADER.sub(" ", cleaned)
        cleaned = _RE_DOU_SECAO.sub("", cleaned)
        # Ensure pipe tables never remain glued to preceding non-table text after footer removal.
        cleaned = re.sub(r"(?m)^([^|\n]+\S)(\|[^\n]+\|)$", r"\1\n\n\2", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r" *\n *", "\n", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    async def _fetch_dou(self, doc_info: dict) -> Document:
        """Fetch a DOU act over HTTP and convert to markdown."""
        url = doc_info["document_url"]
        if "/visualiza/index.jsp" in url:
            # Old DOU page links are a frameset around the PDF viewer servlet.
            soup = (await self.http.request(url)).soup()
            frame = soup.find("frame", attrs={"name": "visualizador"})
            if frame is None or not frame.get("src"):
                raise ValueError("DOU page viewer has no PDF frame")
            url = urljoin(url, frame["src"])
        if "/servlet/INPDFViewer" in url:
            # The whole DOU journal page, which also holds neighbouring acts.
            markdown, raw, ext = await self.download(url)
            if ext != ".pdf":
                raise ValueError(f"DOU PDF viewer returned {ext}, not a PDF")
            markdown = self._clean_dou_pdf_markdown(markdown)
            valid, reason = valid_markdown(markdown)
            if not valid:
                raise ValueError(f"Invalid markdown: {reason}")
            return Document(
                **{**doc_info, "document_url": url},
                text_markdown=markdown,
                raw=raw,
                raw_ext=ext,
            )
        if "/materia/-/asset_publisher/" in url:
            # Azion blocks this legacy path (403); the article slug resolves under /web/dou/-/.
            slug = _RE_EDITION_PREFIX.sub("", url.rstrip("/").rsplit("/", 1)[-1])
            url = f"https://www.in.gov.br/web/dou/-/{slug}"
        response = await self.http.request(url)
        text_div = response.soup().find("div", class_="texto-dou")
        if not text_div:
            raise ValueError("Could not find div.texto-dou in page")
        for p in text_div.find_all("p", class_=["identifica", "ementa"]):
            p.decompose()
        text_div = clean_norm_soup(
            text_div, unwrap_links=True, remove_disclaimers=True, remove_empty_tags=True
        )
        text_markdown = await self.markdown(html=str(text_div), base_url=url)
        if "the requested url was not found" in text_markdown.lower():
            raise ValueError("Document URL returned 'not found' message")
        return Document(
            **{**doc_info, "document_url": url},
            text_markdown=text_markdown,
            raw=response.content,
            raw_ext=".html",
        )

    @staticmethod
    def _normalize_govbr_pdf_url(url: str) -> str | None:
        """Return a Plone-normalized (lowercase ASCII) filename URL for ``gov.br/icmbio`` PDFs.

        Legacy Joomla-to-Plone migrations on ``gov.br/icmbio`` (2012–2018) normalized
        uploaded PDF IDs to lowercase ASCII (folding diacritics and ordinal indicators
        such as ``º`` -> ``o``) while leaving mixed-case/accented ``href`` links in HTML.
        Returns ``None`` when *url* is not a ``gov.br/icmbio`` PDF or is already normalized.
        """
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        if host not in {"gov.br", "www.gov.br"} or not parts.path.lower().startswith(
            "/icmbio/"
        ):
            return None
        prefix, sep, filename = parts.path.rpartition("/")
        if not sep or not filename.lower().endswith(".pdf"):
            return None
        decoded = unquote(filename)
        if "/" in decoded or "\\" in decoded:
            return None
        compat = unicodedata.normalize("NFKD", decoded)
        normalized_name = "".join(
            ch for ch in compat if not unicodedata.combining(ch)
        ).lower()
        quoted_name = quote(normalized_name, safe="-._~!$&'()*+,;=:@")
        new_path = f"{prefix}/{quoted_name}"
        if new_path == parts.path:
            return None
        return urlunsplit(
            (parts.scheme, parts.netloc, new_path, parts.query, parts.fragment)
        )

    async def _fetch_govbr_pdf(self, doc_info: dict) -> Document:
        """Fetch a PDF ref, retrying with Plone-normalized filename on gov.br/icmbio HTTP 404."""
        try:
            return await self.fetch_pdf(doc_info)
        except HttpError as exc:
            if exc.status != 404:
                raise
            normalized_url = self._normalize_govbr_pdf_url(doc_info["document_url"])
            if normalized_url is None:
                raise
            logger.warning(
                "ICMBIO | gov.br PDF 404 for %s; retrying Plone-normalized URL %s",
                doc_info["document_url"],
                normalized_url,
            )
            return await self.fetch_pdf({**doc_info, "document_url": normalized_url})

    async def fetch(self, doc_info: dict) -> Document:
        """Fetch the act from DOU (with gov.br/icmbio PDF fallback) or directly as PDF."""
        url = doc_info["document_url"]
        if urlsplit(url).path.lower().endswith(".pdf"):
            return await self._fetch_govbr_pdf(doc_info)
        fallback_url = doc_info.get("_govbr_pdf_url")
        try:
            return await self._fetch_dou(doc_info)
        except Exception as exc:
            if not fallback_url:
                raise
            logger.warning(
                "ICMBIO | DOU fetch failed for %s (%s); falling back to gov.br PDF %s",
                url,
                exc,
                fallback_url,
            )
            return await self._fetch_govbr_pdf(
                {**doc_info, "document_url": fallback_url}
            )

    async def _iter_documents(self, target_years: range) -> AsyncIterator[dict]:
        seen_keys: set[NormKey] = set()
        seen_urls: set[str] = set()
        failed_years: set[int] = set()
        restart = None
        seen_tokens = set()
        while True:
            ds, next_tokens, complete = await self._fetch_page(restart)
            if ds is None:
                raise ValueError("PowerBI listing returned no dataset")
            for row in self._parse_dsr_rows(ds):
                row_year = self._parse_row_year(row)
                govbr_url: str | None = None
                matched_key: NormKey | None = None
                if row_year is not None and row_year in target_years:
                    link_dou = self._extract_dou_link(row)
                    matched_key, entry = await self._match_govbr_entry(
                        row.get("ato", ""),
                        link_dou,
                        row_year,
                        failed_years=failed_years,
                    )
                    if entry is not None:
                        govbr_url = entry.url
                ref = self._row_to_doc(row, govbr_url=govbr_url)
                if ref:
                    if matched_key is not None:
                        seen_keys.add(matched_key)
                    if govbr_url is not None:
                        seen_urls.add(govbr_url)
                    seen_urls.add(ref["document_url"])
                    yield ref
            if complete:
                break
            token_key = json.dumps(next_tokens)
            if not next_tokens or token_key in seen_tokens:
                raise ValueError("PowerBI pagination did not advance")
            seen_tokens.add(token_key)
            restart = next_tokens

        for archive_year in target_years:
            if archive_year not in GOVBR_ARCHIVE_YEARS:
                continue
            archive = await self._get_govbr_archive(
                archive_year, failed_years=failed_years
            )
            for key, entry in archive.items():
                if key in seen_keys or entry.url in seen_urls:
                    continue
                seen_keys.add(key)
                seen_urls.add(entry.url)
                yield {
                    "year": entry.year,
                    "title": entry.title,
                    "summary": entry.summary,
                    "type": self._classify_type(entry.title),
                    "document_url": entry.url,
                    "situation": "não consta",
                }

    async def list_documents(self, year: int | None) -> AsyncIterator[dict]:
        target_years = range(year, year + 1) if year is not None else self.years
        async with aclosing(self._iter_documents(target_years)) as refs:
            async for ref in refs:
                yield ref

    async def search_refs(
        self,
        query: Query,
        *,
        strict_native: bool = False,
        on_error: Callable[[DocRef, Exception], Awaitable[None] | None] | None = None,
    ) -> AsyncIterator[DocRef]:
        """Search PowerBI and restrict gov.br archive lookups to ``query.year_range``."""
        if strict_native and not self.capabilities.supports_query(query):
            raise UnsupportedQueryError(
                f"{self.name} does not natively support {query!r} "
                f"(capabilities={self.capabilities!r})"
            )
        if query.limit == 0:
            return

        target_years = query.year_range(self.years)

        async def _on_search_error(ref: DocRef, exc: Exception) -> None:
            await self._report_search_error(ref, exc, on_error)

        yielded = 0
        token: Token | None = None
        try:
            token = _search_error_handler.set(_on_search_error)
            async with aclosing(self._iter_documents(target_years)) as refs:
                async for raw_ref in refs:
                    _search_error_handler.reset(token)
                    token = None
                    ref = dict(raw_ref)
                    if isinstance(ref.get("title"), str):
                        ref["title"] = clean_title(ref["title"])
                    if matches_query(ref, query):
                        yield ref
                        yielded += 1
                        if query.limit is not None and yielded >= query.limit:
                            return
                    token = _search_error_handler.set(_on_search_error)
        except Exception as exc:
            if token is not None:
                _search_error_handler.reset(token)
                token = None
            await self._report_search_error({"year": None}, exc, on_error)
        finally:
            if token is not None:
                _search_error_handler.reset(token)
