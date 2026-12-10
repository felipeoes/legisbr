"""Base scraper for SAPL (Sistema de Apoio ao Processo Legislativo) API sites.

Many Brazilian state legislatures use SAPL with identical REST API structures.
This base class provides the shared logic for:
  - Paginated norm search via ``/api/norma/normajuridica/``
  - Subject (assunto) fetching via ``/api/norma/assuntonorma/``
  - PDF processing with pypdfium2 → OCR fallback
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import aclosing
from typing import Any
from urllib.parse import urlencode, urljoin, urlsplit, urlunsplit

from legisbr.core.document import DocRef, Document, clean_title
from legisbr.core.http import (
    HttpError,
    ResponseTooLargeError,
    _BlockedAddressError,
)
from legisbr.core.query import (
    Query,
    SearchCapabilities,
    UnsupportedQueryError,
    match_type_entry,
    matches_query,
    normalize_search_text,
    split_query_number,
)
from legisbr.core.scraper import (
    DEFAULT_INVALID_SITUATION,
    DEFAULT_VALID_SITUATION,
    BaseScraper,
    _search_error_handler,
)


_OCR_MERGED_NO_RE = re.compile(
    r"\b(lei|decreto|resolu[çc][aã]o|emenda)\s*n([º°o0])\b", re.IGNORECASE
)
_MD_LINE_PREFIX_RE = re.compile(r"^(?:[#*>]\s*)+")
_SAPL_DETAIL_PATH_RE = re.compile(r"/norma/\d+/?$", re.IGNORECASE)


def normalize_title_text(text: str) -> str:
    """Normalize a title-ish line for loose comparisons."""
    text = _OCR_MERGED_NO_RE.sub(r"\1 n\2", text)
    return re.sub("\\s+", " ", re.sub("[^\\w\\s]", " ", text.casefold())).strip()


def norm_line(raw: str) -> tuple[str, str]:
    """Return ``(compact, lower)`` for *raw*, where compact collapses whitespace."""
    compact = " ".join(raw.split())
    return (compact, compact.lower())


class SAPLBaseScraper(BaseScraper):
    """Base scraper for SAPL API-based state legislation sites.

    Subclasses must define class attributes ``types``, ``base_url``, and ``name``.
    """

    _SEI_NOISE_PATTERNS: tuple[str, ...] = (
        "(assinado eletronicamente)",
        "documento assinado eletronicamente",
        "horário oficial de brasília",
        "horario oficial de brasilia",
        "fundamento no cap. iii, art. 14 do decreto estadual",
        "a autenticidade deste documento pode ser conferida no site",
        "acao=documento_conferir",
        "controlador_externo.php",
        "id_orgao_acesso_externo",
        "código verificador",
        "codigo verificador",
        "código crc",
        "codigo crc",
        "referência: caso responda este documento",
        "referencia: caso responda este documento",
    )
    _SAPL_TITLE_RE = re.compile(
        r"^(?:[#*>]\s*)*(CONSTITUIÇÃO ESTADUAL|DECRETO LEGISLATIVO|DECRETO|EMENDA CONSTITUCIONAL|EMENDA [ÀA] CONSTITUIÇÃO|LEI COMPLEMENTAR|LEI DELEGADA|LEI|RESOLU[ÇC][AÃ]O)(?:\b|(?=n[º°o0]))",
        re.IGNORECASE,
    )
    # Line starts that open a document appended after the law; site-specific (see Piauí).
    _EXTRA_DOC_START_PATTERNS: tuple[str, ...] = ()
    _FOOTER_BLOCK_PATTERNS: tuple[str, ...] = (
        "a autenticidade do documento pode ser conferida",
        "a autenticidade deste documento pode ser conferida",
        "informando o código verificador",
        "informando o codigo verificador",
        "documento.imprimir",
        "controlador.php",
        "infrasistem",
        "assinatura eletr",
    )
    _PROCESS_NUMBER_RE = re.compile("^\\d{5}\\.\\d{6,7}/\\d{4}[-.]\\d{2}$")
    _SEI_PAGE_COUNTER_RE = re.compile("^\\d{1,3}\\s*/\\s*\\d{1,3}$")
    _SEI_TIMESTAMP_RE = re.compile("^\\d{1,2}/\\d{1,2}/\\d{4},\\s*\\d{1,2}:\\d{2}$")
    _SEI_VERSION_RE = re.compile("^\\d[\\dv\\s]{6,}$", re.IGNORECASE)
    _CLOSING_RE = re.compile("^(pal[áa]cio\\b|sala das sess)", re.IGNORECASE)
    # A title deeper than this is a cross-reference or a reversed text layer, not the header.
    _HEADER_MAX_WORDS = 60
    _HEADER_MAX_SHARE = 0.15
    _FOOTER_BLOCK_MAX_LINES = 6

    def _title_match_score(self, line: str, expected_title: str) -> int:
        """Score how well a line matches the expected document title."""
        normalized_line = normalize_title_text(line)
        normalized_expected = normalize_title_text(expected_title)
        line_tokens = {
            token for token in re.findall("\\w+", normalized_line) if len(token) > 1
        }
        expected_tokens = [
            token for token in re.findall("\\w+", normalized_expected) if len(token) > 1
        ]
        score = 0
        for token in expected_tokens:
            if token in line_tokens:
                score += 2 if token.isdigit() else 1
        return score

    def _build_pdf_fetch_urls(self, pdf_link: str) -> list[str]:
        """Build ordered candidate URLs for fetching a SAPL attachment."""
        resolved = urljoin(self.base_url, pdf_link)
        candidates: list[str] = []

        def _add(url: str) -> None:
            if url and url not in candidates:
                candidates.append(url)

        base_parts = urlsplit(self.base_url)
        resolved_parts = urlsplit(resolved)
        if (
            base_parts.scheme == "https"
            and resolved_parts.scheme == "http"
            and (resolved_parts.netloc == base_parts.netloc)
        ):
            _add(
                urlunsplit(
                    (
                        "https",
                        resolved_parts.netloc,
                        resolved_parts.path,
                        resolved_parts.query,
                        resolved_parts.fragment,
                    )
                )
            )
        _add(resolved)
        return candidates

    def _is_norm_content_line(self, compact: str, lower: str) -> bool:
        """Return whether a line looks like substantive legal text."""
        if not compact:
            return False
        if self._SAPL_TITLE_RE.match(compact):
            return True
        stripped_lower = _MD_LINE_PREFIX_RE.sub("", lower).strip()
        stripped_upper = _MD_LINE_PREFIX_RE.sub("", compact).strip().upper()
        return bool(
            re.match(
                "^(art\\.|§|\\$|par[aá]grafo|cap[ií]tulo|t[ií]tulo|se[çc][aã]o|anexo\\b|(?:[ivxlcdm]+|\\d+)\\s*-)",
                stripped_lower,
            )
            or stripped_upper.startswith("PALÁCIO")
        )

    def _is_footer_block_line(self, compact: str, lower: str) -> bool:
        """Return whether a line starts a SEI/authenticity footer block."""
        if not compact:
            return False
        if any((pattern in lower for pattern in self._FOOTER_BLOCK_PATTERNS)):
            return True
        if lower.startswith(("(assinatura", "assinatura", "sei/")):
            return True
        return lower.startswith("http") and "sei" in lower

    def _is_footer_noise_line(self, compact: str, lower: str) -> bool:
        """Return whether a single line is page/process/timestamp noise (dropped alone)."""
        return bool(
            self._PROCESS_NUMBER_RE.match(compact)
            or self._SEI_PAGE_COUNTER_RE.match(compact)
            or self._SEI_TIMESTAMP_RE.match(compact)
            or (self._SEI_VERSION_RE.match(compact) and "v" in lower)
            or lower.startswith("roraima, em ")
        )

    def _format_year_url(
        self, year: int, page: int = 1, tipo: Any | None = None
    ) -> str:
        """Format URL for SAPL API query for a given year (optionally narrowed by *tipo*)."""
        base = (
            f"{self.base_url}/api/norma/normajuridica/"
            f"?page={page}&ano={year}&page_size={self._page_size}"
        )
        return f"{base}&tipo={tipo}" if tipo is not None else base

    def _format_subjects_url(self, page: int = 1) -> str:
        """Format URL for SAPL subject listing."""
        return f"{self.base_url}/api/norma/assuntonorma/?page={page}&page_size={self._page_size}"

    def _infer_situation(self, item: dict[str, Any]) -> str:
        """Infer document situation from SAPL payload fields."""
        return (
            DEFAULT_INVALID_SITUATION
            if item.get("data_vigencia")
            else DEFAULT_VALID_SITUATION
        )

    def _resolve_type_name(self, tipo_id: int | None) -> str:
        """Resolve SAPL type id to human-readable label."""
        return self._id_to_type.get(tipo_id, "Outros") if tipo_id else "Outros"

    def _strip_sei_noise(self, lines: list[str]) -> list[str]:
        """Remove SEI verification, signature, and page-counter lines."""
        out: list[str] = []
        for raw_line in lines:
            compact, lower = norm_line(raw_line)
            if not compact:
                out.append("")
                continue
            if any((pattern in lower for pattern in self._SEI_NOISE_PATTERNS)):
                continue
            if lower.startswith(("sei nº", "sei n°", "sei no ")):
                continue
            if "sei" in lower and re.search("\\bpg\\.\\s*\\d+\\b", lower):
                continue
            out.append(raw_line)
        return out

    def _find_exact_title_match(
        self, compact_lines: list[str], normalized_expected: str
    ) -> int | None:
        """Return the index of the first line that exactly matches (or starts with) the expected title.

        Returns ``None`` when no match is found.
        """
        for idx, compact in enumerate(compact_lines):
            norm = normalize_title_text(compact)
            if norm and (
                norm == normalized_expected
                or norm.startswith(f"{normalized_expected} ")
            ):
                return idx
        return None

    def _find_fuzzy_title_match(
        self, lines: list[str], expected_title: str, title_candidates: list[int]
    ) -> int | None:
        """Score each title candidate against *expected_title* and return the best if score ≥ 3.

        Returns ``None`` when no candidate scores high enough.
        """
        scored = [
            (self._title_match_score(lines[idx], expected_title), idx)
            for idx in title_candidates
        ]
        best_score, best_idx = max(scored, default=(0, None))
        if best_idx is not None and best_score >= 3:
            return best_idx
        return None

    def _find_first_norm_content_index(self, compact_lines: list[str]) -> int | None:
        """Return the index of the first line that looks like norm body content.

        Matches ``Art.``, ``Capítulo``, ``Título``, ``Seção``, ``Anexo``, or
        ``PALÁCIO`` patterns.  Returns ``None`` when nothing matches.
        """
        for idx, compact in enumerate(compact_lines):
            stripped = _MD_LINE_PREFIX_RE.sub("", compact).strip()
            if re.match(
                "^(art\\.|cap[ií]tulo|t[ií]tulo|se[çc][aã]o|anexo\\b)",
                stripped.lower(),
            ) or stripped.upper().startswith("PALÁCIO"):
                return idx
        return None

    @staticmethod
    def _is_false_title_candidate(compact: str) -> bool:
        """Reject promulgating-clause tails (``Lei:``) and mid-sentence prose citations."""
        stripped = _MD_LINE_PREFIX_RE.sub("", compact).strip().strip("*_").strip()
        if not stripped:
            return True
        if stripped.endswith(":"):
            return True
        lowered = stripped.lower()
        if re.search(r",\s*(?:que|e\s+n[ao]|nos\s+termos)\b", lowered):
            return True
        if re.search(r"\bfoi\s+\w+", lowered):
            return True
        return False

    @staticmethod
    def _extract_expected_norm_number(expected_title: str) -> str | None:
        """Return the primary norm number (digits only) from *expected_title* if present."""
        match = re.search(
            r"(?:n[º°o°.]*\s*)?(\d{1,3}(?:\.\d{3})+|\d{1,6})(?:\s*/|\s*,|\s+de\b|$)",
            expected_title,
            re.IGNORECASE,
        )
        if not match:
            return None
        digits = re.sub(r"\D", "", match.group(1)).lstrip("0")
        return digits or "0"

    @classmethod
    def _conflicts_with_expected_number(
        cls, compact: str, expected_number: str | None
    ) -> bool:
        """Return True if *compact* names a different norm number than *expected_number*."""
        if not expected_number:
            return False
        numbers = [
            re.sub(r"\D", "", m).lstrip("0") or "0"
            for m in re.findall(r"\b\d{1,3}(?:\.\d{3})+|\b\d{1,6}\b", compact)
        ]
        # Ignore 4-digit years (18xx-20xx) unless expected_number itself is that year.
        non_year = [
            n
            for n in numbers
            if not (
                len(n) == 4 and n[:2] in {"18", "19", "20"} and n != expected_number
            )
        ]
        if not non_year:
            return False
        return expected_number not in non_year

    def _select_best_title_candidate(
        self,
        compact_lines: list[str],
        title_candidates: list[int],
        expected_title: str | None = None,
    ) -> int:
        """Pick the best SAPL-title candidate, preferring numbered ones before the first article.

        Candidates appearing after the first norm-body line are deprioritised.
        When *expected_title* carries a norm number, candidates naming a
        different norm number (mid-body cross-references) are ignored so the
        document top is preserved.
        """
        first_norm = self._find_first_norm_content_index(compact_lines)
        if first_norm is not None:
            before = [idx for idx in title_candidates if idx <= first_norm]
            title_candidates = before or title_candidates
        expected_number = (
            self._extract_expected_norm_number(expected_title)
            if expected_title
            else None
        )
        if expected_number is not None:
            compatible = [
                idx
                for idx in title_candidates
                if not self._conflicts_with_expected_number(
                    compact_lines[idx], expected_number
                )
            ]
            if not compatible:
                return 0
            title_candidates = compatible
        numbered = [
            idx
            for idx in title_candidates
            if re.search(r"\b\d{1,6}\b", compact_lines[idx])
        ]
        if numbered:
            return numbered[-1]
        if expected_number is not None:
            return 0
        return title_candidates[-1]

    def _collect_title_candidates(self, compact_lines: list[str]) -> list[int]:
        """Return indices of lines matching ``_SAPL_TITLE_RE`` (excluding false tails)."""
        return [
            idx
            for idx, compact in enumerate(compact_lines)
            if self._SAPL_TITLE_RE.match(compact)
            and not self._is_false_title_candidate(compact)
        ]

    def _header_boundary(self, lines: list[str]) -> int:
        """Index past which a title line can no longer be the start of the content."""
        total = sum(len(line.split()) for line in lines)
        allowed = max(self._HEADER_MAX_WORDS, total * self._HEADER_MAX_SHARE)
        seen = 0
        for idx, line in enumerate(lines):
            if seen > allowed:
                return idx
            seen += len(line.split())
        return len(lines)

    def _find_content_start(self, lines: list[str], expected_title: str | None) -> int:
        """Return the index of the first line of the actual norm content.

        Searches for the title line using exact match, fuzzy token-score, then
        falls back to the last numbered SAPL-title-RE candidate.  Returns 0 if
        no reliable start can be found.
        """
        lines = lines[: self._header_boundary(lines)]
        normalized_expected = (
            normalize_title_text(expected_title) if expected_title else ""
        )
        compact_lines = [" ".join(line.split()) for line in lines]
        title_candidates = self._collect_title_candidates(compact_lines)
        if normalized_expected:
            exact = self._find_exact_title_match(compact_lines, normalized_expected)
            if exact is not None:
                return exact
            if title_candidates:
                expected_number = self._extract_expected_norm_number(expected_title)
                compatible = [
                    idx
                    for idx in title_candidates
                    if not self._conflicts_with_expected_number(
                        compact_lines[idx], expected_number
                    )
                ]
                if compatible:
                    fuzzy = self._find_fuzzy_title_match(
                        lines, expected_title, compatible
                    )
                    if fuzzy is not None:
                        return fuzzy
        if title_candidates:
            return self._select_best_title_candidate(
                compact_lines, title_candidates, expected_title=expected_title
            )
        return 0

    def _filter_footer_blocks(
        self, line_tuples: list[tuple[str, str, str]]
    ) -> list[tuple[str, str, str]]:
        """Remove footer blocks and single noise lines without swallowing body or annex text.

        A block is the footer line plus up to ``_FOOTER_BLOCK_MAX_LINES`` continuation
        lines; it ends early at a blank line, a table row, or substantive legal text.
        """
        out: list[tuple[str, str, str]] = []
        remaining = 0
        for raw_line, compact, lower in line_tuples:
            if self._is_footer_block_line(compact, lower):
                remaining = self._FOOTER_BLOCK_MAX_LINES
                continue
            if remaining:
                if (
                    not compact
                    or compact.startswith("|")
                    or self._is_norm_content_line(compact, lower)
                ):
                    remaining = 0
                else:
                    remaining -= 1
                    continue
            if self._is_footer_noise_line(compact, lower):
                continue
            out.append((raw_line, compact, lower))
        return out

    def _truncate_extra_documents(
        self, line_tuples: list[tuple[str, str, str]]
    ) -> list[str]:
        """Stop at an appended document (message, protocol stamp) after the law's closing formula.

        Accepts (raw, compact, lower) tuples; returns original raw lines.
        """
        out: list[str] = []
        closed = False
        for raw_line, compact, lower in line_tuples:
            if self._is_footer_block_line(compact, lower) or self._is_footer_noise_line(
                compact, lower
            ):
                continue
            if closed and lower.startswith(self._EXTRA_DOC_START_PATTERNS):
                break
            closed = closed or bool(self._CLOSING_RE.match(compact))
            out.append(raw_line)
        return out

    def _clean_sapl_pdf_markdown(
        self, text_markdown: str, expected_title: str | None = None
    ) -> str:
        """Strip common SAPL / SEI verification footer noise from extracted PDFs."""
        normalized = (
            text_markdown.replace("\r\n", "\n")
            .replace("\r", "\n")
            .replace("\x0c", "\n")
            .replace("\u200b", "")
        )
        lines = self._strip_sei_noise(normalized.split("\n"))
        start = self._find_content_start(lines, expected_title)
        if start:
            lines = lines[start:]
        line_tuples = [(line, *norm_line(line)) for line in lines]
        filtered_tuples = self._filter_footer_blocks(line_tuples)
        lines = self._truncate_extra_documents(filtered_tuples)
        result = re.sub("\\n{3,}", "\n\n", "\n".join(lines))
        return result.strip()

    capabilities = SearchCapabilities(
        native_year=True,
        native_type=True,
        native_number=True,
        native_text=True,
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.subjects: dict[int, str] = {}
        self._subjects_loaded = False
        self._subjects_lock = asyncio.Lock()
        self._id_to_type = {value: name for name, value in self.types.items()}
        self._page_size = 100

    async def _ensure_subjects(self) -> None:
        """Lazily load SAPL subject lookup tables once per scraper instance."""
        if self._subjects_loaded:
            return
        async with self._subjects_lock:
            if self._subjects_loaded:
                return
            first_url = self._format_subjects_url()
            first = (await self.http.request(first_url)).json()
            if not isinstance(first, dict) or not isinstance(
                first.get("results"), list
            ):
                raise ValueError(
                    f"Malformed SAPL assuntonorma response from {first_url}: missing results"
                )
            pages = (first.get("pagination") or {}).get("total_pages") or 1
            page_payloads: list[tuple[str, Any]] = [(first_url, first)]
            if pages > 1:
                extra_urls = [
                    self._format_subjects_url(page) for page in range(2, pages + 1)
                ]
                responses = await asyncio.gather(
                    *(self.http.request(u) for u in extra_urls)
                )
                page_payloads.extend(
                    (u, response.json())
                    for u, response in zip(extra_urls, responses, strict=True)
                )
            loaded: dict[int, str] = {}
            for page_url, data in page_payloads:
                if not isinstance(data, dict) or not isinstance(
                    data.get("results"), list
                ):
                    raise ValueError(
                        f"Malformed SAPL assuntonorma response from {page_url}: missing results"
                    )
                for item in data["results"]:
                    if isinstance(item, dict) and "id" in item and "assunto" in item:
                        loaded[item["id"]] = item["assunto"]
            self.subjects = loaded
            self._subjects_loaded = True

    async def setup(self) -> None:
        return None

    async def _get_docs_links(self, url: str, data: dict | None = None) -> list[dict]:
        if data is None:
            data = (await self.http.request(url)).json()
        results = data.get("results")
        if not isinstance(results, list):
            raise ValueError(f"Malformed SAPL API response from {url}: missing results")
        refs = []
        for item in results:
            raw_title = item.get("__str__")
            raw_year = item.get("ano")
            if not raw_title or raw_year is None:
                continue
            try:
                year_val = int(raw_year)
            except (TypeError, ValueError):
                continue
            link_detail = item.get("link_detail_backend") or ""
            item_url = item.get("texto_integral") or (
                urljoin(self.base_url, link_detail) if link_detail else ""
            )
            ref = {
                "id": item.get("id"),
                "norm_number": item.get("numero"),
                "title": str(raw_title),
                "situation": self._infer_situation(item),
                "summary": item.get("ementa") or "",
                "subject": [
                    s_name
                    for s in (item.get("assuntos") or [])
                    if (s_name := self.subjects.get(s))
                ],
                "date": item.get("data"),
                "origin": item.get("esfera_federacao"),
                "publication": item.get("veiculo_publicacao"),
                "type": self._resolve_type_name(item.get("tipo")),
                "year": year_val,
                "document_url": item_url,
                "_pdf_link": item.get("texto_integral"),
            }
            refs.append(ref)
        return refs

    async def _list_year_query(
        self, year: int, *, tipo: Any | None = None
    ) -> AsyncIterator[DocRef]:
        await self._ensure_subjects()
        url = self._format_year_url(year, tipo=tipo)
        first = (await self.http.request(url)).json()

        async def fetch_page(page: int) -> list[dict]:
            return (
                await self._get_docs_links(url, first)
                if page == 1
                else await self._get_docs_links(
                    self._format_year_url(year, page, tipo=tipo)
                )
            )

        total_pages = (first.get("pagination") or {}).get("total_pages") or 1
        async with aclosing(self.paginate(fetch_page, total_pages)) as refs:
            async for ref in refs:
                yield ref

    async def list_documents(self, year: int | None) -> AsyncIterator[DocRef]:
        if year is None:
            return
        async with aclosing(self._list_year_query(year)) as refs:
            async for ref in refs:
                yield ref

    async def _iter_year_refs(
        self, year: int | None, types: Sequence[str] | None
    ) -> AsyncIterator[DocRef]:
        if types is None:
            async with aclosing(self.list_documents(year)) as refs:
                async for ref in refs:
                    yield ref
            return
        if year is None:
            return
        wanted = {normalize_search_text(t) for t in types}
        wanted.discard("")
        if not wanted:
            return
        selected = [
            (name, value)
            for name, value in self.types.items()
            if normalize_search_text(name) in wanted
        ]
        if not selected:
            return
        for name, value in selected:
            try:
                async with aclosing(self._list_year_query(year, tipo=value)) as refs:
                    async for ref in refs:
                        yield ref
            except Exception as exc:
                error_ref: DocRef = {"year": year, "type": name}
                search_handler = _search_error_handler.get()
                if search_handler is not None:
                    await search_handler(error_ref, exc)
                else:
                    await self.error(error_ref, exc)

    async def search_refs(
        self,
        query: Query,
        *,
        strict_native: bool = False,
        on_error: Callable[[DocRef, Exception], Awaitable[None] | None] | None = None,
    ) -> AsyncIterator[DocRef]:
        """Native SAPL REST search without pre-fetching assuntonorma tables."""
        if strict_native and not self.capabilities.supports_query(query):
            raise UnsupportedQueryError(f"{self.name} does not support {query!r}")
        if query.limit == 0:
            return

        base_params: dict[str, Any] = {}
        if query.type is not None:
            matched = match_type_entry(self.types, query.type)
            if matched is None:
                return
            base_params["tipo"] = matched[1]
        if query.number is not None:
            q_head, _ = split_query_number(query.number)
            base_params["numero"] = q_head or query.number
        if query.text is not None:
            base_params["ementa"] = query.text

        has_post_filter = (
            query.text is not None
            or query.number is not None
            or query.situation is not None
        )
        if query.limit is None:
            page_size = self._page_size
        elif has_post_filter:
            page_size = min(self._page_size, max(20, query.limit))
        else:
            page_size = min(self._page_size, query.limit)

        target_years: list[int | None] = (
            [None]
            if query.years is None
            else ([query.years] if isinstance(query.years, int) else list(query.years))
        )

        yielded = 0
        for year in target_years:
            page = 1
            total_pages = 1
            while page <= total_pages:
                params = {
                    **base_params,
                    "page": page,
                    "page_size": page_size,
                }
                if year is not None:
                    params["ano"] = year
                url = f"{self.base_url}/api/norma/normajuridica/?{urlencode(params)}"
                try:
                    data = (await self.http.request(url)).json()
                    total_pages = (data.get("pagination") or {}).get("total_pages") or 1
                    refs = await self._get_docs_links(url, data)
                    for ref in refs:
                        ref["title"] = clean_title(ref["title"])
                except Exception as exc:
                    await self._report_search_error(
                        {"year": year, "document_url": url}, exc, on_error
                    )
                    break
                for ref in refs:
                    if not matches_query(ref, query):
                        continue
                    yield ref
                    yielded += 1
                    if query.limit is not None and yielded >= query.limit:
                        return
                page += 1

    async def fetch(self, ref: dict) -> Document:
        pdf_link = ref.get("_pdf_link") or ref.get("document_url")
        if not isinstance(pdf_link, str) or not pdf_link.strip():
            raise ValueError("SAPL API returned no texto_integral attachment")
        parsed_path = urlsplit(pdf_link.strip()).path
        if (
            not parsed_path
            or parsed_path == "/"
            or _SAPL_DETAIL_PATH_RE.search(parsed_path)
        ):
            raise ValueError("SAPL API returned no texto_integral attachment")

        errors: list[Exception] = []
        downloaded: tuple[str, str, bytes, str] | None = None
        for url in self._build_pdf_fetch_urls(pdf_link.strip()):
            try:
                markdown, raw, ext = await self.download(url)
                markdown = self._clean_sapl_pdf_markdown(
                    markdown, expected_title=ref["title"]
                )
                downloaded = (url, markdown, raw, ext)
                break
            except (_BlockedAddressError, ResponseTooLargeError):
                raise
            except (HttpError, ValueError) as exc:
                errors.append(exc)
        if downloaded is None:
            causes = "; ".join(f"{type(exc).__name__}: {exc}" for exc in errors)
            raise ValueError(f"No SAPL attachment variant succeeded: {causes}")

        url, markdown, raw, ext = downloaded
        cleaned_ref = {k: v for k, v in ref.items() if not k.startswith("_")}
        return Document(
            **{
                **cleaned_ref,
                "document_url": url,
                "text_markdown": markdown,
                "raw": raw,
                "raw_ext": ext,
            }
        )
