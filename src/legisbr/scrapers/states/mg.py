from __future__ import annotations

import csv
import html
import io
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import replace
from urllib.parse import quote, urlencode, urljoin

from bs4 import BeautifulSoup
from bs4.element import NavigableString, Tag

from legisbr.core.convert import valid_markdown, wrap_html
from legisbr.core.document import DocRef, Document, clean_title
from legisbr.core.query import (
    Query,
    SearchCapabilities,
    UnsupportedQueryError,
    match_type_entry,
    matches_query,
    normalize_number,
)
from legisbr.core.scraper import DEFAULT_VALID_SITUATION, BaseScraper

logger = logging.getLogger(__name__)

TYPES = [
    "Ato das Disposições Constitucionais Transitórias",
    "Constituição Estadual",
    "Decisão",
    "Decreto",
    "Decreto-Lei",
    "Deliberação",
    "Emenda Constitucional",
    "Instrução Normativa",
    "Lei",
    "Lei Complementar",
    "Lei Constitucional",
    "Lei Delegada",
    "Ordem de Serviço",
    "Portaria",
    "Resolução",
]
SITUATIONS = {
    DEFAULT_VALID_SITUATION: DEFAULT_VALID_SITUATION,
    "Revogada": "Revogada",
    "Declarada inconstitucional": "Declarada inconstitucional",
    "Tornada sem efeito": "Tornada sem efeito",
    "Efeitos cessados": "Efeitos cessados",
}
_PAGE_SIZE = 10
_COUNT_PATTERN = re.compile(
    "(\\d[\\d\\.,]*)\\s*artigo(?:s)?\\s*encontrado(?:s)?", re.IGNORECASE
)
_TYPE_CODE_MAP = {
    "ADT": "Ato das Disposições Constitucionais Transitórias",
    "CON": "Constituição Estadual",
    "DCJ": "Decisão",
    "DCS": "Decisão",
    "DNP": "Decisão",
    "DEC": "Decreto",
    "DNE": "Decreto",
    "DSN": "Decreto",
    "DEL": "Decreto-Lei",
    "DCE": "Deliberação",
    "DLB": "Deliberação",
    "EMC": "Emenda Constitucional",
    "IDG": "Instrução Normativa",
    "LEI": "Lei",
    "LCP": "Lei Complementar",
    "LDL": "Lei Delegada",
    "OSV": "Ordem de Serviço",
    "PRT": "Portaria",
    "PSN": "Portaria",
    "PTC": "Portaria",
    "RAL": "Resolução",
}
_CSV_DOWNLOAD_URL = (
    "https://dadosabertos.almg.gov.br/arquivo/legislacao-mineira/download?ano={year}"
)
_CSV_TITLE_PREFIX = {
    "ADT": "Ato das Disposições Constitucionais Transitórias",
    "CON": "Constituição Estadual",
    "DNE": "Decreto com Numeração Especial",
    "DSN": "Decreto sem Número",
    "EMC": "Emenda à Constituição",
}
_PT_LOWER_WORDS = frozenset({"de", "do", "da", "dos", "das", "e", "em", "a", "o"})
_BR_TAG_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_TYPE_NAME_TO_CODES: dict[str, list[str]] = {}
for _code, _type_name in _TYPE_CODE_MAP.items():
    _TYPE_NAME_TO_CODES.setdefault(_type_name, []).append(_code)
_TYPE_PATTERNS = [
    (
        re.compile("^ato das disposições constitucionais transitórias\\b", re.I),
        TYPES[0],
    ),
    (re.compile("^constituição\\b", re.I), TYPES[1]),
    (re.compile("^decisão\\b", re.I), TYPES[2]),
    (re.compile("^decreto(?: com numeração especial| sem número)?\\b", re.I), TYPES[3]),
    (re.compile("^decreto-lei\\b", re.I), TYPES[4]),
    (re.compile("^deliberação\\b", re.I), TYPES[5]),
    (re.compile("^emenda à constituição\\b", re.I), TYPES[6]),
    (re.compile("^instrução normativa\\b", re.I), TYPES[7]),
    (re.compile("^lei complementar\\b", re.I), TYPES[9]),
    (re.compile("^lei constitucional\\b", re.I), TYPES[10]),
    (re.compile("^lei delegada\\b", re.I), TYPES[11]),
    (re.compile("^lei\\b", re.I), TYPES[8]),
    (re.compile("^ordem de serviço\\b", re.I), TYPES[12]),
    (re.compile("^portaria\\b", re.I), TYPES[13]),
    (re.compile("^resolução\\b", re.I), TYPES[14]),
]
_TITLE_SITUATION_PATTERNS = [
    (re.compile("\\(revogada\\)$", re.I), "Revogada"),
    (
        re.compile("\\(declarada inconstitucional\\)$", re.I),
        "Declarada inconstitucional",
    ),
    (re.compile("\\(tornada sem efeito\\)$", re.I), "Tornada sem efeito"),
    (re.compile("\\(efeitos cessados\\)$", re.I), "Efeitos cessados"),
]
_PDF_OBSERVATION_PATTERN = re.compile(
    r"(?:obs(?:erva(?:c|ç)(?:a|ã)o)?:?\s*)?a\s+imagem\s+d[ao]s?\s+.+?est[aá]\s+dispon[ií]vel\s+em:?",
    re.IGNORECASE,
)
_UPDATE_FOOTER_RE = re.compile(
    r"Data\s+da\s+[uú]ltima\s+atualiza[çc][aã]o\s*:\s*\d{1,2}[º°o]?/\d{1,2}/\d{2,4}\.?",
    re.IGNORECASE,
)
_ASCII_DIVIDER_RE = re.compile(r"^[=\-_]{3,}$")
_SUBSTANTIVE_TEXT_PATTERN = re.compile(
    "\\b(art\\.\\s*\\d+[º°o]?|decreta|resolve(?:m)?|delibera(?:m)?|decide(?:m)?|promulgo|promulga|sanciona|cap[ií]tulo|par[aá]grafo|belo horizonte|pal[aá]cio da inconfid[eê]ncia)\\b",
    re.IGNORECASE,
)
_ALMG_SHARE_URL_PATTERN = re.compile(
    r"""https?://www\.alm[ag]\.gov\.br/[^\s"'<>()]*(?:utm[ _]*source|utm_medium|utm_campaign|BtnCompartilhar|Compartilhar|WhatsApp)[^\s"'<>()]*""",
    re.IGNORECASE,
)
_TIMESTAMPED_SHARE_LINK_PATTERN = re.compile(
    "(\\(\\s*trecho\\s+a\\s+partir\\s+de\\s+\\d{1,2}:\\d{2}:\\d{2}s?)\\s*https?://.*?(\\)\\s*:?)",
    re.IGNORECASE | re.DOTALL,
)
_MAIN_OPEN_RE = re.compile(r"<main\b", re.IGNORECASE)
_MAIN_CLOSE_RE = re.compile(r"</main\s*>", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"[ \t\r\n\f]+")


def _slice_main_html(html: str) -> str:
    """Return the ``<main>...</main>`` slice when present, else *html*."""
    start = _MAIN_OPEN_RE.search(html)
    if start is None:
        return html
    end = _MAIN_CLOSE_RE.search(html, start.end())
    if end is None:
        return html
    return html[start.start() : end.end()]


class MGAlmgScraper(BaseScraper):
    """Webscraper for Minas Gerais state legislation website (https://www.almg.gov.br)

    Year start (earliest on source): 1831

    Example search request: https://www.almg.gov.br/atividade-parlamentar/leis/legislacao-mineira?pagina=2&aba=pesquisa&q=&ano=1989&dataFim=&num=&ordem=0&pesquisou=true&dataInicio=
    """

    types = TYPES
    situations = SITUATIONS
    name = "MINAS_GERAIS"
    base_url = "https://www.almg.gov.br"
    capabilities = SearchCapabilities(
        native_year=True,
        native_type=True,
        native_number=True,
        native_text=True,
    )

    @staticmethod
    def _clean_text(value: str) -> str:
        return re.sub("\\s+", " ", value.replace("\xa0", " ")).strip()

    def _index_labels(self, soup: BeautifulSoup) -> dict[str, Tag]:
        """Build a first-seen normalized-text index over all ``<span>`` tags."""
        index: dict[str, Tag] = {}
        for tag in soup.find_all("span"):
            key = self._clean_text(tag.get_text(" ", strip=True))
            if key and key not in index:
                index[key] = tag
        return index

    def _lookup_label(self, labels_index: dict[str, Tag], *labels: str) -> Tag | None:
        for label in labels:
            tag = labels_index.get(self._clean_text(label))
            if tag is not None:
                return tag
        return None

    def _find_label(self, soup: BeautifulSoup, *labels: str) -> Tag | None:
        wanted = {self._clean_text(label) for label in labels}
        for tag in soup.find_all("span"):
            if self._clean_text(tag.get_text(" ", strip=True)) in wanted:
                return tag
        return None

    def _build_search_url(
        self,
        year: int | None,
        page: int = 1,
        *,
        number: str = "",
        text: str = "",
        norm_type_code: str = "",
    ) -> str:
        """Build ALMG search URL from arguments."""
        params = {
            "pagina": str(page),
            "aba": "pesquisa",
            "q": text,
            "ano": "" if year is None else str(year),
            "dataFim": "",
            "num": number,
            "ordem": "0",
            "pesquisou": "true",
            "dataInicio": "",
        }
        if norm_type_code:
            params["tipo"] = norm_type_code
        return f"{self.base_url}/atividade-parlamentar/leis/legislacao-mineira?{urlencode(params)}"

    def _normalize_type(self, title: str, html_link: str = "") -> str:
        clean_title = self._clean_text(title)
        code_match = re.search("/legislacao-mineira/(?:texto/)?([A-Z]{3})/", html_link)
        if code_match:
            canonical_type = _TYPE_CODE_MAP.get(code_match.group(1))
            if canonical_type:
                return canonical_type
        for pattern, canonical_type in _TYPE_PATTERNS:
            if pattern.match(clean_title):
                return canonical_type
        prefix_match = re.match(
            "(.+?)(?:\\s+(?:n[º°o]|n\\.|número)\\s*\\d|\\s+\\d)",
            clean_title,
            re.IGNORECASE,
        )
        if prefix_match:
            return prefix_match.group(1).strip()
        logger.warning(
            f"Could not normalize Minas Gerais norm type from title='{title}' link='{html_link}'"
        )
        return "Unknown"

    def _extract_total_pages(self, soup: BeautifulSoup) -> int:
        """Extract total result pages from listing page count or pagination links."""
        count_node = soup.find(
            string=re.compile("artigo(?:s)?\\s*encontrado(?:s)?", re.IGNORECASE)
        )
        if count_node:
            match = _COUNT_PATTERN.search(self._clean_text(str(count_node)))
            if match:
                count = int(re.sub("\\D", "", match.group(1)))
                if count == 0:
                    return 0
                return (count + _PAGE_SIZE - 1) // _PAGE_SIZE
        page_numbers = []
        for anchor in soup.select(".pagination a"):
            label = self._clean_text(anchor.get_text(" ", strip=True))
            if label.isdigit():
                page_numbers.append(int(label))
        if page_numbers:
            return max(page_numbers)
        return 1 if soup.find_all("article") else 0

    async def _get_docs_links(
        self, url: str, soup: BeautifulSoup | None = None
    ) -> list[dict]:
        """Get documents from a year listing page."""
        listing_soup = soup or (await self.http.request(url)).soup()
        if not listing_soup:
            return []
        docs = []
        for item in listing_soup.find_all("article"):
            link = item.find("a", href=True)
            if not link:
                continue
            title = self._clean_text(link.get_text(" ", strip=True))
            full_text = self._clean_text(item.get_text(" ", strip=True))
            summary = full_text.removeprefix(title).strip()
            href = str(link.get("href", ""))
            docs.append(
                {
                    "title": title,
                    "summary": summary,
                    "_html_link": href,
                    "type": self._normalize_type(title, href),
                }
            )
        return docs

    def _extract_labeled_text(self, label_node: Tag | None) -> str:
        if label_node is None:
            return ""
        parts: list[str] = []
        for sibling in label_node.next_siblings:
            if isinstance(sibling, Tag):
                if sibling.name == "span":
                    break
                if sibling.name == "hr" and parts:
                    break
                text = sibling.get_text(" ", strip=True)
            elif isinstance(sibling, NavigableString):
                text = str(sibling).strip()
            else:
                continue
            clean_text = self._clean_text(text)
            if clean_text:
                parts.append(clean_text)
        return self._clean_text(" ".join(parts))

    def _extract_origin_text(
        self, soup: BeautifulSoup, *, labels: dict[str, Tag] | None = None
    ) -> str:
        origin_label = (
            self._lookup_label(labels, "Origem", "Origens")
            if labels is not None
            else self._find_label(soup, "Origem", "Origens")
        )
        if origin_label is None:
            return ""
        parent = origin_label.parent if isinstance(origin_label.parent, Tag) else None
        if parent is not None:
            hidden_titles = [
                self._clean_text(h2.get_text(" ", strip=True))
                for h2 in parent.find_all("h2", class_="d-none")
                if self._clean_text(h2.get_text(" ", strip=True))
            ]
            if hidden_titles:
                return ", ".join(hidden_titles)
        return self._extract_labeled_text(origin_label)

    def _get_text_links(self, soup: BeautifulSoup) -> list[str]:
        links: list[str] = []
        seen: set[str] = set()
        for label in ("Texto atualizado", "Texto original"):
            for anchor in soup.find_all("a", href=True):
                if self._clean_text(anchor.get_text(" ", strip=True)) == label:
                    href = str(anchor.get("href", ""))
                    if href and href not in seen:
                        links.append(href)
                        seen.add(href)
        for label in ("Texto atualizado", "Texto original"):
            for elem in soup.find_all(
                string=re.compile(re.escape(label), re.IGNORECASE)
            ):
                parent = elem.parent
                if not isinstance(parent, Tag):
                    continue
                if parent.name == "a" and parent.get("href"):
                    href = str(parent.get("href", ""))
                    if href and href not in seen:
                        links.append(href)
                        seen.add(href)
                    continue
                a_tag = parent.find("a", href=True)
                if a_tag:
                    href = str(a_tag.get("href", ""))
                    if href and href not in seen:
                        links.append(href)
                        seen.add(href)
        return links

    @staticmethod
    def _normalize_situation_value(situation: str) -> str:
        normalized = re.sub("\\s+", " ", situation).strip().casefold()
        if not normalized:
            return DEFAULT_VALID_SITUATION
        return {
            DEFAULT_VALID_SITUATION.casefold(): DEFAULT_VALID_SITUATION,
            "vigente": DEFAULT_VALID_SITUATION,
            "revogada": "Revogada",
            "declarada inconstitucional": "Declarada inconstitucional",
            "inconstitucional": "Declarada inconstitucional",
            "tornada sem efeito": "Tornada sem efeito",
            "efeitos cessados": "Efeitos cessados",
        }.get(normalized, situation.strip())

    @classmethod
    def _strip_html_tags(cls, value: str) -> str:
        if not value:
            return ""
        text = _BR_TAG_RE.sub(" ", value)
        text = _HTML_TAG_RE.sub("", text)
        return cls._clean_text(html.unescape(text))

    @classmethod
    def _format_origin(cls, origin: str) -> str:
        cleaned = cls._clean_text(origin)
        if not cleaned or not cleaned.isupper():
            return cleaned
        words = cleaned.split()
        formatted = [
            word.lower()
            if idx > 0 and word.lower() in _PT_LOWER_WORDS
            else word.title()
            for idx, word in enumerate(words)
        ]
        return " ".join(formatted)

    @staticmethod
    def _format_csv_date(raw_date: str) -> str:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw_date):
            y, m, d = raw_date.split("-")
            return f"{d}/{m}/{y}"
        if re.fullmatch(r"\d{8}", raw_date):
            return f"{raw_date[6:8]}/{raw_date[4:6]}/{raw_date[0:4]}"
        return raw_date

    def _build_text_url(
        self, tipo: str, numero: str, ano: str, complemento: str, variant: str
    ) -> str:
        encoded_tipo = quote(tipo, safe="")
        encoded_num = quote(numero, safe="")
        encoded_ano = quote(ano, safe="")
        if complemento:
            encoded_comp = quote(complemento, safe="")
            return (
                f"{self.base_url}/legislacao-mineira/texto/"
                f"{encoded_tipo}/{encoded_num}/{encoded_ano}/{encoded_comp}/{variant}"
            )
        return (
            f"{self.base_url}/legislacao-mineira/texto/"
            f"{encoded_tipo}/{encoded_num}/{encoded_ano}/{variant}"
        )

    def _format_csv_title(
        self,
        tipo_code: str,
        norm_type: str,
        numero: str,
        complemento: str,
        ano: str,
        raw_date: str,
        situation: str,
    ) -> str:
        prefix = _CSV_TITLE_PREFIX.get(tipo_code, norm_type)
        fmt_num = ""
        if numero and numero != "0":
            fmt_num = (
                f"{int(numero):,}".replace(",", ".") if numero.isdigit() else numero
            )
        if complemento:
            fmt_num = f"{fmt_num}-{complemento}" if fmt_num else complemento
        fmt_date = self._format_csv_date(raw_date)
        if fmt_num and fmt_date:
            title = f"{prefix} nº {fmt_num}, de {fmt_date}"
        elif fmt_num:
            title = f"{prefix} nº {fmt_num}, de {ano}"
        elif fmt_date:
            title = f"{prefix}, de {fmt_date}"
        else:
            title = f"{prefix}, de {ano}"
        if situation and situation != DEFAULT_VALID_SITUATION:
            title = f"{title} ({situation})"
        return title

    def _parse_csv_row(
        self, row: dict[str, str | None], default_year: int
    ) -> dict | None:
        link_atualizado = self._clean_text(row.get("LinkTextoAtualizado") or "")
        link_original = self._clean_text(row.get("LinkTextoOriginal") or "")
        if not link_atualizado and not link_original:
            return None
        tipo_code = self._clean_text(row.get("Tipo") or "").upper()
        numero = self._clean_text(row.get("Numero") or "")
        ano_str = self._clean_text(row.get("Ano") or "") or str(default_year)
        complemento = self._clean_text(row.get("Complemento") or "")
        if not tipo_code:
            return None
        variant = "atualizado" if link_atualizado else "original"
        text_url = self._build_text_url(
            tipo_code, numero, ano_str, complemento, variant
        )
        norm_type = _TYPE_CODE_MAP.get(tipo_code) or self._normalize_type(
            tipo_code, text_url
        )
        situation = self._normalize_situation_value(row.get("Situacao") or "")
        raw_date = self._clean_text(row.get("DataLegislacao") or "")
        title = self._format_csv_title(
            tipo_code, norm_type, numero, complemento, ano_str, raw_date, situation
        )
        ref: dict[str, object] = {
            "year": int(ano_str) if ano_str.isdigit() else default_year,
            "type": norm_type,
            "title": title,
            "summary": self._clean_text(row.get("Ementa") or ""),
            "situation": situation,
            "origin": self._format_origin(row.get("Origem") or ""),
            "publication": self._strip_html_tags(row.get("Fonte") or ""),
            "tags": self._clean_text(row.get("Resumo") or ""),
            "subject": self._clean_text(row.get("AssuntoGeral") or ""),
            "indexation": self._clean_text(row.get("Indexacao") or ""),
            "date": raw_date,
            "document_url": text_url,
            "_direct_text_url": text_url,
            "_from_csv": True,
        }
        if link_atualizado and link_original:
            ref["_fallback_text_url"] = self._build_text_url(
                tipo_code, numero, ano_str, complemento, "original"
            )
        return ref

    def _infer_title_situation(self, title: str) -> str:
        clean_title_text = self._clean_text(title)
        for pattern, canonical_situation in _TITLE_SITUATION_PATTERNS:
            if pattern.search(clean_title_text):
                return canonical_situation
        return DEFAULT_VALID_SITUATION

    def _infer_situation(
        self, title: str, soup: BeautifulSoup, *, labels: dict[str, Tag] | None = None
    ) -> str:
        label = (
            self._lookup_label(labels, "Situação")
            if labels is not None
            else self._find_label(soup, "Situação")
        )
        situation = self._extract_labeled_text(label)
        if situation:
            return self._normalize_situation_value(self._clean_text(situation))
        return self._infer_title_situation(title)

    def _is_pdf_observation_block(self, text: str) -> bool:
        return bool(_PDF_OBSERVATION_PATTERN.search(self._clean_text(text)))

    def _is_annex_stub(self, text: str) -> bool:
        normalized = self._clean_text(text.strip(' "“”'))
        if not normalized or len(normalized) > 180:
            return False
        if normalized.casefold().startswith("(a que se refere"):
            return True
        return bool(re.fullmatch("anexo(?:\\s+[ivxlcdm]+)?", normalized, re.IGNORECASE))

    def _strip_trailing_annex_stubs(self, text_norm_span: Tag) -> None:
        container = text_norm_span
        direct_children = [
            child for child in text_norm_span.children if isinstance(child, Tag)
        ]
        if len(direct_children) == 1 and direct_children[0].name == "div":
            container = direct_children[0]
        while True:
            blocks = [
                child
                for child in container.children
                if isinstance(child, Tag)
                and self._clean_text(child.get_text(" ", strip=True))
            ]
            if not blocks:
                return
            last_block = blocks[-1]
            if not self._is_annex_stub(last_block.get_text(" ", strip=True)):
                return
            last_block.decompose()

    def _prepare_text_norma_html(
        self, text_norm_span: Tag, document_page_url: str
    ) -> tuple[str, str, list[str]]:
        # Detach from any outer page tree so find_parent() never escapes textNorma.
        clean_span = text_norm_span.extract()
        pdf_links: list[str] = []
        for anchor in list(clean_span.find_all("a", href=True)):
            if anchor.decomposed:
                continue
            href = str(anchor.get("href", ""))
            if "mediaserver" not in href:
                continue
            pdf_links.append(urljoin(document_page_url, href))
            block = anchor.find_parent(["p", "div", "li"])
            anchor_host = block if block is not None else anchor
            prev_block = anchor_host.find_previous_sibling(["p", "div", "li"])
            if prev_block is not None and self._is_pdf_observation_block(
                prev_block.get_text(" ", strip=True)
            ):
                prev_block.decompose()
            block_text = (
                block.get_text(" ", strip=True)
                if block
                else anchor.get_text(" ", strip=True)
            )
            if block is not None and self._is_pdf_observation_block(block_text):
                block.decompose()
            else:
                anchor.decompose()
                if block is not None and not re.sub(
                    r"[\s.:;,-]+", "", block.get_text(" ", strip=True)
                ):
                    block.decompose()
        for footer_block in list(clean_span.find_all(["p", "div"])):
            if footer_block.decomposed:
                continue
            if footer_block.find(["p", "div"]):
                continue
            block_text = self._clean_text(footer_block.get_text(" ", strip=True))
            if not block_text or not _UPDATE_FOOTER_RE.search(block_text):
                continue
            prev_block = footer_block.find_previous_sibling(["p", "div"])
            if prev_block is not None and _ASCII_DIVIDER_RE.fullmatch(
                self._clean_text(prev_block.get_text(" ", strip=True))
            ):
                prev_block.decompose()
            remainder = _UPDATE_FOOTER_RE.sub("", block_text).strip(" .")
            if not remainder:
                footer_block.decompose()
        self._strip_trailing_annex_stubs(clean_span)
        # ALMG's page script collapses textNorma whitespace; without that, html-to-markdown
        # glues words split across <p>s in rowspan tables ("doParaíso").
        html_string = _WHITESPACE_RE.sub(" ", str(clean_span))
        html_string = _UPDATE_FOOTER_RE.sub("", html_string)
        html_string = self._strip_malformed_share_links(html_string)
        plain_text = self._clean_text(clean_span.get_text(" ", strip=True))
        return (html_string, plain_text, pdf_links)

    def _strip_malformed_share_links(self, html_string: str) -> str:
        html_string = _TIMESTAMPED_SHARE_LINK_PATTERN.sub("\\1\\2", html_string)
        html_string = _ALMG_SHARE_URL_PATTERN.sub("", html_string)
        return re.sub("\\s+\\)", ")", html_string)

    def _has_substantive_html_text(self, text: str) -> bool:
        clean_text = self._clean_text(text)
        if not clean_text:
            return False
        if _SUBSTANTIVE_TEXT_PATTERN.search(clean_text):
            return True
        return len(clean_text) >= 350

    async def _resolve_mg_text_page(
        self, text_links: list[str]
    ) -> tuple[str, Tag | None, bytes | None, str]:
        "Iterate candidate text-page URLs and return the first with textNorma."
        last_error = "Failed to fetch document text page"
        for text_link in text_links:
            candidate_url = urljoin(self.base_url, text_link)
            if candidate_url.rstrip("/") == self.base_url.rstrip("/"):
                last_error = (
                    "Document link resolves to base URL (no document text available)"
                )
                continue
            span, page_raw, error = await self._try_fetch_text_norma(candidate_url)
            if span is not None:
                return (candidate_url, span, page_raw, "")
            if error:
                last_error = error
        return ("", None, None, last_error)

    async def _convert_mg_content(
        self,
        text_norm_span: Tag,
        document_page_url: str,
        page_raw: bytes | None,
        title: str,
        data: dict,
        year: int,
    ) -> Document | None:
        "Convert a textNorma span to a Document (HTML or PDF path)."
        html_string, plain_text, pdf_links = self._prepare_text_norma_html(
            text_norm_span, document_page_url
        )
        if pdf_links and (not self._has_substantive_html_text(plain_text)):
            pdf_link = pdf_links[0]
            logger.info(
                f"Document {title} is an image PDF, extracting text from image. URL: {document_page_url}"
            )
            text_markdown, raw, content_ext = await self.download(pdf_link)
            valid, reason = valid_markdown(text_markdown)
            if not valid:
                raise ValueError(f"Invalid PDF markdown: {reason}")
            return Document(
                **data,
                year=year,
                text_markdown=text_markdown,
                document_url=pdf_link,
                raw=raw,
                raw_ext=content_ext or ".pdf",
            )
        html_string = wrap_html(html_string)
        text_markdown = await self.markdown(
            html=html_string, base_url=document_page_url
        )
        valid, reason = valid_markdown(text_markdown)
        if not valid:
            raise ValueError(f"Invalid markdown: {reason}")
        return Document(
            **data,
            year=year,
            text_markdown=text_markdown,
            document_url=document_page_url,
            raw=page_raw,
            raw_ext=".html",
        )

    async def fetch(self, doc_info: dict) -> Document | None:
        """Get document data from a listing entry."""
        doc_info = dict(doc_info)
        raw_doc_url = str(doc_info.get("document_url") or "")
        if (
            doc_info.get("_from_csv")
            or doc_info.get("_direct_text_url")
            or "/legislacao-mineira/texto/" in raw_doc_url
        ):
            direct_url = str(doc_info.get("_direct_text_url") or raw_doc_url)
            if not direct_url:
                raise ValueError("Missing Minas Gerais document link")
            text_links = [direct_url]
            fallback_url = str(doc_info.get("_fallback_text_url") or "")
            if fallback_url and fallback_url != direct_url:
                text_links.append(fallback_url)
            title = doc_info.get("title", "Unknown")
            doc_type = doc_info.get("type") or self._normalize_type(title, direct_url)
            data = {
                "title": title,
                "summary": doc_info.get("summary", ""),
                "type": doc_type,
                "origin": doc_info.get("origin", ""),
                "situation": (
                    self._normalize_situation_value(str(doc_info["situation"]))
                    if doc_info.get("situation")
                    else self._infer_title_situation(title)
                ),
                "publication": doc_info.get("publication", ""),
                "tags": doc_info.get("tags", ""),
                "subject": doc_info.get("subject", ""),
                "indexation": doc_info.get("indexation", ""),
                "date": doc_info.get("date", ""),
            }
            (
                document_page_url,
                text_norm_span,
                page_raw,
                error,
            ) = await self._resolve_mg_text_page(text_links)
            if text_norm_span is None:
                raise ValueError(error or "Failed to fetch document text page")
            return await self._convert_mg_content(
                text_norm_span,
                document_page_url,
                page_raw,
                title,
                data,
                doc_info.get("year", 0),
            )
        detail_link = doc_info.get("_html_link") or doc_info.get("document_url", "")
        if not detail_link:
            raise ValueError("Missing Minas Gerais document link")
        title = doc_info.get("title", "Unknown")
        detail_url = urljoin(self.base_url, detail_link)
        detail_response = await self.http.request(detail_url)
        soup_data = BeautifulSoup(_slice_main_html(detail_response.text), "lxml")
        if not soup_data:
            raise ValueError("Failed to fetch document page (soup is None)")
        text_links = self._get_text_links(soup_data)
        if not text_links:
            raise ValueError("No text link found (Texto atualizado/original)")
        doc_type = doc_info.get("type") or self._normalize_type(title, detail_link)
        labels = self._index_labels(soup_data)
        data = {
            "title": title,
            "summary": doc_info.get("summary", ""),
            "type": doc_type,
            "origin": self._extract_origin_text(soup_data, labels=labels),
            "situation": self._infer_situation(title, soup_data, labels=labels),
            "publication": self._extract_labeled_text(
                self._lookup_label(labels, "Fonte")
            ),
            "tags": self._extract_labeled_text(self._lookup_label(labels, "Resumo")),
            "subject": self._extract_labeled_text(
                self._lookup_label(labels, "Assunto Geral")
            ),
        }
        (
            document_page_url,
            text_norm_span,
            page_raw,
            error,
        ) = await self._resolve_mg_text_page(text_links)
        if text_norm_span is None:
            raise ValueError(error or "Failed to fetch document text page")
        return await self._convert_mg_content(
            text_norm_span,
            document_page_url,
            page_raw,
            title,
            data,
            doc_info.get("year", 0),
        )

    @staticmethod
    def _has_valid_empty_listing(soup: BeautifulSoup) -> bool:
        """Return True when a 0-page ALMG HTML response contains a valid empty marker."""
        if (
            soup.find(
                string=re.compile(r"artigo(?:s)?\s*encontrado(?:s)?", re.IGNORECASE)
            )
            is not None
        ):
            return True
        return bool(
            re.search(
                r"nenhum\s+(?:artigo|resultado|registro|documento)\s+encontrado",
                soup.get_text(" ", strip=True),
                re.IGNORECASE,
            )
        )

    async def _list_documents_html(
        self, year: int, *, csv_error: Exception | None = None
    ) -> AsyncIterator[dict]:
        """Paginated HTML fallback when the Dados Abertos CSV endpoint is unavailable or empty."""
        url = self._build_search_url(year, 1)
        soup = (await self.http.request(url)).soup()
        total_pages = self._extract_total_pages(soup)
        if total_pages == 0 and not self._has_valid_empty_listing(soup):
            if csv_error is not None:
                raise csv_error
            raise ValueError(f"Malformed ALMG listing page: {url}")

        async def fetch_page(page: int) -> list[dict]:
            return (
                await self._get_docs_links(url, soup=soup)
                if page == 1
                else await self._get_docs_links(self._build_search_url(year, page))
            )

        async with aclosing(self.paginate(fetch_page, total_pages)) as refs:
            async for ref in refs:
                yield {
                    "year": year,
                    "situation": self._infer_title_situation(ref.get("title", "")),
                    **ref,
                    "title": clean_title(ref["title"]),
                    "document_url": urljoin(self.base_url, ref["_html_link"]),
                }

    async def list_documents(self, year: int) -> AsyncIterator[dict]:
        url = _CSV_DOWNLOAD_URL.format(year=year)
        csv_error: Exception | None = None
        yielded_csv = 0
        fallback_reason = ""
        try:
            response = await self.http.request(url, ok_statuses=(404,))
            if response.status == 404:
                fallback_reason = "HTTP 404"
            else:
                csv_text = response.text.lstrip("\ufeff")
                if not csv_text.strip():
                    fallback_reason = "empty response"
                else:
                    reader = csv.DictReader(io.StringIO(csv_text))
                    fieldnames = set(reader.fieldnames or ())
                    if not {"Tipo", "Numero", "Ano"}.issubset(fieldnames):
                        raise ValueError(f"Malformed ALMG CSV for year {year}")
                    for row in reader:
                        ref = self._parse_csv_row(row, year)
                        if ref is not None:
                            yielded_csv += 1
                            yield ref
                    if yielded_csv == 0:
                        fallback_reason = "0 rows"
        except Exception as exc:
            if yielded_csv > 0:
                raise
            csv_error = exc
            fallback_reason = str(exc) or type(exc).__name__

        if yielded_csv > 0:
            return

        logger.warning(
            "MINAS_GERAIS: Dados Abertos CSV unavailable for year=%s (%s); "
            "falling back to HTML listing",
            year,
            fallback_reason or "0 rows",
        )
        async with aclosing(
            self._list_documents_html(year, csv_error=csv_error)
        ) as refs:
            async for ref in refs:
                yield ref

    @staticmethod
    def _infer_year(ref: dict) -> int:
        url_text = str(ref.get("_html_link") or ref.get("document_url") or "")
        url_match = re.search(
            r"/legislacao-mineira/(?:texto/)?[A-Z]{3}/[^/]+/((?:18|19|20)\d{2})\b",
            url_text,
        )
        if url_match:
            return int(url_match.group(1))
        for text in (ref.get("title", ""), url_text):
            matches = re.findall(r"\b((?:18|19|20)\d{2})\b", str(text))
            if matches:
                return int(matches[-1])
        return 0

    async def search_refs(
        self,
        query: Query,
        *,
        strict_native: bool = False,
        on_error: Callable[[DocRef, Exception], Awaitable[None] | None] | None = None,
    ) -> AsyncIterator[DocRef]:
        """Targeted ALMG search using native ``num``, ``q``, ``ano``, and ``tipo`` filters."""
        if strict_native and not self.capabilities.supports_query(query):
            raise UnsupportedQueryError(f"{self.name} does not support {query!r}")
        if query.limit == 0:
            return

        # ALMG's `q=` parameter searches full norm bodies natively; trust native
        # text matching instead of dropping hits whose short ementa omits the term.
        filter_query = replace(query, text=None)
        type_codes: list[str] = [""]
        if query.type is not None:
            matched = match_type_entry(TYPES, query.type)
            if matched is None:
                return
            canonical_type = matched[0]
            filter_query = replace(filter_query, type=canonical_type)
            type_codes = _TYPE_NAME_TO_CODES.get(canonical_type) or [""]

        query_number = ""
        if query.number:
            head = query.number.partition("/")[0]
            query_number = normalize_number(head) or query.number
        target_years: list[int | None] = (
            [None]
            if query.years is None
            else ([query.years] if isinstance(query.years, int) else list(query.years))
        )

        yielded = 0
        seen_urls: set[str] = set()
        for year in target_years:
            for norm_type_code in type_codes:
                url = self._build_search_url(
                    year,
                    1,
                    number=query_number,
                    text=query.text or "",
                    norm_type_code=norm_type_code,
                )
                try:
                    first_soup = (await self.http.request(url)).soup()
                    total_pages = self._extract_total_pages(first_soup)
                    if total_pages == 0 and not self._has_valid_empty_listing(
                        first_soup
                    ):
                        raise ValueError(f"Malformed ALMG search page: {url}")
                except Exception as exc:
                    await self._report_search_error(
                        {"year": year, "document_url": url}, exc, on_error
                    )
                    continue

                for page in range(1, total_pages + 1):
                    page_url = (
                        url
                        if page == 1
                        else self._build_search_url(
                            year,
                            page,
                            number=query_number,
                            text=query.text or "",
                            norm_type_code=norm_type_code,
                        )
                    )
                    try:
                        items = await self._get_docs_links(
                            page_url, soup=first_soup if page == 1 else None
                        )
                    except Exception as exc:
                        await self._report_search_error(
                            {"year": year, "document_url": page_url}, exc, on_error
                        )
                        continue
                    for raw in items:
                        doc_url = urljoin(self.base_url, raw["_html_link"])
                        if doc_url in seen_urls:
                            continue
                        ref: DocRef = {
                            "year": year if year is not None else self._infer_year(raw),
                            "situation": self._infer_title_situation(
                                raw.get("title", "")
                            ),
                            **raw,
                            "title": clean_title(raw["title"]),
                            "document_url": doc_url,
                        }
                        if not matches_query(ref, filter_query):
                            continue
                        seen_urls.add(doc_url)
                        yield ref
                        yielded += 1
                        if query.limit is not None and yielded >= query.limit:
                            return

    async def _try_fetch_text_norma(
        self, url: str
    ) -> tuple[Tag | None, bytes | None, str]:
        response = await self.http.request(url, ok_statuses=(404,))
        if response.status == 404:
            return (None, None, f"HTTP 404 for {url}")
        span = BeautifulSoup(_slice_main_html(response.text), "lxml").find(
            "span", class_="textNorma"
        )
        if span is not None:
            return (span.extract(), response.content, "")
        return (None, None, "Could not find span.textNorma in document page")
