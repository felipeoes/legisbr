from __future__ import annotations

import asyncio
import base64
import copy
import re
import unicodedata
import urllib.parse
from collections.abc import AsyncIterator, Callable
from typing import Any

from bs4 import BeautifulSoup, Tag

from legisbr.core.convert import (
    clean_norm_soup,
    strip_html_chrome,
    valid_markdown,
    wrap_html,
)
from legisbr.core.document import Document
from legisbr.core.query import SearchCapabilities
from legisbr.core.scraper import DEFAULT_VALID_SITUATION, BaseScraper

TYPES = {
    "Constituição Estadual": "Constituição Estadual",
    # ALERJ's DecretoInt / DecretoAnoInt views list legislative decrees ("Texto do Decreto Legislativo").
    "Decreto Legislativo": {
        "view_name": "DecretoInt",
        "ano_view": "DecretoAnoInt",
        "int_view_unid": "1103082e25d77b2203256500004ddfd5",
        "page_id": 50,
    },
    "Emenda Constitucional": {
        "view_name": "EmendaInt",
        "ano_view": "EmendaAnoInt",
        "int_view_unid": "c1eb7d14b66cd425032565000049f541",
        "page_id": 51,
    },
    "Lei Complementar": {
        "view_name": "LeiCompInt",
        "ano_view": "LeiCompAnoInt",
        "int_view_unid": "a99e317a9cfec383032568620071f5d2",
        "page_id": 52,
    },
    "Lei Ordinária": {
        "view_name": "LeiOrdInt",
        "ano_view": "LeiOrdAnoInt",
        "int_view_unid": "c8aa0900025feef6032564ec0060dfff",
        "page_id": 53,
    },
    "Resolução": {
        "view_name": "ResolucaoInt",
        "ano_view": "ResolucaoAnoInt",
        "int_view_unid": "803720d56d09c0e70325663200757b59",
        "page_id": 54,
    },
}
SITUATIONS = {}


class RJAlerjScraper(BaseScraper):
    """Webscraper for ALERJ (Assembleia Legislativa do Rio de Janeiro) website (https://www.alerj.rj.gov.br/)

    Year start (earliest on source): 1891

    Example search request: http://alerjln1.alerj.rj.gov.br/contlei.nsf/DecretoAnoInt?OpenForm&Start=1&Count=1000

    Uses ALERJ's ``*AnoInt`` year-categorized Lotus Domino views for O(1) per-year
    lookups while canonicalizing emitted ``document_url`` values to each type's
    ``*Int`` view UNID so existing archives resume cleanly without duplicates.
    """

    types = TYPES
    situations = SITUATIONS
    name = "RIO_DE_JANEIRO"
    yearless = False
    parallel_types = True
    base_url = "http://alerjln1.alerj.rj.gov.br/contlei.nsf"
    capabilities = SearchCapabilities(native_year=True, native_type=True)

    _EXPAND_POS_RE = re.compile(r"(?:^|[?&])Expand=([\d.]+)", re.IGNORECASE)
    _ALT_YEAR_RE = re.compile(r"\b(\d{1,4})\b")

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.params = {"OpenForm": "", "Start": 1, "Count": 1000}
        self.lotus_base_url = "https://www3.alerj.rj.gov.br/lotus_notes/default.asp"
        self._year_pos_cache: dict[str, dict[int, list[str]]] = {}
        self._year_map_locks: dict[str, asyncio.Lock] = {}

    async def setup(self) -> None:
        """Reset lazy year-category index cache (zero HTTP requests)."""
        self._year_pos_cache = {}

    def _get_year_map_lock(self, norm_type: str) -> asyncio.Lock:
        lock = self._year_map_locks.get(norm_type)
        if lock is None:
            lock = asyncio.Lock()
            self._year_map_locks[norm_type] = lock
        return lock

    def _format_search_url(self, norm_type_id: dict[str, Any], start: int = 1) -> str:
        """Format url for search request."""
        inner_path = f"/contlei.nsf/{norm_type_id['view_name']}?OpenForm&Count={self.params['Count']}&Start={start}"
        encoded_path = base64.b64encode(inner_path.encode("utf-8")).decode("ascii")
        params = {"id": norm_type_id["page_id"], "url": encoded_path}
        return f"{self.lotus_base_url}?{urllib.parse.urlencode(params)}"

    def _format_ano_index_url(self, spec: dict[str, Any], start: int = 1) -> str:
        """Format URL for a collapsed ``*AnoInt`` year-category index."""
        ano_view = spec.get("ano_view", spec["view_name"])
        index_count = max(1000, int(self.params["Count"]))
        inner_path = (
            f"/contlei.nsf/{ano_view}?OpenForm&Count={index_count}&Start={start}"
        )
        return self._build_wrapped_data_role_url(spec["page_id"], inner_path)

    def _format_ano_expand_url(
        self, spec: dict[str, Any], pos: str, start_offset: int = 1
    ) -> str:
        """Format URL for an expanded ``*AnoInt`` year category page."""
        ano_view = spec.get("ano_view", spec["view_name"])
        inner_path = (
            f"/contlei.nsf/{ano_view}?OpenForm"
            f"&Start={pos}.{start_offset}&Count={self.params['Count']}&Expand={pos}"
        )
        return self._build_wrapped_data_role_url(spec["page_id"], inner_path)

    def _build_wrapped_data_role_url(self, page_id: int, data_role: str) -> str:
        encoded_path = base64.b64encode(data_role.encode("utf-8")).decode("ascii")
        params = {"id": page_id, "url": encoded_path}
        return f"{self.lotus_base_url}?{urllib.parse.urlencode(params)}"

    @staticmethod
    def _parse_category_year(label: str) -> int | None:
        """Parse a Domino ``*AnoInt`` category label into a 4-digit year.

        Handles standard 4-digit years (including pre-1970 years like ``1968``)
        and 1- or 2-digit Domino typos such as ``7`` (2007) or ``95`` (1995).
        """
        cleaned = label.strip()
        if re.fullmatch(r"\d{4}", cleaned):
            year = int(cleaned)
            return year if year > 0 else None
        if re.fullmatch(r"\d{1,2}", cleaned):
            short_year = int(cleaned)
            if short_year <= 0:
                return None
            return 2000 + short_year if short_year < 50 else 1900 + short_year
        return None

    @classmethod
    def _parse_ano_index_page(cls, soup: BeautifulSoup) -> dict[int, list[str]]:
        """Parse collapsed ``*AnoInt`` category rows into ``{year: [expand_pos, ...]}``."""
        year_map: dict[int, list[str]] = {}
        for tr in soup.find_all("tr"):
            if tr.find("tr") is not None:
                continue
            link = tr.find("a", attrs={"data-role": True}) or tr.find("a", href=True)
            if not isinstance(link, Tag):
                continue
            role = str(link.get("data-role") or link.get("href") or "")
            match = cls._EXPAND_POS_RE.search(role)
            if not match:
                continue
            label = tr.get_text(" ", strip=True)
            if not label:
                img = link.find("img", alt=True)
                if isinstance(img, Tag):
                    alt_match = cls._ALT_YEAR_RE.search(str(img.get("alt") or ""))
                    if alt_match:
                        label = alt_match.group(1)
            cat_year = cls._parse_category_year(label)
            if cat_year is None:
                continue
            pos = match.group(1)
            positions = year_map.setdefault(cat_year, [])
            if pos not in positions:
                positions.append(pos)
        return year_map

    async def _load_year_map(
        self, norm_type: str, spec: dict[str, Any]
    ) -> dict[int, list[str]]:
        cached = self._year_pos_cache.get(norm_type)
        if cached is not None:
            return cached
        async with self._get_year_map_lock(norm_type):
            cached = self._year_pos_cache.get(norm_type)
            if cached is not None:
                return cached
            soup = (await self.http.request(self._format_ano_index_url(spec))).soup()
            year_map = self._parse_ano_index_page(soup)
            if soup.find("table") is None or not year_map:
                raise ValueError(
                    f"Malformed RJ listing page for {norm_type}: no year categories found"
                )
            self._year_pos_cache[norm_type] = year_map
            return year_map

    def _parse_ano_expanded_page(
        self,
        norm_type: str,
        spec: dict[str, Any],
        soup: BeautifulSoup,
        cat_year: int,
        target_pos: str,
    ) -> tuple[list[dict[str, Any]], bool, int]:
        """Parse an expanded ``*AnoInt`` category page.

        Returns ``(docs, hit_next_category, raw_doc_rows)``. Uses the category
        header ``cat_year`` for ``title``, ``date``, and ``year`` so Domino
        row-date typos still match the category year cleanly, and canonicalizes
        every ``document_url`` to the type's canonical ``*Int`` view UNID.
        """
        docs: list[dict[str, Any]] = []
        hit_next_category = False
        raw_doc_rows = 0
        page_id: int = spec["page_id"]
        int_view_unid: str | None = spec.get("int_view_unid")

        for tr in soup.find_all("tr"):
            if tr.find("tr") is not None:
                continue
            links = tr.find_all("a", attrs={"data-role": True}) or tr.find_all(
                "a", href=True
            )
            doc_link: Tag | None = None
            other_category = False
            for a in links:
                if not isinstance(a, Tag):
                    continue
                role = str(a.get("data-role") or a.get("href") or "")
                if "OpenDocument" in role:
                    doc_link = a
                    break
                match = self._EXPAND_POS_RE.search(role)
                if match and match.group(1) != target_pos:
                    other_category = True
            if doc_link is None:
                if other_category:
                    hit_next_category = True
                    break
                continue

            raw_doc_rows += 1
            tds = tr.find_all("td")
            if len(tds) < 5:
                continue
            raw_role = str(
                doc_link.get("data-role") or doc_link.get("href") or ""
            ).strip()
            if not raw_role:
                continue
            unid = raw_role.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]
            if not unid:
                continue
            canonical_role = (
                f"/contlei.nsf/{int_view_unid}/{unid}?OpenDocument"
                if int_view_unid
                else raw_role
            )
            wrapped_url = self._build_wrapped_data_role_url(page_id, canonical_role)
            document_url = urllib.parse.urljoin(self.base_url, canonical_role).split(
                "?", 1
            )[0]
            number = doc_link.get_text(strip=True) or tds[1].get_text(strip=True)
            author = tds[3].get_text(strip=True)
            summary = tds[4].get_text(strip=True)
            docs.append(
                {
                    "title": f"{norm_type} {number}/{cat_year}",
                    "date": str(cat_year),
                    "author": author,
                    "summary": summary,
                    "_html_link": wrapped_url,
                    "_unid": unid,
                    "document_url": document_url,
                    "type": norm_type,
                    "year": cat_year,
                    "situation": DEFAULT_VALID_SITUATION,
                }
            )
        return (docs, hit_next_category, raw_doc_rows)

    def _parse_listing_page(
        self, norm_type: str, page_id: int, soup: BeautifulSoup, year: int | None
    ) -> tuple[list[dict[str, Any]], list[int], int]:
        """Parse listing rows and return ``(docs, parsed_years, raw_candidate_rows)``."""
        html_links = []
        page_years = []
        raw_row_count = 0
        for tr in soup.find_all("tr"):
            tds = tr.find_all("td")
            if len(tds) not in {4, 6}:
                continue
            link_tag = tds[0].find("a", attrs={"data-role": True}) or tds[0].find("a")
            year_text = tds[1].get_text(strip=True)
            if link_tag or year_text.isdigit():
                raw_row_count += 1
            if not link_tag:
                continue
            try:
                row_year = int(year_text)
            except ValueError:
                continue
            page_years.append(row_year)
            if year is not None and row_year != year:
                continue
            doc_data_role = link_tag.get("data-role") or link_tag.get("href")
            if not doc_data_role:
                continue
            wrapped_url = self._build_wrapped_data_role_url(page_id, doc_data_role)
            document_url = urllib.parse.urljoin(self.base_url, doc_data_role)
            number = tds[0].get_text(strip=True)
            if len(tds) == 6:
                author = tds[5].get_text(strip=True)
                summary = tds[4].get_text(strip=True)
            else:
                author = tds[2].get_text(strip=True)
                summary = tds[3].get_text(strip=True)
            html_links.append(
                {
                    "title": f"{norm_type} {number}/{row_year}",
                    "date": str(row_year),
                    "author": author,
                    "summary": summary,
                    "_html_link": wrapped_url,
                    "document_url": document_url.replace("?OpenDocument", ""),
                }
            )
        return (html_links, page_years, raw_row_count)

    def _get_docs_html_links(
        self, norm_type: str, page_id: int, soup: BeautifulSoup, year: int | None
    ) -> tuple[list[dict[str, Any]], list[int]]:
        """Get documents html links from soup object."""
        html_links, page_years, _ = self._parse_listing_page(
            norm_type, page_id, soup, year
        )
        return (html_links, page_years)

    _FOOTER_SECTION_LABELS = frozenset(
        {
            "ficha técnica",
            "ficha tecnica",
            "texto da revogação :",
            "texto da revogação:",
            "texto da revogação",
            "texto da revogacao",
            "redação texto anterior",
            "redacao texto anterior",
            "texto da regulamentação",
            "texto da regulamentacao",
            "leis relacionadas ao assunto desta lei",
            "atalho para outros documentos",
        }
    )

    @staticmethod
    def _is_site_footer_stop_node(node: Any) -> bool:
        if isinstance(node, Tag):
            classes = {c.lower() for c in (node.get("class") or [])}
            if "inferior" in classes or node.get("id") == "rodape":
                return True
            if node.name == "div":
                text = node.get_text(" ", strip=True).lower()
                if text.startswith("clique aqui caso você tenha dificuldade"):
                    return True
        return False

    def _extract_norm_content_root(self, soup: BeautifulSoup) -> BeautifulSoup | None:
        page_content = soup.find("div", class_="pagina_central")
        div_conteudo = soup.find("div", id="divConteudo")
        if page_content and div_conteudo and (div_conteudo.parent is page_content):
            fragment = BeautifulSoup("<div></div>", "lxml")
            container = fragment.div
            for child in div_conteudo.children:
                if getattr(child, "name", None) is None and (not str(child).strip()):
                    continue
                container.append(copy.copy(child))
            # Stray Domino </div> tags spill norm content out of div.pagina_central
            # into ancestor wrappers (conteudo_total, controle, interna, body).
            current: Tag | None = div_conteudo
            while current is not None and current.name not in {
                "body",
                "html",
                "[document]",
            }:
                stopped = False
                for sibling in current.next_siblings:
                    if getattr(sibling, "name", None) is None and (
                        not str(sibling).strip()
                    ):
                        continue
                    if self._is_site_footer_stop_node(sibling):
                        stopped = True
                        break
                    container.append(copy.copy(sibling))
                if stopped:
                    break
                parent = current.parent
                current = parent if isinstance(parent, Tag) else None
            if container.get_text(" ", strip=True):
                return container
        return div_conteudo or soup.body

    def _clean_norm_content_root(self, content_root: BeautifulSoup) -> None:
        for tag in content_root.find_all(["form", "map"]):
            tag.decompose()
        for div_to_remove in content_root.find_all("div", class_="alert alert-warning"):
            div_to_remove.decompose()
        for div_to_remove in content_root.find_all("div", id="barraBotoes"):
            div_to_remove.decompose()
        # Domino UI icons (twisties, spacers) sit on alerjln1, which refuses connections.
        for icon in content_root.select('img[src*="/icons/"]'):
            icon.decompose()
        strip_html_chrome(content_root)
        clean_norm_soup(content_root)
        for text_node in list(content_root.strings):
            if text_node.decomposed or not text_node.strip():
                continue
            parent = text_node.parent
            if (
                parent
                and parent is not content_root
                and not parent.decomposed
                and parent.name in {"div", "font", "span"}
            ):
                lowered = text_node.strip().lower()
                if lowered.startswith("clique aqui caso você tenha dificuldade"):
                    parent.decompose()
                elif lowered in {"por nº", "por ano", "por autor", "por assunto"}:
                    parent.decompose()
        for tag in content_root.find_all(["div", "b", "font", "span"], recursive=False):
            text = tag.get_text(" ", strip=True)
            lowered = text.lower()
            if lowered in {
                "lei complementar",
                "decreto legislativo",
                "emenda constitucional",
                "lei ordinária",
                "resolução",
                "resoluções",
                "emendas constitucionais",
                "legislação - decretos legislativos",
            }:
                tag.decompose()
            elif lowered.startswith("texto da ") or lowered.startswith("texto do "):
                tag.decompose()

    def _trim_to_norm_start(self, content_root: BeautifulSoup) -> None:
        start_tag = None
        patterns = [
            re.compile("^LEI\\b.*\\bN[.º°o]*\\b", re.IGNORECASE),
            re.compile("^DECRETO\\b", re.IGNORECASE),
            re.compile("^RESOLU[ÇC][AÃ]O\\b", re.IGNORECASE),
            re.compile("^EMENDA\\b", re.IGNORECASE),
            re.compile("^O GOVERNADOR\\b", re.IGNORECASE),
            re.compile("^ART\\.\\s*1", re.IGNORECASE),
        ]
        for tag in content_root.find_all(["b", "font", "div", "p"], recursive=False):
            text = tag.get_text(" ", strip=True)
            if any((pattern.search(text) for pattern in patterns)):
                start_tag = tag
                break
        if start_tag:
            for sibling in list(start_tag.previous_siblings):
                if getattr(sibling, "extract", None):
                    sibling.extract()

    @staticmethod
    def _normalize_rj_text(text: str) -> str:
        ascii_text = (
            unicodedata.normalize("NFKD", text)
            .encode("ascii", "ignore")
            .decode("ascii")
        )
        return re.sub("[^a-z0-9]+", "", ascii_text.lower())

    @staticmethod
    def _extract_doc_number_and_year(
        title: str, date: str | None = None
    ) -> tuple[str, str]:
        title = title or ""
        date = date or ""
        match = re.search("(\\d+(?:\\.\\d+)*)\\s*/\\s*(\\d{4})", title)
        if match:
            return (match.group(1), match.group(2))
        year_match = re.search("(\\d{4})", date)
        return ("", year_match.group(1) if year_match else "")

    def _find_best_matching_container(
        self,
        content_root: BeautifulSoup,
        candidate_names: list[str],
        matches: Callable[[str, str], bool],
    ) -> Tag | None:
        candidate_tags = []
        for tag in content_root.find_all(candidate_names):
            tag_text = tag.get_text(" ", strip=True)
            normalized_tag_text = self._normalize_rj_text(tag_text)
            if not normalized_tag_text:
                continue
            if not matches(tag_text, normalized_tag_text):
                continue
            candidate_tags.append((len(normalized_tag_text), tag))
        if not candidate_tags:
            return None
        _, best_tag = min(candidate_tags, key=lambda item: item[0])
        container = best_tag
        while container.parent and container.parent is not content_root:
            parent = container.parent
            if getattr(parent, "name", None) not in {"table", "div", "p", "td"}:
                break
            parent_text = parent.get_text(" ", strip=True)
            normalized_parent_text = self._normalize_rj_text(parent_text)
            if not normalized_parent_text:
                break
            if not matches(parent_text, normalized_parent_text):
                break
            container = parent
        return container

    def _remove_summary_element(
        self, content_root: BeautifulSoup, summary: str
    ) -> None:
        if not summary:
            return
        normalized_summary = self._normalize_rj_text(summary)
        if not normalized_summary:
            return

        def matches(tag_text: str, normalized_tag_text: str) -> bool:
            if normalized_summary not in normalized_tag_text:
                return False
            is_dedicated_ementa = (
                len(normalized_tag_text) <= len(normalized_summary) * 1.25
                and len(tag_text) < 600
                and not re.match(r"^art\.\s*\d", tag_text.strip(), re.IGNORECASE)
            )
            if not is_dedicated_ementa and (
                "art." in tag_text.lower() or "o governador" in tag_text.lower()
            ):
                return False
            return True

        best_tag = self._find_best_matching_container(
            content_root, ["table", "div", "p", "td", "span", "font"], matches
        )
        if best_tag:
            best_tag.decompose()

    def _remove_header_metadata_element(
        self, content_root: BeautifulSoup, doc_info: dict[str, Any]
    ) -> None:
        number, year = self._extract_doc_number_and_year(
            doc_info.get("title", ""), doc_info.get("date", "")
        )
        normalized_number = self._normalize_rj_text(number)
        normalized_year = self._normalize_rj_text(year)

        def matches(tag_text: str, normalized_tag_text: str) -> bool:
            if (
                "datadapromulgacao" not in normalized_tag_text
                and "datadalei" not in normalized_tag_text
            ):
                return False
            if normalized_number and normalized_number not in normalized_tag_text:
                return False
            if normalized_year and normalized_year not in normalized_tag_text:
                return False
            if "art." in tag_text.lower() or "o governador" in tag_text.lower():
                return False
            return True

        best_tag = self._find_best_matching_container(
            content_root, ["table", "div", "p", "td", "span", "font"], matches
        )
        if best_tag:
            best_tag.decompose()

    def _detect_situation(self, soup: BeautifulSoup) -> str:
        """Detect revocation or unconstitutionality status from Domino tables or CSS."""
        status = soup.select_one("[class*=situacao], [id*=situacao], [class*=status]")
        if status:
            status_text = status.get_text(" ", strip=True)
            if re.search(r"\binconstitucional\b", status_text, re.IGNORECASE):
                return "Declarada inconstitucional"
            if re.search(r"\bRevogad[ao]\b", status_text, re.IGNORECASE):
                return "Revogada"
        detected: str | None = None
        for table in soup.find_all("table"):
            table_text = " ".join(table.get_text(" ", strip=True).split())
            if not table_text or len(table_text) > 2000:
                continue
            for tr in table.find_all("tr"):
                cells = [
                    " ".join(cell.get_text(" ", strip=True).split())
                    for cell in tr.find_all(["td", "th"], recursive=False)
                ]
                if not cells:
                    continue
                for idx, cell_text in enumerate(cells):
                    norm_label = self._normalize_rj_text(cell_text)
                    if norm_label not in {"situacao", "tipoderevogacao"}:
                        continue
                    if idx + 1 >= len(cells):
                        continue
                    val_norm = self._normalize_rj_text(cells[idx + 1])
                    if not val_norm or val_norm in {"emvigor", "naoconsta"}:
                        continue
                    if "inconstitucional" in val_norm:
                        return "Declarada inconstitucional"
                    if any(
                        token in val_norm
                        for token in ("revogad", "revogac", "expressa", "tacita")
                    ):
                        detected = "Revogada"
        return detected or DEFAULT_VALID_SITUATION

    def _is_footer_metadata_table(self, table: Tag) -> bool:
        """Return True if *table* is a Domino Ficha Técnica / Situação / Revogação footer table."""
        text = " ".join(table.get_text(" ", strip=True).split())
        if not text or len(text) > 1500:
            return False
        lowered = text.lower()
        if "art." in lowered or "o governador" in lowered:
            return False
        norm = self._normalize_rj_text(text)
        if "tipoderevogacao" in norm:
            return True
        if ("projeto" in norm or "proposta" in norm) and (
            "autoria" in norm or "datadepublicacao" in norm
        ):
            return True
        if norm.startswith("autoria") and len(text) < 400:
            return True
        if norm.startswith("situacao") and (
            len(text) < 200
            or "tipodeacao" in norm
            or "numerodaacao" in norm
            or "liminardeferida" in norm
        ):
            return True
        return False

    _SUBSTANTIVE_BODY_RE = re.compile(
        r"(?:\bart\.?\s*1(?![\d.])|\bartigo\s+1(?![\d.])"
        r"|\bo\s+governador\b|\ba\s+assembleia\b"
        r"|\bdecreta\s*:|\bresolve\s*:|\bfa[çc]o\s+saber\b)",
        re.IGNORECASE,
    )

    @classmethod
    def _has_substantive_body_before(
        cls, content_root: BeautifulSoup | Tag, tag: Tag
    ) -> bool:
        """Return True when *tag* is preceded by substantive norm body inside *content_root*."""
        parts: list[str] = []
        for node in tag.find_all_previous(string=True):
            if content_root not in node.parents:
                continue
            parent = node.parent
            if isinstance(parent, Tag) and parent.name in {"script", "style"}:
                continue
            text = node.strip()
            if text:
                parts.append(text)
        parts.reverse()
        preceding = " ".join(parts)
        if len(preceding) >= 300:
            return True
        return len(preceding) >= 60 and bool(cls._SUBSTANTIVE_BODY_RE.search(preceding))

    def _strip_domino_footer_sections(self, content_root: BeautifulSoup | Tag) -> None:
        """Truncate Domino footer metadata starting at _Section2, Ficha Técnica, or footer tables."""
        cutoff_tag: Tag | None = None
        for tag in content_root.find_all(True):
            if tag.decomposed:
                continue
            if tag.name == "a" and tag.get("name") == "_Section2":
                cutoff_tag = tag
                break
            if (
                tag.name == "table"
                and self._is_footer_metadata_table(tag)
                and self._has_substantive_body_before(content_root, tag)
            ):
                cutoff_tag = tag
                break
            if tag.name in {"b", "strong", "font", "div", "p"}:
                label = " ".join(tag.get_text(" ", strip=True).split()).lower()
                if label in self._FOOTER_SECTION_LABELS:
                    cutoff_tag = tag
                    break
        if cutoff_tag is not None:
            node: Tag | None = cutoff_tag
            while node is not None and node is not content_root:
                for sibling in list(node.next_siblings):
                    if isinstance(sibling, Tag):
                        if not sibling.decomposed:
                            sibling.decompose()
                    else:
                        sibling.extract()
                parent = node.parent
                node = parent if isinstance(parent, Tag) else None
            if not cutoff_tag.decomposed:
                cutoff_tag.decompose()

    @staticmethod
    def _clean_extracted_markdown(text_markdown: str) -> str:
        labels = {
            "Lei Complementar",
            "Lei Ordinária",
            "Resolução",
            "Resoluções",
            "Emenda Constitucional",
            "Emendas Constitucionais",
            "Decreto Legislativo",
            "Legislação - Decretos Legislativos",
        }
        lines = text_markdown.splitlines()
        while lines and (not lines[0].strip()):
            lines.pop(0)
        while lines:
            stripped = lines[0].strip().strip("*").strip()
            lowered = stripped.lower()
            if (
                stripped in labels
                or lowered.startswith("texto da ")
                or lowered.startswith("texto do ")
            ):
                lines.pop(0)
                while lines and (not lines[0].strip()):
                    lines.pop(0)
                continue
            break
        return "\n".join(lines).strip()

    async def fetch(self, doc_info: dict) -> Document:
        if doc_info.get("constitution"):
            return await self.fetch_constitution(doc_info)
        year = doc_info["year"]
        doc_html_link = doc_info["_html_link"]
        document_url = doc_info.get("document_url") or doc_html_link.strip().replace(
            "?OpenDocument", ""
        )
        # The ASP wrapper renders the Domino page server-side; some take >2 minutes.
        response = await self.http.request(doc_html_link, timeout=300)
        soup = response.soup()
        situation = self._detect_situation(soup)
        content_root = self._extract_norm_content_root(soup)
        if not content_root:
            raise ValueError("Page body is empty")
        self._strip_domino_footer_sections(content_root)
        self._clean_norm_content_root(content_root)
        self._trim_to_norm_start(content_root)
        self._remove_header_metadata_element(content_root, doc_info)
        self._remove_summary_element(content_root, doc_info.get("summary", ""))
        html_string = str(content_root)
        full_html = wrap_html(html_string)
        text_markdown = (
            await self.markdown(html=full_html, base_url=doc_html_link)
        ).strip()
        text_markdown = self._clean_extracted_markdown(text_markdown)
        valid, reason = valid_markdown(text_markdown)
        if not valid:
            raise ValueError(f"Invalid markdown: {reason}")
        result = {
            **{k: v for k, v in doc_info.items() if not k.startswith("_")},
            "year": year,
            "situation": situation,
            "text_markdown": text_markdown,
            "document_url": document_url,
            "raw": response.content,
            "raw_ext": ".html",
        }
        return Document(**result)

    def _build_constitution_section_url(self, data_role: str) -> str:
        """Builds the URL for a section of the constitution."""
        encoded_path = base64.b64encode(data_role.encode("utf-8")).decode("ascii")
        query_params = {"id": 73, "url": encoded_path}
        return f"{self.lotus_base_url}?{urllib.parse.urlencode(query_params)}"

    def _clean_constitution_section_soup(self, soup: BeautifulSoup) -> None:
        """Cleans the BeautifulSoup object of a constitution section."""
        for div_to_remove in soup.find_all("div", class_="alert alert-warning"):
            div_to_remove.decompose()
        for div_to_remove in soup.find_all("div", id="barraBotoes"):
            div_to_remove.decompose()
        for tag_to_remove in list(
            soup.find_all(
                string=re.compile("Texto do Título|Texto do Capítulo|Texto da Seção")
            )
        ):
            if tag_to_remove.decomposed:
                continue
            parent = tag_to_remove.parent
            if (
                parent
                and parent is not soup
                and not parent.decomposed
                and parent.name not in {"body", "html"}
                and parent.get("id") != "divConteudo"
            ):
                parent.decompose()
        for img_to_remove in soup.select('img[src*="/icons/"]'):
            img_to_remove.decompose()

    async def _fetch_constitution_section(self, a_link: Tag) -> str | None:
        """Fetch a single constitution section and return its HTML."""
        section_url = self._build_constitution_section_url(a_link["data-role"])
        section_soup = (await self.http.request(section_url)).soup()
        if not section_soup:
            return None
        self._clean_constitution_section_soup(section_soup)
        content_div = section_soup.find("div", id="divConteudo")
        if content_div:
            return str(content_div)
        return None

    async def list_type(
        self, year: int | None, norm_type: str, spec: Any
    ) -> AsyncIterator[dict[str, Any]]:
        if norm_type == "Constituição Estadual":
            if year is None or year == 1989:
                yield {
                    "year": 1989,
                    "type": norm_type,
                    "title": "Constituição Estadual do Rio de Janeiro",
                    "document_url": (
                        f"{self.lotus_base_url}"
                        "?id=73&url=L2NvbnN0ZXN0Lm5zZi9JbmRpY2VJbnQ/T3BlbkZvcm0mU3RhcnQ9MSZDb3VudD0zMDA="
                    ),
                    "situation": DEFAULT_VALID_SITUATION,
                    "constitution": True,
                }
            return

        year_map = await self._load_year_map(norm_type, spec)
        target_years = (
            list(year_map) if year is None else ([year] if year in year_map else [])
        )
        if not target_years:
            return

        count = int(self.params["Count"])
        for cat_year in target_years:
            seen_unids: set[str] = set()
            for pos in year_map[cat_year]:
                start_offset = 1
                while True:
                    soup = (
                        await self.http.request(
                            self._format_ano_expand_url(spec, pos, start_offset)
                        )
                    ).soup()
                    if soup.find("table") is None:
                        raise ValueError(
                            f"Malformed RJ expanded listing page for {norm_type} ({cat_year})"
                        )
                    docs, hit_next_category, raw_doc_rows = (
                        self._parse_ano_expanded_page(
                            norm_type, spec, soup, cat_year, pos
                        )
                    )
                    new_in_page = 0
                    for doc in docs:
                        unid = doc.pop("_unid")
                        if unid in seen_unids:
                            continue
                        seen_unids.add(unid)
                        new_in_page += 1
                        yield doc
                    if (
                        hit_next_category
                        or raw_doc_rows == 0
                        or new_in_page == 0
                        or raw_doc_rows < count
                    ):
                        break
                    start_offset += raw_doc_rows

    async def fetch_constitution(self, ref: dict) -> Document:
        soup = (await self.http.request(ref["document_url"])).soup()
        links = [
            a
            for a in soup.find_all("a", attrs={"data-role": True})
            if "Indice" not in a["data-role"]
            and "OpenNavigator" not in a["data-role"]
            and ("EMENDAS CONSTITUCIONAIS" not in a.text.strip().upper())
        ]
        parts = []
        for offset in range(0, len(links), self.workers):
            batch = await asyncio.gather(
                *(
                    self._fetch_constitution_section(a)
                    for a in links[offset : offset + self.workers]
                )
            )
            if any((part is None for part in batch)):
                raise ValueError("Constitution section is missing")
            parts.extend(batch)
        html = wrap_html("<hr/>".join(parts))
        return Document(
            **{
                **ref,
                "text_markdown": await self.markdown(
                    html=html, base_url=ref["document_url"]
                ),
                "raw": html.encode(),
                "raw_ext": ".html",
            }
        )
