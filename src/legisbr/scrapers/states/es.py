from __future__ import annotations

import calendar
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from datetime import date, timedelta
from typing import Any
from urllib.parse import parse_qs, urlencode, urljoin, urlparse

from bs4 import BeautifulSoup, Comment, Tag

from legisbr.core.convert import (
    infer_type_by_prefix,
    remove_summary_element,
)
from legisbr.core.document import DocRef, Document, clean_title
from legisbr.core.query import (
    Query,
    SearchCapabilities,
    UnsupportedQueryError,
    match_type_entry,
    matches_query,
    normalize_number,
    normalize_search_text,
)
from legisbr.core.scraper import (
    DEFAULT_INVALID_SITUATION,
    DEFAULT_VALID_SITUATION,
    BaseScraper,
)

logger = logging.getLogger(__name__)

_CONSLEGIS_HOST = "conteudo.seg.es.gov.br"
_CONSLEGIS_BASE = f"https://{_CONSLEGIS_HOST}/APINormas"
_CONSLEGIS_BUSCAR_URL = f"{_CONSLEGIS_BASE}/Buscar"

TYPES: dict[str, int | str] = {
    "Acórdão do Colegiado da Procuradoria": 18,
    "Ato Administrativo": 10,
    "Constituição Estadual": 1,
    "Decreto Executivo": 12,
    "Decreto Legislativo": 5,
    "Decreto Normativo": 6,
    "Decreto Regulamentar": 9,
    "Decreto Suplementar": 11,
    "Emenda à Constituição Estadual": 2,
    "Lei Complementar": 4,
    "Lei Delegada": 8,
    "Lei Ordinária": 3,
    "Resolução": 7,
    "Decreto-R": "conslegis:1",
    "Decreto-S": "conslegis:2",
}
_CONSLEGIS_TYPES: dict[str, int] = {
    "Decreto-R": 1,
    "Decreto-S": 2,
    "Lei Complementar": 3,
    "Lei Delegada": 4,
    "Lei Ordinária": 5,
}
_CONSLEGIS_ID_TO_TYPE: dict[int, str] = {v: k for k, v in _CONSLEGIS_TYPES.items()}
_CONSLEGIS_OVERLAP_TYPES: frozenset[str] = frozenset(
    {
        normalize_search_text("Lei Complementar"),
        normalize_search_text("Lei Delegada"),
        normalize_search_text("Lei Ordinária"),
    }
)
_CONSLEGIS_PRE_ALES_IDS: tuple[int, ...] = (1, 2)
_CONSLEGIS_POST_ALES_IDS: tuple[int, ...] = (3, 4, 5)

VALID_SITUATIONS = {"Em Vigor": 2}
INVALID_SITUATIONS = {
    "Declarada Inconstitucional": 4,
    "Declarada Insubisistente": 5,
    "Eficácia Suspensa": 7,
    "Não Emitida. Falha de Sequência.": 9,
    "Revogada": 3,
    "Tornado Sem Efeito": 10,
}
SITUATIONS = {**VALID_SITUATIONS, **INVALID_SITUATIONS}
_MANIFESTO_RE = re.compile("MANIFESTO\\s+DE\\s+ASSINATURAS", re.IGNORECASE)
_AUTH_FOOTER_RE = re.compile(
    "(?:^\\s*P[áa]gina\\s+\\d+(?:\\s+de\\s+\\d+)?\\s*$\\s*)?^\\s*Autenticar documento em https://www3\\.al\\.es\\.gov\\.br/autenticidade\\s*$[\\s\\S]{0,120}?com o identificador\\s+[0-9A-F]+\\s*,?\\s*[\\s\\S]{0,220}?ICP-Brasil\\.?(?:\\s*^\\s*P[áa]gina\\s+\\d+(?:\\s+de\\s+\\d+)?\\s*$)?",
    re.IGNORECASE | re.MULTILINE,
)
_PAGE_NUMBER_RE = re.compile("(?im)^\\s*P[áa]gina\\s+\\d+(?:\\s+de\\s+\\d+)?\\s*$")
_DISCLAIMER_RE = re.compile(
    r"(?:(?<=\n)|^)[ \t]*(?:[*~_(][ \t]*)*(?:Est[ea]|Ess[ea])\s+(?:texto|ato|publica[çc][aã]o)\s+n[aã]o\s+substitui[^\n]{0,200}(?:\n(?!\n)[^\n]{1,160}){0,3}",
    re.IGNORECASE,
)
_WATERMARK_RE = re.compile(
    "P[ÁáAa]GINA\\s+\\d+\\s*/\\s*\\d+\\s+PARA\\s+VERIFICAR\\s+A\\s+AUTENTICIDADE\\s+DESTE\\s+DOCUMENTO.*?(?:https?://\\S+)",
    re.IGNORECASE | re.DOTALL,
)
_OPERATIVE_START_RE = re.compile(r"^(?:Art\.?|§|Par[aá]grafo)\b", re.IGNORECASE)
_ENACTING_RE = re.compile(
    r"\b(?:resolve|decreta|declara|promulga|sanciono)\s*:", re.IGNORECASE
)
_BRASAO_RE = re.compile(r"bras[aã]o", re.IGNORECASE)
_VETO_NOTE_RE = re.compile(r"\s*\*\s*COM\s+VETO.*$", re.IGNORECASE)
_MD_MARKERS_RE = re.compile(r"[*_~`]+")
_NON_ALNUM_RE = re.compile(r"[^\w]+", re.UNICODE)
_CONSLEGIS_REVOKED_RE = re.compile(r"\*\s*\(?\s*revogad[ao]\b", re.IGNORECASE)
_ALES_TITLE_NUM_RE = re.compile(
    r"(?:n[º°o.]*\s*)?(\d+(?:\.\d+)*)\s*/\s*(?:18|19|20)\d{2}\b", re.IGNORECASE
)
_TITLE_DATE_SPLIT_RE = re.compile(r"\s+-\s+|,\s*de\s+", re.IGNORECASE)
_NORM_NUM_RE = re.compile(r"(\d+(?:\.\d+)*)(?![A-Za-z]|-[A-Za-z])")
_YEAR_RE = re.compile(r"\b((?:18|19|20)\d{2})\b")
_ISO_DATE_PREFIX_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


def _collapse_blank_lines(text: str) -> str:
    """Collapse excessive blank lines introduced by artifact removal."""
    return re.sub("\\n{3,}", "\n\n", text).strip()


def _normalize_summary_text(text: str) -> str:
    cleaned = _MD_MARKERS_RE.sub("", text).replace("\xad", "")
    return _NON_ALNUM_RE.sub("", cleaned).casefold()


def _strip_summary(text_markdown: str, summary: str, *, doc_type: str = "") -> str:
    """Remove a standalone opening summary paragraph without deleting titles or articles.

    Never strips summaries on `Ato Administrativo` (where the listing summary IS
    `Art. 1º` / the operative clause) and never slices off text preceding the summary.
    """
    if not summary or not text_markdown:
        return text_markdown
    if doc_type.strip().casefold() == "ato administrativo":
        return text_markdown
    norm_summary = _normalize_summary_text(summary)
    norm_summary_no_veto = _normalize_summary_text(_VETO_NOTE_RE.sub("", summary))
    if not norm_summary:
        return text_markdown

    paragraphs = text_markdown.split("\n\n")
    offset = 0
    seen_enacting = False
    for idx, para in enumerate(paragraphs[:5]):
        plain = " ".join(_MD_MARKERS_RE.sub("", para).split())
        if _OPERATIVE_START_RE.match(plain):
            break
        if seen_enacting:
            break
        if _ENACTING_RE.search(plain):
            seen_enacting = True
            offset += len(para) + 2
            continue
        if offset >= 400:
            break
        norm_para = _normalize_summary_text(para)
        if norm_para and norm_para in (norm_summary, norm_summary_no_veto):
            del paragraphs[idx]
            return _collapse_blank_lines("\n\n".join(paragraphs))
        offset += len(para) + 2
    return text_markdown


def _clean_markdown(
    text_markdown: str, summary: str = "", *, doc_type: str = ""
) -> str:
    """Remove ES-specific PDF/HTML artefacts and standalone duplicate summaries."""
    match = _MANIFESTO_RE.search(text_markdown)
    if match:
        text_markdown = text_markdown[: match.start()].strip()
    text = _AUTH_FOOTER_RE.sub("", text_markdown)
    text = _WATERMARK_RE.sub("", text)
    text = _PAGE_NUMBER_RE.sub("", text)
    text = _DISCLAIMER_RE.sub("", text)
    text = _collapse_blank_lines(text)
    return _strip_summary(text, summary, doc_type=doc_type)


def _strip_decorative_crest_images(soup: BeautifulSoup) -> None:
    """Decompose decorative ES portal header crests while keeping genuine annex images."""
    body = soup.find("body") or soup
    for img in list(body.find_all("img")):
        if img.decomposed:
            continue
        src = str(img.get("src") or "").strip()
        alt = str(img.get("alt") or "").strip()
        if _BRASAO_RE.search(src) or _BRASAO_RE.search(alt):
            img.decompose()
            continue
        width = str(img.get("width") or "").strip().lower().removesuffix("px").strip()
        height = str(img.get("height") or "").strip().lower().removesuffix("px").strip()
        if width.isdigit() and height.isdigit():
            w, h = int(width), int(height)
            if w <= 5 and h <= 5:
                img.decompose()
                continue
            if w <= 120 and h <= 120:
                prev_text = "".join(
                    s.strip()
                    for s in img.find_all_previous(string=True)
                    if not isinstance(s, Comment)
                    and s.strip()
                    and body in s.parents
                    and (s.parent.name if isinstance(s.parent, Tag) else "")
                    not in ("style", "script", "title")
                )
                if len(prev_text) < 120:
                    img.decompose()


def _extract_es_norm_number(title: str) -> str | None:
    if m := _ALES_TITLE_NUM_RE.search(title):
        norm = normalize_number(m.group(1))
        return norm or None
    head = _TITLE_DATE_SPLIT_RE.split(title, maxsplit=1)[0]
    if m2 := _NORM_NUM_RE.search(head):
        norm = normalize_number(m2.group(1))
        return norm or None
    return None


def _pick_conslegis_link(links: Any) -> str | None:
    """Prefer ``Documento Revisado`` over ``Arquivo Original`` when present."""
    if not isinstance(links, list):
        return None
    fallback: str | None = None
    for entry in links:
        if not isinstance(entry, dict):
            continue
        uri = str(entry.get("uriDestino") or "").strip()
        if not uri:
            continue
        texto = normalize_search_text(str(entry.get("texto") or ""))
        if "documento revisado" in texto or "revisado" in texto:
            return uri
        if fallback is None:
            fallback = uri
    return fallback


def _format_conslegis_date(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    if m := _ISO_DATE_PREFIX_RE.match(text):
        return f"{m.group(3)}/{m.group(2)}/{m.group(1)}"
    return text


def _infer_conslegis_situation(descricao: str) -> str:
    if descricao and _CONSLEGIS_REVOKED_RE.search(descricao):
        return DEFAULT_INVALID_SITUATION
    return "Em Vigor"


class ESAlesScraper(BaseScraper):
    """Webscraper for Espirito Santo state legislation (ALES + Conslegis SEG).

    Year start (earliest on source): 1947

    Combines the ALES portal (``https://www3.al.es.gov.br/legislacao``) for all
    legislative norms and administrative acts with the Conslegis SEG REST API
    (``https://conteudo.seg.es.gov.br/APINormas/``) for executive ``Decreto-R``,
    ``Decreto-S``, ``Lei Delegada``, and any ``Lei Complementar`` /
    ``Lei Ordinária`` missing from ALES.

    Document types:
      - "TEXTO COMPLETO" links (.html) — static Word HTML exports served at
        /Arquivo/Documents/legislacao/html/. All content is in the initial HTTP
        response and is fetched directly via aiohttp.
      - "NORMA ORIGINAL" links (.pdf) — scanned PDFs at
        /Arquivo/Documents/legislacao/image/. Downloaded and converted via
        pypdfium2 with LLM OCR fallback.
      - "Digital.aspx" links — document viewer URLs; the embedded PDF path is
        extracted from the ``arquivo`` query param and fetched as a regular PDF.
      - Conslegis SEG PDFs — direct PDF endpoints at
        ``conteudo.seg.es.gov.br/APINormas/AtoNormativo/<id>``.

    Skipped document types:
      - URLs containing ``/DiariosPDF/`` are skipped entirely. These are Official
        Gazette (Diário Oficial) edition PDFs that bundle many norms into a single
        file; they do not represent an individual legislative document and would
        pollute the dataset with unrelated content.
    """

    name = "ESPIRITO_SANTO"
    types = TYPES
    situations = SITUATIONS
    base_url = "https://www3.al.es.gov.br"
    capabilities = SearchCapabilities(
        native_year=True,
        native_type=True,
        native_number=True,
        native_situation=True,
        native_text=True,
    )

    def _format_search_url(
        self,
        year: int | None = None,
        *,
        tipo: int | None = None,
        numero: str | None = None,
        situacao: int | None = None,
        termo: str | None = None,
    ) -> str:
        """Format ALES search URL with optional native query parameters."""
        params: list[tuple[str, str]] = []
        if year is not None:
            params.append(("ano", str(year)))
        if tipo is not None:
            params.append(("tipo", str(tipo)))
        if numero:
            params.append(("numero", numero))
        if situacao is not None:
            params.append(("situacao", str(situacao)))
        if termo:
            params.append(("termo", termo))
        params.append(("interno", "1"))
        return (
            f"{self.base_url}/legislacao/consulta-legislacao.aspx?{urlencode(params)}"
        )

    @staticmethod
    def _infer_norm_type(title: str) -> str:
        return infer_type_by_prefix(title, list(TYPES))

    @staticmethod
    def _infer_ales_year(ref: dict[str, Any], fallback: int | None) -> int:
        if fallback is not None:
            return fallback
        for field in (ref.get("date", ""), ref.get("title", "")):
            matches = _YEAR_RE.findall(str(field))
            if matches:
                return int(matches[-1])
        return 0

    def _resolve_doc_url(self, doc_link: str) -> str | None:
        """Return the fetchable URL, or None for diary and non-PDF Digital.aspx links."""
        url = urljoin(self.base_url, doc_link)
        if url.endswith(".pd"):
            url += "f"
        if "Processo2/Digital.aspx" in url:
            arquivo = parse_qs(urlparse(url).query).get("arquivo", [""])[0]
            if not arquivo.lower().endswith(".pdf"):
                return None
            url = urljoin(self.base_url, "/" + arquivo.lstrip("/"))
        return None if "/DiariosPDF/" in url else url

    def _parse_docs_from_soup(self, soup: BeautifulSoup) -> list[dict[str, Any]]:
        """Parse document entries from a listing page soup."""
        docs: list[dict[str, Any]] = []
        container = soup.find("div", class_="kt-portlet__body")
        if not container:
            return docs
        items = container.find_all("div", class_="kt-widget5__item")
        for item in items:
            title_tag = item.find("a", class_="kt-widget5__title")
            if not title_tag:
                continue
            title_raw = title_tag.text
            norm_type = next(
                (line.strip() for line in title_raw.splitlines() if line.strip()), ""
            )
            title = re.sub("\\r\\n +", " ", title_raw.strip())
            if not norm_type:
                norm_type = self._infer_norm_type(title)
            summary_tag = item.find("a", class_="kt-widget5__desc")
            summary = summary_tag.text.strip() if summary_tag else ""
            info_divs = item.find_all("div", class_="kt-widget5__info")
            info_spans = (
                info_divs[0].find_all("span", class_="kt-font-info")
                if info_divs
                else []
            )
            pub_date = info_spans[0].text.strip() if info_spans else ""
            situation = info_spans[1].text.strip() if len(info_spans) > 1 else ""
            authors = ""
            if len(info_divs) > 1:
                author_span = info_divs[1].find("span", class_="kt-font-info")
                if author_span:
                    authors = author_span.text.strip()
            doc_link_tags = item.find_all("a", class_="btn-label-info")
            if not doc_link_tags:
                continue
            doc_link = doc_link_tags[0].get("href")
            if not isinstance(doc_link, str) or not doc_link.strip():
                continue
            doc_link = doc_link.strip()
            if "processo.aspx?" in doc_link.lower():
                logger.info(
                    f"Skipping '{title_raw.strip()}' since it is a process link"
                )
                continue
            if doc_link.lower().endswith(".docx"):
                logger.info(
                    f"Skipping '{title_raw.strip()}' since it is a docx document"
                )
                continue
            if self._resolve_doc_url(doc_link) is None:
                logger.info(
                    f"Skipping '{title_raw.strip()}': diary or non-PDF Digital.aspx link"
                )
                continue
            docs.append(
                {
                    "title": title,
                    "type": norm_type,
                    "norm_type": norm_type,
                    "situation": situation,
                    "summary": summary,
                    "date": pub_date,
                    "authors": authors,
                    "doc_link": doc_link,
                }
            )
        return docs

    def _has_next_page(self, soup: BeautifulSoup) -> bool:
        """Return True if a functional lbNext button exists on the page."""
        btn = soup.find(id="ContentPlaceHolder1_lbNext")
        return bool(btn) and "aspNetDisabled" not in (btn.get("class") or [])

    async def _fetch_state_page(
        self, url: str, post_data: dict[str, str] | None = None
    ) -> tuple[BeautifulSoup | None, str | None, str | None]:
        """Fetch a page (GET or POST) and return (soup, viewstate, eventvalidation)."""
        resp = await self.http.request(
            url, method="POST" if post_data is not None else "GET", data=post_data
        )
        try:
            soup = resp.soup()
        except Exception:
            logger.exception(f"Failed to read response body for {url}")
            return (None, None, None)
        vs = soup.find(id="__VIEWSTATE")
        ev = soup.find(id="__EVENTVALIDATION")
        vs_val = vs.get("value") if vs else None
        ev_val = ev.get("value") if ev else None
        return (
            soup,
            str(vs_val) if isinstance(vs_val, str) else None,
            str(ev_val) if isinstance(ev_val, str) else None,
        )

    async def _fetch_first_page(
        self, url: str
    ) -> tuple[BeautifulSoup | None, str | None, str | None]:
        """GET the first page and return (soup, viewstate, eventvalidation)."""
        return await self._fetch_state_page(url)

    async def _fetch_next_page(
        self, url: str, viewstate: str, eventvalidation: str
    ) -> tuple[BeautifulSoup | None, str | None, str | None]:
        """POST the lbNext button to advance one page."""
        return await self._fetch_postback(
            url, viewstate, eventvalidation, "ctl00$ContentPlaceHolder1$lbNext"
        )

    async def _fetch_postback(
        self,
        url: str,
        viewstate: str,
        eventvalidation: str,
        target: str,
        arg: str = "",
        items_per_page: str = "100",
    ) -> tuple[BeautifulSoup | None, str | None, str | None]:
        """POST a generic target and return (soup, viewstate, eventvalidation)."""
        return await self._fetch_state_page(
            url,
            {
                "__EVENTTARGET": target,
                "__EVENTARGUMENT": arg,
                "__VIEWSTATE": viewstate,
                "__EVENTVALIDATION": eventvalidation,
                "ctl00$ContentPlaceHolder1$ddl_ItensExibidos": items_per_page,
            },
        )

    @staticmethod
    def _extract_page_signature(soup: BeautifulSoup) -> tuple[tuple[str, str], ...]:
        """Build a raw page signature from unfiltered ``kt-widget5__item`` rows."""
        container = soup.find("div", class_="kt-portlet__body")
        if not container:
            return ()
        entries: list[tuple[str, str]] = []
        for item in container.find_all("div", class_="kt-widget5__item"):
            title_tag = item.find("a", class_="kt-widget5__title")
            title = (
                " ".join(title_tag.get_text(" ", strip=True).split())
                if title_tag
                else ""
            )
            link_tag = item.find("a", class_="btn-label-info")
            href = str(link_tag.get("href") or "").strip() if link_tag else ""
            if title or href:
                entries.append((title, href))
        return tuple(entries)

    async def _iter_ales_pages(
        self,
        url: str,
        *,
        fallback_year: int | None,
        force_100: bool = True,
    ) -> AsyncIterator[DocRef]:
        """Paginate an ALES listing/search URL sequentially with cycle detection."""
        soup, vs, ev = await self._fetch_first_page(url)
        if soup is None or not vs or not ev:
            raise ValueError("Missing Espírito Santo form state")
        if force_100 or self._has_next_page(soup):
            soup, vs, ev = await self._fetch_postback(
                url,
                vs,
                ev,
                "ctl00$ContentPlaceHolder1$ddl_ItensExibidos",
                items_per_page="100",
            )
        seen_pages: set[tuple[tuple[str, str], ...]] = set()
        while True:
            if soup is None or not vs or not ev:
                raise ValueError("Missing Espírito Santo result state")
            docs = self._parse_docs_from_soup(soup)
            page_sig = self._extract_page_signature(soup)
            if page_sig in seen_pages:
                raise ValueError("Pagination did not advance")
            seen_pages.add(page_sig)
            for ref in docs:
                yield {
                    "year": self._infer_ales_year(ref, fallback_year),
                    **ref,
                    "situation": ref.get("situation") or DEFAULT_VALID_SITUATION,
                    "document_url": urljoin(self.base_url, ref["doc_link"]),
                }
            if not self._has_next_page(soup):
                break
            soup, vs, ev = await self._fetch_next_page(url, vs, ev)

    async def _fetch_conslegis_window(
        self,
        tipo: int,
        *,
        year: int | None = None,
        numero: int | None = None,
        descricao: str | None = None,
        window: tuple[date, date] | None = None,
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "numeroAtoNormativo": numero,
            "anoAtoNormativo": year,
            "tipoAtoNormativo": tipo,
            "publicacao": (
                {
                    "dataInicioBusca": window[0].isoformat(),
                    "dataFimBusca": window[1].isoformat(),
                }
                if window is not None
                else None
            ),
            "descricao": descricao,
        }
        resp = await self.http.request(
            _CONSLEGIS_BUSCAR_URL,
            method="POST",
            json=payload,
            ok_statuses=(400, 404),
        )
        if resp.status == 404:
            return []
        if resp.status == 400:
            body = resp.text
            if "1.000" in body or "1000" in body:
                if window is None and year is not None:
                    windows: list[tuple[date, date]] = [
                        (
                            date(year, month, 1),
                            date(year, month, calendar.monthrange(year, month)[1]),
                        )
                        for month in range(1, 13)
                    ]
                    # Also capture late-December acts published early next year.
                    windows.append((date(year + 1, 1, 1), date(year + 1, 3, 31)))
                    combined: list[dict[str, Any]] = []
                    for sub_window in windows:
                        combined.extend(
                            await self._fetch_conslegis_window(
                                tipo,
                                year=year,
                                numero=numero,
                                descricao=descricao,
                                window=sub_window,
                            )
                        )
                    return combined
                if window is not None and window[0] < window[1]:
                    mid = window[0] + (window[1] - window[0]) // 2
                    left = await self._fetch_conslegis_window(
                        tipo,
                        year=year,
                        numero=numero,
                        descricao=descricao,
                        window=(window[0], mid),
                    )
                    right = await self._fetch_conslegis_window(
                        tipo,
                        year=year,
                        numero=numero,
                        descricao=descricao,
                        window=(mid + timedelta(days=1), window[1]),
                    )
                    return left + right
                raise ValueError(
                    f"Conslegis query exceeded 1000-result cap: {body[:200]}"
                )
            raise ValueError(f"Conslegis API error (HTTP 400): {body[:200]}")

        data = resp.json()
        if data is None:
            return []
        if not isinstance(data, list):
            raise ValueError(
                f"Unexpected Conslegis API response: {type(data).__name__}"
            )
        return [item for item in data if isinstance(item, dict)]

    async def _fetch_conslegis_items(
        self,
        tipo: int,
        *,
        year: int | None = None,
        numero: int | None = None,
        descricao: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query Conslegis SEG ``/Buscar`` with automatic 404 and >1,000-cap handling."""
        raw_items = await self._fetch_conslegis_window(
            tipo, year=year, numero=numero, descricao=descricao
        )
        deduped: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for item in raw_items:
            uri = _pick_conslegis_link(item.get("links")) or ""
            num_year = str(item.get("numeroAnoAtoNormativo") or "").strip()
            key = (num_year, uri)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
        return deduped

    @staticmethod
    def _conslegis_item_to_ref(
        item: dict[str, Any], tipo_code: int, fallback_year: int | None
    ) -> tuple[DocRef, str | None] | None:
        uri = _pick_conslegis_link(item.get("links"))
        if not uri:
            return None
        norm_type = _CONSLEGIS_ID_TO_TYPE.get(
            tipo_code, str(item.get("tipoAtoNormativo") or "").strip() or "Decreto-R"
        )
        raw_num_year = str(item.get("numeroAnoAtoNormativo") or "").strip()
        raw_num, _, raw_year = raw_num_year.partition("/")
        norm_num = normalize_number(raw_num) or None
        item_year = (
            int(raw_year.strip())
            if raw_year.strip().isdigit()
            else (fallback_year if fallback_year is not None else 0)
        )
        if norm_num and item_year:
            title = f"{norm_type} nº {norm_num}/{item_year}"
        elif norm_num:
            title = f"{norm_type} nº {norm_num}"
        else:
            title = clean_title(f"{norm_type} {raw_num_year}".strip())
        descricao = str(item.get("descricao") or "").strip()
        ref: DocRef = {
            "year": item_year,
            "title": clean_title(title),
            "type": norm_type,
            "situation": _infer_conslegis_situation(descricao),
            "summary": descricao,
            "date": _format_conslegis_date(item.get("publicacao")),
            "authors": str(item.get("autoriaAtoNormativo") or "").strip(),
            "document_url": uri,
            "_conslegis": True,
        }
        if norm_num:
            ref["number"] = norm_num
        return ref, norm_num

    async def fetch(self, doc_info: dict[str, Any]) -> Document | None:
        """Get document data from an ALES HTML/PDF link or Conslegis SEG PDF URL."""
        doc_info = dict(doc_info)
        is_conslegis = bool(doc_info.get("_conslegis"))
        doc_link = doc_info.pop("doc_link", None) or doc_info.get("document_url", "")
        if not doc_link:
            raise ValueError("Missing Espírito Santo document link")
        if is_conslegis or _CONSLEGIS_HOST in str(doc_link):
            doc_info["document_url"] = str(doc_link)
            doc_info.setdefault("situation", "Em Vigor")
            doc = await self.fetch_pdf(doc_info)
            cleaned = _clean_markdown(doc.text_markdown, doc.summary, doc_type=doc.type)
            if not cleaned or not cleaned.strip():
                raise ValueError("Markdown empty after ES-specific cleanup")
            if cleaned != doc.text_markdown:
                doc.text_markdown = cleaned
            return doc

        norm_type = doc_info.pop("norm_type", "")
        inferred_type = (
            doc_info.get("type")
            or norm_type
            or self._infer_norm_type(doc_info.get("title", ""))
        )
        if inferred_type:
            doc_info["type"] = inferred_type
        doc_type = doc_info.get("type", "")
        summary = doc_info.get("summary", "")
        url = self._resolve_doc_url(doc_link)
        if url is None:
            raise ValueError(f"Unsupported document link: {doc_link}")
        if url.lower().endswith(".pdf"):
            text_markdown, raw, content_ext = await self.download(url)
            cleaned = _clean_markdown(text_markdown, summary, doc_type=doc_type)
            doc_info["text_markdown"] = cleaned
            if not doc_info["text_markdown"] or not doc_info["text_markdown"].strip():
                raise ValueError("Markdown empty after ES-specific cleanup")
            doc_info["document_url"] = url
            doc_info["raw"] = raw
            doc_info["raw_ext"] = content_ext
            return Document(**doc_info)
        resp = await self.http.request(url)
        raw_bytes = resp.content
        soup = resp.soup()
        if not soup:
            raise ValueError("Failed to fetch HTML document")
        _strip_decorative_crest_images(soup)
        if summary and doc_type.strip().casefold() != "ato administrativo":
            clean_summary = _VETO_NOTE_RE.sub("", summary).strip()
            remove_summary_element(soup, clean_summary or summary)
        # Drop empty <p> wrappers left behind by crest or summary removal.
        for tag in list(soup.find_all(["p", "div"])):
            if (
                isinstance(tag, Tag)
                and not tag.decomposed
                and not tag.get_text(strip=True)
                and not tag.find("img")
            ):
                tag.decompose()
        text_markdown = await self.markdown(html=str(soup), base_url=url)
        cleaned = _clean_markdown(text_markdown, summary, doc_type=doc_type)
        if not cleaned or not cleaned.strip():
            raise ValueError("Markdown empty after ES-specific cleanup")
        return Document(
            **{
                **doc_info,
                "document_url": url,
                "text_markdown": cleaned,
                "raw": raw_bytes,
                "raw_ext": ".html",
            }
        )

    async def _yield_conslegis_types(
        self,
        year: int,
        tipo_codes: Sequence[int],
        seen_ales_keys: set[tuple[str, str]],
    ) -> AsyncIterator[DocRef]:
        for tipo_code in tipo_codes:
            tipo_name = _CONSLEGIS_ID_TO_TYPE[tipo_code]
            tipo_norm = normalize_search_text(tipo_name)
            try:
                items = await self._fetch_conslegis_items(tipo_code, year=year)
            except Exception as exc:
                if self._run_id is not None:
                    await self.error({"year": year, "type": tipo_name}, exc)
                    continue
                raise
            for item in items:
                converted = self._conslegis_item_to_ref(item, tipo_code, year)
                if converted is None:
                    continue
                ref, norm_num = converted
                if (
                    tipo_norm in _CONSLEGIS_OVERLAP_TYPES
                    and norm_num is not None
                    and (tipo_norm, norm_num) in seen_ales_keys
                ):
                    continue
                yield ref

    async def list_documents(self, year: int) -> AsyncIterator[DocRef]:
        """List non-overlap Conslegis executive decrees, then ALES, then overlap Conslegis norms."""
        seen_ales_keys: set[tuple[str, str]] = set()
        # Yield non-overlap Conslegis types (Decreto-R=1, Decreto-S=2) before ALES so
        # conteudo.seg.es.gov.br downloads overlap with ALES's slow Ato Administrativo PDFs.
        async for ref in self._yield_conslegis_types(
            year, _CONSLEGIS_PRE_ALES_IDS, seen_ales_keys
        ):
            yield ref

        url = self._format_search_url(year)
        async for ref in self._iter_ales_pages(url, fallback_year=year, force_100=True):
            type_norm = normalize_search_text(str(ref.get("type") or ""))
            if type_norm in _CONSLEGIS_OVERLAP_TYPES:
                norm_num = _extract_es_norm_number(str(ref.get("title") or ""))
                if norm_num is not None:
                    seen_ales_keys.add((type_norm, norm_num))
            yield ref

        async for ref in self._yield_conslegis_types(
            year, _CONSLEGIS_POST_ALES_IDS, seen_ales_keys
        ):
            yield ref

    async def _iter_year_refs(
        self, year: int | None, types: Sequence[str] | None
    ) -> AsyncIterator[DocRef]:
        """Support native ``--types`` narrowing without losing full-year single-pass speed."""
        if types is None:
            assert year is not None
            async for ref in self.list_documents(year):
                yield ref
            return
        wanted = {normalize_search_text(t) for t in types}
        if not wanted or year is None:
            return

        ales_selected: list[tuple[str, int]] = []
        conslegis_pre: list[int] = []
        conslegis_post: list[int] = []
        for name, raw_val in TYPES.items():
            if normalize_search_text(name) not in wanted:
                continue
            if isinstance(raw_val, int):
                ales_selected.append((name, raw_val))
                if name in _CONSLEGIS_TYPES:
                    conslegis_post.append(_CONSLEGIS_TYPES[name])
            elif isinstance(raw_val, str) and raw_val.startswith("conslegis:"):
                conslegis_pre.append(int(raw_val.split(":", 1)[1]))

        seen_ales_keys: set[tuple[str, str]] = set()
        if conslegis_pre:
            async for ref in self._yield_conslegis_types(
                year, conslegis_pre, seen_ales_keys
            ):
                yield ref

        for type_name, tipo_id in ales_selected:
            url = self._format_search_url(year, tipo=tipo_id)
            try:
                async for ref in self._iter_ales_pages(
                    url, fallback_year=year, force_100=True
                ):
                    type_norm = normalize_search_text(str(ref.get("type") or ""))
                    if type_norm in _CONSLEGIS_OVERLAP_TYPES:
                        norm_num = _extract_es_norm_number(str(ref.get("title") or ""))
                        if norm_num is not None:
                            seen_ales_keys.add((type_norm, norm_num))
                    yield ref
            except Exception as exc:
                if self._run_id is not None:
                    await self.error({"year": year, "type": type_name}, exc)
                    continue
                raise

        if conslegis_post:
            async for ref in self._yield_conslegis_types(
                year, conslegis_post, seen_ales_keys
            ):
                yield ref

    async def search_refs(
        self,
        query: Query,
        *,
        strict_native: bool = False,
        on_error: Callable[[DocRef, Exception], Awaitable[None] | None] | None = None,
    ) -> AsyncIterator[DocRef]:
        """Native hybrid search across ALES query parameters and Conslegis SEG ``/Buscar``."""
        if strict_native and not self.capabilities.supports_query(query):
            raise UnsupportedQueryError(f"{self.name} does not support {query!r}")
        if query.limit == 0:
            return

        ales_type_id: int | None = None
        use_ales = True
        conslegis_type_ids: list[int] = [1, 2, 3, 4, 5]
        if query.type is not None:
            matched = match_type_entry(TYPES, query.type)
            if matched is None:
                return
            type_name, raw_val = matched
            if isinstance(raw_val, int):
                ales_type_id = raw_val
                conslegis_type_ids = (
                    [_CONSLEGIS_TYPES[type_name]]
                    if type_name in _CONSLEGIS_TYPES
                    else []
                )
            elif isinstance(raw_val, str) and raw_val.startswith("conslegis:"):
                use_ales = False
                conslegis_type_ids = [int(raw_val.split(":", 1)[1])]

        ales_sit_id: int | None = None
        if query.situation is not None:
            matched_sit = match_type_entry(SITUATIONS, query.situation)
            if matched_sit is not None:
                ales_sit_id = matched_sit[1]

        num_head: str | None = None
        if query.number is not None:
            raw_head = str(query.number).split("/", 1)[0]
            num_head = normalize_number(raw_head) or None
        num_int = int(num_head) if (num_head and num_head.isdigit()) else None

        target_years: list[int | None] = (
            [None]
            if query.years is None
            else ([query.years] if isinstance(query.years, int) else list(query.years))
        )

        yielded = 0
        seen_urls: set[str] = set()
        seen_ales_overlap: set[tuple[str, int, str]] = set()

        for year in target_years:
            if use_ales:
                ales_url = self._format_search_url(
                    year,
                    tipo=ales_type_id,
                    numero=num_head,
                    situacao=ales_sit_id,
                    termo=query.text,
                )
                try:
                    async for ref in self._iter_ales_pages(
                        ales_url, fallback_year=year, force_100=False
                    ):
                        doc_url = str(ref.get("document_url") or "")
                        if doc_url in seen_urls:
                            continue
                        if not matches_query(ref, query):
                            continue
                        type_norm = normalize_search_text(str(ref.get("type") or ""))
                        if type_norm in _CONSLEGIS_OVERLAP_TYPES:
                            norm_num = _extract_es_norm_number(
                                str(ref.get("title") or "")
                            )
                            if norm_num is not None:
                                seen_ales_overlap.add(
                                    (type_norm, int(ref.get("year") or 0), norm_num)
                                )
                        seen_urls.add(doc_url)
                        yield ref
                        yielded += 1
                        if query.limit is not None and yielded >= query.limit:
                            return
                except Exception as exc:
                    await self._report_search_error(
                        {"year": year, "document_url": ales_url}, exc, on_error
                    )

            for tipo_code in conslegis_type_ids:
                tipo_name = _CONSLEGIS_ID_TO_TYPE[tipo_code]
                tipo_norm = normalize_search_text(tipo_name)
                try:
                    items = await self._fetch_conslegis_items(
                        tipo_code,
                        year=year,
                        numero=num_int,
                        descricao=query.text,
                    )
                except Exception as exc:
                    await self._report_search_error(
                        {
                            "year": year,
                            "type": tipo_name,
                            "document_url": _CONSLEGIS_BUSCAR_URL,
                        },
                        exc,
                        on_error,
                    )
                    continue
                for item in items:
                    converted = self._conslegis_item_to_ref(item, tipo_code, year)
                    if converted is None:
                        continue
                    ref, norm_num = converted
                    doc_url = str(ref.get("document_url") or "")
                    if doc_url in seen_urls:
                        continue
                    if (
                        tipo_norm in _CONSLEGIS_OVERLAP_TYPES
                        and norm_num is not None
                        and (tipo_norm, int(ref.get("year") or 0), norm_num)
                        in seen_ales_overlap
                    ):
                        continue
                    if not matches_query(ref, query):
                        continue
                    seen_urls.add(doc_url)
                    yield ref
                    yielded += 1
                    if query.limit is not None and yielded >= query.limit:
                        return
