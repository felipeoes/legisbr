"""Santa Catarina state legislation scraper.

Scrapes the ALESC legislation system at ``leis.alesc.sc.gov.br``.
The site is a NextJS app whose act pages render metadata in an outer shell
and load the act body inside an ``<iframe src="/ato-normativo/{id}/compilado">``
or ``<iframe src="/ato-normativo/{id}/documento">``.

Search: GET ``/legislativo?ano={year}&page={page}&pageSize=50`` (legislative acts)
        GET ``/executivo?ano={year}&page={page}&pageSize=50`` (executive decrees)
Document: GET ``/ato-normativo/{id}`` (or legacy ``/ato-normativo/{path}/{id}``),
          then follow the document ``<iframe>`` for the act body.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import aclosing
from contextvars import Token
from dataclasses import replace
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup, Tag

from legisbr.core.convert import (
    _is_image_bytes,
    bytes_to_markdown,
    calc_pages,
    detect_extension,
    is_pdf,
    sniff_extension,
    strip_html_chrome,
)
from legisbr.core.document import DocRef, Document, clean_title
from legisbr.core.http import Response
from legisbr.core.query import (
    Query,
    SearchCapabilities,
    UnsupportedQueryError,
    match_type_entry,
    matches_query,
    normalize_search_text,
)
from legisbr.core.scraper import (
    DEFAULT_INVALID_SITUATION,
    DEFAULT_VALID_SITUATION,
    BaseScraper,
    _search_error_handler,
)

_RE_TYPE_FROM_TITLE = re.compile(
    "^(ATO DA MESA|LEI COMPLEMENTAR|LEI|DECRETO LEGISLATIVO|DECRETO-LEI|DECRETO|EMENDA CONSTITUCIONAL|RESOLUÇÃO|PORTARIA|INSTRUÇÃO NORMATIVA)",
    re.IGNORECASE,
)
_LOWERCASE_TYPE_WORDS = frozenset({"da", "de", "do", "das", "dos", "e"})
_RE_HEADER_REVOKED = re.compile(r"\brevogad[ao]\s+pel[ao]\b", re.IGNORECASE)
_RE_BODY_START = re.compile(r"^(?:art\.?\s*1|artigo\s+1)\b", re.IGNORECASE)
_RE_LOADING_STUB = re.compile(r"\bcarregando\s+documento\b", re.IGNORECASE)
_RE_VIGENCIA_ACTIVE = re.compile(r"[-–—]\s*atual\b", re.IGNORECASE)
_RE_VIGENCIA_ENDED = re.compile(r"[-–—]\s*\d{1,2}/\d{1,2}/\d{2,4}\b")
_NON_DOC_IFRAME_HOSTS = frozenset(
    {
        "www.googletagmanager.com",
        "googletagmanager.com",
        "doubleclick.net",
        "www.youtube.com",
        "youtube.com",
        "player.vimeo.com",
    }
)
_BINARY_EXTENSIONS = frozenset({".docx", ".doc", ".odt", ".xlsx", ".zip"})
# Executive titles are "<CODE>-<number> <date>" (INT-000001); names confirmed from the
# pages' TipoNorma meta ("Instrução Normativa - INT"). Never store the code as the type.
_RE_CODE_TITLE = re.compile("^([A-Z]{2,4})-\\d+")
_EXEC_CODES = {
    "DEC": "Decreto",
    "DEL": "Decreto-Lei",
    "INT": "Instrução Normativa",
    "MPV": "Medida Provisória",
    "ONI": "Orientação Normativa",
    "PRT": "Portaria",
    "PRV": "Provimento",
    "RES": "Resolução",
}
TYPES = {
    "Constituição Estadual": "/ato-normativo/legislativo/52785",
    "Legislativo": "legislativo",
    "Executivo": "executivo",
}
_NORM_TYPE_BRANCHES: dict[str, tuple[str, ...]] = {
    "decreto": ("Executivo",),
    "decreto-lei": ("Executivo",),
    "instrucao normativa": ("Executivo",),
    "medida provisoria": ("Executivo",),
    "orientacao normativa": ("Executivo",),
    "provimento": ("Executivo",),
    "portaria": ("Executivo", "Legislativo"),
    "resolucao": ("Executivo", "Legislativo"),
    "lei": ("Legislativo",),
    "lei complementar": ("Legislativo",),
    "emenda constitucional": ("Legislativo",),
    "ato da mesa": ("Legislativo",),
    "decreto legislativo": ("Legislativo",),
}
SITUATIONS: list[str] = []
_CONSTITUTION_YEAR = 1989
_PAGE_SIZE = 50
_RE_TOTAL_RESULTS = re.compile(
    r"Exibindo\s+\d+\s*-\s*\d+\s+de\s+(\d[\d.]*)", re.IGNORECASE
)


class SantaCatarinaScraper(BaseScraper):
    """Scraper for Santa Catarina legislation (leis.alesc.sc.gov.br).

    Year start (earliest on source): 1946
    """

    types = TYPES
    situations = SITUATIONS
    name = "SANTA_CATARINA"
    base_url = "https://leis.alesc.sc.gov.br"
    capabilities = SearchCapabilities(native_year=True, native_type=True)

    @staticmethod
    def _title_case_type(raw: str) -> str:
        words = raw.split()
        return " ".join(
            word.lower()
            if idx > 0 and word.lower() in _LOWERCASE_TYPE_WORDS
            else word.title()
            for idx, word in enumerate(words)
        )

    @classmethod
    def _infer_type(cls, title: str) -> str:
        if code := _RE_CODE_TITLE.match(title):
            if code[1] not in _EXEC_CODES:
                raise ValueError(f"Unknown SC act code {code[1]!r} in {title!r}")
            return _EXEC_CODES[code[1]]
        m = _RE_TYPE_FROM_TITLE.match(title)
        if m:
            return cls._title_case_type(m.group(1))
        prefix_match = re.match(
            "(.+?)(?:\\s+(?:n[º°o]|n\\.|número)\\s*\\d|\\s+\\d)", title, re.IGNORECASE
        )
        raw_type = prefix_match.group(1).strip() if prefix_match else title
        return cls._title_case_type(raw_type) if raw_type.isupper() else raw_type

    @classmethod
    def _infer_listing_type(cls, title: str, fallback: str) -> str:
        try:
            return cls._infer_type(" ".join(title.split()))
        except ValueError:
            return fallback

    @staticmethod
    def _find_meta_content(soup: BeautifulSoup, name: str) -> str:
        target = name.casefold()
        for meta in soup.find_all("meta"):
            meta_name = str(meta.get("name") or "").strip().casefold()
            if meta_name == target:
                return " ".join(str(meta.get("content") or "").split())
        return ""

    @classmethod
    def _extract_summary(cls, soup: BeautifulSoup) -> str:
        meta_ementa = cls._find_meta_content(soup, "Ementa")
        if meta_ementa:
            return meta_ementa
        for ementa_p in soup.find_all(
            "p", class_=re.compile(r"\bementa\b", re.IGNORECASE)
        ):
            text = " ".join(ementa_p.get_text(" ", strip=True).split())
            if text:
                return text
        return ""

    @classmethod
    def _extract_situation(cls, soup: BeautifulSoup) -> str:
        vigente = cls._find_meta_content(soup, "Vigente").casefold()
        if vigente == "sim":
            return "Vigente"
        if vigente in {"nao", "não"}:
            return "Não vigente"
        for el in soup.find_all(["p", "div", "span", "td"], limit=40):
            if el.find(["p", "div"]):
                continue
            text = " ".join(el.get_text(" ", strip=True).split())
            if not text:
                continue
            if _RE_BODY_START.match(text):
                break
            if len(text) < 250 and _RE_HEADER_REVOKED.search(text):
                if not re.search(r"\bfica(?:m)?\s+revogad", text, re.IGNORECASE):
                    return DEFAULT_INVALID_SITUATION
        return "Não consta"

    @classmethod
    def _extract_outer_situation(cls, soup: BeautifulSoup) -> str:
        aside = soup.find("aside") or soup.find(class_="ato-dados")
        if aside is None:
            return "Não consta"
        for el in aside.find_all(
            ["h3", "h4", "h5", "button", "summary", "span", "p", "dt"]
        ):
            text = " ".join(el.get_text(" ", strip=True).split()).casefold()
            if text.startswith(("revogado por", "revogada por")):
                return DEFAULT_INVALID_SITUATION
        for dt in aside.find_all("dt"):
            if dt.get_text(" ", strip=True).casefold() == "vigência":
                dd = dt.find_next_sibling("dd")
                if dd is not None:
                    vig = " ".join(dd.get_text(" ", strip=True).split())
                    if _RE_VIGENCIA_ACTIVE.search(vig):
                        return "Vigente"
                    if _RE_VIGENCIA_ENDED.search(vig):
                        return "Não vigente"
        return "Não consta"

    @staticmethod
    def _clean_iframe_src(iframe: Tag | None) -> str | None:
        if iframe is None:
            return None
        src = iframe.get("src")
        if not isinstance(src, str):
            return None
        cleaned = src.strip()
        if not cleaned or cleaned.lower().startswith(
            ("about:", "javascript:", "data:")
        ):
            return None
        return cleaned

    @classmethod
    def _find_document_iframe_src(cls, soup: BeautifulSoup) -> str | None:
        viewer_iframe = soup.select_one(".visualizador-folha iframe[src]")
        if src := cls._clean_iframe_src(viewer_iframe):
            return src
        fallback_src: str | None = None
        for iframe in soup.find_all("iframe", src=True):
            src = cls._clean_iframe_src(iframe)
            if not src:
                continue
            parsed = urlsplit(src)
            if (parsed.hostname or "").lower() in _NON_DOC_IFRAME_HOSTS:
                continue
            path_lower = parsed.path.lower()
            title_lower = str(iframe.get("title") or "").strip().casefold()
            if (
                "/ato-normativo/" in path_lower
                or path_lower.endswith(
                    ("/compilado", "/documento", ".pdf", ".docx", ".html", ".htm")
                )
                or title_lower.startswith("texto do ato")
            ):
                return src
            if fallback_src is None:
                fallback_src = src
        return fallback_src

    @staticmethod
    def _is_spa_shell(soup: BeautifulSoup) -> bool:
        return (
            soup.select_one(
                ".visualizador-carregando, .visualizador-ato-normativo, .visualizador-folha"
            )
            is not None
        )

    @staticmethod
    def _validate_not_loading_stub(text_markdown: str, url: str) -> None:
        stripped = text_markdown.strip()
        if not stripped or _RE_LOADING_STUB.search(stripped):
            raise ValueError(f"SC document returned empty/SPA loading stub from {url}")

    @staticmethod
    def _is_binary_response(response: Response, url: str) -> bool:
        sniffed = sniff_extension(response.content)
        path_lower = urlsplit(url).path.lower()
        if (
            is_pdf(response.content, response.content_type)
            or sniffed == ".pdf"
            or path_lower.endswith(".pdf")
        ):
            return True
        declared = detect_extension(response.content_type, response.filename)
        if declared == ".docx" or path_lower.endswith(".docx"):
            return True
        return sniffed in _BINARY_EXTENSIONS or _is_image_bytes(response.content)

    async def _convert_binary_response(
        self, response: Response, url: str
    ) -> tuple[str, bytes, str]:
        sniffed = sniff_extension(response.content)
        path_lower = urlsplit(url).path.lower()
        is_pdf_target = (
            is_pdf(response.content, response.content_type)
            or sniffed == ".pdf"
            or path_lower.endswith(".pdf")
        )
        declared = detect_extension(response.content_type, response.filename)
        is_docx_target = declared == ".docx" or path_lower.endswith(".docx")
        if is_pdf_target:
            if sniffed != ".pdf":
                raise ValueError(f"Expected PDF from {url}")
            ext = ".pdf"
        elif is_docx_target:
            if sniffed != ".docx":
                raise ValueError(f"Expected DOCX from {url}")
            ext = ".docx"
        else:
            ext = sniffed or declared
        content_type = response._get_header("content-type") or response.content_type
        markdown = await bytes_to_markdown(
            response.content,
            content_type,
            url,
            self.http,
            self.ocr,
            pdf_executor=self.pdf_executor,
            pdf_workers=self.pdf_workers,
        )
        return (markdown, response.content, ext)

    async def fetch(self, doc_info: dict) -> Document:
        """Fetch the act page, follow its document iframe when present, and convert to markdown."""
        doc_info = dict(doc_info)
        if not doc_info.get("_constitution"):
            doc_info["type"] = self._infer_type(" ".join(doc_info["title"].split()))
        document_url = doc_info["document_url"]
        outer_response = await self.http.request(document_url)

        outer_soup: BeautifulSoup | None = None
        body_response = outer_response
        body_url = document_url

        if not self._is_binary_response(outer_response, document_url):
            outer_soup = outer_response.soup()
            iframe_src = self._find_document_iframe_src(outer_soup)
            if iframe_src is not None:
                resolve_base = (
                    outer_response.url
                    if outer_response.url
                    and urlsplit(outer_response.url).netloc
                    == urlsplit(document_url).netloc
                    else document_url
                )
                iframe_url = urljoin(resolve_base, iframe_src)
                if iframe_url in {document_url, resolve_base}:
                    raise ValueError(
                        f"SC document iframe points back to outer page: {iframe_url}"
                    )
                body_response = await self.http.request(iframe_url)
                body_url = iframe_url
            elif self._is_spa_shell(outer_soup):
                raise ValueError(
                    f"SC SPA viewer page has no document iframe: {document_url}"
                )

        body_soup: BeautifulSoup | None = None
        if self._is_binary_response(body_response, body_url):
            text_markdown, raw, raw_ext = await self._convert_binary_response(
                body_response, body_url
            )
            if outer_soup is not None and not doc_info.get("summary"):
                summary = self._extract_summary(outer_soup)
                if summary:
                    doc_info["summary"] = summary
            doc_info["situation"] = (
                self._extract_outer_situation(outer_soup)
                if outer_soup is not None
                else "Não consta"
            )
        else:
            body_soup = (
                outer_soup
                if body_response is outer_response and outer_soup is not None
                else body_response.soup()
            )
            if self._is_spa_shell(body_soup):
                raise ValueError(
                    f"SC document iframe returned SPA loading shell: {body_url}"
                )
            summary = self._extract_summary(body_soup)
            if not summary and outer_soup is not None and outer_soup is not body_soup:
                summary = self._extract_summary(outer_soup)
            if summary and not doc_info.get("summary"):
                doc_info["summary"] = summary
            strip_html_chrome(body_soup)
            situation = self._extract_situation(body_soup)
            if (
                situation == "Não consta"
                and outer_soup is not None
                and outer_soup is not body_soup
            ):
                situation = self._extract_outer_situation(outer_soup)
            doc_info["situation"] = situation
            text_markdown = await self.markdown(html=str(body_soup), base_url=body_url)
            raw, raw_ext = body_response.content, ".html"

        self._validate_not_loading_stub(text_markdown, body_url)

        cleaned_ref = {k: v for k, v in doc_info.items() if not k.startswith("_")}
        return Document(
            **{
                **cleaned_ref,
                "document_url": document_url,
                "text_markdown": text_markdown,
                "raw": raw,
                "raw_ext": raw_ext,
            }
        )

    def _listing_url(self, path: str, year: int, page: int) -> str:
        return f"{self.base_url}/{path}?ano={year}&page={page}&pageSize={_PAGE_SIZE}&sort=data_desc"

    @staticmethod
    def _parse_listing_page(
        soup: BeautifulSoup, page: int
    ) -> tuple[list[tuple[str, str]], int | None]:
        links = soup.select('.card-title a[href*="/ato-normativo/"]')
        page_text = soup.get_text(" ", strip=True)
        if not links and not any(
            marker in page_text
            for marker in (
                "Resultados da Pesquisa",
                "Exibindo ",
                "Nenhum resultado encontrado",
            )
        ):
            raise ValueError(f"Malformed SC listing page {page}")
        items: list[tuple[str, str]] = []
        for link in links:
            href = link.get("href")
            title = link.get_text(strip=True)
            if not isinstance(href, str) or not href or not title:
                continue
            items.append((href, title))
        total_match = _RE_TOTAL_RESULTS.search(page_text)
        total = (
            int(total_match.group(1).replace(".", ""))
            if total_match is not None
            else None
        )
        return (items, total)

    async def list_type(
        self, year: int, norm_type: str, path: str
    ) -> AsyncIterator[dict]:
        if norm_type == "Constituição Estadual":
            # The constitution is only linked from every page's footer; list it once.
            if year == _CONSTITUTION_YEAR or (
                bool(self.years)
                and _CONSTITUTION_YEAR not in self.years
                and year == self.years.start
            ):
                yield {
                    "year": _CONSTITUTION_YEAR,
                    "type": norm_type,
                    "title": "Constituição do Estado de Santa Catarina",
                    "document_url": f"{self.base_url}{path}",
                    "situation": DEFAULT_VALID_SITUATION,
                    "_constitution": True,
                }
            return

        first_soup = (await self.http.request(self._listing_url(path, year, 1))).soup()
        first_items, total = self._parse_listing_page(first_soup, 1)
        seen: set[str] = set()
        emitted = 0
        for href, title in first_items:
            if href in seen:
                continue
            seen.add(href)
            emitted += 1
            yield {
                "year": year,
                "type": self._infer_listing_type(title, norm_type),
                "title": title,
                "document_url": urljoin(self.base_url, href),
                "situation": DEFAULT_VALID_SITUATION,
            }
        if emitted == 0:
            return

        if total is not None:
            total_pages = calc_pages(total, _PAGE_SIZE)
            if total_pages <= 1:
                return

            async def fetch_page(page: int) -> list[DocRef]:
                soup = (
                    await self.http.request(self._listing_url(path, year, page))
                ).soup()
                items, _ = self._parse_listing_page(soup, page)
                return [
                    {
                        "year": year,
                        "type": self._infer_listing_type(title, norm_type),
                        "title": title,
                        "document_url": urljoin(self.base_url, href),
                        "situation": DEFAULT_VALID_SITUATION,
                        "_href": href,
                    }
                    for href, title in items
                ]

            async with aclosing(
                self.paginate(fetch_page, total_pages, start=2)
            ) as refs:
                async for ref in refs:
                    href = ref.pop("_href")
                    if href in seen:
                        continue
                    seen.add(href)
                    yield ref
            return

        page = 2
        while True:
            soup = (await self.http.request(self._listing_url(path, year, page))).soup()
            items, _ = self._parse_listing_page(soup, page)
            new_links: list[tuple[str, str]] = []
            for href, title in items:
                if href in seen:
                    continue
                seen.add(href)
                new_links.append((href, title))
            if not new_links:
                break
            for href, title in new_links:
                yield {
                    "year": year,
                    "type": self._infer_listing_type(title, norm_type),
                    "title": title,
                    "document_url": urljoin(self.base_url, href),
                    "situation": DEFAULT_VALID_SITUATION,
                }
            page += 1

    async def _iter_year_refs(
        self, year: int | None, types: Sequence[str] | None
    ) -> AsyncIterator[DocRef]:
        if types is None or year is None:
            async with aclosing(super()._iter_year_refs(year, types)) as refs:
                async for ref in refs:
                    yield ref
            return
        selected: dict[str, set[str] | None] = {}
        for requested in types:
            branch_match = match_type_entry(TYPES, requested)
            if branch_match is not None:
                selected[branch_match[0]] = None
                continue
            norm_key = normalize_search_text(requested)
            branch_names = _NORM_TYPE_BRANCHES.get(norm_key)
            if branch_names is None:
                continue
            for branch_name in branch_names:
                existing = selected.get(branch_name)
                if branch_name in selected and existing is None:
                    continue
                if existing is None:
                    selected[branch_name] = {norm_key}
                else:
                    existing.add(norm_key)
        for branch_name, wanted_norm_types in selected.items():
            try:
                async with aclosing(
                    self.list_type(year, branch_name, TYPES[branch_name])
                ) as refs:
                    async for ref in refs:
                        if wanted_norm_types is None or (
                            normalize_search_text(str(ref.get("type") or ""))
                            in wanted_norm_types
                        ):
                            yield ref
            except Exception as exc:
                error_ref: DocRef = {"year": year, "type": branch_name}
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
        """Support both portal branches (Legislativo/Executivo) and real norm types."""
        if strict_native and not self.capabilities.supports_query(query):
            raise UnsupportedQueryError(
                f"{self.name} does not natively support {query!r} "
                f"(capabilities={self.capabilities!r})"
            )
        if query.limit == 0:
            return

        is_branch_filter = False
        selected_branches: list[tuple[str, str]]
        if query.type is not None:
            branch_match = match_type_entry(TYPES, query.type)
            if branch_match is not None:
                selected_branches = [branch_match]
                is_branch_filter = branch_match[0] in {"Legislativo", "Executivo"}
            else:
                branch_names = _NORM_TYPE_BRANCHES.get(
                    normalize_search_text(query.type)
                )
                if branch_names is None:
                    return
                selected_branches = [(name, TYPES[name]) for name in branch_names]
        else:
            selected_branches = list(TYPES.items())

        async def _on_search_error(err_ref: DocRef, exc: Exception) -> None:
            await self._report_search_error(err_ref, exc, on_error)

        check_query = replace(query, type=None) if is_branch_filter else query
        yielded = 0
        token: Token[Callable[[DocRef, Exception], Awaitable[None]] | None] | None = (
            None
        )
        try:
            for year in query.year_range(self.years):
                for branch_name, branch_path in selected_branches:
                    try:
                        token = _search_error_handler.set(_on_search_error)
                        async with aclosing(
                            self.list_type(year, branch_name, branch_path)
                        ) as refs:
                            async for raw_ref in refs:
                                _search_error_handler.reset(token)
                                token = None
                                ref = dict(raw_ref)
                                ref.setdefault("year", year)
                                if isinstance(ref.get("title"), str):
                                    ref["title"] = clean_title(ref["title"])
                                    if not ref.get("_constitution"):
                                        try:
                                            ref["type"] = self._infer_type(ref["title"])
                                        except ValueError:
                                            pass
                                if matches_query(ref, check_query):
                                    yield ref
                                    yielded += 1
                                    if (
                                        query.limit is not None
                                        and yielded >= query.limit
                                    ):
                                        return
                                token = _search_error_handler.set(_on_search_error)
                    except Exception as exc:
                        if token is not None:
                            _search_error_handler.reset(token)
                            token = None
                        await self._report_search_error(
                            {"year": year, "type": branch_name}, exc, on_error
                        )
                    finally:
                        if token is not None:
                            _search_error_handler.reset(token)
                            token = None
        finally:
            if token is not None:
                _search_error_handler.reset(token)
