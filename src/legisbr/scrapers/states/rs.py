from __future__ import annotations

import asyncio
import html
import logging
import re
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlencode, urljoin, urlsplit

from bs4 import BeautifulSoup

from legisbr.core.convert import (
    bytes_to_markdown,
    doc_bytes_to_markdown,
    sniff_extension,
    valid_markdown,
    wrap_html,
)
from legisbr.core.document import Document
from legisbr.core.query import SearchCapabilities
from legisbr.core.scraper import DEFAULT_VALID_SITUATION, BaseScraper

logger = logging.getLogger(__name__)

TYPES = {}
SITUATIONS = {"Não consta": "Não consta"}
_ONCLICK_ID_RE = re.compile(r"""['"]([^'"]+)['"]""")
_WINDOW_OPEN_RE = re.compile(r"""window\.open\(\s*['"]([^'"]+)['"]""", re.IGNORECASE)
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


class RSAlrsScraper(BaseScraper):
    """Webscraper for Rio Grande do Sul state legislation website (https://www.al.rs.gov.br/legis)

    Year start (earliest on source): 1830

    Example search request (GET): https://www.al.rs.gov.br/legis/M010/M0100008.asp?txthNRO_PROPOSICAO=&txthAdin=&txthQualquerPalavra=&cboTipoNorma=&TxtNumero_Norma=&TxtAno=1830&txtData=&txtDataInicial=&txtDataFinal=&txtPalavraChave=&TxtQualquerPalavra=&CmbPROPOSICAO=&txtProcAdin=&cmbNumero_Docs=5000&txtOrdenacao=data&txtOperacaoFormulario=Pesquisar&pagina=1
    """

    types = TYPES
    situations = SITUATIONS
    name = "RIO_GRANDE_DO_SUL"
    base_url = "https://www.al.rs.gov.br"
    capabilities = SearchCapabilities(native_year=True)
    _DOCS_PER_PAGE = 5000

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._asp_lock = asyncio.Lock()

    def _build_search_url(self, year: int, page: int = 1) -> str:
        """Build search URL for page 1 (initial search with year filter).

        Page 1 uses the search form endpoint (M0100008.asp) with all filter params.
        Pages 2+ use the pagination endpoint (M0100017.asp?txtPage=N) which relies
        on the server-side session state set by the page-1 request.
        """
        if page > 1:
            return (
                f"{self.base_url}/legis/M010/M0100017.asp"
                f"?txtPage={page}&txtNumDocs={self._DOCS_PER_PAGE}"
            )
        params = {
            "txthNRO_PROPOSICAO": "",
            "txthAdin": "",
            "txthQualquerPalavra": "",
            "cboTipoNorma": "",
            "TxtNumero_Norma": "",
            "TxtAno": year,
            "txtData": "",
            "txtDataInicial": "",
            "txtDataFinal": "",
            "txtPalavraChave": "",
            "TxtQualquerPalavra": "",
            "CmbPROPOSICAO": "",
            "txtProcAdin": "",
            "cmbNumero_Docs": self._DOCS_PER_PAGE,
            "txtOrdenacao": "data",
            "txtOperacaoFormulario": "Pesquisar",
        }
        return f"{self.base_url}/legis/M010/M0100008.asp?{urlencode(params)}"

    @staticmethod
    def _extract_cookies(headers: Any) -> dict[str, str]:
        raw_values: list[str] = []
        if hasattr(headers, "getall"):
            raw_values.extend(str(v) for v in headers.getall("Set-Cookie", []))
        elif isinstance(headers, dict):
            for key, val in headers.items():
                if key.lower() == "set-cookie":
                    if isinstance(val, (list, tuple)):
                        raw_values.extend(str(v) for v in val)
                    elif val:
                        raw_values.append(str(val))
        cookies: dict[str, str] = {}
        for raw in raw_values:
            part = raw.split(";", 1)[0].strip()
            name, sep, value = part.partition("=")
            if sep and name.strip():
                cookies[name.strip()] = value.strip()
        return cookies

    async def _get_docs_links(
        self,
        url: str,
        soup: BeautifulSoup | None = None,
        *,
        headers: dict[str, str] | None = None,
    ) -> list:
        """Get documents html links from given page.
        Returns a list of dicts with keys 'type', 'title', 'date',  'summary', '_html_link'
        """
        if soup is None:
            req_kwargs: dict[str, Any] = {"headers": headers} if headers else {}
            soup = (await self.http.request(url, **req_kwargs)).soup()
        table = soup.find("table", class_="TableResultado")
        if table is None:
            raise ValueError("Missing RS results table")
        items = table.find_all("tr")
        html_links = []
        for item in items:
            tds = item.find_all("td")
            if len(tds) != 4:
                continue
            if "tipo norma" in "".join([td.text for td in tds]).lower():
                continue
            type = tds[0].text.strip().capitalize()
            norm_number = tds[1].text.strip()
            date = tds[2].text.strip()
            title = f"{type} {norm_number} DE {date}"
            summary = tds[3].text.strip()
            link_tag = tds[1].find("a")
            onclick = link_tag.get("onclick") if link_tag else None
            match = _ONCLICK_ID_RE.search(onclick) if isinstance(onclick, str) else None
            if match is None:
                continue
            norm_id = match.group(1)
            html_link = f"{self.base_url}/legis/M010/M0100018.asp?Hid_IdNorma={norm_id}&Texto=&Origem=1"
            html_links.append(
                {
                    "type": type,
                    "title": title,
                    "date": date,
                    "summary": summary,
                    "_html_link": html_link,
                }
            )
        return html_links

    @staticmethod
    def _clean_rs_markdown(text: str) -> str:
        """Remove RS ALRS PDF footer artifacts that leak between pages.

        The footer of every page in the RS ALRS PDFs contains the URL
        http://www.al.rs.gov.br/legis which html-to-markdown extracts at each
        page break in several forms:
          - bare line:            'http://www.al.rs.gov.br/legis'
          - with page number:     'http://www.al.rs.gov.br/legis  4'
          - inside a table row:   '| http://www.al.rs.gov.br/legis  | … | 3 |'
        Dropping every line that contains the URL covers all observed variants.
        A line filter, not a regex: base64 image lines are megabytes long and
        ``[^\\n]*URL`` backtracks quadratically on them, freezing the event loop.
        """
        return "\n".join(
            line for line in text.split("\n") if "://www.al.rs.gov.br/legis" not in line
        ).strip()

    def _get_html_string(self, soup: BeautifulSoup) -> str:
        """Get html string from soup."""
        table = soup.find("table")
        if not table:
            return ""
        table = table.find("tbody") or table
        items = table.find_all("tr", recursive=False)
        if len(items) <= 5:
            return ""
        tr = items[-1]
        if tr.find("iframe") is not None:
            return ""
        if not tr.get_text(strip=True) and not tr.find("img"):
            return ""
        return wrap_html(tr.decode_contents())

    async def _download_doc(self, url: str) -> tuple[str, bytes, str]:
        """Download and convert an RS legacy Word 97 (.doc) attachment."""
        response = await self.http.request(url)
        final_url = response.url or url
        sniffed = sniff_extension(response.content)
        if sniffed == ".doc":
            markdown = await asyncio.to_thread(doc_bytes_to_markdown, response.content)
            return (markdown, response.content, ".doc")
        if sniffed == ".docx":
            markdown = await bytes_to_markdown(
                response.content,
                response._get_header("content-type") or response.content_type,
                final_url,
                self.http,
                self.ocr,
                pdf_executor=self.pdf_executor,
                pdf_workers=self.pdf_workers,
            )
            return (markdown, response.content, ".docx")
        raise ValueError(f"Expected Word .doc content from {final_url}")

    async def download(self, url: str) -> tuple[str, bytes, str]:
        if urlsplit(url).path.strip().lower().endswith(".doc"):
            return await self._download_doc(url)
        try:
            return await super().download(url)
        except ValueError as exc:
            if not str(exc).startswith("Legacy Word/Office (OLE2)"):
                raise
            return await self._download_doc(url)

    async def fetch(self, doc_info: dict) -> Document | None:
        """Get document data from given document dict."""
        if doc_info.get("_constitution"):
            return await self.fetch_pdf(doc_info)
        doc_info = dict(doc_info)
        detail_url = doc_info.pop("_html_link", None) or doc_info.get("document_url")
        if not detail_url:
            raise ValueError("Missing RS document URL")
        detail_resp = await self.http.request(detail_url)
        if "a página não pode ser exibida" in html.unescape(detail_resp.text).lower():
            logger.error(f"Error getting document data: {detail_url}")
            raise ValueError("Page could not be displayed or soup is None")
        soup = detail_resp.soup()
        if not soup:
            logger.error(f"Error getting document data: {detail_url}")
            raise ValueError("Page could not be displayed or soup is None")
        situation_td = soup.find("td", string="Situação:")
        situation_next = situation_td.find_next("td") if situation_td else None
        situation = situation_next.text.strip() if situation_next else None
        subject_td = soup.find("td", string="Assunto:")
        subject_next = subject_td.find_next("td") if subject_td else None
        subject = subject_next.text.strip() if subject_next else None
        links_td = soup.find("td", string=re.compile("Links:"))
        links_next = links_td.find_next("td") if links_td else None
        link_tag = links_next.find("a", href=True) if links_next else None
        if link_tag is None:
            raise ValueError(f"Missing text link on RS detail page: {detail_url}")
        html_link = urljoin(detail_url, str(link_tag["href"]))
        response = await self.http.request(html_link)
        resp_text = response.text
        resp_lower = resp_text.lower()
        if "norma sem texto" in resp_lower or "sem texto para exibi" in resp_lower:
            raise ValueError("Norm has no text content")
        soup = response.soup()
        if not soup:
            raise ValueError("Norm has no text content")
        pdf_link = None
        html_string = self._get_html_string(soup)
        if not html_string:
            iframe = soup.find("iframe")
            iframe_src = iframe.get("src") if iframe else None
            if isinstance(iframe_src, str) and iframe_src.strip():
                pdf_link = iframe_src.strip()
            else:
                m = _WINDOW_OPEN_RE.search(resp_text)
                if not m:
                    logger.error(f"Could not find PDF link for document: {html_link}")
                    raise ValueError("No PDF link found (no iframe, no window.open)")
                pdf_link = m.group(1)
        pdf_link = urljoin(html_link, pdf_link) if pdf_link else None
        document_url = pdf_link if pdf_link else html_link
        if html_string:
            text_markdown = await self.markdown(html=html_string, base_url=html_link)
            raw, content_ext = response.content, ".html"
        else:
            text_markdown, raw, content_ext = await self.download(pdf_link)
        text_markdown = self._clean_rs_markdown(text_markdown)
        valid, reason = valid_markdown(text_markdown)
        if not valid:
            logger.error(f"Error getting markdown from {document_url}")
            raise ValueError(f"Invalid markdown: {reason}")
        result = {
            **doc_info,
            "situation": situation or DEFAULT_VALID_SITUATION,
            "subject": subject,
            "text_markdown": text_markdown.strip(),
            "document_url": document_url,
            "raw": raw,
            "raw_ext": content_ext,
        }
        return Document(**result)

    async def list_documents(self, year: int) -> AsyncIterator[dict]:
        if year == 1989 or (
            bool(self.years) and 1989 not in self.years and year == self.years.start
        ):
            yield {
                "year": 1989,
                "type": "Constituição Estadual",
                "title": "Constituição do Estado do Rio Grande do Sul",
                "document_url": "https://ww2.al.rs.gov.br/dal/LinkClick.aspx?fileticket=9p-X_3esaNg%3d&tabid=3683&mid=5358",
                "situation": DEFAULT_VALID_SITUATION,
                "_constitution": True,
            }
        async with self._asp_lock:
            url = self._build_search_url(year, 1)
            response = await self.http.request(
                url,
                allow_redirects=False,
                ok_statuses=(200, 301, 302, 303, 307, 308),
            )
            cookies = self._extract_cookies(response.headers)
            if response.status in _REDIRECT_STATUSES:
                location = response._get_header("location")
                if location:
                    page1_url = urljoin(response.url, location)
                    req_kwargs: dict[str, Any] = (
                        {
                            "headers": {
                                "Cookie": "; ".join(
                                    f"{k}={v}" for k, v in cookies.items()
                                )
                            }
                        }
                        if cookies
                        else {}
                    )
                    response = await self.http.request(page1_url, **req_kwargs)
                    cookies.update(self._extract_cookies(response.headers))
            session_headers: dict[str, str] | None = (
                {"Cookie": "; ".join(f"{k}={v}" for k, v in cookies.items())}
                if cookies
                else None
            )
            soup = response.soup()
            pages = 1
            last = soup.find("img", alt="Última Página")
            last_link = last.find_parent("a") if last else None
            last_href = last_link.get("href") if last_link else None
            if isinstance(last_href, str) and "txtPage=" in last_href:
                page_str = last_href.split("txtPage=")[-1].split("&")[0]
                if page_str.isdigit():
                    pages = int(page_str)
            for page in range(1, pages + 1):
                refs = (
                    await self._get_docs_links(url, soup=soup)
                    if page == 1
                    else await self._get_docs_links(
                        self._build_search_url(year, page),
                        headers=session_headers,
                    )
                )
                for ref in refs:
                    yield {
                        "year": year,
                        "situation": DEFAULT_VALID_SITUATION,
                        **ref,
                        "document_url": ref["_html_link"],
                    }
