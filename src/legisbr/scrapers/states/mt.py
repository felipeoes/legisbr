from __future__ import annotations
import logging
import asyncio
import re
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any
from urllib.parse import urlencode, urljoin, urlsplit

from bs4 import BeautifulSoup

from legisbr.core.convert import (
    calc_pages,
    clean_norm_soup,
    infer_type_by_prefix,
    remove_summary_element,
    strip_html_chrome,
    valid_markdown,
)
from legisbr.core.document import Document
from legisbr.core.query import SearchCapabilities
from legisbr.core.scraper import DEFAULT_VALID_SITUATION, BaseScraper

logger = logging.getLogger(__name__)

TYPES = {
    "Constituição Estadual": 1,
    "Emenda Constitucional": 2,
    "Lei Complementar": 3,
    "Lei Ordinária": 4,
    "Decreto Legislativo": 6,
    "Resolução": 7,
    "Ato": 8,
}
HISTORIC_TYPES = {
    "Emenda Constitucional": "emenda-constitucional",
    "Lei Complementar": "lei-complementar",
    "Lei Ordinária": "lei-ordinaria",
    "Lei Provincial": "lei-provincial",
    "Decreto Legislativo": "decreto-legislativo",
    "Resolução": "resolucao",
    "Resolução Provincial": "resolucao-provincial",
    "Regulamento": "regulamento",
}
SITUATIONS = {}

_CHALLENGE_HTML_RE = re.compile(
    r"challenges\.cloudflare\.com/turnstile"
    r"|cf-turnstile"
    r"|/cdn-cgi/challenge-platform"
    r"|cf_chl_opt",
    re.IGNORECASE,
)
_CHALLENGE_ACTION_RE = re.compile(r"(?:^|/)challenge(?:$|[/?#])", re.IGNORECASE)
_EMPTY_RESULTS_RE = re.compile(
    r"nenhum(?:a)?\s+(?:registro|norma(?:\s+jur[ií]dica)?|resultado|ato|documento)"
    r"(?:\s+(?:foi\s+)?encontrad[oa])?"
    r"|n[aã]o\s+(?:foram\s+encontrados?|foi\s+encontrad[oa]|h[aá])\s+(?:nenhum(?:a)?\s+)?"
    r"(?:registros?|normas?|resultados?|atos?)",
    re.IGNORECASE,
)


class MTAlmtScraper(BaseScraper):
    """Webscraper for Mato Grosso state legislation website (https://www.al.mt.gov.br/norma-juridica)

    Year start (earliest on source): 1979

    Example search request: https://www.al.mt.gov.br/norma-juridica

    params = {
        almt_form_norma_juridica_ato_busca_avancada[atoTipo][autocomplete]: 4
        almt_form_norma_juridica_ato_busca_avancada[conteudoDispositivo]:
        almt_form_norma_juridica_ato_busca_avancada[ementa]:
        almt_form_norma_juridica_ato_busca_avancada[numero]:
        almt_form_norma_juridica_ato_busca_avancada[ano]: 1977
        almt_form_norma_juridica_ato_busca_avancada[autor][autocomplete]:
        almt_form_norma_juridica_ato_busca_avancada[apelido]:
        almt_form_norma_juridica_ato_busca_avancada[tagCondicao]: e
        almt_form_norma_juridica_ato_busca_avancada[dataPublicacaoDe]:
        almt_form_norma_juridica_ato_busca_avancada[dataPublicacaoAte]:
        almt_form_norma_juridica_ato_busca_avancada[dataPromulgacaoDe]:
        almt_form_norma_juridica_ato_busca_avancada[dataPromulgacaoAte]:
        almt_form_norma_juridica_ato_busca_avancada[dataInicioVigenciaDe]:
        almt_form_norma_juridica_ato_busca_avancada[dataInicioVigenciaAte]:
        almt_form_norma_juridica_ato_busca_avancada[dataFimVigenciaDe]:
        almt_form_norma_juridica_ato_busca_avancada[dataFimVigenciaAte]:
        almt_form_norma_juridica_ato_busca_avancada[revogarNormaJuridica]: nao
        almt_form_norma_juridica_ato_busca_avancada[possuiVeto]:
        almt_form_norma_juridica_ato_busca_avancada[possuiRemissao]:
        almt_form_norma_juridica_ato_busca_avancada[_token]: token
        page: 1
    }

    Example search request for historic data: https://www.al.mt.gov.br/norma-juridica/pesquisa-historica

    params = {
        almt_form_norma_juridica_pesquisa_historica[tipo]: lei-ordinaria
        almt_form_norma_juridica_pesquisa_historica[restringeBusca]: c
        almt_form_norma_juridica_pesquisa_historica[palavraChave]:
        almt_form_norma_juridica_pesquisa_historica[numero]:
        almt_form_norma_juridica_pesquisa_historica[ano]: 1958
        almt_form_norma_juridica_pesquisa_historica[observacao]:
        almt_form_norma_juridica_pesquisa_historica[dataInicio]:
        almt_form_norma_juridica_pesquisa_historica[dataFim]:
        almt_form_norma_juridica_pesquisa_historica[_token]: token
        page: 1
    }
    """

    types = TYPES
    situations = SITUATIONS
    name = "MATO_GROSSO"
    base_url = "https://www.al.mt.gov.br"
    capabilities = SearchCapabilities(native_year=True)

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.max_year_historic = 1978
        self.token: str | None = None
        self.historic_token: str | None = None
        self.regex_total_items = re.compile("Total de registros:\\s+([\\d.]+)")

    def _infer_norm_type(self, title: str, *, is_historic: bool = False) -> str:
        return infer_type_by_prefix(
            title, list(HISTORIC_TYPES if is_historic else TYPES)
        )

    @staticmethod
    def _raise_if_challenge(soup: BeautifulSoup | None, *, url: str = "") -> None:
        """Raise ``ValueError`` when ALMT serves an anti-bot/Cloudflare challenge page."""
        url_is_challenge = bool(
            url
            and "challenge"
            in {seg.lower() for seg in urlsplit(url).path.split("/") if seg}
        )
        is_turnstile = bool(soup is not None and _CHALLENGE_HTML_RE.search(str(soup)))
        form_is_challenge = bool(
            soup is not None and soup.find("form", action=_CHALLENGE_ACTION_RE)
        )
        if url_is_challenge or is_turnstile or form_is_challenge:
            detail = f" ({url})" if url_is_challenge else ""
            if is_turnstile:
                raise ValueError(
                    f"ALMT response blocked by anti-bot challenge (Cloudflare Turnstile){detail}"
                )
            raise ValueError(f"ALMT response blocked by anti-bot challenge{detail}")

    async def _set_token(self) -> None:
        """Fetch optional CSRF token for the historic search form."""
        url = f"{self.base_url}/norma-juridica/pesquisa-historica"
        field_name = "almt_form_norma_juridica_pesquisa_historica[_token]"
        response = await self.http.request(url)
        soup = response.soup()
        self._raise_if_challenge(soup, url=response.url)
        token = ""
        if soup:
            token_element = soup.find("input", {"name": field_name})
            if token_element and token_element.get("value"):
                token = str(token_element["value"])
        self.historic_token = token

    def _build_search_url(
        self, norm_type_id: str, year: int, page: int, is_historic: bool = False
    ) -> str:
        """Build search URL from arguments (no shared state mutation)."""
        if is_historic:
            token = (
                self.historic_token
                if self.historic_token is not None
                else (self.token or "")
            )
            params = {
                "almt_form_norma_juridica_pesquisa_historica[tipo]": norm_type_id,
                "almt_form_norma_juridica_pesquisa_historica[restringeBusca]": "c",
                "almt_form_norma_juridica_pesquisa_historica[palavraChave]": "",
                "almt_form_norma_juridica_pesquisa_historica[numero]": "",
                "almt_form_norma_juridica_pesquisa_historica[ano]": year,
                "almt_form_norma_juridica_pesquisa_historica[observacao]": "",
                "almt_form_norma_juridica_pesquisa_historica[dataInicio]": "",
                "almt_form_norma_juridica_pesquisa_historica[dataFim]": "",
                "almt_form_norma_juridica_pesquisa_historica[_token]": token,
                "page": page,
            }
            return (
                f"{self.base_url}/norma-juridica/pesquisa-historica?{urlencode(params)}"
            )
        else:
            params = {
                "almt_form_norma_juridica_ato_busca_avancada[atoTipo][autocomplete]": norm_type_id,
                "almt_form_norma_juridica_ato_busca_avancada[conteudoDispositivo]": "",
                "almt_form_norma_juridica_ato_busca_avancada[ementa]": "",
                "almt_form_norma_juridica_ato_busca_avancada[numero]": "",
                "almt_form_norma_juridica_ato_busca_avancada[ano]": year,
                "almt_form_norma_juridica_ato_busca_avancada[autor][autocomplete]": "",
                "almt_form_norma_juridica_ato_busca_avancada[apelido]": "",
                "almt_form_norma_juridica_ato_busca_avancada[tagCondicao]": "e",
                "almt_form_norma_juridica_ato_busca_avancada[dataPublicacaoDe]": "",
                "almt_form_norma_juridica_ato_busca_avancada[dataPublicacaoAte]": "",
                "almt_form_norma_juridica_ato_busca_avancada[dataPromulgacaoDe]": "",
                "almt_form_norma_juridica_ato_busca_avancada[dataPromulgacaoAte]": "",
                "almt_form_norma_juridica_ato_busca_avancada[dataInicioVigenciaDe]": "",
                "almt_form_norma_juridica_ato_busca_avancada[dataInicioVigenciaAte]": "",
                "almt_form_norma_juridica_ato_busca_avancada[dataFimVigenciaDe]": "",
                "almt_form_norma_juridica_ato_busca_avancada[dataFimVigenciaAte]": "",
                "almt_form_norma_juridica_ato_busca_avancada[revogado]": "",
                "almt_form_norma_juridica_ato_busca_avancada[possuiVeto]": "",
                "almt_form_norma_juridica_ato_busca_avancada[possuiRemissao]": "",
                "page": page,
            }
            return f"{self.base_url}/norma-juridica?{urlencode(params)}"

    def _get_total_norms(self, soup: BeautifulSoup | None, *, url: str = "") -> int:
        """Get total number of norms from a search page, rejecting challenge/malformed HTML."""
        self._raise_if_challenge(soup, url=url)
        if not soup:
            raise ValueError("Malformed ALMT listing response: empty HTML")
        raw_html = str(soup)
        page_text = soup.get_text(" ", strip=True)
        total_items = self.regex_total_items.search(
            raw_html
        ) or self.regex_total_items.search(page_text)
        if total_items:
            return int(total_items.group(1).replace(".", ""))
        if _EMPTY_RESULTS_RE.search(page_text):
            return 0
        raise ValueError(
            "Malformed ALMT listing response: missing total count and empty-results marker"
        )

    def _extract_docs_from_soup(
        self, soup: BeautifulSoup, is_historic: bool = False
    ) -> list:
        """Parse document list from a search-results soup.

        Extracts norm_type from each item's title (format: "Lei Ordinária - 12383/2023")
        and includes it as ``"type"`` so _merge_context can override the context type.
        """
        items = soup.find_all(
            lambda tag: tag.name == "div" and tag.get("class") == ["col-12"]
        )
        items = items[:-1]
        if not is_historic:
            items = items[2:]
        docs = []
        for item in items:
            h5 = item.find("h5")
            muted = item.find("div", class_="text-muted")
            if h5 is None or muted is None:
                logger.debug(
                    "Skipping malformed listing item (missing h5 or text-muted)"
                )
                continue
            title_raw = h5.text.strip()
            norm_type = (
                title_raw.split(" - ")[0].strip()
                if " - " in title_raw
                else self._infer_norm_type(title_raw, is_historic=is_historic)
            )
            summary = muted.text.strip()
            links = item.find_all("a", href=True)
            if len(links) < 2:
                continue
            norm_link = links[-1]["href"]
            docs.append(
                {
                    "title": title_raw,
                    "type": norm_type,
                    "summary": summary,
                    "norm_link": norm_link,
                    "document_url": urljoin(self.base_url, norm_link),
                }
            )
        return docs

    async def _get_docs_links(self, url: str, is_historic: bool = False) -> list:
        """Fetch a search-results page and return document dicts."""
        response = await self.http.request(url)
        soup = response.soup()
        self._raise_if_challenge(soup, url=response.url)
        if not soup:
            raise ValueError(f"Malformed ALMT listing response for {url}: empty HTML")
        docs = self._extract_docs_from_soup(soup, is_historic)
        if not docs:
            total = self._get_total_norms(soup, url=response.url)
            if total > 0:
                raise ValueError(
                    f"Malformed ALMT listing response for {url}: reported {total} records but parsed 0 items"
                )
        return docs

    @staticmethod
    def _extract_ficha_field(
        ficha_soup: BeautifulSoup, label: str | re.Pattern[str]
    ) -> str:
        tag = ficha_soup.find("strong", string=label)
        if tag is None:
            return ""
        li = tag.find_parent("li")
        if li is None:
            return ""
        raw_text = li.get_text(" ", strip=True)
        cleaned = (
            label.sub("", raw_text)
            if isinstance(label, re.Pattern)
            else raw_text.replace(label, "")
        )
        return " ".join(cleaned.split())

    async def fetch(self, doc_info: dict) -> Document | None:
        is_historic = doc_info.get("is_historic", False)
        doc_info = dict(doc_info)
        norm_link = doc_info.pop("norm_link", None) or doc_info.get("document_url")
        if not norm_link:
            raise ValueError("Missing MT norm link or document URL")
        date_match = re.search(":(\\d{4}-\\d{2}-\\d{2});", norm_link)
        marco = date_match.group(1) if date_match else ""
        norm_base_url = urljoin(self.base_url, norm_link)
        if is_historic:
            ficha_url = norm_base_url
        else:
            ficha_url = f"{norm_base_url}/ficha-tecnica?exibirAnotacao=1"
        compilado_url = (
            f"{norm_base_url}/compilado?exibirAnotacao=1&marcoHistorico={marco}"
        )
        try:
            async with asyncio.TaskGroup() as tg:
                ficha_task = tg.create_task(self.http.request(ficha_url))
                compilado_task = tg.create_task(self.http.request(compilado_url))
        except ExceptionGroup as eg:
            exc = eg.exceptions[0]
            raise exc from exc.__cause__
        ficha, compilado = ficha_task.result(), compilado_task.result()
        ficha_soup, compilado_soup = ficha.soup(), compilado.soup()
        self._raise_if_challenge(ficha_soup, url=ficha.url)
        self._raise_if_challenge(compilado_soup, url=compilado.url)
        author = self._extract_ficha_field(ficha_soup, re.compile("Autor:|Autores:"))
        publication = self._extract_ficha_field(ficha_soup, "Publicação:")
        date = self._extract_ficha_field(ficha_soup, "Data da promulgação:")
        subject = self._extract_ficha_field(
            ficha_soup, re.compile("Assunto:|Assuntos:")
        )
        tags = self._extract_ficha_field(ficha_soup, "Tags:")
        situation = self._extract_ficha_field(ficha_soup, "Situação:")
        frame = compilado_soup.find("turbo-frame")
        if not frame:
            raise ValueError("turbo-frame not found in compilado page")
        # Site header row ("Horário de compilação", PDF/share buttons) and its <hr>.
        clock = frame.find(string=re.compile("Horário de compilação"))
        header = clock.find_parent("div", class_="row") if clock else None
        if header is not None:
            if (rule := header.find_next_sibling("hr")) is not None:
                rule.decompose()
            header.decompose()
        # ALMT footer uses a misspelled <spam id="rodape-norma-juridica"> tag.
        for rodape in list(frame.find_all(id="rodape-norma-juridica")):
            rodape.decompose()
        strip_html_chrome(frame)
        clean_norm_soup(frame, remove_disclaimers=True, unwrap_links=True)
        summary = doc_info.get("summary", "")
        if summary:
            for _ in range(2):
                before = len(frame.find_all(True))
                remove_summary_element(frame, summary)
                if len(frame.find_all(True)) == before:
                    break
        html_str = str(frame)
        text_markdown = await self.markdown(html=html_str, base_url=compilado_url)
        valid, reason = valid_markdown(text_markdown)
        if not valid:
            raise ValueError(reason)
        doc_data = {
            **doc_info,
            "author": author,
            "publication": publication,
            "date": date,
            "subject": subject,
            "tags": tags,
            "situation": situation or doc_info.get("situation", ""),
            "text_markdown": text_markdown,
            "raw": compilado.content,
            "raw_ext": ".html",
        }
        return Document(**doc_data)

    async def list_documents(self, year: int) -> AsyncIterator[dict]:
        historic = year <= self.max_year_historic
        if historic and self.historic_token is None:
            await self._set_token()
        response = await self.http.request(
            self._build_search_url("", year, 1, historic)
        )
        soup = response.soup()
        total = self._get_total_norms(soup, url=response.url)
        first_docs = self._extract_docs_from_soup(soup, historic)
        if total > 0 and not first_docs:
            raise ValueError(
                f"Malformed ALMT listing response for year={year}: reported {total} records but parsed 0 items"
            )

        async def fetch_page(page: int) -> list[dict]:
            return (
                first_docs
                if page == 1
                else await self._get_docs_links(
                    self._build_search_url("", year, page, historic), historic
                )
            )

        async with aclosing(self.paginate(fetch_page, calc_pages(total, 10))) as refs:
            async for ref in refs:
                yield {
                    "year": year,
                    "situation": DEFAULT_VALID_SITUATION,
                    **ref,
                    "is_historic": historic,
                    "document_url": urljoin(self.base_url, ref["norm_link"]),
                }
