"""Paraná state legislation scraper using zero-loss hybrid official HTTP sources.

Combines Casa Civil (``legislacao.pr.gov.br``) as the authoritative index with
ALEP Official Open Data REST API (plain HTTP ``webservices.assembleia.pr.leg.br``)
for legislative norms and DIOE PR OpenAPI (``api.dioe.pr.gov.br``) for 2023+
Decretos, Resoluções, and Portarias, falling back seamlessly to Casa Civil
whenever an act is unmatched or an accelerator endpoint is unavailable.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import unicodedata
from collections import Counter, OrderedDict, defaultdict
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag

from legisbr.core.convert import (
    bytes_to_markdown,
    clean_markdown,
    clean_norm_soup,
    infer_type_from_title,
    sniff_extension,
    valid_markdown,
    wrap_html,
)
from legisbr.core.document import DocRef, Document, clean_title
from legisbr.core.http import HttpClient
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

# CRITICAL: ALEP Open Data MUST use plain HTTP only; HTTPS (port 443) triggers fail2ban 403.
_ALEP_HOST = "webservices.assembleia.pr.leg.br"
_ALEP_BASE = f"http://{_ALEP_HOST}/api/public"
_DIOE_HOST = "api.dioe.pr.gov.br"
_DIOE_BASE = f"https://{_DIOE_HOST}/transparencia/v1"
_DIOE_DIARIO_EXECUTIVO = 3
_DIOE_DECRETO_CATEGORIA = 18555
_DIOE_MIN_YEAR = 2023
_DIOE_TYPES = frozenset({"Decreto", "Resolução", "Portaria"})
_DIOE_DATE_CACHE_MAX = 400
_FAST_API_RPS = 15.0

TYPES: dict[str, int | str] = {
    "Lei": 1,
    "Lei Complementar": 3,
    "Constituição Estadual": 10,
    "Decreto": 11,
    "Emenda Constitucional": 9,
    "Resolução": 13,
    "Portaria": 14,
    "Decreto Legislativo": "alep:4",
    "Resolução da Assembleia": "alep:3",
}
_ALEP_TYPE_IDS: dict[str, int] = {
    "Lei": 1,
    "Lei Complementar": 2,
    "Resolução da Assembleia": 3,
    "Decreto Legislativo": 4,
    "Emenda Constitucional": 5,
}
_ALEP_ID_TO_TYPE: dict[int, str] = {v: k for k, v in _ALEP_TYPE_IDS.items()}

VALID_SITUATIONS: list[str] = []
INVALID_SITUATIONS: list[str] = []
SITUATIONS = {s: s for s in VALID_SITUATIONS + INVALID_SITUATIONS}

_RE_LIST_ITEMS = re.compile("list_cor_(sim|nao)")
_RE_INVALID = re.compile(r"\bRevogad[ao]\s+(?:pelo|pela|por)\b", re.IGNORECASE)
_RE_HEADER_REVOKED = re.compile(
    r"^\(\s*Revogad[ao]\s+(?:pelo|pela|por)\b[^)]*\)$", re.IGNORECASE
)
_RE_BODY_LABEL = re.compile(
    r"^(?:S[uú]mula\s*:|Art\.?|§|Par[aá]grafo)\b", re.IGNORECASE
)
_RE_ANEXOS_LABEL = re.compile(
    r"(?:^|\r?\n)[ \t]*ANEXOS:[ \t]*(?=$|\r?\n|<)", re.MULTILINE
)
_RE_DISCLAIMER = re.compile(
    r"Este\s+texto\s+n[aã]o\s+substitui\s+o\s+publicado", re.IGNORECASE
)
_RE_TOTAL_PAGES = re.compile(r"P[áa]gina\s+\d+\s+de\s+(\d+)", re.IGNORECASE)
_RE_TOTAL_RECORDS = re.compile(r"Total de (\d+) registros")
_RE_COD_ATO = re.compile(r"codAto=(\d+)")
_RE_ALEP_URL_CODIGO = re.compile(
    r"webservices\.assembleia\.pr\.leg\.br/api/public/norma-legal/(\d+)"
)
_RE_SITE_ERROR = re.compile(r'class="msg_aviso">([^<]*)')
_RE_ACT_ERROR = re.compile(r'class=["\']msg_erro["\'][^>]*>([^<]*)')
_RE_TITLE_DATE_SPLIT = re.compile(r"\s+-\s+|,\s*de\s+", re.IGNORECASE)
_RE_NORM_NUMBER = re.compile(r"(\d+(?:\.\d+)*)(?![A-Za-z]|-[A-Za-z])")
_RE_DIOE_DECRETO_TITLE = re.compile(
    r"^\s*decreto\s+(?:n[º°o.]*\s*)?(\d+(?:\.\d+)*)(?![A-Za-z]|-[A-Za-z])",
    re.IGNORECASE,
)
_RE_BR_DATE = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})")
_RE_ISO_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")

_NUM_TOKEN = r"(?:\d{1,3}(?:\.\d{3})+(?!\d)|\d+)"
_ROMAN_NUMERAL = (
    r"(?=[IVXLCDM])M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})"
)

# Empirically verified canonical agency aliases bridging Casa Civil and DIOE PR.
_DIOE_AGENCY_ALIASES: dict[str, str] = {
    "CC": "CASACIVIL",
    "DG/CC": "CASACIVIL",
    "CASA CIVIL": "CASACIVIL",
    "PRESP": "PARANA ESPORTE",
    "PARANA ESPORTE": "PARANA ESPORTE",
    "SESA-FUNEAS": "FUNEAS",
    "FUNEAS": "FUNEAS",
    "DETRAN/PR": "DETRAN",
    "DETRAN": "DETRAN",
    "AMEP - AGENCIA DE ASSUNTOS METROPOLITANOS DO PARANA": "AMEP",
    "AMEP": "AMEP",
    "IDR - PARANA": "IDR",
    "IDR-PARANA": "IDR",
    "IDR": "IDR",
    "IAT - INSTITUTO AGUA E TERRA": "IAT",
    "IAT": "IAT",
    "SEI": "SEIA",
    "SEIA": "SEIA",
    "FUNDACAO DE APOIO A ATIVIDADE DE SEGURANCA PUBLICA DO PARANA": "FUNDASEG",
    "FUNDASEG": "FUNDASEG",
    "FAASP": "FUNDASEG",
    "CASA MILITAR": "CASA MILITAR",
    "CM": "CASA MILITAR",
    "RECEITA ESTADUAL DO PARANA": "REPR",
    "REPR": "REPR",
    "DTE/SEFA": "SEFA:DTE",
    "SEFA-DOE": "SEFA:DOE",
    "SEFA/DOE": "SEFA:DOE",
    "SEFA/DG": "SEFA:DG",
    "SEIL/DER": "DER",
}
_DIOE_AGENCY_CANONICAL_VALUES: frozenset[str] = frozenset(_DIOE_AGENCY_ALIASES.values())

_DIOE_SUBUNIT_TOKENS: frozenset[str] = frozenset(
    {
        "DEPEN",
        "DEPPEN",
        "DPC",
        "PCP",
        "PMPR",
        "CBMPR",
        "FUNDASEG",
        "FUNDACAO DE APOIO A ATIVIDADE DE SEGURANCA PUBLICA DO PARANA",
        "FUNEAS",
        "FUNDEPAR",
        "DETRAN",
        "DER",
        "APPA",
        "ADAPAR",
        "AGEPAR",
        "IPARDES",
        "IDR",
        "IDR - PARANA",
        "IAT",
        "JUCEPAR",
        "LOTTOPAR",
        "PARANA ESPORTE",
        "CCTG",
        "IPEM",
        "UEL",
        "UEM",
        "UEPG",
        "UENP",
        "UNIOESTE",
        "UNICENTRO",
        "UNESPAR",
        "E-PARANA COMUNICACAO",
    }
)

_RE_DIOE_MULTI_ACT = re.compile(
    r"\b(?:portarias|resolu[çc][õo]es|decretos)\b"
    r"|\b\d+\s+(?:a|e)\s+\d+\b"
    r"|\d+\s*[,;]\s*\d+",
    re.IGNORECASE,
)
_RE_DIOE_NON_ACT = re.compile(
    r"^(?:retifica[çc][ãa]o|errata|aviso\s+de\s+errata"
    r"|extrato\s+(?:de|da)\s+portaria|extrato\s+portaria"
    r"|torna\s+sem\s+efeito|exclus[ãa]o)\b",
    re.IGNORECASE,
)
_RE_DIOE_CONTRADICT_CAT = re.compile(
    r"^(?:DESPACHO|EDITAL|AVISO|TERMO|EXTRATO\s+DE\s+(?:CONTRATO|CONVENIO)|ATO\s+DE)\b"
)
_RE_DIOE_RES_PREFIX = re.compile(r"^(?:RESOLU[ÇC][ÃA]O|RES\.?\s*\d)", re.IGNORECASE)
_RE_DIOE_PORT_PREFIX = re.compile(r"^PORTARIA\b", re.IGNORECASE)
_RE_DIOE_RES_NORM = re.compile(r"^RESOLU[ÇC][ÃAÂ]O\b")
_RE_DIOE_PORT_NORM = re.compile(r"^PORTARIA\b")
_RE_DIOE_HEAD_SPLIT = re.compile(
    r"\s+[-–—]\s+|,\s*de\s+|\b\d{2}\.\d{3}\.\d{3}-\d\b", re.IGNORECASE
)
_RE_DIOE_LEAD_INDEX = re.compile(r"^\d{1,2}\.?\s+(?=(?:Resolu|Portar))", re.IGNORECASE)
_RE_DIOE_LEAD_CEF = re.compile(r"^(?:CEF_)(?=Res)", re.IGNORECASE)
_RE_DIOE_INLINE_DATE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")
_RE_DIOE_TRAILING_YEAR = re.compile(r"(?<=\d)[./_-](?:20\d{2}|[23]\d)(?=\b|_|\s|$|-)")
_RE_DIOE_NUM_TOKENS = re.compile(_NUM_TOKEN)
_RE_DIOE_TITLE_PARSE = re.compile(
    rf"^(?:RESOLU[ÇC][ÃAÂ]O|RESOLU\.?|RES\.?(?=\s|\d|\b)|PORTARIA|PORT\.?(?=\s|\d|\b))\s*"
    rf"(?:CONJUNTA\s+)?"
    rf"(?:(?!N[º°O.]*(?:\s|\d))[A-Z][A-Z0-9/.-]{{0,18}}\s+)?"
    rf"(?:N[º°O.]*\s*)?"
    rf"({_NUM_TOKEN})"
    rf"(?:\s*([./-])\s*(\d{{1,4}}))?",
    re.IGNORECASE,
)
_RE_DIOE_BARE_NUM_YEAR = re.compile(rf"({_NUM_TOKEN})([./])(20\d{{2}})")

_RE_CC_DATE_SPLIT = re.compile(r"\s+-\s+\d{1,2}\s+de\s+|\s*,\s*de\s+", re.IGNORECASE)
_RE_CC_TRAIL_PAREN = re.compile(r"\s*\([^)]*\)\s*$")
_RE_CC_TRAIL_REPUB = re.compile(r"\s+REPUBLICAD[AO]\b.*$", re.IGNORECASE)
_RE_CC_TYPE_PREFIX = re.compile(
    r"^(?:AVISO\s+DE\s+ERRATA\s*-\s*)?(?:RESOLU[ÇC][ÃA]O|PORTARIA)\s+",
    re.IGNORECASE,
)
_RE_CC_CONJUNTA_PREFIX = re.compile(r"^CONJUNTA\s+", re.IGNORECASE)
_RE_CC_NUM_PREFIX = re.compile(r"^n[º°o.]*\s*", re.IGNORECASE)
_RE_CC_NUM_SUFFIX = re.compile(r"\s+n[º°o.]*$", re.IGNORECASE)
_RE_CC_NUM_FIRST = re.compile(
    rf"^(?:n[º°o.]*\s*)?({_NUM_TOKEN})(?:([./-])(\d{{1,4}}))?(?:\s*[-/ ]\s*(.+))?$",
    re.IGNORECASE,
)
_RE_CC_AG_FIRST = re.compile(
    rf"^([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9/._ -]*?)\s+(?:n[º°o.]*\s*)?({_NUM_TOKEN})"
    rf"(?:([./-])(\d{{1,4}}))?(?:\s|$|-|/)",
    re.IGNORECASE,
)
_RE_CC_AG_NOSPACE = re.compile(
    rf"^([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9/._ -]*?)\s+n[º°o.]*({_NUM_TOKEN})"
    rf"(?:([./-])(\d{{1,4}}))?",
    re.IGNORECASE,
)
_RE_CC_YEAR_TOKEN = re.compile(r"\b(20\d{2})\b")

# Runtime quality gates & HTML vs plain-text detection for DIOE Texto payloads.
_RE_DOUBLED_ACCENT = re.compile(r"([ÇçÃãÕõÁáÉéÍíÓóÚúÂâÊêÔôº])\1")
_RE_DIOE_HTML_MARKUP = re.compile(
    r"<!doctype\s|<(?:/?)(?:html|head|body|p|div|pre|table|tr|td|th|br|h[1-6]|ul|ol|li|article|section)(?=[\s/>])",
    re.IGNORECASE,
)

# Plain-text paragraph reflow patterns for line-wrapped DIOE legal texts.
_RE_PLAIN_HARD_START = re.compile(
    rf"^(?:"
    rf"(?i:(?:Artigo|Art\.?)\s*\d+)"
    rf"|§\s*(?:\d+|(?i:[uú]nico\b))"
    rf"|(?i:Par[aá]grafo\s+(?:[uú]nico\b|\d+))"
    rf"|(?:T[ÍI]TULO|CAP[ÍI]TULO|SE[ÇC][ÃA]O|SUBSE[ÇC][ÃA]O|LIVRO|TABELA|QUADRO|DISPOSI[ÇC][ÕO]ES)\b"
    rf"|(?:ANEXO\b|(?i:Anexo\s+(?:[àa]\s+|[IVXLCDM\d]+\b)))"
    rf"|(?i:S[uú]mula\s*:|Ementa\s*:)"
    rf"|(?i:CONSIDERANDO\b)"
    rf"|(?i:(?:RESOLVE|RESOLVEM|DECRETA|DETERMINA|CREDENCIAR|DESIGNAR|EXONERAR|NOMEAR|AUTORIZAR|HOMOLOGAR|DISPENSAR|INSTITUIR|REVOGAR)\s*:)"
    rf"|{_ROMAN_NUMERAL}\s*[-–—]\s+"
    rf"|[a-z]\)\s+"
    rf"|[•●▪]\s+"
    rf"|(?i:(?:Publique-se|Registre-se|Anote-se|Cumpra-se|Comunique-se|Intime-se|D[eê]-se\s+ci[eê]ncia)\b)"
    rf"|(?i:\(?\s*(?:Datado\s+e\s+)?assinado\s+(?:eletronicamente|digitalmente)\b)"
    rf"|[A-ZÀ-Þ][A-Za-zÀ-ÿ\s.-]{{1,35}},\s*(?i:\d{{1,2}}\s+de\s+[A-Za-zçÇ]+\s+de\s+\d{{4}}|datado\s+e\s+assinado)"
    rf"|Total(?:\s+Geral)?\b"
    rf")"
)
_RE_PLAIN_CLOSING_START = re.compile(
    r"^(?:"
    r"(?i:(?:Publique-se|Registre-se|Anote-se|Cumpra-se|Comunique-se)\b)"
    r"|(?i:\(?\s*(?:Datado\s+e\s+)?assinado\s+(?:eletronicamente|digitalmente)\b)"
    r"|[A-ZÀ-Þ][A-Za-zÀ-ÿ\s.-]{1,35},\s*(?i:\d{1,2}\s+de\s+[A-Za-zçÇ]+\s+de\s+\d{4}|datado\s+e\s+assinado)"
    r")"
)
_RE_PLAIN_RESET_CLOSING = re.compile(
    r"^(?:ANEXO|T[ÍI]TULO|CAP[ÍI]TULO|(?i:Anexo\s+[àa]\s+)|(?i:Art\.?\s*\d))"
)
_RE_PLAIN_STANDALONE_HEADING = re.compile(
    r"^(?:"
    r"(?i:(?:RESOLU[ÇC][ÃA]O|PORTARIA|DECRETO|LEI|INSTRU[ÇC][ÃA]O\s+NORMATIVA|DELIBERA[ÇC][ÃA]O)\s+"
    r"(?:CONJUNTA\s+)?(?:[A-Z0-9/.-]+\s+)?(?:N[º°O.]*\s*)?\d+)"
    r"|(?:ANEXO|T[ÍI]TULO|CAP[ÍI]TULO|SE[ÇC][ÃA]O|SUBSE[ÇC][ÃA]O)\b"
    r")"
)
_RE_PLAIN_ABBREV_END = re.compile(
    r"(?:(?i:\b(?:n|no|nº|art|arts|inc|par|fl|fls|pág|pag|sr|sra|dr|dra|ex|etc|obs|ref|proc|tel|min|máx|max)\.)|\b[A-Z]\.)$"
)
_RE_PLAIN_TABULAR_END = re.compile(
    r"(?:\d+,\d{2}|\d{1,3}\.\s*[xX\d]{3}\.\s*[xX\d]{3}\s*-[xX\d]{1,2}|\d{2}/\d{2}/\d{4})$"
)
_RE_PLAIN_CONT_WORD = re.compile(
    r"(?:[,–—-]|(?i:\b(?:de|da|do|das|dos|e|ou|em|a|o|os|as|no|na|nos|nas|com|por|para|que|ao|à|às|aos|pelo|pela|pelos|pelas|sob|sobre|entre|até|sem|se|um|uma|uns|umas|seu|sua|seus|suas|nº|n\.º|n°|art|artigo|lei|decreto|portaria|resolução)))$"
)


@dataclass(frozen=True, slots=True)
class _DioeEntry:
    """Lightweight parsed DIOE materia index entry cached per publication date."""

    kind: str
    agency: str
    num: str
    act_year: str
    conjunta: bool
    eid: str
    proto: str


@dataclass(frozen=True, slots=True)
class _ParsedCcRow:
    """Parsed Casa Civil Resolução/Portaria epígrafe for strict DIOE matching."""

    agency: str
    num: str
    act_year: str
    conjunta: bool
    repub: bool
    nao_pub: bool


def _norm_dioe_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped).strip().upper()


def _canon_dioe_agency(raw: str) -> str:
    n = _norm_dioe_text(raw)
    if not n:
        return ""
    if n in _DIOE_AGENCY_ALIASES:
        return _DIOE_AGENCY_ALIASES[n]
    head = n.split(" - ", 1)[0].strip()
    if head in _DIOE_AGENCY_ALIASES:
        return _DIOE_AGENCY_ALIASES[head]
    return n


def _split_num_and_year(raw_num: str, sep: str, raw_yr: str) -> tuple[str, str]:
    """Normalize ``(num, act_year)``, handling dot-year and UEPG ``YYYY.NNN``."""
    digits_num = raw_num.replace(".", "")
    if (
        sep == "."
        and len(digits_num) == 4
        and digits_num.startswith("20")
        and raw_yr
        and len(raw_yr) <= 4
        and not (len(raw_yr) == 4 and raw_yr.startswith("20"))
        and not (len(raw_yr) == 2 and "20" <= raw_yr <= "39")
    ):
        return (str(int(raw_yr)), digits_num)

    num = str(int(digits_num))
    act_year = ""
    if raw_yr:
        if len(raw_yr) == 4 and raw_yr.startswith("20"):
            act_year = raw_yr
        elif len(raw_yr) == 2 and "20" <= raw_yr <= "39":
            act_year = "20" + raw_yr
    return (num, act_year)


def _has_multiple_act_numbers(mtit: str) -> bool:
    """Reject multi-act bundles like ``Res_2859_2860_2025`` or ``PORTARIAS 274 A 402``."""
    if _RE_DIOE_MULTI_ACT.search(mtit):
        return True
    head = _RE_DIOE_HEAD_SPLIT.split(mtit, maxsplit=1)[0]
    head = _RE_DIOE_LEAD_INDEX.sub("", head)
    head = _RE_DIOE_INLINE_DATE.sub("", head)
    head = _RE_DIOE_TRAILING_YEAR.sub("", head)
    nums = [
        tok
        for tok in _RE_DIOE_NUM_TOKENS.findall(head)
        if not (len(tok) == 4 and tok.isdigit() and 2015 <= int(tok) <= 2039)
    ]
    return len(nums) >= 2


def _parse_cc_res_port_row(row: dict[str, Any]) -> _ParsedCcRow:
    """Parse canonical ``(agency, num, act_year, flags)`` from a Casa Civil row."""
    title = str(row.get("title") or "").strip()
    title_norm = _norm_dioe_text(title)
    nao_pub = "NAO PUBLICADO" in title_norm
    repub = any(w in title_norm for w in ("REPUBLICAD", "ERRATA", "RETIFIC"))
    conjunta = "CONJUNTA" in title_norm

    head = _RE_CC_DATE_SPLIT.split(title, maxsplit=1)[0].strip()
    head = _RE_CC_TRAIL_PAREN.sub("", head).strip()
    head = _RE_CC_TRAIL_REPUB.sub("", head).strip()
    body = _RE_CC_TYPE_PREFIX.sub("", head).strip()
    body_nc = _RE_CC_CONJUNTA_PREFIX.sub("", body).strip()

    agency_raw = ""
    num = ""
    act_year = ""

    m_num_first = _RE_CC_NUM_FIRST.match(body_nc)
    m_ag_first = _RE_CC_AG_FIRST.match(body_nc)
    m_ag_nospace = _RE_CC_AG_NOSPACE.match(body_nc)

    body_no_n = _RE_CC_NUM_PREFIX.sub("", body_nc)
    if body_no_n and body_no_n[0].isdigit() and m_num_first:
        num, act_year = _split_num_and_year(
            m_num_first.group(1),
            m_num_first.group(2) or "",
            m_num_first.group(3) or "",
        )
        tail = (m_num_first.group(4) or "").strip()
        if tail:
            parts = [
                p.strip()
                for p in re.split(r"[/\- ]+", _norm_dioe_text(tail))
                if p.strip()
            ]
            agency_raw = parts[-1] if parts else tail
    elif m_ag_first:
        agency_raw = _RE_CC_NUM_SUFFIX.sub("", m_ag_first.group(1).strip()).strip()
        num, act_year = _split_num_and_year(
            m_ag_first.group(2),
            m_ag_first.group(3) or "",
            m_ag_first.group(4) or "",
        )
    elif m_ag_nospace:
        agency_raw = m_ag_nospace.group(1).strip()
        num, act_year = _split_num_and_year(
            m_ag_nospace.group(2),
            m_ag_nospace.group(3) or "",
            m_ag_nospace.group(4) or "",
        )

    agency_canon = _canon_dioe_agency(agency_raw)
    if (
        conjunta
        and "/" in agency_canon
        and agency_canon not in _DIOE_AGENCY_CANONICAL_VALUES
    ):
        agency_canon = _canon_dioe_agency(agency_canon.split("/", 1)[0])

    if not act_year:
        if ym := _RE_CC_YEAR_TOKEN.search(title):
            act_year = ym.group(1)

    return _ParsedCcRow(
        agency=agency_canon,
        num=num,
        act_year=act_year,
        conjunta=conjunta,
        repub=repub,
        nao_pub=nao_pub,
    )


def _parse_dioe_entry(entry: dict[str, Any], eid_str: str) -> _DioeEntry | None:
    """Parse one raw unfiltered DIOE materia into a compact ``_DioeEntry``."""
    cat = entry.get("Categoria") if isinstance(entry.get("Categoria"), dict) else {}
    cl = entry.get("Cliente") if isinstance(entry.get("Cliente"), dict) else {}
    mat = entry["Materia"] if isinstance(entry.get("Materia"), dict) else entry

    proto = mat.get("protocolo")
    if proto is None:
        proto = mat.get("Protocolo")
    if proto is None:
        return None
    proto_str = str(proto)

    mtit = str(mat.get("titulo") or mat.get("Titulo") or "").strip()
    if not mtit:
        return None
    mtit_n = _norm_dioe_text(mtit)

    # 1. Decreto entries live strictly in Categoria 18555.
    raw_cat_id = cat.get("id")
    if raw_cat_id == _DIOE_DECRETO_CATEGORIA or str(raw_cat_id) == str(
        _DIOE_DECRETO_CATEGORIA
    ):
        if _has_multiple_act_numbers(mtit):
            return None
        if _RE_DIOE_NON_ACT.search(mtit):
            return None
        if any(w in mtit_n for w in ("REPUBLICA", "RETIFIC", "ERRATA")):
            return None
        m_dec = _RE_DIOE_DECRETO_TITLE.match(mtit)
        if not m_dec:
            return None
        norm_num = str(int(normalize_number(m_dec.group(1))))
        return _DioeEntry(
            kind="Decreto",
            agency="CASACIVIL",
            num=norm_num,
            act_year="",
            conjunta=False,
            eid=eid_str,
            proto=proto_str,
        )

    # 2. Strict single-act Resolução / Portaria parsing.
    cname = _norm_dioe_text(str(cat.get("nome") or ""))
    cfull = _norm_dioe_text(str(cat.get("nome_completo") or ""))
    cl_nf = _norm_dioe_text(str(cl.get("nome_fantasia") or ""))
    cl_nm = _norm_dioe_text(str(cl.get("nome") or ""))

    kind = ""
    if "RESOLU" in cname:
        kind = "Resolução"
    elif "PORTAR" in cname:
        kind = "Portaria"
    elif _RE_DIOE_RES_PREFIX.match(mtit):
        kind = "Resolução"
    elif _RE_DIOE_PORT_PREFIX.match(mtit):
        kind = "Portaria"
    else:
        return None

    if _RE_DIOE_CONTRADICT_CAT.match(mtit_n):
        return None
    if _RE_DIOE_RES_NORM.match(mtit_n):
        kind = "Resolução"
    elif _RE_DIOE_PORT_NORM.match(mtit_n):
        kind = "Portaria"

    if _has_multiple_act_numbers(mtit):
        return None
    if _RE_DIOE_NON_ACT.search(mtit):
        return None
    if any(w in mtit_n for w in ("META4", "REPUBLICA", "RETIFICAD", "ERRATA")):
        return None

    cat_segs = [s.strip() for s in cfull.split(";") if s.strip()]
    agency_segs = cat_segs[:-1] if cat_segs else []

    agency = ""
    if agency_segs and agency_segs[-1] in _DIOE_SUBUNIT_TOKENS:
        agency = _canon_dioe_agency(agency_segs[-1])
    if not agency:
        agency = _canon_dioe_agency(cl_nf or cl_nm)

    if agency == "SEFA" and kind == "Portaria":
        if "DTE" in mtit_n:
            agency = "SEFA:DTE"
        elif "DOE" in mtit_n:
            agency = "SEFA:DOE"
        elif "SEFA/DG" in mtit_n or "DG/SEFA" in mtit_n or "EXTRATO" in mtit_n:
            agency = "SEFA:DG"
    if agency == "SEEC" and "CONSEC" in mtit_n:
        agency = "CONSEC"
    if agency == "SEPL" and "CPAR" in mtit_n:
        agency = "CPAR"

    clean_t = _RE_DIOE_LEAD_INDEX.sub("", mtit)
    clean_t = _RE_DIOE_LEAD_CEF.sub("", clean_t)
    clean_t = clean_t.replace("_", " ")

    conjunta = "CONJUNTA" in mtit_n
    num = ""
    act_year = ""

    m = _RE_DIOE_TITLE_PARSE.match(clean_t)
    if m:
        num, act_year = _split_num_and_year(
            m.group(1), m.group(2) or "", m.group(3) or ""
        )
    elif m2 := _RE_DIOE_BARE_NUM_YEAR.fullmatch(clean_t.strip()):
        num, act_year = _split_num_and_year(m2.group(1), m2.group(2), m2.group(3))

    if not num:
        return None

    return _DioeEntry(
        kind=kind,
        agency=agency,
        num=num,
        act_year=act_year,
        conjunta=conjunta,
        eid=eid_str,
        proto=proto_str,
    )


def _match_cc_row_to_dioe(
    iso_date: str | None,
    kind: str,
    parsed: _ParsedCcRow,
    cc_dan_counts: Counter[tuple[str, str, str]],
    dioe_by_dan: dict[tuple[str, str, str, str], list[_DioeEntry]],
) -> tuple[str, str] | None:
    """Return ``(eid, proto)`` only on strict 1-to-1 ``(date, kind, agency, num)`` match."""
    if (
        not iso_date
        or parsed.nao_pub
        or parsed.repub
        or not parsed.agency
        or not parsed.num
        or cc_dan_counts[(iso_date, parsed.agency, parsed.num)] != 1
    ):
        return None
    cands = dioe_by_dan.get((iso_date, kind, parsed.agency, parsed.num), [])
    if len(cands) > 1:
        cands = [c for c in cands if c.conjunta == parsed.conjunta] or cands
    if len(cands) > 1 and parsed.act_year:
        cands = [
            c for c in cands if not c.act_year or c.act_year == parsed.act_year
        ] or cands
    if len(cands) != 1:
        return None
    cand = cands[0]
    if cand.conjunta != parsed.conjunta:
        return None
    if cand.act_year and parsed.act_year and cand.act_year != parsed.act_year:
        return None
    return (cand.eid, cand.proto)


def _match_cc_decreto_to_dioe(
    title: str,
    iso_date: str | None,
    norm_num: str | None,
    cc_date_num_counts: Counter[tuple[str, str]],
    cc_num_counts: Counter[str],
    dioe_by_date_num: dict[tuple[str, str], list[tuple[str, str]]],
    dioe_by_num: dict[str, list[tuple[str, str]]],
) -> tuple[str, str] | None:
    """Return ``(eid, proto)`` only on unambiguous 1-to-1 Decreto match."""
    if not norm_num:
        return None
    title_norm = _norm_dioe_text(title)
    if any(w in title_norm for w in ("NAO PUBLICAD", "REPUBLICA", "RETIFIC", "ERRATA")):
        return None
    if iso_date is not None:
        date_cands = dioe_by_date_num.get((iso_date, norm_num), [])
        if date_cands:
            if len(date_cands) == 1 and cc_date_num_counts[(iso_date, norm_num)] == 1:
                return date_cands[0]
            return None
    if cc_num_counts[norm_num] != 1:
        return None
    num_cands = dioe_by_num.get(norm_num, [])
    if len(num_cands) == 1:
        return num_cands[0]
    return None


def _reflow_dioe_plain_text(texto: str) -> str:
    """Reflow line-wrapped plain-text DIOE acts into structured legal Markdown."""
    normalized = texto.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n\n")
    paragraphs: list[str] = []
    cur_para = ""
    prev_line = ""
    in_closing = False
    para_lines = 0

    def _flush() -> None:
        nonlocal cur_para, prev_line, para_lines
        if cur_para:
            paragraphs.append(cur_para)
            cur_para = ""
            prev_line = ""
            para_lines = 0

    for raw in normalized.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw).strip()
        if not line:
            _flush()
            in_closing = False
            continue
        if len(line) < 300 and _RE_DISCLAIMER.search(line):
            continue
        if _RE_PLAIN_CLOSING_START.match(line):
            in_closing = True
        elif _RE_PLAIN_RESET_CLOSING.match(line):
            in_closing = False

        if not cur_para:
            cur_para = line
            prev_line = line
            para_lines = 1
            continue

        should_break = False
        if in_closing and len(prev_line) < 85:
            should_break = True
        elif _RE_PLAIN_HARD_START.match(line):
            should_break = True
        elif prev_line[-1] in ":;!?":
            should_break = True
        elif prev_line.endswith(".") and not _RE_PLAIN_ABBREV_END.search(prev_line):
            should_break = True
        elif (
            para_lines == 1
            and _RE_PLAIN_STANDALONE_HEADING.match(prev_line)
            and not _RE_PLAIN_CONT_WORD.search(prev_line)
        ):
            should_break = True
        elif _RE_PLAIN_TABULAR_END.search(prev_line) or _RE_PLAIN_TABULAR_END.search(
            line
        ):
            should_break = True
        elif (
            len(prev_line) <= 42
            and not _RE_PLAIN_CONT_WORD.search(prev_line)
            and not line[0].islower()
            and not cur_para.startswith(("Súmula:", "Ementa:", "SÚMULA:", "EMENTA:"))
        ):
            should_break = True

        if should_break:
            _flush()
            cur_para = line
            prev_line = line
            para_lines = 1
        else:
            if cur_para.endswith("-") and not cur_para.endswith(" -"):
                cur_para = cur_para + line
            else:
                cur_para = f"{cur_para} {line}"
            prev_line = line
            para_lines += 1

    _flush()
    return clean_markdown("\n\n".join(paragraphs))


def _codigo_sort_key(value: Any) -> tuple[int, str]:
    text = str(value or "").strip()
    return (int(text), text) if text.isdigit() else (-1, text)


def _normalize_alep_number(raw: Any) -> str | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return str(raw) if raw >= 0 else None
    text = str(raw).strip()
    if not text:
        return None
    head = text.split("/", 1)[0].strip()
    if re.search(r"[A-Za-z]", head):
        return None
    norm = normalize_number(head)
    return str(int(norm)) if norm else None


def _extract_norm_number(title: str) -> str | None:
    head = _RE_TITLE_DATE_SPLIT.split(title, maxsplit=1)[0]
    match = _RE_NORM_NUMBER.search(head)
    if not match:
        return None
    norm = normalize_number(match.group(1))
    return str(int(norm)) if norm else None


def _parse_iso_date(raw: Any) -> str | None:
    text = str(raw or "").strip()
    if not text:
        return None
    if m := _RE_BR_DATE.search(text):
        day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{year:04d}-{month:02d}-{day:02d}"
    if m := _RE_ISO_DATE.search(text):
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return None


def _index_alep_items(
    items: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Index ALEP items by normalized integer number, preferring highest ``codigo``."""
    by_number: dict[str, dict[str, Any]] = {}
    unindexed: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict) or item.get("codigo") is None:
            continue
        norm_num = _normalize_alep_number(item.get("numero"))
        if norm_num is None:
            unindexed.append(item)
            continue
        existing = by_number.get(norm_num)
        if existing is None or _codigo_sort_key(item.get("codigo")) > _codigo_sort_key(
            existing.get("codigo")
        ):
            by_number[norm_num] = item
    return by_number, unindexed


class ParanaCVScraper(BaseScraper):
    """Scraper for Paraná state legislation (Casa Civil + ALEP + DIOE PR).

    Year start (earliest on source): 1947 (ALEP) / 2025 (Casa Civil default)

    Lists each Casa Civil type and year with one unpaginated request to
    ``listarAtosAno.do``, enriches matching legislative acts via ALEP Open Data
    and 2023+ Decretos, Resoluções, and Portarias via DIOE PR OpenAPI, emits
    ALEP-only acts, and falls back seamlessly to Casa Civil HTML whenever an act
    is unmatched or unavailable.
    """

    types = TYPES
    situations = SITUATIONS
    name = "PARANA"
    base_url = "https://www.legislacao.pr.gov.br"
    capabilities = SearchCapabilities(
        native_year=True,
        native_type=True,
        native_number=True,
        native_text=True,
        direct_id=True,
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._cc_sem = asyncio.Semaphore(2)
        self._dioe_sem = asyncio.Semaphore(8)
        self._dioe_date_cache: OrderedDict[str, tuple[_DioeEntry, ...]] = OrderedDict()
        self._dioe_date_inflight: dict[
            str, tuple[asyncio.Event, list[tuple[_DioeEntry, ...]]]
        ] = {}
        self._host_rates_configured = False

    def _ensure_host_rates(self) -> None:
        if self._host_rates_configured:
            return
        self._host_rates_configured = True
        set_host_rps = getattr(self.http, "set_host_rps", None)
        if callable(set_host_rps):
            set_host_rps(_ALEP_HOST, _FAST_API_RPS)
            set_host_rps(_DIOE_HOST, _FAST_API_RPS)

    async def setup(self) -> None:
        self._ensure_host_rates()

    async def _request_fast(self, url: str, method: str = "GET", **kwargs: Any) -> Any:
        """Issue a direct (non-proxied) request to fast official APIs (ALEP / DIOE)."""
        self._ensure_host_rates()
        if (
            isinstance(self.http, HttpClient)
            or getattr(self.http, "proxy_service", None) is not None
        ):
            kwargs.setdefault("use_proxy", False)
        return await self.http.request(url, method=method, **kwargs)

    async def _request_casa_civil(self, url: str, **kwargs: Any) -> Any:
        """Guard direct-IP Casa Civil fetches to <=2 concurrent requests when unproxied."""
        if getattr(self.http, "proxy_service", None) is None:
            async with self._cc_sem:
                return await self.http.request(url, **kwargs)
        return await self.http.request(url, **kwargs)

    @staticmethod
    def _extract_cod_ato(doc_info: dict[str, Any]) -> str:
        raw_id = str(doc_info.get("id") or "").strip()
        if raw_id and not raw_id.startswith("alep:"):
            return raw_id
        match = _RE_COD_ATO.search(str(doc_info.get("document_url") or ""))
        return match.group(1) if match else ""

    @staticmethod
    def _parse_results_table(soup: BeautifulSoup) -> list[dict[str, str]]:
        """Extract document metadata from the results table."""
        table = soup.find("table", id="list_tabela")
        if not table:
            return []
        docs: list[dict[str, str]] = []
        for row in table.find_all("tr", class_=_RE_LIST_ITEMS):
            tds = row.find_all("td")
            link_tag = tds[0].find("a", href=True) if len(tds) >= 4 else None
            match = _RE_COD_ATO.search(link_tag["href"]) if link_tag else None
            if not match:
                continue
            docs.append(
                {
                    "id": match.group(1),
                    "title": tds[1].text.strip(),
                    "summary": tds[2].text.strip(),
                    "date": tds[3].text.strip(),
                }
            )
        return docs

    @staticmethod
    def _clean_form_html(form: Tag) -> str:
        """Strip Paraná attachment table, disclaimer footer, Voltar button, and ANEXOS chrome."""
        table = form.find("table", id="list_tabela")
        if isinstance(table, Tag):
            table.decompose()
        for inp in list(form.find_all("input")):
            if not inp.decomposed:
                inp.decompose()
        for p in list(form.find_all("p")):
            if p.decomposed:
                continue
            txt = " ".join(p.get_text(" ", strip=True).split())
            if len(txt) < 300 and _RE_DISCLAIMER.search(txt):
                prev = p.find_previous_sibling()
                if isinstance(prev, Tag) and prev.name == "hr":
                    prev.decompose()
                p.decompose()
        clean_norm_soup(
            form,
            remove_disclaimers=True,
            unwrap_links=False,
            remove_images=False,
            remove_empty_tags=True,
            remove_style_tags=True,
            remove_script_tags=True,
        )
        html_string = _RE_ANEXOS_LABEL.sub("", str(form)).strip()
        html_string = html_string.replace("javascript:listarAssinaturas();", "")
        return wrap_html(html_string)

    async def _request_casa_civil_act(
        self, html_link: str
    ) -> tuple[Any, BeautifulSoup, Tag]:
        """Fetch a Casa Civil act page, retrying ``tipoVisualizacao=original`` on XML errors."""
        response = await self._request_casa_civil(html_link)
        html = response.text
        if error := _RE_SITE_ERROR.search(html):
            raise ValueError(
                f"Paraná act display failed: {error.group(1).strip() or 'msg_aviso'}"
            )
        if act_error := _RE_ACT_ERROR.search(html):
            logger.debug(
                "PARANA: Casa Civil default view failed for %s (%s); retrying tipoVisualizacao=original",
                html_link,
                act_error.group(1).strip(),
            )
            response = await self._request_casa_civil(
                f"{html_link}&tipoVisualizacao=original"
            )
            html = response.text
            if error := _RE_SITE_ERROR.search(html):
                raise ValueError(
                    f"Paraná act display failed: {error.group(1).strip() or 'msg_aviso'}"
                )
            if error := _RE_ACT_ERROR.search(html):
                raise ValueError(
                    f"Paraná act display failed: {error.group(1).strip() or 'msg_erro'}"
                )
        soup = response.soup()
        form = soup.find("form", attrs={"name": "pesquisarAtoForm"})
        if not isinstance(form, Tag):
            raise ValueError("No pesquisarAtoForm found")
        return (response, soup, form)

    async def _fetch_casa_civil(self, doc_info: dict[str, Any]) -> Document:
        """Fetch a single act's HTML from Casa Civil and convert to markdown."""
        cod_ato = self._extract_cod_ato(doc_info)
        if not cod_ato:
            raise ValueError("Missing Paraná act id (codAto)")
        html_link = urljoin(
            self.base_url, f"/legislacao/pesquisarAto.do?action=exibir&codAto={cod_ato}"
        )
        response, soup, form = await self._request_casa_civil_act(html_link)
        situation = self._infer_situation(soup)
        html_string = self._clean_form_html(form)
        text_markdown = (
            await self.markdown(html=html_string, base_url=html_link)
        ).strip()
        valid, reason = valid_markdown(text_markdown)
        if not valid:
            raise ValueError(f"Invalid markdown: {reason}")
        result = {
            **doc_info,
            "text_markdown": text_markdown,
            "document_url": html_link,
            "situation": situation,
            "raw": response.content,
            "raw_ext": ".html",
        }
        return Document(**result)

    async def _fetch_alep(self, doc_info: dict[str, Any], alep_codigo: str) -> Document:
        """Fetch an act's official PDF from ALEP Open Data (plain HTTP)."""
        detail_url = f"{_ALEP_BASE}/norma-legal/{alep_codigo}"
        detail_resp = await self._request_fast(detail_url)
        detail_data = detail_resp.json()
        val = detail_data.get("valor") if isinstance(detail_data, dict) else None
        if not isinstance(val, dict):
            val = detail_data if isinstance(detail_data, dict) else {}

        download_url: str | None = None
        if val.get("nomeArquivo") or val.get("nomeArquivoAtual"):
            download_url = f"{_ALEP_BASE}/norma-legal/imprimir/{alep_codigo}"
        else:
            movs = [
                mov
                for mov in (val.get("movimentacoes") or [])
                if isinstance(mov, dict)
                and mov.get("nomeArquivo")
                and mov.get("codigo") is not None
            ]
            if movs:
                latest_mov = max(
                    movs,
                    key=lambda m: (
                        str(m.get("data") or ""),
                        str(m.get("dataLancamento") or ""),
                        _codigo_sort_key(m.get("codigo")),
                    ),
                )
                download_url = f"{_ALEP_BASE}/norma-legal/imprimir-movimentacao/{latest_mov['codigo']}"

        if not download_url:
            raise ValueError(f"ALEP norm {alep_codigo} has no downloadable file")

        dl_resp = await self._request_fast(download_url)
        dl_data = dl_resp.json()
        if not isinstance(dl_data, dict) or dl_data.get("sucesso") is False:
            raise ValueError(f"ALEP download failed for norm {alep_codigo}")
        arquivo_b64 = dl_data.get("arquivo")
        if not isinstance(arquivo_b64, str) or not arquivo_b64.strip():
            raise ValueError(f"ALEP returned empty file for norm {alep_codigo}")

        pdf_bytes = base64.b64decode(arquivo_b64)
        ext = sniff_extension(pdf_bytes) or ".pdf"
        text_markdown = (
            await bytes_to_markdown(
                pdf_bytes,
                "application/pdf" if ext == ".pdf" else "application/octet-stream",
                download_url,
                self.http,
                self.ocr,
                pdf_executor=self.pdf_executor,
                pdf_workers=self.pdf_workers,
            )
        ).strip()
        valid, reason = valid_markdown(text_markdown)
        if not valid:
            raise ValueError(f"Invalid ALEP markdown: {reason}")
        canonical_url = str(doc_info.get("document_url") or detail_url)
        result = {
            **doc_info,
            "document_url": canonical_url,
            "situation": doc_info.get("situation") or DEFAULT_VALID_SITUATION,
            "text_markdown": text_markdown,
            "raw": pdf_bytes,
            "raw_ext": ext,
        }
        return Document(**result)

    async def _fetch_dioe(
        self, doc_info: dict[str, Any], eid: str, proto: str
    ) -> Document:
        """Fetch an act's official text (HTML or plain text) from DIOE PR OpenAPI."""
        dioe_url = (
            f"{_DIOE_BASE}/diarios/{_DIOE_DIARIO_EXECUTIVO}"
            f"/edicoes/{eid}/materias/{proto}"
        )
        response = await self._request_fast(dioe_url)
        data = response.json()
        texto = data.get("Texto") if isinstance(data, dict) else None
        if (
            not isinstance(texto, str)
            or len(texto.strip()) <= 100
            or "Arquivo não encontrado" in texto
        ):
            raise ValueError(f"DIOE materia {eid}/{proto} has no usable Texto")
        if "\ufffd" in texto:
            raise ValueError(f"DIOE materia {eid}/{proto} has corrupted UTF-8")
        if len(_RE_DOUBLED_ACCENT.findall(texto)) >= 3:
            raise ValueError(
                f"DIOE materia {eid}/{proto} has doubled-accent RTF corruption"
            )
        texto_lower = texto.lower()
        if "snoovrlp" in texto_lower or "\\pard" in texto_lower:
            raise ValueError(
                f"DIOE materia {eid}/{proto} contains leaked RTF control words"
            )
        canonical_url = str(doc_info.get("document_url") or dioe_url)
        raw_bytes = texto.encode("utf-8")
        ref = {
            **doc_info,
            "situation": doc_info.get("situation") or DEFAULT_VALID_SITUATION,
        }
        if _RE_DIOE_HTML_MARKUP.search(texto):
            text_markdown = (await self.markdown(html=texto, base_url=dioe_url)).strip()
            valid, reason = valid_markdown(text_markdown)
            if not valid:
                raise ValueError(f"Invalid DIOE HTML markdown: {reason}")
            cleaned_ref = {k: v for k, v in ref.items() if not k.startswith("_")}
            return Document(
                **{
                    **cleaned_ref,
                    "document_url": canonical_url,
                    "text_markdown": text_markdown,
                    "raw": raw_bytes,
                    "raw_ext": ".html",
                }
            )
        text_markdown = _reflow_dioe_plain_text(texto)
        valid, reason = valid_markdown(text_markdown)
        if not valid:
            raise ValueError(f"Invalid DIOE plain-text markdown: {reason}")
        cleaned_ref = {k: v for k, v in ref.items() if not k.startswith("_")}
        return Document(
            **{
                **cleaned_ref,
                "document_url": canonical_url,
                "text_markdown": text_markdown,
                "raw": raw_bytes,
                "raw_ext": ".txt",
            }
        )

    async def fetch(self, doc_info: dict[str, Any]) -> Document:
        """Fetch a single document via ALEP / DIOE acceleration or Casa Civil fallback."""
        has_cc_id = bool(self._extract_cod_ato(doc_info))

        alep_codigo = str(doc_info.get("_alep_codigo") or "").strip()
        if not alep_codigo:
            if m := _RE_ALEP_URL_CODIGO.search(str(doc_info.get("document_url") or "")):
                alep_codigo = m.group(1)
        if alep_codigo:
            try:
                return await self._fetch_alep(doc_info, alep_codigo)
            except Exception as exc:
                if not has_cc_id:
                    raise
                logger.warning(
                    "PARANA: ALEP fetch failed for %s (codigo=%s); falling back to Casa Civil: %s",
                    doc_info.get("title", alep_codigo),
                    alep_codigo,
                    exc,
                )

        dioe_eid = str(doc_info.get("_dioe_eid") or "").strip()
        dioe_proto = str(doc_info.get("_dioe_proto") or "").strip()
        if dioe_eid and dioe_proto:
            try:
                return await self._fetch_dioe(doc_info, dioe_eid, dioe_proto)
            except Exception as exc:
                if not has_cc_id:
                    raise
                logger.warning(
                    "PARANA: DIOE fetch failed for %s (%s/%s); falling back to Casa Civil: %s",
                    doc_info.get("title", dioe_proto),
                    dioe_eid,
                    dioe_proto,
                    exc,
                )

        return await self._fetch_casa_civil(doc_info)

    async def fetch_by_id(self, cod_ato: str) -> Document:
        """Fetch a single Paraná act directly by its ``codAto`` identifier."""
        cod = str(cod_ato).strip()
        html_link = urljoin(
            self.base_url, f"/legislacao/pesquisarAto.do?action=exibir&codAto={cod}"
        )
        response, soup, form = await self._request_casa_civil_act(html_link)
        situation = self._infer_situation(soup)
        table = form.find("table", id="list_tabela")
        if isinstance(table, Tag):
            table.decompose()
        lines = [
            clean_title(line)
            for line in form.get_text("\n").splitlines()
            if line.strip()
        ]
        title = lines[0] if lines else f"Ato {cod}"
        year_match = re.search(r"\b((?:18|19|20)\d{2})\b", " ".join(lines[:5]))
        year = int(year_match.group(1)) if year_match else 0
        norm_type = infer_type_from_title(title, TYPES) or "Lei"
        html_string = self._clean_form_html(form)
        text_markdown = (
            await self.markdown(html=html_string, base_url=html_link)
        ).strip()
        valid, reason = valid_markdown(text_markdown)
        if not valid:
            raise ValueError(f"Invalid markdown: {reason}")
        return Document(
            id=cod,
            title=title,
            year=year,
            type=norm_type,
            situation=situation,
            document_url=html_link,
            text_markdown=text_markdown,
            raw=response.content,
            raw_ext=".html",
        )

    @staticmethod
    def _infer_row_year(row: dict[str, Any], fallback: int | None) -> int:
        if fallback is not None:
            return fallback
        for field in (row.get("date", ""), row.get("title", "")):
            matches = re.findall(r"\b((?:18|19|20)\d{2})\b", str(field))
            if matches:
                return int(matches[-1])
        return 0

    @staticmethod
    def _parse_search_pagination(soup: BeautifulSoup) -> tuple[int, int | None]:
        """Return ``(total_pages, total_records)`` parsed from ``barra_paginacao``."""
        text = soup.get_text(" ", strip=True)
        pages_match = _RE_TOTAL_PAGES.search(text)
        records_match = _RE_TOTAL_RECORDS.search(text)
        total_records = int(records_match.group(1)) if records_match else None
        total_pages = int(pages_match.group(1)) if pages_match else 1
        return (max(1, total_pages), total_records)

    async def _query_alep_filtrar(
        self, payload: dict[str, Any]
    ) -> list[dict[str, Any]]:
        url = f"{_ALEP_BASE}/norma-legal/filtrar"
        response = await self._request_fast(url, method="POST", json=payload)
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("Unexpected ALEP filtrar response")
        if data.get("sucesso") is False:
            raise ValueError(f"ALEP filtrar failed: {data.get('erro')}")
        lista = data.get("lista")
        return (
            [item for item in lista if isinstance(item, dict)]
            if isinstance(lista, list)
            else []
        )

    @staticmethod
    def _alep_item_to_ref(
        item: dict[str, Any],
        default_type: str,
        fallback_year: int | None,
    ) -> DocRef | None:
        codigo = item.get("codigo")
        if codigo is None or not str(codigo).strip():
            return None
        codigo_str = str(codigo).strip()
        raw_type_id = item.get("codigoTipoNormaLegal")
        norm_type = (
            _ALEP_ID_TO_TYPE.get(int(raw_type_id), default_type)
            if isinstance(raw_type_id, int)
            or (isinstance(raw_type_id, str) and raw_type_id.isdigit())
            else default_type
        )
        if not norm_type:
            norm_type = str(item.get("descricaoTipoNormaLegal") or "Lei").strip()
        numero = str(item.get("numero") or "").strip()
        raw_ano = item.get("ano")
        year = fallback_year
        if raw_ano is not None and str(raw_ano).strip().isdigit():
            year = int(str(raw_ano).strip())
        if year is None:
            year = 0
        date_str = str(item.get("dataPublicacao") or item.get("data") or "").strip()
        title_parts = [norm_type]
        if numero:
            title_parts.append(f"nº {numero}")
        if year:
            title_parts.append(f"de {year}")
        ref: DocRef = {
            "id": f"alep:{codigo_str}",
            "title": clean_title(" ".join(title_parts)),
            "summary": str(item.get("ementa") or "").strip(),
            "date": date_str,
            "year": year,
            "type": norm_type,
            "situation": DEFAULT_VALID_SITUATION,
            "document_url": f"{_ALEP_BASE}/norma-legal/{codigo_str}",
            "_alep_codigo": codigo_str,
        }
        if numero:
            ref["number"] = numero
        if item.get("autores"):
            ref["authors"] = item["autores"]
        if item.get("assunto"):
            ref["subject"] = item["assunto"]
        if item.get("palavraChave"):
            ref["keywords"] = item["palavraChave"]
        if item.get("numeroDiarioOficial"):
            ref["official_gazette"] = str(item["numeroDiarioOficial"])
        return ref

    def _cache_dioe_date(self, iso_date: str, entries: tuple[_DioeEntry, ...]) -> None:
        self._dioe_date_cache[iso_date] = entries
        self._dioe_date_cache.move_to_end(iso_date)
        while len(self._dioe_date_cache) > _DIOE_DATE_CACHE_MAX:
            self._dioe_date_cache.popitem(last=False)

    async def _fetch_dioe_date_entries(self, iso_date: str) -> tuple[_DioeEntry, ...]:
        """Fetch unfiltered DIOE materias for one ``YYYY-MM-DD`` date and cache parsed entries."""
        async with self._dioe_sem:
            try:
                ed_resp = await self._request_fast(
                    f"{_DIOE_BASE}/diarios/{_DIOE_DIARIO_EXECUTIVO}/edicoes?data={iso_date}"
                )
                edicoes = ed_resp.json()
            except Exception as exc:
                logger.debug(
                    "PARANA: DIOE listing skipped for date %s: %s", iso_date, exc
                )
                return ()
            if edicoes is None or edicoes == []:
                self._cache_dioe_date(iso_date, ())
                return ()
            if not isinstance(edicoes, list):
                return ()

            parsed_entries: list[_DioeEntry] = []
            all_ok = True
            for ed in edicoes:
                if not isinstance(ed, dict) or ed.get("id") is None:
                    continue
                eid_str = str(ed["id"])
                try:
                    mat_resp = await self._request_fast(
                        f"{_DIOE_BASE}/diarios/{_DIOE_DIARIO_EXECUTIVO}"
                        f"/edicoes/{eid_str}/materias"
                    )
                    materias = mat_resp.json()
                except Exception as exc:
                    all_ok = False
                    logger.debug(
                        "PARANA: DIOE edition %s skipped for date %s: %s",
                        eid_str,
                        iso_date,
                        exc,
                    )
                    continue
                if materias is None:
                    continue
                if not isinstance(materias, list):
                    all_ok = False
                    continue
                for raw_entry in materias:
                    if not isinstance(raw_entry, dict):
                        continue
                    parsed = _parse_dioe_entry(raw_entry, eid_str)
                    if parsed is not None:
                        parsed_entries.append(parsed)

            result = tuple(parsed_entries)
            if all_ok:
                self._cache_dioe_date(iso_date, result)
            return result

    async def _get_dioe_date_entries(self, iso_date: str) -> tuple[_DioeEntry, ...]:
        """Return cached or freshly fetched DIOE entries for *iso_date* (single-flight)."""
        cached = self._dioe_date_cache.get(iso_date)
        if cached is not None:
            self._dioe_date_cache.move_to_end(iso_date)
            return cached

        inflight = self._dioe_date_inflight.get(iso_date)
        if inflight is not None:
            event, box = inflight
            await event.wait()
            return box[0] if box else ()

        event = asyncio.Event()
        box: list[tuple[_DioeEntry, ...]] = []
        self._dioe_date_inflight[iso_date] = (event, box)
        try:
            entries = await self._fetch_dioe_date_entries(iso_date)
            box.append(entries)
            return entries
        finally:
            self._dioe_date_inflight.pop(iso_date, None)
            event.set()

    async def _fetch_dioe_entries_for_dates(
        self, dates: set[str]
    ) -> dict[str, tuple[_DioeEntry, ...]]:
        """Fetch or reuse cached unfiltered DIOE entries for a set of ``YYYY-MM-DD`` dates."""
        if not dates:
            return {}
        ordered = sorted(dates)
        results = await asyncio.gather(
            *(self._get_dioe_date_entries(d) for d in ordered)
        )
        return dict(zip(ordered, results, strict=True))

    async def search_refs(
        self,
        query: Query,
        *,
        strict_native: bool = False,
        on_error: Callable[[DocRef, Exception], Awaitable[None] | None] | None = None,
    ) -> AsyncIterator[DocRef]:
        """Targeted hybrid search combining ALEP Open Data and Casa Civil ``action=listar``."""
        if strict_native and not self.capabilities.supports_query(query):
            raise UnsupportedQueryError(f"{self.name} does not support {query!r}")
        if query.limit == 0:
            return

        type_name = ""
        raw_type_id: int | str | None = None
        if query.type is not None:
            matched = match_type_entry(TYPES, query.type)
            if matched is None:
                return
            type_name, raw_type_id = matched

        is_alep_only = isinstance(raw_type_id, str) and raw_type_id.startswith("alep:")
        alep_type_id: int | None = (
            int(raw_type_id.split(":", 1)[1])
            if is_alep_only
            else _ALEP_TYPE_IDS.get(type_name)
        )
        use_alep = is_alep_only or query.type is None or alep_type_id is not None
        use_casa_civil = not is_alep_only
        cc_type_id = "" if raw_type_id is None or is_alep_only else str(raw_type_id)

        target_years: list[int | None] = (
            [None]
            if query.years is None
            else ([query.years] if isinstance(query.years, int) else list(query.years))
        )

        numero_ato = ""
        if query.number is not None:
            head = str(query.number).split("/", 1)[0]
            numero_ato = normalize_number(head) or head.strip()

        yielded = 0
        seen_cc_ids: set[str] = set()
        seen_alep_codigos: set[str] = set()

        for year in target_years:
            alep_by_key: dict[tuple[str, int, str], dict[str, Any]] = {}
            alep_items: list[dict[str, Any]] = []
            matched_alep_codigos: set[str] = set()

            if use_alep:
                alep_payload: dict[str, Any] = {"numeroMaximoRegistro": 500}
                if year is not None:
                    alep_payload["ano"] = year
                if alep_type_id is not None:
                    alep_payload["codigoTipoNormaLegal"] = alep_type_id
                if numero_ato and numero_ato.isdigit():
                    alep_payload["numero"] = int(numero_ato)
                if query.text:
                    alep_payload["ementa"] = query.text
                try:
                    raw_items = await self._query_alep_filtrar(alep_payload)
                    for item in raw_items:
                        codigo = item.get("codigo")
                        if codigo is None:
                            continue
                        item_type_id = item.get("codigoTipoNormaLegal")
                        item_type = (
                            _ALEP_ID_TO_TYPE.get(int(item_type_id), type_name)
                            if isinstance(item_type_id, int)
                            or (
                                isinstance(item_type_id, str) and item_type_id.isdigit()
                            )
                            else type_name or "Lei"
                        )
                        raw_ano = item.get("ano")
                        item_year = (
                            int(str(raw_ano).strip())
                            if raw_ano is not None and str(raw_ano).strip().isdigit()
                            else (year or 0)
                        )
                        norm_num = _normalize_alep_number(item.get("numero"))
                        if norm_num is not None:
                            key = (
                                normalize_search_text(item_type),
                                item_year,
                                norm_num,
                            )
                            existing = alep_by_key.get(key)
                            if existing is None or _codigo_sort_key(
                                codigo
                            ) > _codigo_sort_key(existing.get("codigo")):
                                alep_by_key[key] = item
                        alep_items.append(item)
                except Exception as exc:
                    if is_alep_only:
                        await self._report_search_error(
                            {
                                "year": year,
                                "type": type_name,
                                "document_url": f"{_ALEP_BASE}/norma-legal/filtrar",
                            },
                            exc,
                            on_error,
                        )
                        continue
                    logger.debug(
                        "PARANA: ALEP search fallback to Casa Civil for %s: %s",
                        query,
                        exc,
                    )

            if use_casa_civil:
                year_str = "" if year is None else str(year)
                if not query.text and cc_type_id and numero_ato:
                    search_url = (
                        f"{self.base_url}/legislacao/pesquisarAto.do"
                        "?action=listar&opt=r&site=1"
                    )
                    base_payload: dict[str, str] = {
                        "tipoAto": cc_type_id,
                        "nroAto": numero_ato,
                        "anoAto": year_str,
                        "optPesquisa": "r",
                        "pesquisou": "true",
                        "site": "1",
                    }
                else:
                    search_url = (
                        f"{self.base_url}/legislacao/pesquisarAto.do"
                        "?action=listar&opt=t&site=1"
                    )
                    base_payload = {
                        "tiposAto": cc_type_id,
                        "tiposAtoStr": cc_type_id,
                        "anoInicialAto": year_str,
                        "anoFinalAto": year_str,
                        "nroInicialAto": numero_ato,
                        "nroFinalAto": numero_ato,
                        "optTexto": "1",
                        "texto": query.text or "",
                        "opcaoAno": "2" if year_str else "1",
                        "opcaoNro": "2" if numero_ato else "1",
                        "pesquisou": "true",
                        "site": "1",
                    }

                page = 1
                total_pages = 1
                total_records: int | None = None
                while page <= total_pages:
                    if page == 1:
                        page_url = search_url
                        payload = base_payload
                    else:
                        page_url = (
                            f"{search_url}&indice={page}&totalRegistros={total_records}"
                            if total_records is not None
                            else f"{search_url}&indice={page}"
                        )
                        payload = {**base_payload, "paginaAtual": str(page)}
                    try:
                        response = await self._request_casa_civil(
                            page_url, method="POST", data=payload
                        )
                        soup = response.soup()
                        html = str(soup)
                        if error := _RE_SITE_ERROR.search(html):
                            raise ValueError(
                                f"Paraná search failed: {error.group(1).strip()}"
                            )
                        rows = self._parse_results_table(soup)
                        if page == 1:
                            if (
                                not rows
                                and "Nenhum registro encontrado" not in html
                                and soup.find(
                                    "form", attrs={"name": "pesquisarAtoForm"}
                                )
                                is None
                            ):
                                raise ValueError("Unrecognized Paraná search page")
                            total_pages, total_records = self._parse_search_pagination(
                                soup
                            )
                    except Exception as exc:
                        await self._report_search_error(
                            {"year": year, "document_url": page_url}, exc, on_error
                        )
                        break
                    if not rows:
                        break
                    for row in rows:
                        if row["id"] in seen_cc_ids:
                            continue
                        seen_cc_ids.add(row["id"])
                        row_year = self._infer_row_year(row, year)
                        row_type = (
                            type_name
                            or infer_type_from_title(row["title"], TYPES)
                            or "Lei"
                        )
                        ref: DocRef = {
                            **row,
                            "title": clean_title(row["title"]),
                            "year": row_year,
                            "type": row_type,
                            "situation": DEFAULT_VALID_SITUATION,
                            "document_url": urljoin(
                                self.base_url,
                                f"/legislacao/pesquisarAto.do?action=exibir&codAto={row['id']}",
                            ),
                        }
                        alep_code: str | None = None
                        norm_num = _extract_norm_number(row["title"])
                        if norm_num is not None:
                            alep_match = alep_by_key.get(
                                (normalize_search_text(row_type), row_year, norm_num)
                            )
                            if alep_match is not None:
                                alep_code = str(alep_match["codigo"]).strip()
                                ref["_alep_codigo"] = alep_code
                        if not matches_query(ref, query):
                            continue
                        if alep_code is not None:
                            matched_alep_codigos.add(alep_code)
                        yield ref
                        yielded += 1
                        if query.limit is not None and yielded >= query.limit:
                            return
                    page += 1

            # Emit remaining ALEP-only / unmatched ALEP refs (ALEP \ CC).
            deduped_alep: list[dict[str, Any]] = list(alep_by_key.values())
            indexed_codigos = {str(it["codigo"]).strip() for it in deduped_alep}
            for item in alep_items:
                code = str(item.get("codigo") or "").strip()
                if (
                    code
                    and code not in indexed_codigos
                    and _normalize_alep_number(item.get("numero")) is None
                ):
                    deduped_alep.append(item)
                    indexed_codigos.add(code)

            for item in deduped_alep:
                code = str(item.get("codigo") or "").strip()
                if (
                    not code
                    or code in matched_alep_codigos
                    or code in seen_alep_codigos
                ):
                    continue
                seen_alep_codigos.add(code)
                ref = self._alep_item_to_ref(item, type_name, year)
                if ref is None or not matches_query(ref, query):
                    continue
                yield ref
                yielded += 1
                if query.limit is not None and yielded >= query.limit:
                    return

    @staticmethod
    def _total(soup: BeautifulSoup) -> int:
        """Return the act count a year listing reports."""
        html = str(soup)
        # The site's error page also says "Nenhum registro encontrado".
        if error := _RE_SITE_ERROR.search(html):
            raise ValueError(f"Paraná listing failed: {error.group(1).strip()}")
        if match := _RE_TOTAL_RECORDS.search(soup.get_text()):
            return int(match.group(1))
        if "Nenhum registro encontrado" in html:
            return 0
        raise ValueError("Unrecognized Paraná listing page")

    async def _fetch_casa_civil_year_rows(
        self, year: int, norm_type_id: int
    ) -> list[dict[str, str]]:
        # One unpaginated request lists every act of the type and year, from every
        # agency. The paginated search sorts by date without a tiebreak, so its pages
        # overlapped and skipped acts (2025: 649 of 682 Leis).
        response = await self.http.request(
            f"{self.base_url}/legislacao/listarAtosAno.do"
            f"?action=listarAtos&anoAto={year}&isPaginado=false",
            method="POST",
            data={
                "codTipoAto": str(norm_type_id),
                "codTipoAtoSelecionado": str(norm_type_id),
                "codOrgaoUnidade": "",
                "codOrgaoUnidadeSelecionado": "",
                "pesquisou": "",
                "anoAtoPesquisado": "0",
                "paginaAtual": "",
                "isPaginado": "true",
                "site": "1",
            },
            # A year of resoluções (15k rows) takes the server ~2 minutes.
            timeout=600,
            # 13 MB is too much for a proxy; listings use the direct IP.
            use_proxy=False,
        )
        soup = response.soup()
        total = self._total(soup)
        rows = self._parse_results_table(soup)
        if len(rows) != total:
            raise ValueError(f"Paraná listed {len(rows)} of {total} acts")
        deduped: list[dict[str, str]] = []
        seen: set[str] = set()
        for row in rows:
            if row["id"] in seen:  # the site repeats a few rows and counts them
                continue
            seen.add(row["id"])
            deduped.append(row)
        return deduped

    async def list_type(
        self, year: int, norm_type: str, norm_type_id: int | str
    ) -> AsyncIterator[DocRef]:
        # ALEP-only legislative types (Decreto Legislativo, Resolução da Assembleia).
        if isinstance(norm_type_id, str) and norm_type_id.startswith("alep:"):
            alep_type_id = int(norm_type_id.split(":", 1)[1])
            alep_raw = await self._query_alep_filtrar(
                {
                    "ano": year,
                    "codigoTipoNormaLegal": alep_type_id,
                    "numeroMaximoRegistro": 5000,
                }
            )
            by_number, unindexed = _index_alep_items(alep_raw)
            seen_codes: set[str] = set()
            for item in [*by_number.values(), *unindexed]:
                code = str(item.get("codigo") or "").strip()
                if not code or code in seen_codes:
                    continue
                seen_codes.add(code)
                ref = self._alep_item_to_ref(item, norm_type, year)
                if ref is not None:
                    yield ref
            return

        # Casa Civil authoritative year listing.
        rows = await self._fetch_casa_civil_year_rows(year, int(norm_type_id))

        # Hybrid ALEP acceleration + ALEP \ CC extras for Lei / LC / EC.
        alep_by_num: dict[str, dict[str, Any]] = {}
        alep_unindexed: list[dict[str, Any]] = []
        if norm_type in _ALEP_TYPE_IDS:
            try:
                alep_raw = await self._query_alep_filtrar(
                    {
                        "ano": year,
                        "codigoTipoNormaLegal": _ALEP_TYPE_IDS[norm_type],
                        "numeroMaximoRegistro": 5000,
                    }
                )
                alep_by_num, alep_unindexed = _index_alep_items(alep_raw)
            except Exception as exc:
                logger.debug(
                    "PARANA: ALEP listing skipped for %s/%s; using Casa Civil only: %s",
                    norm_type,
                    year,
                    exc,
                )

        # Hybrid DIOE acceleration for 2023+ Decretos, Resoluções, and Portarias
        # using a shared per-date unfiltered edition cache.
        dioe_by_date_num: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(
            list
        )
        dioe_by_num: dict[str, list[tuple[str, str]]] = defaultdict(list)
        cc_dec_date_num_counts: Counter[tuple[str, str]] = Counter()
        cc_dec_num_counts: Counter[str] = Counter()
        dioe_by_dan: dict[tuple[str, str, str, str], list[_DioeEntry]] = defaultdict(
            list
        )
        parsed_cc_by_id: dict[str, tuple[str | None, _ParsedCcRow]] = {}
        cc_dan_counts: Counter[tuple[str, str, str]] = Counter()

        if norm_type in _DIOE_TYPES and year >= _DIOE_MIN_YEAR and rows:
            pub_dates = {
                iso for row in rows if (iso := _parse_iso_date(row.get("date")))
            }
            if pub_dates:
                try:
                    entries_by_date = await self._fetch_dioe_entries_for_dates(
                        pub_dates
                    )
                    if norm_type == "Decreto":
                        for iso_date, entries in entries_by_date.items():
                            for entry in entries:
                                if entry.kind != "Decreto":
                                    continue
                                pair = (entry.eid, entry.proto)
                                dioe_by_date_num[(iso_date, entry.num)].append(pair)
                                dioe_by_num[entry.num].append(pair)
                        if dioe_by_date_num or dioe_by_num:
                            for row in rows:
                                dec_num = _extract_norm_number(row["title"])
                                if dec_num is None:
                                    continue
                                cc_dec_num_counts[dec_num] += 1
                                row_iso = _parse_iso_date(row.get("date"))
                                if row_iso is not None:
                                    cc_dec_date_num_counts[(row_iso, dec_num)] += 1
                    else:
                        for iso_date, entries in entries_by_date.items():
                            for entry in entries:
                                if entry.kind != norm_type:
                                    continue
                                dioe_by_dan[
                                    (iso_date, entry.kind, entry.agency, entry.num)
                                ].append(entry)
                        if dioe_by_dan:
                            for row in rows:
                                iso_date = _parse_iso_date(row.get("date"))
                                parsed = _parse_cc_res_port_row(row)
                                parsed_cc_by_id[row["id"]] = (iso_date, parsed)
                                if iso_date and parsed.agency and parsed.num:
                                    cc_dan_counts[
                                        (iso_date, parsed.agency, parsed.num)
                                    ] += 1
                except Exception as exc:
                    logger.debug(
                        "PARANA: DIOE listing skipped for %s/%s; using Casa Civil only: %s",
                        norm_type,
                        year,
                        exc,
                    )

        matched_alep_nums: set[str] = set()
        for row in rows:
            ref: DocRef = {
                **row,
                "year": year,
                "type": norm_type,
                "situation": DEFAULT_VALID_SITUATION,
                "document_url": urljoin(
                    self.base_url,
                    f"/legislacao/pesquisarAto.do?action=exibir&codAto={row['id']}",
                ),
            }
            norm_num = _extract_norm_number(row["title"])
            if norm_num is not None and norm_num in alep_by_num:
                ref["_alep_codigo"] = str(alep_by_num[norm_num]["codigo"]).strip()
                matched_alep_nums.add(norm_num)
            elif (
                norm_type == "Decreto"
                and norm_num is not None
                and (dioe_by_date_num or dioe_by_num)
            ):
                iso_date = _parse_iso_date(row.get("date"))
                dioe_match = _match_cc_decreto_to_dioe(
                    row["title"],
                    iso_date,
                    norm_num,
                    cc_dec_date_num_counts,
                    cc_dec_num_counts,
                    dioe_by_date_num,
                    dioe_by_num,
                )
                if dioe_match is not None:
                    ref["_dioe_eid"], ref["_dioe_proto"] = dioe_match
            elif dioe_by_dan and row["id"] in parsed_cc_by_id:
                iso_date, parsed = parsed_cc_by_id[row["id"]]
                dioe_match = _match_cc_row_to_dioe(
                    iso_date, norm_type, parsed, cc_dan_counts, dioe_by_dan
                )
                if dioe_match is not None:
                    ref["_dioe_eid"], ref["_dioe_proto"] = dioe_match
            yield ref

        # Zero-loss: also emit any ALEP-only acts missing from Casa Civil (ALEP \ CC).
        if alep_by_num or alep_unindexed:
            seen_extra: set[str] = set()
            for norm_num, item in alep_by_num.items():
                if norm_num in matched_alep_nums:
                    continue
                code = str(item.get("codigo") or "").strip()
                if not code or code in seen_extra:
                    continue
                seen_extra.add(code)
                extra_ref = self._alep_item_to_ref(item, norm_type, year)
                if extra_ref is not None:
                    yield extra_ref
            for item in alep_unindexed:
                code = str(item.get("codigo") or "").strip()
                if not code or code in seen_extra:
                    continue
                seen_extra.add(code)
                extra_ref = self._alep_item_to_ref(item, norm_type, year)
                if extra_ref is not None:
                    yield extra_ref

    @staticmethod
    def _infer_situation(soup: BeautifulSoup) -> str:
        status = soup.find(string=re.compile(r"^\s*Situa[çc][ãa]o\s*:", re.IGNORECASE))
        if status is not None:
            text = status.parent.get_text(" ", strip=True)
            sibling = status.parent.find_next_sibling()
            if sibling is not None and (not text.partition(":")[2].strip()):
                text += " " + sibling.get_text(" ", strip=True)
            if _RE_INVALID.search(text):
                return DEFAULT_INVALID_SITUATION
            return DEFAULT_VALID_SITUATION
        # Paraná Casa Civil places whole-act revocations inside pesquisarAtoForm
        # directly below "Publicado no Diário Oficial..." before Súmula: / Art. 1º
        # as a standalone parenthesized notice `(Revogado pelo ...)`.
        form = soup.find("form", attrs={"name": "pesquisarAtoForm"})
        if not isinstance(form, Tag):
            return DEFAULT_VALID_SITUATION
        for p in form.find_all("p"):
            label = p.find("b", class_="labelAto")
            label_text = label.get_text(" ", strip=True) if label else ""
            if label_text and _RE_BODY_LABEL.match(label_text):
                break
            p_text = " ".join(p.get_text(" ", strip=True).split())
            if not p_text:
                continue
            if _RE_BODY_LABEL.match(p_text):
                break
            if _RE_HEADER_REVOKED.match(p_text):
                return DEFAULT_INVALID_SITUATION
        return DEFAULT_VALID_SITUATION
