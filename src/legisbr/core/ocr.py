"""Shared PydanticAI OCR with bounded rendering and all-or-nothing batches."""

from __future__ import annotations

import asyncio
import io
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, cast

from pydantic_core import to_jsonable_python
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from legisbr.core import pdf as _pdf
from legisbr.core._markdown import _MULTI_BLANK_RE, clean_md_tag
from legisbr.core.images import _detect_image_mime
from legisbr.core.pdf import pdf_page_count, render_pdf_batch, slice_pdf_pages

if TYPE_CHECKING:
    from pydantic_ai import BinaryContent
    from pydantic_ai.settings import ModelSettings
    from pydantic_ai.usage import RunUsage

__all__ = [
    "DEFAULT_PROMPT",
    "OCR",
    "OCRError",
    "OCRRefusalError",
    "clean_md_tag",
    "usage_scope",
]

usage_scope: ContextVar[str] = ContextVar("ocr_usage_scope", default="global")

_INSTALL_HINT = (
    'Install OCR support with: uv add "legisbr[ocr]" (or: pip install "legisbr[ocr]")'
)
_SUPPORTED_IMAGE_MIMES = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/gif",
        "image/webp",
        "image/bmp",
        "image/tiff",
    }
)
_PASSTHROUGH_IMAGE_MIMES = frozenset(
    {"image/png", "image/jpeg", "image/gif", "image/webp"}
)
_MAX_IMAGE_FRAMES = 100
_IMAGE_JPEG_QUALITY = 85
_RETRYABLE_STATUS_CODES = frozenset({408, 429})
_NON_RETRYABLE_EXC_NAMES = (
    "ModelRequestRejectedError",
    "ModelAuthenticationError",
    "ModelNotFoundError",
    "ModelQuotaExceededError",
    "ContentFilterError",
)
_TRANSIENT_EXC_NAMES = (
    "ModelConnectionError",
    "ModelTimeoutError",
    "ModelRequestTimeout",
    "ModelRateLimitError",
    "ModelServerError",
    "ModelUnavailableError",
    "ModelOverloadedError",
)


def _is_retryable_ocr_error(exc: BaseException) -> bool:
    """Return True only for transient network/rate-limit/5xx OCR errors."""
    if isinstance(exc, BaseExceptionGroup):
        return bool(exc.exceptions) and any(
            _is_retryable_ocr_error(sub) for sub in exc.exceptions
        )
    if isinstance(exc, TimeoutError):
        return True
    try:
        import pydantic_ai.exceptions as pe
    except ImportError:
        return False

    non_retryable = tuple(
        cls
        for name in _NON_RETRYABLE_EXC_NAMES
        if (cls := getattr(pe, name, None)) is not None
    )
    if non_retryable and isinstance(exc, non_retryable):
        return False

    transient = tuple(
        cls
        for name in _TRANSIENT_EXC_NAMES
        if (cls := getattr(pe, name, None)) is not None
    )
    if transient and isinstance(exc, transient):
        return True

    http_err = getattr(pe, "ModelHTTPError", None)
    if http_err is not None and isinstance(exc, http_err):
        status = getattr(exc, "status_code", None)
        return isinstance(status, int) and (
            status in _RETRYABLE_STATUS_CODES or status >= 500
        )
    return False


class OCRError(Exception):
    pass


class OCRRefusalError(OCRError):
    """Raised when the OCR model refuses transcription or leaks chat commentary."""


_DEFAULT_USER_PROMPT = "Transcreva o documento."
_REFUSAL_RETRY_USER_PROMPT = (
    "Transcreva fielmente todo o texto e tabelas visíveis nas imagens em Markdown, "
    "incluindo anexos, planilhas, listas ou páginas rotacionadas. Use [ilegível] "
    "apenas para palavras ou números realmente ilegíveis. Omita silenciosamente "
    "páginas em branco, verso com transparência ou apenas carimbo administrativo; "
    "retorne exatamente [EM BRANCO] somente se todas as páginas do lote não tiverem "
    "conteúdo normativo. Nunca escreva rótulos de página (Página N), Observação:, "
    "notas entre colchetes ou comentários sobre estas regras, nem recuse ou adicione "
    "explicações ou desculpas."
)
_MAX_REFUSAL_RETRIES = 1

_BLANK_SENTINEL_LINE_RE = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+)?"
    r"(?:(?:\*{1,2}|_{1,2})?\[?p[aá]g(?:ina|\.)?[ \t]*\d+(?:[ \t]*(?:/|de)[ \t]*\d+)?\]?"
    r"(?:(?:\*{1,2}|_{1,2})(?:[ \t]*[:\-–—])?[ \t]*|"
    r"[:\-–—](?:\*{1,2}|_{1,2})?[ \t]*|"
    r"[ \t]+(?:[:\-–—][ \t]*)?))?"
    r"(?:\*{1,2}|_{1,2})?\[em\s+branco\](?:\*{1,2}|_{1,2})?[ \t]*$",
    re.IGNORECASE,
)
_PAGE_RULE_LINE_RE = re.compile(r"^[ \t]*(?:-{3,}|\*{3,}|_{3,})[ \t]*$")

# High-precision refusal / chat-leakage detectors verified for zero false positives
# against Portuguese legal prose (e.g. "como modelo", "como assistente", "regulamento").
_REFUSAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "pt_cannot_transcribe",
        re.compile(
            r"\bn[aã]o\s+(?:[eé]\s+poss[ií]vel|foi\s+poss[ií]vel|consigo|posso)\s+"
            r"(?:transcrever|reproduzir\s+(?:integralmente|fielmente|literalmente)|"
            r"(?:fornecer|realizar|fazer)\s+a\s+transcri[cç][aã]o)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "pt_cannot_extract_or_read_doc",
        re.compile(
            r"\bn[aã]o\s+(?:[eé]\s+poss[ií]vel|foi\s+poss[ií]vel|consigo|posso)\s+"
            r"(?:extrair|ler)\s+(?:com\s+(?:exatid[aã]o|fidelidade|seguran[cç]a)\s+|"
            r"fielmente\s+|integralmente\s+)?"
            r"(?:o\s+texto|o\s+conte[uú]do|os\s+t[ií]tulos|os\s+dados|"
            r"este\s+documento|esta\s+(?:imagem|p[aá]gina)|a\s+imagem)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "pt_illegible_image_meta",
        re.compile(
            r"\b(?:a\s+imagem|o\s+texto\s+(?:do\s+documento|da\s+norma|da\s+imagem))\s+"
            r"(?:est[aá]|apresenta(?:-se)?)\s+"
            r"(?:praticamente|completamente|totalmente|quase\s+totalmente|extremamente|muito)\s+"
            r"(?:ileg[ií]vel|desbotad[ao]|esmaecid[ao]|borrad[ao]|apagad[ao])\b",
            re.IGNORECASE,
        ),
    ),
    (
        "pt_apology_refusal",
        re.compile(
            r"\b(?:desculpe|sinto\s+muito|lamento)\b[^\n]{0,80}\b"
            r"(?:n[aã]o\s+(?:[eé]\s+poss[ií]vel|consigo|posso)|transcrever|transcri[cç][aã]o|"
            r"imagem\s+(?:ileg[ií]vel|desbotada|borrada))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "pt_chat_rescan_suggestion",
        re.compile(
            r"\b(?:recomendo|sugiro|recomenda-se|seria\s+necess[aá]rio|[eé]\s+necess[aá]ria)\s+"
            r"(?:enviar|fornecer|uma\s+vers[aã]o|uma\s+digitaliza[cç][aã]o|uma\s+imagem)\b"
            r"[^\n]{0,80}\b(?:resolu[cç][aã]o|contraste|nitidez|qualidade)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "pt_chat_assistant_offer",
        re.compile(
            r"\b(?:posso(?:,\s*se\s+desejar,)?\s+(?:transcrever\s+(?:a\s+parte|apenas)|"
            r"fazer\s+uma\s+das\s+seguintes\s+op[cç][oõ]es|ajudar\s+de\s+outras?\s+formas?)|"
            r"por\s+favor\s+confirme\s+se\s+deseja\s+que\s+eu|"
            r"indique\s+qual\s+op[cç][aã]o\s+prefere)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "pt_ai_self_reference",
        re.compile(
            r"\bcomo\s+(?:uma?\s+)?(?:ia\b|intelig[eê]ncia\s+artificial|"
            r"modelo\s+de\s+linguagem|assistente\s+(?:de\s+ia|virtual))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "pt_prompt_rule_echo",
        re.compile(
            r"\b(?:(?:omitid[ao]s?|ignorad[ao]s?|descartad[ao]s?)\s+"
            r"(?:conforme|segundo|de\s+acordo\s+com)\s+as\s+(?:regras|instru[cç][oõ]es)|"
            r"(?:conforme|segundo|de\s+acordo\s+com)\s+as\s+(?:regras|instru[cç][oõ]es),?\s+"
            r"(?:(?:(?:as?|estas?|essas?)\s+)?p[aá]ginas?\b|"
            r"(?:foi|foram|[eé]|s[aã]o)\s+(?:omitid[ao]s?|ignorad[ao]s?)))",
            re.IGNORECASE,
        ),
    ),
    (
        "pt_verso_stamp_commentary",
        re.compile(
            r"\b(?:verso\s+com\s+carimbo|"
            r"(?:(?:a|esta|essa)\s+(?:primeira\s+|segunda\s+|terceira\s+|[uú]ltima\s+)?)?"
            r"p[aá]gina(?:\s+\d+)?\s+[eé]\s+(?:o\s+|um\s+)?verso\b|"
            r"p[aá]gina\s+(?:cont[eé]m|apresenta|possui)\s+(?:apenas|somente|s[oó])\s+"
            r"(?:(?:os?|uns?)\s+)?(?:carimbos?(?:\s+administrativos?)?|texto\s+espelhado)|"
            r"texto\s+espelhado(?:/transparente)?\s*(?:,|vazando|sem\s+conte[uú]do|ignorad|omitid))",
            re.IGNORECASE,
        ),
    ),
    (
        "pt_no_normative_content_meta",
        re.compile(
            r"\b(?:sem|n[aã]o\s+(?:h[aá]|cont[eé]m|possui))\s+(?:conte[uú]do|texto)\s+"
            r"(?:normativo\s+)?"
            r"(?:a\s+transcrever|para\s+(?:transcrever|transcri[cç][aã]o)|transcrit[ií]vel)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "pt_bracket_omitted_meta",
        re.compile(
            r"\[(?:cabe[cç]alho|rodap[eé]|carimbo|verso|p[aá]gina(?:\s+\d+)?)\s+"
            r"(?:omitid[ao]|ignorad[ao]|em\s+branco)(?:[^\n\]]{0,160})?\]",
            re.IGNORECASE,
        ),
    ),
    (
        "en_apology_refusal",
        re.compile(
            r"\b(?:i['’]?m\s+sorry|i\s+am\s+sorry|i\s+apologize|sorry,\s+but)\b[^\n]{0,80}\b"
            r"(?:can(?:not|['’]?t)|unable|not\s+able|transcribe|extract|read|assist|help|fulfill)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "en_cannot_transcribe",
        re.compile(
            r"\b(?:i\s+(?:cannot|can['’]?t|am\s+unable\s+to|['’]?m\s+unable\s+to|"
            r"am\s+not\s+able\s+to|['’]?m\s+not\s+able\s+to)|unable\s+to|cannot)\s+"
            r"(?:accurately\s+|faithfully\s+|reliably\s+|fully\s+|verbatim\s+)?"
            r"(?:transcribe|extract|read|reproduce)\s+(?:this|the)\s+"
            r"(?:document|image|page|text|pdf|scan|content)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "en_chat_offer",
        re.compile(
            r"\b(?:i\s+can\s+help\s+in\s+other\s+ways|"
            r"i\s+(?:cannot|can['’]?t)\s+(?:fulfill|comply\s+with|assist\s+with)\s+this\s+request|"
            r"please\s+(?:provide|upload|send)\s+a\s+(?:clearer|higher[- ]resolution|better[- ]quality)\s+"
            r"(?:image|scan|version|copy|pdf))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "en_ai_self_reference",
        re.compile(
            r"\bas\s+an?\s+(?:ai\b|artificial\s+intelligence|language\s+model)\b",
            re.IGNORECASE,
        ),
    ),
)


def _detect_ocr_refusal(text: str) -> str | None:
    """Return a refusal/chat-leak pattern label if *text* contains LLM refusal chatter."""
    for label, pattern in _REFUSAL_PATTERNS:
        if pattern.search(text):
            return label
    return None


def _strip_blank_sentinels(text: str) -> str:
    """Strip standalone or page-labeled ``[EM BRANCO]`` markers and attached rules."""
    if "em branco" not in text.lower():
        return text
    lines = text.splitlines()
    items: list[tuple[int, str]] = []
    has_sentinel = False
    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        if _BLANK_SENTINEL_LINE_RE.match(line):
            items.append((idx, "sentinel"))
            has_sentinel = True
        elif _PAGE_RULE_LINE_RE.match(line) and (
            idx == 0
            or not lines[idx - 1].strip()
            or _BLANK_SENTINEL_LINE_RE.match(lines[idx - 1])
            or _PAGE_RULE_LINE_RE.match(lines[idx - 1])
        ):
            items.append((idx, "hr"))
        else:
            items.append((idx, "text"))
    if not has_sentinel:
        return text
    if not any(kind == "text" for _, kind in items):
        return ""

    removed_indices: set[int] = set()
    removed_pos: set[int] = set()
    for pos, (line_idx, kind) in enumerate(items):
        if kind != "sentinel":
            continue
        removed_indices.add(line_idx)
        removed_pos.add(pos)
        prev_pos = pos - 1
        while prev_pos >= 0 and prev_pos in removed_pos:
            prev_pos -= 1
        if prev_pos >= 0 and items[prev_pos][1] == "hr":
            removed_indices.add(items[prev_pos][0])
            removed_pos.add(prev_pos)
            continue
        next_pos = pos + 1
        while next_pos < len(items) and next_pos in removed_pos:
            next_pos += 1
        if next_pos < len(items) and items[next_pos][1] == "hr":
            removed_indices.add(items[next_pos][0])
            removed_pos.add(next_pos)

    # Trim orphan leading/trailing HRs left adjacent to a removed sentinel.
    for pos in range(len(items)):
        if pos in removed_pos:
            continue
        if items[pos][1] == "hr" and (
            (pos - 1) in removed_pos or (pos + 1) in removed_pos
        ):
            removed_indices.add(items[pos][0])
            removed_pos.add(pos)
            continue
        break
    for pos in range(len(items) - 1, -1, -1):
        if pos in removed_pos:
            continue
        if items[pos][1] == "hr" and (
            (pos - 1) in removed_pos or (pos + 1) in removed_pos
        ):
            removed_indices.add(items[pos][0])
            removed_pos.add(pos)
            continue
        break

    kept = [line for idx, line in enumerate(lines) if idx not in removed_indices]
    return _MULTI_BLANK_RE.sub("\n\n", "\n".join(kept)).strip()


class _WorkConservingDocGate:
    """Per-document concurrency gate: capped under contention, full burst when alone."""

    def __init__(self, ocr: OCR) -> None:
        self._ocr = ocr
        self._in_flight = 0
        self._wake = asyncio.Event()
        self._waiting = 0

    async def __aenter__(self) -> _WorkConservingDocGate:
        while self._in_flight >= self._ocr._doc_limit():
            self._wake.clear()
            self._waiting += 1
            self._ocr._doc_waiters.add(self._wake)
            try:
                await self._wake.wait()
            finally:
                self._waiting -= 1
                if self._waiting == 0:
                    self._ocr._doc_waiters.discard(self._wake)
        self._in_flight += 1
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self._in_flight -= 1
        self._wake.set()


DEFAULT_PROMPT = """Você é um especialista em transcrição e formatação de documentos legislativos oficiais em Markdown. As páginas fornecidas podem conter normas jurídicas, anexos oficiais, tabelas orçamentárias/PPA, planilhas contábeis, quadros ou listas de servidores, formulários ou digitalizações desbotadas/rotacionadas. Transcreva fielmente todo o conteúdo visível em Markdown, seguindo rigorosamente estas regras:

*   **Fidelidade Absoluta (CRÍTICO):** Transcreva textos e tabelas exata e literalmente como aparecem no documento. Não altere palavras, não corrija gramática, não modifique pontuação e não invente conteúdo. Se uma página estiver rotacionada ou de cabeça para baixo, leia-a na orientação correta. Use `[ilegível]` apenas para palavras, números ou células realmente ilegíveis por borrão, carimbo ou desgaste.
*   **Estrutura Legal (quando presente):** Respeite rigorosamente a numeração e a hierarquia legislativa: títulos, capítulos, seções, artigos (Art.), parágrafos (§), incisos (algarismos romanos: I, II, III) e alíneas (letras: a, b, c).
*   **Formatação Markdown:**
    * Use títulos Markdown (`##` ou `###`) para títulos, capítulos, seções e títulos de anexos.
    * Aplique **negrito** ou *itálico* exatamente onde o texto original estiver em destaque.
    * Preserve tabelas e planilhas com a sintaxe de tabelas do Markdown. Nunca envolva texto ou tabelas em blocos de código (```).
    * Se houver uma *ementa* (o bloco de texto que resume a norma, geralmente recuado à direita no topo), formate-a como citação (usando `>` antes do bloco).
*   **Continuidade:** O texto ou tabela pode ser continuação de uma página anterior ou terminar de forma abrupta. Extraia desde a primeira palavra ou linha válida até a última, mesmo que comece ou termine no meio de uma frase ou tabela.
*   **Limpeza e Exclusões (ATENÇÃO):** Ignore cabeçalhos (headers), rodapés (footers), números de página, datas de impressão ou marcas d'água. **Exclua obrigatoriamente qualquer nota editorial ou aviso legal que inicie com "Este texto não substitui..." ou "Esse texto não substitui..." ou outras notas e observações similares, independentemente de onde apareçam na página.**
*   **Páginas em branco ou verso:** Se uma página estiver em branco ou for o verso de uma folha contendo apenas carimbos administrativos (como "PUBLICADO NO DIÁRIO OFICIAL"), anotações manuscritas isoladas, furos de arquivo e/ou texto espelhado/transparente vazando do outro lado do papel (invertido horizontalmente), omita-a **silenciosamente** — sem escrever `Página N`, `[EM BRANCO]`, `[Cabeçalho omitido...]`, `Observação:` nem explicações citando estas regras (`conforme as regras`). Retorne exatamente `[EM BRANCO]` (sem qualquer outro texto) **somente** quando todo o lote recebido tiver zero conteúdo normativo.

**Saída estrita:** Retorne **apenas** o Markdown transcrito (ou exatamente `[EM BRANCO]` se todo o lote for vazio/verso). Nunca insira rótulos de página (`## Página N`, `**Página N**`, `[Página N/M]`), notas editoriais (`Observação:`, `[Cabeçalho omitido...]`) ou comentários mencionando estas regras. Nunca recuse transcrever uma página por ser tabela, anexo, planilha, lista, formulário ou imagem degradada/invertida. Nunca inclua a tag ```markdown, saudações, desculpas, recomendações, perguntas ou explicações em português ou inglês."""


class OCR:
    def __init__(
        self,
        models: str,
        prompt: str = DEFAULT_PROMPT,
        batch_size: int = 5,
        concurrency: int = 24,
        pdf_input: bool = False,
        dpi: int = 120,
        model_settings: Mapping[str, Any] | None = None,
    ) -> None:
        try:
            from pydantic_ai import Agent, BinaryContent
            from pydantic_ai.models.fallback import FallbackModel
            from pydantic_ai.usage import RunUsage
        except ImportError as exc:
            raise ImportError(_INSTALL_HINT) from exc

        names = [name.strip() for name in models.split(",") if name.strip()]
        if not names or batch_size < 1 or concurrency < 1 or dpi < 1:
            raise ValueError("OCR needs models and positive batch_size/concurrency/dpi")
        self._binary_content = BinaryContent
        effective_settings: dict[str, Any] = {"thinking": False}
        if all(name.startswith("anthropic:") for name in names):
            effective_settings["anthropic_cache_instructions"] = True
        if model_settings is not None:
            effective_settings.update(model_settings)
        self.model_settings: dict[str, Any] = effective_settings

        explicit_cache = (
            model_settings is not None
            and "anthropic_cache_instructions" in model_settings
        )
        built_models = [
            self._build_model(name, cache_instructions=not explicit_cache)
            for name in names
        ]
        model = (
            FallbackModel(*built_models) if len(built_models) > 1 else built_models[0]
        )
        self.agent = Agent(
            model,
            instructions=prompt,
            output_type=str,
            model_settings=cast("ModelSettings", effective_settings),
        )
        self.sem = asyncio.Semaphore(concurrency)
        self._render_sem = asyncio.Semaphore(min(4, max(1, concurrency)))
        self._active_docs = 0
        self._doc_waiters: set[asyncio.Event] = set()
        self.batch_size = batch_size
        self.concurrency = concurrency
        self.pdf_input = pdf_input
        self.dpi = dpi
        self.usage: dict[str, RunUsage] = defaultdict(RunUsage)
        self._scoped_usage: dict[str, dict[str, RunUsage]] = defaultdict(
            lambda: defaultdict(RunUsage)
        )

    @staticmethod
    def _build_model(name: str, *, cache_instructions: bool) -> Any:
        if cache_instructions and name.startswith("anthropic:"):
            from pydantic_ai.models.anthropic import AnthropicModel

            return AnthropicModel(
                name.removeprefix("anthropic:"),
                settings=cast("ModelSettings", {"anthropic_cache_instructions": True}),
            )
        return name

    def _doc_limit(self) -> int:
        if self._active_docs <= 1:
            return max(1, self.concurrency)
        return max(1, min(self.concurrency, 12, (self.concurrency * 3) // 4))

    def _notify_doc_waiters(self) -> None:
        for waiter in list(self._doc_waiters):
            waiter.set()

    def _doc_semaphore(self) -> _WorkConservingDocGate:
        return _WorkConservingDocGate(self)

    async def _run_once(self, prompt_text: str, parts: Sequence[BinaryContent]) -> str:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(5),
            wait=wait_exponential_jitter(initial=2, max=25, jitter=3),
            retry=retry_if_exception(_is_retryable_ocr_error),
            reraise=True,
        ):
            with attempt:
                result = await self.agent.run([prompt_text, *parts])
                model = result.response.model_name or "unknown"
                usage = result.usage
                self.usage[model].incr(usage)
                self._scoped_usage[usage_scope.get()][model].incr(usage)
                cleaned = clean_md_tag(result.output.strip()).strip()
                return _strip_blank_sentinels(cleaned)
        raise AssertionError("Retry loop did not execute")

    async def _run(self, parts: Sequence[BinaryContent]) -> str:
        for refusal_attempt in range(_MAX_REFUSAL_RETRIES + 1):
            prompt_text = (
                _DEFAULT_USER_PROMPT
                if refusal_attempt == 0
                else _REFUSAL_RETRY_USER_PROMPT
            )
            cleaned = await self._run_once(prompt_text, parts)
            if not cleaned:
                return ""
            refusal_reason = _detect_ocr_refusal(cleaned)
            if refusal_reason is None:
                return cleaned
            if refusal_attempt == _MAX_REFUSAL_RETRIES:
                raise OCRRefusalError(
                    f"OCR model refused or leaked commentary ({refusal_reason})"
                )
        raise AssertionError("Refusal retry loop did not execute")

    def usage_for(self, scope: str) -> dict[str, Any]:
        return {
            model: to_jsonable_python(usage)
            for model, usage in self._scoped_usage.get(scope, {}).items()
        }

    @staticmethod
    def _to_rgb_for_jpeg(img: Any) -> Any:
        from PIL import Image

        if img.mode in ("RGB", "L"):
            return img
        if img.mode in ("RGBA", "LA") or (
            img.mode == "P" and "transparency" in img.info
        ):
            rgba = img.convert("RGBA")
            try:
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.getchannel("A"))
                return bg
            finally:
                rgba.close()
        return img.convert("RGB")

    @classmethod
    def _encode_frame_jpeg(cls, frame: Any) -> bytes:
        from PIL import Image

        w, h = frame.size
        if w <= 0 or h <= 0 or w * h > _pdf._MAX_RENDER_PIXELS:
            raise ValueError(
                f"Image frame dimensions ({w}x{h}) exceed pixel limit ({_pdf._MAX_RENDER_PIXELS})"
            )
        max_edge = _pdf._MAX_OCR_LONGEST_EDGE
        rgb = cls._to_rgb_for_jpeg(frame)
        resized = None
        try:
            target = rgb
            if max(w, h) > max_edge:
                scale = max_edge / max(w, h)
                new_w = max(1, round(w * scale))
                new_h = max(1, round(h * scale))
                resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
                target = resized
            buf = io.BytesIO()
            target.save(buf, format="JPEG", quality=_IMAGE_JPEG_QUALITY)
            return buf.getvalue()
        finally:
            if resized is not None:
                resized.close()
            if rgb is not frame:
                rgb.close()

    @classmethod
    def _prepare_image_bytes(cls, data: bytes) -> list[tuple[bytes, str]]:
        from PIL import Image, ImageSequence

        mime = _detect_image_mime(data)
        if mime not in _SUPPORTED_IMAGE_MIMES:
            raise ValueError(
                f"Unsupported or unrecognized image format: {mime or 'unknown'}"
            )
        with Image.open(io.BytesIO(data)) as img:
            n_frames = getattr(img, "n_frames", 1)
            if n_frames > _MAX_IMAGE_FRAMES:
                raise ValueError(
                    f"Image frame count ({n_frames}) exceeds limit ({_MAX_IMAGE_FRAMES})"
                )
            w, h = img.size
            if w <= 0 or h <= 0 or w * h > _pdf._MAX_RENDER_PIXELS:
                raise ValueError(
                    f"Image dimensions ({w}x{h}) exceed pixel limit ({_pdf._MAX_RENDER_PIXELS})"
                )
            if (
                mime in _PASSTHROUGH_IMAGE_MIMES
                and n_frames <= 1
                and max(w, h) <= _pdf._MAX_OCR_LONGEST_EDGE
            ):
                return [(data, mime)]
            frames: list[tuple[bytes, str]] = []
            for idx, frame in enumerate(ImageSequence.Iterator(img)):
                if idx >= _MAX_IMAGE_FRAMES:
                    raise ValueError(
                        f"Image frame count exceeds limit ({_MAX_IMAGE_FRAMES})"
                    )
                frames.append((cls._encode_frame_jpeg(frame), "image/jpeg"))
            return frames

    async def _prepare_image_parts(self, raw: bytes) -> list[BinaryContent]:
        async with self._render_sem:
            prepared = await asyncio.to_thread(self._prepare_image_bytes, raw)
        return [
            self._binary_content(data=img_bytes, media_type=media_type)
            for img_bytes, media_type in prepared
        ]

    async def images(self, pngs: Sequence[bytes]) -> str:
        self._active_docs += 1
        pending: list[BinaryContent] = []
        try:
            doc_sem = self._doc_semaphore()
            tasks: list[asyncio.Task[str]] = []

            async with asyncio.TaskGroup() as group:

                async def dispatch(batch_parts: list[BinaryContent]) -> None:
                    await doc_sem.__aenter__()
                    try:

                        async def run_batch() -> str:
                            try:
                                async with self.sem:
                                    return await self._run(batch_parts)
                            finally:
                                batch_parts.clear()
                                await doc_sem.__aexit__(None, None, None)

                        tasks.append(group.create_task(run_batch()))
                    except BaseException:
                        batch_parts.clear()
                        await doc_sem.__aexit__(None, None, None)
                        raise

                for raw in pngs:
                    prepared = await self._prepare_image_parts(raw)
                    pending.extend(prepared)
                    prepared.clear()
                    while len(pending) >= self.batch_size:
                        batch_parts = pending[: self.batch_size]
                        del pending[: self.batch_size]
                        await dispatch(batch_parts)
                if pending:
                    batch_parts = pending
                    pending = []
                    await dispatch(batch_parts)
            if not tasks:
                return ""
            return "\n\n".join(task.result() for task in tasks)
        except ExceptionGroup as exc:
            cause = exc.exceptions[0] if len(exc.exceptions) == 1 else exc
            raise OCRError("Image OCR failed") from cause
        except Exception as exc:
            raise OCRError("Image OCR failed") from exc
        finally:
            pending.clear()
            self._active_docs -= 1
            if self._active_docs <= 1:
                self._notify_doc_waiters()

    async def _render_batch_async(
        self,
        data: bytes,
        batch_pages: list[int],
        *,
        total_pages: int | None = None,
    ) -> list[BinaryContent]:
        if self.pdf_input:
            if total_pages is not None and len(batch_pages) == total_pages:
                chunk_bytes = data
            else:
                chunk_bytes = await _pdf.run_pdf_task(
                    slice_pdf_pages,
                    data,
                    [p + 1 for p in batch_pages],
                    strict=True,
                )
            return [
                self._binary_content(data=chunk_bytes, media_type="application/pdf")
            ]
        images = await _pdf.run_pdf_task(
            render_pdf_batch,
            data,
            dpi=self.dpi,
            image_format="jpeg",
            page_indices=batch_pages,
        )
        return [
            self._binary_content(data=img, media_type="image/jpeg") for img in images
        ]

    async def pdf(self, data: bytes, pages: Sequence[int] | None = None) -> str:
        self._active_docs += 1
        try:
            if pages is None:
                async with self._render_sem:
                    count = await _pdf.run_pdf_task(pdf_page_count, data)
                target_pages = list(range(count))
                total_pages: int | None = count
            else:
                target_pages = list(pages)
                total_pages = None
            if not target_pages:
                return ""

            doc_sem = self._doc_semaphore()

            async def batch(batch_pages: list[int]) -> str:
                async with doc_sem:
                    async with self._render_sem:
                        parts = await self._render_batch_async(
                            data, batch_pages, total_pages=total_pages
                        )
                    try:
                        async with self.sem:
                            return await self._run(parts)
                    finally:
                        parts.clear()

            tasks: list[asyncio.Task[str]] = []
            async with asyncio.TaskGroup() as group:
                for offset in range(0, len(target_pages), self.batch_size):
                    batch_pages = target_pages[offset : offset + self.batch_size]
                    tasks.append(group.create_task(batch(batch_pages)))
            return "\n\n".join(task.result() for task in tasks)
        except ExceptionGroup as exc:
            cause = exc.exceptions[0] if len(exc.exceptions) == 1 else exc
            raise OCRError(
                "PDF OCR failed; no partial document was returned"
            ) from cause
        except Exception as exc:
            raise OCRError("PDF OCR failed; no partial document was returned") from exc
        finally:
            self._active_docs -= 1
            if self._active_docs <= 1:
                self._notify_doc_waiters()
