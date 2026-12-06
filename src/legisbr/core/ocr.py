"""Shared PydanticAI OCR with bounded rendering and all-or-nothing batches."""

from __future__ import annotations

import asyncio
import io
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
from legisbr.core._markdown import clean_md_tag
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
    "clean_md_tag",
    "usage_scope",
]

usage_scope: ContextVar[str] = ContextVar("ocr_usage_scope", default="global")

_INSTALL_HINT = (
    'Install OCR support with: uv add "legisbr[ocr]" (or: pip install "legisbr[ocr]")'
)
_PNG_COMPATIBLE_MODES = frozenset({"1", "L", "LA", "RGB", "RGBA"})
_RETRYABLE_STATUS_CODES = frozenset({408, 429})
_NON_RETRYABLE_EXC_NAMES = (
    "ModelRequestRejectedError",
    "ModelAuthenticationError",
    "ModelNotFoundError",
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
            if self._in_flight < self._ocr._doc_limit():
                break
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


DEFAULT_PROMPT = """Você é um especialista de extração e formatação de textos jurídicos. O documento fornecido é uma norma jurídica. Extraia todo o conteúdo principal e formate-o em Markdown, seguindo rigorosamente estas regras:

*   **Fidelidade Absoluta (CRÍTICO):** Transcreva o texto exata e literalmente como aparece no documento. Não altere nenhuma palavra, não corrija gramática e não modifique a pontuação. Preservar a exatidão legal é essencial. Não introduza nenhuma palavra ou frase que não esteja presente no documento original.
*   **Estrutura Legal:** Respeite rigorosamente a numeração e a hierarquia legislativa: títulos, capítulos, seções, artigos (Art.), parágrafos (§), incisos (algarismos romanos: I, II, III) e alíneas (letras: a, b, c).
*   **Formatação Markdown:**
    * Use títulos Markdown (`##` ou `###`) para títulos, capítulos e seções.
    * Aplique **negrito** ou *itálico* exatamente onde o texto original estiver em destaque.
    * Caso haja tabelas, preserve a formatação tabular usando a sintaxe de tabelas do Markdown.
    * Se houver uma *ementa* (o bloco de texto que resume a norma, geralmente recuado à direita no topo), formate-a como citação (usando `>` antes do bloco).
*   **Continuidade:** O texto pode ser continuação de uma página anterior ou terminar de forma abrupta. Extraia desde a primeira palavra válida até a última, mesmo que comece ou termine no meio de uma frase.
*   **Limpeza e Exclusões (ATENÇÃO):** Ignore cabeçalhos (headers), rodapés (footers), números de página, datas de impressão ou marcas d'água. **Exclua obrigatoriamente qualquer nota editorial ou aviso legal que inicie com "Este texto não substitui..." ou "Esse texto não substitui..." ou outras notas e observações similares, independentemente de onde apareçam na página.**

Nota: o documento recebido pode estar em branco. Nesse caso, retorne exatamente [EM BRANCO].

Retorne apenas o texto extraído em Markdown. Não inclua a tag ```markdown, saudações, introduções ou explicações adicionais."""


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

    async def _run(self, parts: Sequence[BinaryContent]) -> str:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(5),
            wait=wait_exponential_jitter(initial=2, max=25, jitter=3),
            retry=retry_if_exception(_is_retryable_ocr_error),
            reraise=True,
        ):
            with attempt:
                result = await self.agent.run(["Transcreva o documento.", *parts])
                model = result.response.model_name or "unknown"
                usage = result.usage
                self.usage[model].incr(usage)
                self._scoped_usage[usage_scope.get()][model].incr(usage)
                cleaned = clean_md_tag(result.output.strip()).strip()
                if not cleaned or cleaned.upper() == "[EM BRANCO]":
                    return ""
                return cleaned
        raise AssertionError("Retry loop did not execute")

    def usage_for(self, scope: str) -> dict[str, Any]:
        return {
            model: to_jsonable_python(usage)
            for model, usage in self._scoped_usage.get(scope, {}).items()
        }

    @staticmethod
    def _transcode_to_png(data: bytes) -> list[bytes]:
        from PIL import Image, ImageSequence

        frames: list[bytes] = []
        with Image.open(io.BytesIO(data)) as img:
            for frame in ImageSequence.Iterator(img):
                converted = (
                    frame
                    if frame.mode in _PNG_COMPATIBLE_MODES
                    else frame.convert("RGB")
                )
                try:
                    buf = io.BytesIO()
                    converted.save(buf, format="PNG")
                    frames.append(buf.getvalue())
                finally:
                    if converted is not frame:
                        converted.close()
        return frames

    async def _prepare_image_parts(self, raw: bytes) -> list[BinaryContent]:
        mime = _detect_image_mime(raw)
        if mime in {"image/png", "image/jpeg", "image/gif", "image/webp"}:
            return [self._binary_content(data=raw, media_type=mime)]
        if mime in {"image/bmp", "image/tiff"}:
            png_frames = await asyncio.to_thread(self._transcode_to_png, raw)
            return [
                self._binary_content(data=png_bytes, media_type="image/png")
                for png_bytes in png_frames
            ]
        raise ValueError(
            f"Unsupported or unrecognized image format: {mime or 'unknown'}"
        )

    async def images(self, pngs: Sequence[bytes]) -> str:
        self._active_docs += 1
        try:
            all_parts: list[BinaryContent] = []
            for raw in pngs:
                all_parts.extend(await self._prepare_image_parts(raw))
            if not all_parts:
                return ""
            doc_sem = self._doc_semaphore()

            async def run_batch(batch_parts: list[BinaryContent]) -> str:
                async with doc_sem:
                    async with self.sem:
                        return await self._run(batch_parts)

            tasks: list[asyncio.Task[str]] = []
            async with asyncio.TaskGroup() as group:
                for offset in range(0, len(all_parts), self.batch_size):
                    batch_parts = all_parts[offset : offset + self.batch_size]
                    tasks.append(group.create_task(run_batch(batch_parts)))
            return "\n\n".join(task.result() for task in tasks)
        except ExceptionGroup as exc:
            cause = exc.exceptions[0] if len(exc.exceptions) == 1 else exc
            raise OCRError("Image OCR failed") from cause
        except Exception as exc:
            raise OCRError("Image OCR failed") from exc
        finally:
            self._active_docs -= 1
            if self._active_docs <= 1:
                self._notify_doc_waiters()

    def _render_batch(
        self,
        data: bytes,
        start: int,
        end: int,
        *,
        page_indices: Sequence[int] | None = None,
    ) -> list[BinaryContent]:
        if self.pdf_input:
            if page_indices is not None:
                chunk_bytes = slice_pdf_pages(
                    data, [p + 1 for p in page_indices], strict=True
                )
            elif start == 0 and end > 0 and end == pdf_page_count(data):
                chunk_bytes = data
            else:
                chunk_bytes = slice_pdf_pages(
                    data, list(range(start + 1, end + 1)), strict=True
                )
            return [
                self._binary_content(data=chunk_bytes, media_type="application/pdf")
            ]
        return [
            self._binary_content(data=img, media_type="image/jpeg")
            for img in render_pdf_batch(
                data,
                start,
                end,
                dpi=self.dpi,
                image_format="jpeg",
                page_indices=page_indices,
            )
        ]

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
