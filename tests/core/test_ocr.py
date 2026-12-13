from __future__ import annotations

import asyncio
import io

import pypdf
import pytest
from PIL import Image
from pydantic_ai.messages import BinaryContent, ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from legisbr.core.ocr import OCR, OCRError


def pdf_bytes():
    writer = pypdf.PdfWriter()
    for _ in range(3):
        writer.add_blank_page(width=595, height=842)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _pdf_with_pages(n: int) -> bytes:
    writer = pypdf.PdfWriter()
    for _ in range(n):
        writer.add_blank_page(width=595, height=842)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


@pytest.mark.parametrize("pdf_input", [False, True])
@pytest.mark.parametrize("failed_batch", [0, 1, 2])
async def test_any_failed_batch_rejects_entire_pdf(pdf_input, failed_batch):
    ocr = OCR("test", batch_size=1, concurrency=1, pdf_input=pdf_input)
    calls = 0

    async def respond(messages, info):
        nonlocal calls
        current = calls
        calls += 1
        if current == failed_batch:
            raise ValueError("batch failed")
        return ModelResponse(parts=[TextPart("page")])

    with ocr.agent.override(model=FunctionModel(respond)):
        with pytest.raises(OCRError):
            await ocr.pdf(pdf_bytes())


async def test_shared_concurrency_and_usage():
    ocr = OCR("test", batch_size=1, concurrency=2)
    active = peak = 0
    reached_two = asyncio.Event()

    async def respond(messages, info):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active >= 2:
            reached_two.set()
        else:
            try:
                await asyncio.wait_for(reached_two.wait(), timeout=2.0)
            except TimeoutError:
                pass
        await asyncio.sleep(0.01)
        active -= 1
        return ModelResponse(parts=[TextPart("page")])

    with ocr.agent.override(model=FunctionModel(respond)):
        texts = await asyncio.gather(*(ocr.pdf(pdf_bytes()) for _ in range(3)))
    assert texts == ["page\n\npage\n\npage"] * 3
    assert peak == 2
    assert sum(usage.requests for usage in ocr.usage.values()) == 9


async def test_successful_blank_batch_and_markdown_fence_stripping():
    ocr = OCR("test", batch_size=1, concurrency=1)
    assert ocr.agent.output_type is str
    calls = 0

    async def respond(messages, info):
        nonlocal calls
        calls += 1
        assert info.output_tools == []
        if calls == 1:
            return ModelResponse(parts=[TextPart("```markdown\npage 1\n```")])
        if calls == 2:
            return ModelResponse(parts=[TextPart("   \n\t  ")])
        return ModelResponse(parts=[TextPart("page 3")])

    with ocr.agent.override(model=FunctionModel(respond)):
        assert await ocr.pdf(pdf_bytes()) == "page 1\n\n\n\npage 3"
    assert calls == 3


async def test_live_usage_cost_can_be_saved_to_sqlite() -> None:
    import json
    from decimal import Decimal

    from pydantic_ai.usage import RunUsage

    from legisbr.core.store import Store

    ocr = OCR("test")
    ocr._scoped_usage["live"]["claude-haiku-5-5"] = RunUsage(
        input_tokens=42, output_tokens=10, requests=1, cost=Decimal("0.000123")
    )
    async with Store(":memory:") as store:
        run_id = await store.start_run("OCR_TEST")
        await store.finish_run(run_id, 1, 0, ocr.usage_for("live"))
        saved = json.loads(
            store.connection.execute("SELECT llm_usage FROM runs").fetchone()[0]
        )
    assert saved["claude-haiku-5-5"]["input_tokens"] == 42
    assert saved["claude-haiku-5-5"]["cost"] == "0.000123"


def test_ocr_missing_pydantic_ai_raises_install_hint(monkeypatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "pydantic_ai", None)
    with pytest.raises(
        ImportError, match=r'uv add "legisbr\[ocr\]".*pip install "legisbr\[ocr\]"'
    ) as exc_info:
        OCR("openai:gpt-4.1-mini")
    assert "ocr-" not in str(exc_info.value)


async def test_pdf_rendering_is_decoupled_from_llm_sem_and_bounded_by_render_sem(
    monkeypatch,
) -> None:
    import legisbr.core.ocr as ocr_mod
    from legisbr.core import pdf as pdf_mod

    ocr = OCR("test", batch_size=1, concurrency=1)
    # With concurrency=1, LLM sem has 1 slot; rendering happens OUTSIDE self.sem so
    # a second document can render while the first holds the sole LLM slot!
    llm_busy = asyncio.Event()
    batch1_rendered_while_llm_busy = asyncio.Event()
    render_calls = 0

    async def async_pdf_task(fn, *args, **kwargs):
        if fn is ocr_mod.render_pdf_batch:
            nonlocal render_calls
            idx = render_calls
            render_calls += 1
            if idx == 1:
                await asyncio.wait_for(llm_busy.wait(), timeout=2.0)
                batch1_rendered_while_llm_busy.set()
            return [b"\xff\xd8\xff" + f"batch-{idx}".encode()]
        return fn(*args, **kwargs)

    monkeypatch.setattr(pdf_mod, "run_pdf_task", async_pdf_task)

    async def respond(messages, info):
        if not llm_busy.is_set():
            llm_busy.set()
            await asyncio.wait_for(batch1_rendered_while_llm_busy.wait(), timeout=2.0)
        return ModelResponse(parts=[TextPart("page")])

    with ocr.agent.override(model=FunctionModel(respond)):
        out1, out2 = await asyncio.wait_for(
            asyncio.gather(ocr.pdf(_pdf_with_pages(1)), ocr.pdf(_pdf_with_pages(1))),
            timeout=3.0,
        )

    assert batch1_rendered_while_llm_busy.is_set()
    assert (out1, out2) == ("page", "page")

    # With concurrency=8, _render_sem bounds concurrent renders to min(4, 8) == 4.
    ocr8 = OCR("test", batch_size=1, concurrency=8)
    render_active = render_peak = 0
    reached_four = asyncio.Event()

    async def bounded_pdf_task(fn, *args, **kwargs):
        nonlocal render_active, render_peak
        if fn is ocr_mod.render_pdf_batch:
            render_active += 1
            render_peak = max(render_peak, render_active)
            if render_active >= 4:
                reached_four.set()
            await asyncio.sleep(0.02)
            render_active -= 1
            return [b"\xff\xd8\xffimg"]
        return fn(*args, **kwargs)

    monkeypatch.setattr(pdf_mod, "run_pdf_task", bounded_pdf_task)

    async def fast_respond(messages, info):
        return ModelResponse(parts=[TextPart("ok")])

    with ocr8.agent.override(model=FunctionModel(fast_respond)):
        out = await asyncio.wait_for(ocr8.pdf(_pdf_with_pages(6)), timeout=3.0)
    assert out == "\n\n".join(["ok"] * 6)
    assert render_peak == 4


async def test_ocr_defaults_dpi_validation_and_jpeg_batch_rendering() -> None:
    default_ocr = OCR("test")
    assert default_ocr.concurrency == 24
    assert default_ocr.dpi == 120

    with pytest.raises(ValueError, match="positive"):
        OCR("test", dpi=0)
    ocr_low = OCR("test", dpi=100)
    parts = await ocr_low._render_batch_async(pdf_bytes(), [0])
    assert len(parts) == 1
    assert parts[0].media_type == "image/jpeg"
    assert parts[0].data.startswith(b"\xff\xd8\xff")
    with Image.open(io.BytesIO(parts[0].data)) as img:
        assert img.format == "JPEG"
        assert 800 <= img.width <= 900


async def test_ocr_pdf_doc_sem_prevents_large_pdf_starving_other_docs(
    monkeypatch,
) -> None:
    import legisbr.core.ocr as ocr_mod
    from legisbr.core import pdf as pdf_mod

    ocr = OCR("test", batch_size=1, concurrency=8)
    # While 2 docs are active, doc_limit = max(4, min(12, (8 * 3) // 4)) = 6,
    # leaving 2 global slots for the second doc.
    large_pdf = _pdf_with_pages(12)
    small_pdf = _pdf_with_pages(1)
    large_tag = f"doc-{len(large_pdf)}-".encode()

    large_active = large_peak_contended = 0
    large_saturated = asyncio.Event()
    small_done = asyncio.Event()

    async def async_pdf_task(fn, *args, **kwargs):
        if fn is ocr_mod.render_pdf_batch:
            data = args[0]
            if data == small_pdf:
                await asyncio.wait_for(large_saturated.wait(), timeout=2.0)
            idx = (kwargs.get("page_indices") or [0])[0]
            return [f"doc-{len(data)}-p{idx}".encode()]
        return fn(*args, **kwargs)

    monkeypatch.setattr(pdf_mod, "run_pdf_task", async_pdf_task)

    async def respond(messages, info):
        nonlocal large_active, large_peak_contended
        payload = b""
        for msg in messages:
            for part in getattr(msg, "parts", ()):
                content = getattr(part, "content", None)
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, BinaryContent):
                            payload = item.data
        if payload.startswith(large_tag):
            large_active += 1
            if not small_done.is_set():
                large_peak_contended = max(large_peak_contended, large_active)
            if large_active >= 6:
                large_saturated.set()
            try:
                await asyncio.wait_for(small_done.wait(), timeout=2.0)
            finally:
                large_active -= 1
            return ModelResponse(parts=[TextPart("big")])
        small_done.set()
        return ModelResponse(parts=[TextPart("small")])

    with ocr.agent.override(model=FunctionModel(respond)):
        large_out, small_out = await asyncio.wait_for(
            asyncio.gather(ocr.pdf(large_pdf), ocr.pdf(small_pdf)), timeout=2.0
        )

    assert small_out == "small"
    assert large_peak_contended == 6
    assert large_out == "\n\n".join(["big"] * 12)
    assert ocr._active_docs == 0


async def test_ocr_pdf_explicit_pages_renders_non_contiguous_without_slicing(
    monkeypatch,
) -> None:
    import legisbr.core.ocr as ocr_mod

    pdf5 = _pdf_with_pages(5)

    # 1. Image mode (pdf_input=False): never calls slice_pdf_pages or pdf_page_count!
    def fail_slice(*args, **kwargs):
        raise AssertionError("slice_pdf_pages must not be called in image mode")

    def fail_count(*args, **kwargs):
        raise AssertionError("pdf_page_count must not be called when pages= is given")

    seen_batches: list[list[int]] = []
    real_render = ocr_mod.render_pdf_batch

    def spy_render(data, *args, **kwargs):
        seen_batches.append(list(kwargs["page_indices"]))
        return real_render(data, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(ocr_mod, "slice_pdf_pages", fail_slice)
        mp.setattr(ocr_mod, "pdf_page_count", fail_count)
        mp.setattr(ocr_mod, "render_pdf_batch", spy_render)

        ocr = OCR("test", batch_size=2, concurrency=2, pdf_input=False)

        async def respond_img(messages, info):
            n_imgs = sum(
                1
                for msg in messages
                for part in getattr(msg, "parts", ())
                for item in (
                    part.content
                    if isinstance(getattr(part, "content", None), list)
                    else ()
                )
                if isinstance(item, BinaryContent) and item.media_type == "image/jpeg"
            )
            return ModelResponse(parts=[TextPart(f"imgs:{n_imgs}")])

        with ocr.agent.override(model=FunctionModel(respond_img)):
            out = await ocr.pdf(pdf5, pages=[0, 2, 4])
        assert seen_batches == [[0, 2], [4]]
        assert out == "imgs:2\n\nimgs:1"

    # 2. PDF input mode (pdf_input=True): slices 1-based pages per batch.
    sliced_calls: list[list[int]] = []
    real_slice = ocr_mod.slice_pdf_pages

    def spy_slice(data, pages_1based, *, strict=False):
        sliced_calls.append(list(pages_1based))
        return real_slice(data, pages_1based, strict=strict)

    with monkeypatch.context() as mp:
        mp.setattr(ocr_mod, "slice_pdf_pages", spy_slice)
        ocr_pdf = OCR("test", batch_size=2, concurrency=2, pdf_input=True)

        async def respond_pdf(messages, info):
            return ModelResponse(parts=[TextPart("chunk")])

        with ocr_pdf.agent.override(model=FunctionModel(respond_pdf)):
            out_pdf = await ocr_pdf.pdf(pdf5, pages=[0, 2, 4])
        assert sliced_calls == [[1, 3], [5]]
        assert out_pdf == "chunk\n\nchunk"


async def test_ocr_images_sniffs_mime_types_and_transcodes_bmp_and_tiff() -> None:
    def encode(fmt: str) -> bytes:
        img = Image.new("RGB", (16, 16), (120, 80, 40))
        buf = io.BytesIO()
        img.save(buf, format=fmt)
        return buf.getvalue()

    samples = [
        ("PNG", "image/png", encode("PNG")),
        ("JPEG", "image/jpeg", encode("JPEG")),
        ("GIF", "image/gif", encode("GIF")),
        ("WEBP", "image/webp", encode("WEBP")),
        ("BMP", "image/jpeg", encode("BMP")),
        ("TIFF", "image/jpeg", encode("TIFF")),
    ]
    seen_parts: list[BinaryContent] = []

    async def respond(messages, info):
        for msg in messages:
            for part in getattr(msg, "parts", ()):
                content = getattr(part, "content", None)
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, BinaryContent):
                            seen_parts.append(item)
        return ModelResponse(parts=[TextPart("ok")])

    ocr = OCR("test", batch_size=10, concurrency=1)
    with ocr.agent.override(model=FunctionModel(respond)):
        result = await ocr.images([raw for _, _, raw in samples])

    assert result == "ok"
    assert [p.media_type for p in seen_parts] == [exp for _, exp, _ in samples]
    # BMP and TIFF were re-encoded to valid JPEG bytes.
    assert seen_parts[4].data.startswith(b"\xff\xd8\xff")
    assert seen_parts[5].data.startswith(b"\xff\xd8\xff")

    # Non-image payload raises OCRError.
    with ocr.agent.override(model=FunctionModel(respond)):
        with pytest.raises(OCRError):
            await ocr.images([b"not an image payload"])


async def test_ocr_images_runs_batches_in_parallel_preserving_order() -> None:
    def make_png(color: int) -> bytes:
        img = Image.new("RGB", (8, 8), (color, color, color))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    raw_pngs = [make_png(i * 40) for i in range(4)]
    by_bytes = {raw: i for i, raw in enumerate(raw_pngs)}
    active = peak = 0
    reached_two = asyncio.Event()

    async def respond(messages, info):
        nonlocal active, peak
        idx = -1
        for msg in messages:
            for part in getattr(msg, "parts", ()):
                content = getattr(part, "content", None)
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, BinaryContent) and item.data in by_bytes:
                            idx = by_bytes[item.data]
        active += 1
        peak = max(peak, active)
        if active >= 2:
            reached_two.set()
        else:
            await asyncio.wait_for(reached_two.wait(), timeout=2.0)
        # Reverse sleep order so batch 3 finishes before batch 0!
        await asyncio.sleep(0.01 * (4 - idx))
        active -= 1
        return ModelResponse(parts=[TextPart(f"img{idx}")])

    ocr = OCR("test", batch_size=1, concurrency=4)
    with ocr.agent.override(model=FunctionModel(respond)):
        out = await asyncio.wait_for(ocr.images(raw_pngs), timeout=3.0)

    assert peak >= 2
    assert out == "img0\n\nimg1\n\nimg2\n\nimg3"


async def test_ocr_default_model_settings_anthropic_caching_and_overrides(
    monkeypatch,
) -> None:
    from pydantic_ai.models import ModelRequestParameters

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")

    # 1. Generic/non-Anthropic models default to thinking=False with no Anthropic cache key.
    generic = OCR("test")
    assert generic.model_settings == {"thinking": False}
    assert generic.agent.model_settings == {"thinking": False}

    openai_only = OCR("openai:gpt-4.1-mini")
    assert openai_only.model_settings == {"thinking": False}
    assert "anthropic_cache_instructions" not in openai_only.model_settings

    # 2. Pure Anthropic model(s) auto-enable anthropic_cache_instructions=True.
    anthropic_single = OCR("anthropic:claude-haiku-4-5")
    assert anthropic_single.model_settings == {
        "thinking": False,
        "anthropic_cache_instructions": True,
    }
    anthropic_fallback = OCR("anthropic:claude-haiku-4-5,anthropic:claude-sonnet-4-6")
    assert anthropic_fallback.model_settings == {
        "thinking": False,
        "anthropic_cache_instructions": True,
    }

    # 3. Mixed fallback (Anthropic + OpenAI) enables caching ONLY on the Anthropic model!
    mixed = OCR("anthropic:claude-haiku-4-5,openai:gpt-4.1-mini")
    assert mixed.model_settings == {"thinking": False}
    assert "anthropic_cache_instructions" not in mixed.model_settings
    anth_prepared, anth_params = mixed.agent.model.models[0].prepare_request(
        mixed.agent.model_settings, ModelRequestParameters()
    )
    assert anth_params.thinking is False
    assert anth_prepared == {"anthropic_cache_instructions": True}
    oai_prepared, _ = mixed.agent.model.models[1].prepare_request(
        mixed.agent.model_settings, ModelRequestParameters()
    )
    assert not oai_prepared or "anthropic_cache_instructions" not in oai_prepared

    # 4. Caller model_settings overrides take precedence over defaults.
    custom = OCR(
        "anthropic:claude-haiku-4-5",
        model_settings={
            "thinking": True,
            "anthropic_cache_instructions": False,
            "temperature": 0.0,
        },
    )
    assert custom.model_settings == {
        "thinking": True,
        "anthropic_cache_instructions": False,
        "temperature": 0.0,
    }

    # 5. Model settings are forwarded through Agent -> model.prepare_request() & agent.run().
    prepared_settings, prepared_params = anthropic_single.agent.model.prepare_request(
        anthropic_single.agent.model_settings, ModelRequestParameters()
    )
    assert prepared_params.thinking is False
    assert prepared_settings == {"anthropic_cache_instructions": True}

    seen_settings: list[dict | None] = []

    async def respond(messages, info):
        seen_settings.append(dict(info.model_settings) if info.model_settings else None)
        return ModelResponse(parts=[TextPart("ok")])

    with custom.agent.override(model=FunctionModel(respond)):
        assert await custom.pdf(_pdf_with_pages(1)) == "ok"
    assert seen_settings == [
        {"anthropic_cache_instructions": False, "temperature": 0.0}
    ]


async def test_ocr_pdf_sliding_window_does_not_block_on_slow_straggler(
    monkeypatch,
) -> None:
    import legisbr.core.ocr as ocr_mod

    ocr = OCR("test", batch_size=1, concurrency=2)
    monkeypatch.setattr(
        ocr_mod,
        "render_pdf_batch",
        lambda data, start=0, end=None, **kw: [
            f"batch-{(kw.get('page_indices') or [start])[0]}".encode()
        ],
    )
    release_batch_0 = asyncio.Event()
    later_batches_done = asyncio.Event()
    completed: list[int] = []
    active = peak = 0

    async def respond(messages, info):
        nonlocal active, peak
        batch_idx = -1
        for msg in messages:
            for part in getattr(msg, "parts", ()):
                content = getattr(part, "content", None)
                if isinstance(content, list):
                    for item in content:
                        if hasattr(item, "data") and item.data.startswith(b"batch-"):
                            batch_idx = int(item.data.decode().split("-")[1])
        active += 1
        peak = max(peak, active)
        try:
            if batch_idx == 0:
                await asyncio.wait_for(release_batch_0.wait(), timeout=2.0)
            else:
                await asyncio.sleep(0.005)
                completed.append(batch_idx)
                # Batches 1, 2, AND 3 must all finish while batch 0 is still blocked!
                if set(completed) == {1, 2, 3}:
                    later_batches_done.set()
                    release_batch_0.set()
            return ModelResponse(parts=[TextPart(f"p{batch_idx}")])
        finally:
            active -= 1

    with ocr.agent.override(model=FunctionModel(respond)):
        result = await asyncio.wait_for(ocr.pdf(_pdf_with_pages(4)), timeout=3.0)

    assert later_batches_done.is_set()
    assert peak == 2
    assert result == "p0\n\np1\n\np2\n\np3"


async def test_ocr_pdf_sliding_window_all_or_nothing_cancels_in_flight_batches(
    monkeypatch,
) -> None:
    import legisbr.core.ocr as ocr_mod

    ocr = OCR("test", batch_size=1, concurrency=2)
    monkeypatch.setattr(
        ocr_mod,
        "render_pdf_batch",
        lambda data, start=0, end=None, **kw: [
            f"batch-{(kw.get('page_indices') or [start])[0]}".encode()
        ],
    )
    batch_0_started = asyncio.Event()
    batch_0_cancelled = asyncio.Event()
    started_batches: list[int] = []

    async def respond(messages, info):
        batch_idx = -1
        for msg in messages:
            for part in getattr(msg, "parts", ()):
                content = getattr(part, "content", None)
                if isinstance(content, list):
                    for item in content:
                        if hasattr(item, "data") and item.data.startswith(b"batch-"):
                            batch_idx = int(item.data.decode().split("-")[1])
        started_batches.append(batch_idx)
        if batch_idx == 0:
            batch_0_started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                batch_0_cancelled.set()
                raise
        if batch_idx == 1:
            await asyncio.wait_for(batch_0_started.wait(), timeout=2.0)
            raise ValueError("batch 1 exploded")
        return ModelResponse(parts=[TextPart(f"p{batch_idx}")])

    before_tasks = set(asyncio.all_tasks())
    with ocr.agent.override(model=FunctionModel(respond)):
        with pytest.raises(OCRError) as exc_info:
            await asyncio.wait_for(ocr.pdf(_pdf_with_pages(5)), timeout=3.0)

    assert isinstance(exc_info.value.__cause__, ValueError)
    assert "batch 1 exploded" in str(exc_info.value.__cause__)
    assert batch_0_cancelled.is_set()
    assert not (set(asyncio.all_tasks()) - before_tasks)


async def test_ocr_retry_predicate_retries_transient_up_to_5_and_skips_4xx(
    monkeypatch,
) -> None:
    import pydantic_ai.exceptions as pe
    import legisbr.core.ocr as ocr_mod
    from legisbr.core.ocr import _is_retryable_ocr_error

    # Retryable single exceptions
    assert _is_retryable_ocr_error(TimeoutError("timed out")) is True
    assert _is_retryable_ocr_error(pe.ModelHTTPError(408, "m")) is True
    assert _is_retryable_ocr_error(pe.ModelHTTPError(429, "m")) is True
    assert _is_retryable_ocr_error(pe.ModelHTTPError(500, "m")) is True
    assert _is_retryable_ocr_error(pe.ModelHTTPError(503, "m")) is True
    assert _is_retryable_ocr_error(pe.ModelConnectionError("m", "conn")) is True
    assert _is_retryable_ocr_error(pe.ModelTimeoutError("m", "to")) is True
    assert _is_retryable_ocr_error(pe.ModelRequestTimeout("m", 5.0)) is True
    assert _is_retryable_ocr_error(pe.ModelRateLimitError("m", "rl")) is True
    assert _is_retryable_ocr_error(pe.ModelServerError("m", "srv")) is True
    assert _is_retryable_ocr_error(pe.ModelUnavailableError("m", "unavail")) is True

    # Non-retryable 4xx & rejection errors
    for code in (400, 401, 403, 404):
        assert _is_retryable_ocr_error(pe.ModelHTTPError(code, "m")) is False
    assert _is_retryable_ocr_error(pe.ModelRequestRejectedError("m", "bad")) is False
    assert _is_retryable_ocr_error(pe.ModelAuthenticationError("m", "auth")) is False
    assert _is_retryable_ocr_error(pe.ModelNotFoundError("m", "404")) is False
    assert _is_retryable_ocr_error(ValueError("bad input")) is False

    # FallbackExceptionGroup recursion
    transient_group = pe.FallbackExceptionGroup(
        "all failed", [pe.ModelHTTPError(503, "a"), pe.ModelHTTPError(429, "b")]
    )
    assert _is_retryable_ocr_error(transient_group) is True
    mixed_group = pe.FallbackExceptionGroup(
        "mixed", [pe.ModelHTTPError(404, "a"), pe.ModelHTTPError(503, "b")]
    )
    assert _is_retryable_ocr_error(mixed_group) is True
    permanent_group = pe.FallbackExceptionGroup(
        "permanent", [pe.ModelHTTPError(400, "a"), pe.ModelHTTPError(401, "b")]
    )
    assert _is_retryable_ocr_error(permanent_group) is False

    # Verify _run() does NOT retry 400 (only 1 attempt) and DOES retry 429 up to 5 attempts.
    monkeypatch.setattr(
        ocr_mod, "wait_exponential_jitter", lambda **kw: lambda state: 0
    )
    ocr = OCR("test", batch_size=1, concurrency=1)

    attempts_400 = 0

    async def fail_400(messages, info):
        nonlocal attempts_400
        attempts_400 += 1
        raise pe.ModelHTTPError(400, "test")

    with ocr.agent.override(model=FunctionModel(fail_400)):
        with pytest.raises(OCRError):
            await ocr.pdf(_pdf_with_pages(1))
    assert attempts_400 == 1

    attempts_429 = 0

    async def flaky_429(messages, info):
        nonlocal attempts_429
        attempts_429 += 1
        if attempts_429 < 5:
            raise pe.ModelHTTPError(429, "test")
        return ModelResponse(parts=[TextPart("recovered")])

    with ocr.agent.override(model=FunctionModel(flaky_429)):
        assert await ocr.pdf(_pdf_with_pages(1)) == "recovered"
    assert attempts_429 == 5

    attempts_perm_503 = 0

    async def always_503(messages, info):
        nonlocal attempts_perm_503
        attempts_perm_503 += 1
        raise pe.ModelHTTPError(503, "test")

    with ocr.agent.override(model=FunctionModel(always_503)):
        with pytest.raises(OCRError):
            await ocr.pdf(_pdf_with_pages(1))
    assert attempts_perm_503 == 5


async def test_ocr_images_handles_cmyk_and_multipage_tiffs() -> None:
    # 1. CMYK single-page TIFF
    cmyk_buf = io.BytesIO()
    Image.new("CMYK", (16, 16), (10, 20, 30, 40)).save(cmyk_buf, format="TIFF")
    cmyk_tiff = cmyk_buf.getvalue()

    # 2. Multi-page (3-frame) TIFF with distinct colors + a CMYK frame
    frames = [
        Image.new("RGB", (16, 16), (255, 0, 0)),
        Image.new("RGB", (16, 16), (0, 255, 0)),
        Image.new("CMYK", (16, 16), (0, 0, 255, 10)),
    ]
    multi_buf = io.BytesIO()
    frames[0].save(multi_buf, format="TIFF", save_all=True, append_images=frames[1:])
    multi_tiff = multi_buf.getvalue()

    batches_seen: list[list[BinaryContent]] = []

    async def respond(messages, info):
        batch: list[BinaryContent] = []
        for msg in messages:
            for part in getattr(msg, "parts", ()):
                content = getattr(part, "content", None)
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, BinaryContent):
                            batch.append(item)
        batches_seen.append(batch)
        return ModelResponse(parts=[TextPart(f"b{len(batches_seen)}")])

    ocr = OCR("test", batch_size=2, concurrency=1)
    with ocr.agent.override(model=FunctionModel(respond)):
        out = await ocr.images([cmyk_tiff, multi_tiff])

    assert out == "b1\n\nb2"
    # Total 4 frames (1 CMYK + 3 multi-page TIFF frames), batched into 2 + 2.
    assert [len(b) for b in batches_seen] == [2, 2]
    all_parts = [p for b in batches_seen for p in b]
    assert all(p.media_type == "image/jpeg" for p in all_parts)
    assert all(p.data.startswith(b"\xff\xd8\xff") for p in all_parts)


async def test_ocr_pdf_page_count_uses_render_sem_and_pdf_input_bypasses_slice(
    monkeypatch,
) -> None:
    import legisbr.core.ocr as ocr_mod

    ocr = OCR("test", batch_size=5, concurrency=2, pdf_input=True)
    sem_acquired_during_count: list[bool] = []
    initial_sem_value = ocr._render_sem._value
    real_count = ocr_mod.pdf_page_count

    def spy_count(data: bytes) -> int:
        sem_acquired_during_count.append(ocr._render_sem._value < initial_sem_value)
        return real_count(data)

    def fail_slice(*args, **kwargs):
        raise AssertionError(
            "slice_pdf_pages should be bypassed when start==0 and end==count"
        )

    with monkeypatch.context() as mp:
        mp.setattr(ocr_mod, "pdf_page_count", spy_count)
        mp.setattr(ocr_mod, "slice_pdf_pages", fail_slice)

        async def respond(messages, info):
            return ModelResponse(parts=[TextPart("full")])

        with ocr.agent.override(model=FunctionModel(respond)):
            assert await ocr.pdf(_pdf_with_pages(3)) == "full"
    # First call was pdf_page_count in pdf(), which must hold _render_sem!
    assert sem_acquired_during_count == [True]

    # Out-of-range batch with pdf_input=True raises ValueError via strict=True.
    ocr2 = OCR("test", batch_size=1, concurrency=1, pdf_input=True)
    with pytest.raises(ValueError, match="out of range"):
        await ocr2._render_batch_async(_pdf_with_pages(2), [0, 1, 2, 3, 4])


async def test_ocr_pdf_rendering_is_picklable_under_real_process_executor(
    monkeypatch,
) -> None:
    from legisbr.core import pdf as pdf_mod

    runner = pdf_mod.PdfRunner(executor="process", max_workers=1)
    try:

        async def real_task(fn, *args, **kwargs):
            return await runner.run(fn, *args, **kwargs)

        monkeypatch.setattr(pdf_mod, "run_pdf_task", real_task)
        ocr = OCR("test", batch_size=2, concurrency=2, pdf_input=False)

        async def respond(messages, info):
            return ModelResponse(parts=[TextPart("spawned")])

        with ocr.agent.override(model=FunctionModel(respond)):
            out = await ocr.pdf(_pdf_with_pages(2))
        assert out == "spawned"
    finally:
        runner.shutdown(wait=True)


async def test_ocr_blank_page_sentinel_normalizes_to_empty_string() -> None:
    ocr = OCR("test", batch_size=1, concurrency=1)

    async def respond(messages, info):
        return ModelResponse(parts=[TextPart("[EM BRANCO]")])

    with ocr.agent.override(model=FunctionModel(respond)):
        out = await ocr.pdf(_pdf_with_pages(1))
    assert out == ""


async def test_ocr_work_conserving_doc_gate_caps_contention_and_bursts_alone(
    monkeypatch,
) -> None:
    import legisbr.core.ocr as ocr_mod
    from legisbr.core import pdf as pdf_mod

    async def fast_pdf_task(fn, *args, **kwargs):
        if fn is ocr_mod.render_pdf_batch:
            data = args[0]
            idx = (kwargs.get("page_indices") or [0])[0]
            return [f"doc-{len(data)}-p{idx}".encode()]
        return fn(*args, **kwargs)

    monkeypatch.setattr(pdf_mod, "run_pdf_task", fast_pdf_task)

    def extract_payload(messages) -> bytes:
        for msg in messages:
            for part in getattr(msg, "parts", ()):
                content = getattr(part, "content", None)
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, BinaryContent):
                            return item.data
        return b""

    # (a) When 2 large docs run concurrently at concurrency=20, each is capped at <= 12.
    ocr = OCR("test", batch_size=1, concurrency=20)
    doc_a = _pdf_with_pages(16)
    doc_b = _pdf_with_pages(17)
    tag_a = f"doc-{len(doc_a)}-".encode()
    active_a = active_b = peak_a = peak_b = 0
    both_running = asyncio.Event()

    async def respond_contended(messages, info):
        nonlocal active_a, active_b, peak_a, peak_b
        is_a = extract_payload(messages).startswith(tag_a)
        if is_a:
            active_a += 1
            peak_a = max(peak_a, active_a)
        else:
            active_b += 1
            peak_b = max(peak_b, active_b)
        if active_a >= 8 and active_b >= 8:
            both_running.set()
        try:
            await asyncio.wait_for(both_running.wait(), timeout=2.0)
            await asyncio.sleep(0.01)
        finally:
            if is_a:
                active_a -= 1
            else:
                active_b -= 1
        return ModelResponse(parts=[TextPart("ok")])

    with ocr.agent.override(model=FunctionModel(respond_contended)):
        await asyncio.wait_for(
            asyncio.gather(ocr.pdf(doc_a), ocr.pdf(doc_b)), timeout=3.0
        )
    assert peak_a <= 12
    assert peak_b <= 12
    assert ocr._active_docs == 0

    # (b) When a lone giant doc runs alone, it bursts all the way to full concurrency (20).
    giant = _pdf_with_pages(24)
    lone_active = lone_peak = 0
    reached_full = asyncio.Event()

    async def respond_lone(messages, info):
        nonlocal lone_active, lone_peak
        lone_active += 1
        lone_peak = max(lone_peak, lone_active)
        if lone_active >= 20:
            reached_full.set()
        try:
            await asyncio.wait_for(reached_full.wait(), timeout=2.0)
        finally:
            lone_active -= 1
        return ModelResponse(parts=[TextPart("ok")])

    with ocr.agent.override(model=FunctionModel(respond_lone)):
        out = await asyncio.wait_for(ocr.pdf(giant), timeout=3.0)
    assert lone_peak == 20
    assert len(out.split("\n\n")) == 24
    assert ocr._active_docs == 0

    # (c) Dynamic wake: doc starts contended (capped at 12), bursts to 20 once peer finishes!
    giant2 = _pdf_with_pages(24)
    short = _pdf_with_pages(1)
    short_tag = f"doc-{len(short)}-".encode()
    g_active = g_peak_contended = g_peak_total = 0
    contended_hit = asyncio.Event()
    short_finished = asyncio.Event()
    burst_hit = asyncio.Event()

    async def respond_transition(messages, info):
        nonlocal g_active, g_peak_contended, g_peak_total
        payload = extract_payload(messages)
        if payload.startswith(short_tag):
            await asyncio.wait_for(contended_hit.wait(), timeout=2.0)
            return ModelResponse(parts=[TextPart("short")])
        g_active += 1
        g_peak_total = max(g_peak_total, g_active)
        if not short_finished.is_set():
            g_peak_contended = max(g_peak_contended, g_active)
            if g_active >= 12:
                contended_hit.set()
        if g_active >= 20:
            burst_hit.set()
        try:
            await asyncio.wait_for(burst_hit.wait(), timeout=2.0)
        finally:
            g_active -= 1
        return ModelResponse(parts=[TextPart("g")])

    async def run_short() -> str:
        res = await ocr.pdf(short)
        short_finished.set()
        return res

    with ocr.agent.override(model=FunctionModel(respond_transition)):
        g_out, s_out = await asyncio.wait_for(
            asyncio.gather(ocr.pdf(giant2), run_short()), timeout=3.0
        )
    assert s_out == "short"
    assert g_peak_contended == 12
    assert g_peak_total == 20
    assert len(g_out.split("\n\n")) == 24
    assert ocr._active_docs == 0

    # (d) OCR.images() also tracks _active_docs and restores to 0 on error.
    img_buf = io.BytesIO()
    Image.new("RGB", (4, 4), (1, 2, 3)).save(img_buf, format="PNG")
    raw_png = img_buf.getvalue()

    async def fail_respond(messages, info):
        raise ValueError("boom")

    with ocr.agent.override(model=FunctionModel(fail_respond)):
        with pytest.raises(OCRError):
            await ocr.images([raw_png])
    assert ocr._active_docs == 0


async def test_ocr_doc_limit_bounded_by_concurrency_under_low_memory(
    monkeypatch,
) -> None:
    import legisbr.core.ocr as ocr_mod
    from legisbr.core import pdf as pdf_mod

    # Low-memory concurrency=2 must never exceed 2 per-doc batches (not 4).
    ocr_low = OCR("test", batch_size=1, concurrency=2)
    ocr_low._active_docs = 1
    assert ocr_low._doc_limit() == 2
    ocr_low._active_docs = 2
    assert ocr_low._doc_limit() == 1
    ocr_low._active_docs = 0

    ocr_one = OCR("test", batch_size=1, concurrency=1)
    ocr_one._active_docs = 1
    assert ocr_one._doc_limit() == 1
    ocr_one._active_docs = 2
    assert ocr_one._doc_limit() == 1

    # End-to-end check: with concurrency=2 on a 6-page PDF, at most 2 batches enter
    # rendering/LLM simultaneously (proving _doc_limit() caps buffered batches at 2, not 4).
    in_flight = peak_in_flight = 0

    async def fast_pdf_task(fn, *args, **kwargs):
        nonlocal in_flight, peak_in_flight
        if fn is ocr_mod.render_pdf_batch:
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
            return [b"\xff\xd8\xffbatch"]
        return fn(*args, **kwargs)

    monkeypatch.setattr(pdf_mod, "run_pdf_task", fast_pdf_task)

    async def respond(messages, info):
        nonlocal in_flight
        await asyncio.sleep(0.01)
        in_flight -= 1
        return ModelResponse(parts=[TextPart("ok")])

    with ocr_low.agent.override(model=FunctionModel(respond)):
        out = await asyncio.wait_for(ocr_low.pdf(_pdf_with_pages(6)), timeout=3.0)
    assert out == "\n\n".join(["ok"] * 6)
    assert peak_in_flight <= 2


async def test_ocr_retry_skips_quota_exceeded_and_content_filter_errors() -> None:
    import pydantic_ai.exceptions as pe

    from legisbr.core.ocr import _is_retryable_ocr_error

    quota_err = pe.ModelQuotaExceededError(model_name="gpt-4o", message="no credits")
    assert _is_retryable_ocr_error(quota_err) is False

    http_quota_cls = getattr(pe, "_HTTPModelQuotaExceededError", None)
    assert http_quota_cls is not None
    http_quota_err = http_quota_cls(
        status_code=429, model_name="gpt-4o", body="insufficient_quota"
    )
    assert _is_retryable_ocr_error(http_quota_err) is False

    filter_err = pe.ContentFilterError("blocked")
    assert _is_retryable_ocr_error(filter_err) is False

    # End-to-end: OCR._run fails on attempt 1 without retrying _HTTPModelQuotaExceededError.
    ocr = OCR("test", batch_size=1, concurrency=1)
    attempts = 0

    async def fail_quota(messages, info):
        nonlocal attempts
        attempts += 1
        raise http_quota_err

    with ocr.agent.override(model=FunctionModel(fail_quota)):
        with pytest.raises(OCRError):
            await ocr.pdf(_pdf_with_pages(1))
    assert attempts == 1


async def test_ocr_images_enforces_render_sem_pixel_edge_frame_caps_and_clears_batches(
    monkeypatch,
) -> None:
    import legisbr.core.ocr as ocr_mod
    from legisbr.core import pdf as pdf_mod

    # 1. Oversized PNG (2000x3000 = 6 MP <= 16 MP, longest edge > 1568) is downscaled to 1568px JPEG,
    #    and RGBA alpha is composited onto white when transcoded.
    big_buf = io.BytesIO()
    Image.new("RGBA", (2000, 3000), (0, 0, 0, 0)).save(big_buf, format="PNG")
    big_png = big_buf.getvalue()

    seen_parts: list[BinaryContent] = []
    sem_held_during_prep: list[bool] = []
    captured_batch_lists: list[list[BinaryContent]] = []

    ocr = OCR("test", batch_size=1, concurrency=2)
    initial_render_sem = ocr._render_sem._value
    real_prep = OCR._prepare_image_bytes

    def spy_prep(data: bytes) -> list[tuple[bytes, str]]:
        sem_held_during_prep.append(ocr._render_sem._value < initial_render_sem)
        return real_prep(data)

    real_run = ocr._run

    async def spy_run(parts):
        captured_batch_lists.append(parts)
        return await real_run(parts)

    async def respond(messages, info):
        for msg in messages:
            for part in getattr(msg, "parts", ()):
                content = getattr(part, "content", None)
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, BinaryContent):
                            seen_parts.append(item)
        return ModelResponse(parts=[TextPart("ok")])

    monkeypatch.setattr(ocr, "_prepare_image_bytes", spy_prep)
    monkeypatch.setattr(ocr, "_run", spy_run)
    with ocr.agent.override(model=FunctionModel(respond)):
        out = await ocr.images([big_png])
    assert out == "ok"
    assert sem_held_during_prep == [True]
    assert len(seen_parts) == 1
    assert seen_parts[0].media_type == "image/jpeg"
    with Image.open(io.BytesIO(seen_parts[0].data)) as decoded:
        assert decoded.format == "JPEG"
        assert max(decoded.size) == pdf_mod._MAX_OCR_LONGEST_EDGE
        # Transparent black pixels were composited onto white, not black.
        assert decoded.getpixel((0, 0)) == (255, 255, 255)
    # Batch list passed to _run was cleared in finally.
    assert captured_batch_lists and all(len(b) == 0 for b in captured_batch_lists)

    # 2. Pixel-bomb image (> _MAX_RENDER_PIXELS) is rejected before decoding pixels.
    bomb_buf = io.BytesIO()
    Image.new("L", (5000, 4000), 255).save(bomb_buf, format="PNG")
    bomb_png = bomb_buf.getvalue()
    ocr_plain = OCR("test", batch_size=1, concurrency=1)
    with ocr_plain.agent.override(model=FunctionModel(respond)):
        with pytest.raises(OCRError) as exc_info:
            await ocr_plain.images([bomb_png])
    assert isinstance(exc_info.value.__cause__, ValueError)
    assert "pixel limit" in str(exc_info.value.__cause__)

    # 3. Multi-frame TIFF / animated GIF exceeding _MAX_IMAGE_FRAMES is rejected.
    monkeypatch.setattr(ocr_mod, "_MAX_IMAGE_FRAMES", 3)
    tiff_frames = [Image.new("RGB", (8, 8), (i * 40, 0, 0)) for i in range(4)]
    tiff_buf = io.BytesIO()
    tiff_frames[0].save(
        tiff_buf, format="TIFF", save_all=True, append_images=tiff_frames[1:]
    )
    gif_buf = io.BytesIO()
    tiff_frames[0].save(
        gif_buf, format="GIF", save_all=True, append_images=tiff_frames[1:]
    )
    with ocr_plain.agent.override(model=FunctionModel(respond)):
        for payload in (tiff_buf.getvalue(), gif_buf.getvalue()):
            with pytest.raises(OCRError) as exc_info:
                await ocr_plain.images([payload])
            assert isinstance(exc_info.value.__cause__, ValueError)
            assert "frame count" in str(exc_info.value.__cause__)


async def test_ocr_images_and_pdf_cancellation_restores_active_docs_and_waiters() -> (
    None
):
    ocr = OCR("test", batch_size=1, concurrency=1)
    started = asyncio.Event()

    async def stall(messages, info):
        started.set()
        await asyncio.sleep(10)
        return ModelResponse(parts=[TextPart("never")])

    img_buf = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(img_buf, format="PNG")
    raw_png = img_buf.getvalue()

    with ocr.agent.override(model=FunctionModel(stall)):
        # 1. Cancel OCR.pdf() mid-flight: CancelledError propagates unwrapped and cleans state.
        task_pdf = asyncio.create_task(ocr.pdf(_pdf_with_pages(2)))
        await asyncio.wait_for(started.wait(), timeout=2.0)
        task_pdf.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task_pdf
        assert ocr._active_docs == 0
        assert ocr._doc_waiters == set()

        # 2. Cancel OCR.images() mid-flight: CancelledError propagates unwrapped and cleans state.
        started.clear()
        task_img = asyncio.create_task(ocr.images([raw_png, raw_png]))
        await asyncio.wait_for(started.wait(), timeout=2.0)
        task_img.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task_img
        assert ocr._active_docs == 0
        assert ocr._doc_waiters == set()


def test_ocr_default_prompt_covers_annexes_tables_rotated_and_verso_pages() -> None:
    from legisbr.core.ocr import DEFAULT_PROMPT, _REFUSAL_RETRY_USER_PROMPT

    lower = DEFAULT_PROMPT.lower()
    assert "anexos" in lower
    assert "planilhas" in lower or "tabelas" in lower
    assert "[ilegível]" in lower
    assert "rotacionada" in lower or "cabeça para baixo" in lower
    assert "verso" in lower
    assert "silenciosamente" in lower
    assert "observação:" in lower
    assert "[cabeçalho omitido" in lower
    assert "conforme as regras" in lower
    assert "[em branco]" in lower
    assert "nunca recuse" in lower

    retry_lower = _REFUSAL_RETRY_USER_PROMPT.lower()
    assert "omita silenciosamente" in retry_lower
    assert "observação:" in retry_lower
    assert "[em branco]" in retry_lower


def test_ocr_refusal_detector_catches_refusals_and_avoids_legal_false_positives() -> (
    None
):
    from legisbr.core.ocr import (
        OCRRefusalError,
        _detect_ocr_refusal,
        _is_retryable_ocr_error,
    )

    assert _is_retryable_ocr_error(OCRRefusalError("refused")) is False

    refusal_samples = [
        (
            "Não é possível transcrever integralmente este documento como norma jurídica, "
            "pois as imagens apresentam uma listagem tabular de servidores."
        ),
        (
            "Não é possível transcrever integralmente este documento como texto jurídico, "
            "pois se trata de uma planilha orçamentária."
        ),
        (
            "Não é possível extrair com exatidão os títulos, artigos, parágrafos ou "
            "demais dispositivos da norma sem risco de introduzir texto inexistente."
        ),
        (
            "O texto do documento está praticamente ilegível. Apenas o carimbo "
            '"PUBLICADO NO DIÁRIO OFICIAL" é legível de forma clara.'
        ),
        (
            "I'm sorry, but I can't transcribe this document in the requested form. "
            "Its content is a budget annex (PPA 2012–2015)."
        ),
        "I cannot transcribe this image faithfully.",
        "Desculpe, mas não consigo transcrever o conteúdo desta página.",
        "Recomendo enviar uma versão digitalizada com maior resolução ou contraste.",
        "Posso, se desejar, transcrever apenas trechos específicos com maior precisão.",
        "Como uma inteligência artificial, não posso validar os números.",
        "As an AI language model, I am unable to process this scan.",
        # Real RO prompt-echo blank/verso commentary leaks (LC664, LC672, D16622, D16510)
        "[Cabeçalho omitido — a página 2 é verso com carimbo e foi ignorada]",
        (
            "Observação: a primeira página contém apenas o carimbo administrativo "
            '"PUBLICADO NO DIÁRIO OFICIAL" e uma anotação manuscrita, sem conteúdo '
            "normativo transcritível, e foi omitida conforme as regras."
        ),
        (
            "Página 1: verso com carimbo administrativo e texto espelhado/transparente, "
            "sem conteúdo próprio. Página 2: retificação. Página 3: verso com carimbo "
            "e texto espelhado, ignorada."
        ),
        (
            "Esta página contém apenas carimbos administrativos manuscritos "
            '("PUBLICADO NO DIÁRIO OFICIAL", "REPUBLICADO POR INCORREÇÃO"), sem '
            "conteúdo normativo a transcrever. Conforme as regras, páginas com essas "
            "características são ignoradas."
        ),
        # Closely related prompt-echo variants
        "[Página 2 omitida — verso em branco]",
        "[Rodapé omitido]",
        "A página 3 é o verso da folha anterior.",
        "Não há conteúdo normativo para transcrição nesta folha.",
        "Página ignorada de acordo com as instruções.",
        "Texto espelhado vazando do verso da folha.",
    ]
    for sample in refusal_samples:
        assert _detect_ocr_refusal(sample) is not None, f"Missed refusal: {sample!r}"

    legitimate_samples = [
        "formatação institucional, bem como modelo de gestão a ser desenvolvido em cada Município.",
        "Posicionar-se como modelo de conduta para os adolescentes no cumprimento dos seus deveres.",
        "Pedagogos para atuarem como Assistente Pedagógico de Diretor de Polo.",
        "em conformidade com o regulamento e as emendas de parlamentares.",
        "Não é possível extrair minério ou madeira em área de preservação permanente.",
        "Art. 1º O valor [ilegível] constante da tabela do Anexo I fica atualizado.",
        "Art. 2º O registro não pode ser transcrito no livro auxiliar sem certidão.",
        "Art. 3º Fica aberto crédito adicional suplementar de R$ 100.000,00.",
        # Real Brazilian legislation phrases verified against 4,226-doc corpus
        (
            "o contribuinte deverá creditar-se conforme as regras da restituição "
            "de tributos previstas em portaria do Secretário de Estado da Fazenda."
        ),
        "no verso da Medalha do Mérito Salva-vidas estará estampada, em alto relevo, a inscrição.",
        "autenticada mediante a aposição de carimbo sobre seu canto superior direito;",
        "§ 3º No cabeçalho dos impressos e comunicações oficiais deverá constar o símbolo estadual.",
        "- anotar e transcrever dados; coletar dados e elaborar relatórios de sua área;",
        "O ato administrativo sem conteúdo normativo não produz efeitos gerais.",
        "No verso em branco da cédula constará a rubrica do presidente da mesa.",
        "a maioria absoluta de votos, não computados os em branco e os nulos.",
    ]
    for sample in legitimate_samples:
        assert _detect_ocr_refusal(sample) is None, f"False positive: {sample!r}"


async def test_ocr_refusal_retries_once_and_recovers_or_raises_ocr_refusal_error() -> (
    None
):
    from legisbr.core.ocr import OCRRefusalError, _REFUSAL_RETRY_USER_PROMPT

    # 1. Transient refusal on attempt 1 recovers on corrective retry attempt 2.
    ocr = OCR("test", batch_size=1, concurrency=1)
    prompts_seen: list[str] = []

    async def recover_on_retry(messages, info):
        for msg in messages:
            for part in getattr(msg, "parts", ()):
                content = getattr(part, "content", None)
                if (
                    isinstance(content, list)
                    and content
                    and isinstance(content[0], str)
                ):
                    prompts_seen.append(content[0])
        if len(prompts_seen) == 1:
            return ModelResponse(
                parts=[
                    TextPart(
                        "Não é possível transcrever integralmente este documento como "
                        "norma jurídica, pois se trata de uma planilha."
                    )
                ]
            )
        return ModelResponse(parts=[TextPart("| Cargo | Nome |\n|---|---|\n| A | B |")])

    with ocr.agent.override(model=FunctionModel(recover_on_retry)):
        out = await ocr.pdf(_pdf_with_pages(1))
    assert out == "| Cargo | Nome |\n|---|---|\n| A | B |"
    assert len(prompts_seen) == 2
    assert prompts_seen[1] == _REFUSAL_RETRY_USER_PROMPT

    # 2. Refusal + trailing [EM BRANCO] on a blank verso page recovers to "" on retry.
    calls_verso = 0

    async def recover_blank_verso(messages, info):
        nonlocal calls_verso
        calls_verso += 1
        if calls_verso == 1:
            return ModelResponse(
                parts=[
                    TextPart(
                        "Não é possível transcrever o conteúdo com fidelidade: a página "
                        "está praticamente em branco.\n\n[EM BRANCO]"
                    )
                ]
            )
        return ModelResponse(parts=[TextPart("[EM BRANCO]")])

    with ocr.agent.override(model=FunctionModel(recover_blank_verso)):
        assert await ocr.pdf(_pdf_with_pages(1)) == ""
    assert calls_verso == 2

    # 3. Persistent refusal aborts after 2 attempts (1 retry) with OCRRefusalError cause.
    calls_persist = 0

    async def always_refuse(messages, info):
        nonlocal calls_persist
        calls_persist += 1
        return ModelResponse(
            parts=[TextPart("I'm sorry, but I can't transcribe this document.")]
        )

    with ocr.agent.override(model=FunctionModel(always_refuse)):
        with pytest.raises(OCRError) as exc_info:
            await ocr.pdf(_pdf_with_pages(1))
    assert isinstance(exc_info.value.__cause__, OCRRefusalError)
    assert calls_persist == 2


async def test_ocr_strip_blank_sentinels_partial_batch_and_preserves_inline_text() -> (
    None
):
    from legisbr.core.ocr import _strip_blank_sentinels

    # Exact D16614.pdf trailing separator + sentinel case.
    assert (
        _strip_blank_sentinels(
            "**CONFÚCIO AIRES MOURA**\nGovernador\n\n---\n\n[EM BRANCO]"
        )
        == "**CONFÚCIO AIRES MOURA**\nGovernador"
    )
    # Leading sentinel + separator.
    assert _strip_blank_sentinels("[EM BRANCO]\n\n---\n\nArt. 1º Vigente.") == (
        "Art. 1º Vigente."
    )
    # Middle sentinel between two separators keeps a single separator.
    assert (
        _strip_blank_sentinels("Página 1\n\n---\n\n[EM BRANCO]\n\n---\n\nPágina 3")
        == "Página 1\n\n---\n\nPágina 3"
    )
    # Standalone sentinel without rules.
    assert (
        _strip_blank_sentinels("Página 1\n\n[EM BRANCO]\n\nPágina 3")
        == "Página 1\n\nPágina 3"
    )
    # Emphasized / lowercase sentinels and trailing orphan rule.
    assert (
        _strip_blank_sentinels("Página 1\n\n---\n\n*[em branco]*\n\n---") == "Página 1"
    )
    assert (
        _strip_blank_sentinels("---\n\n**[EM BRANCO]**\n\n---\n\n[EM BRANCO]\n\n---")
        == ""
    )
    # Setext heading underline immediately after text is preserved.
    assert _strip_blank_sentinels("Título\n---\n\n[EM BRANCO]") == "Título\n---"
    # Inline prose mention is never stripped.
    inline = "Art. 1º O campo [em branco] será preenchido pelo interessado."
    assert _strip_blank_sentinels(inline) == inline

    # End-to-end multi-page batch through OCR.pdf().
    ocr = OCR("test", batch_size=5, concurrency=1)

    async def respond_partial_blank(messages, info):
        return ModelResponse(
            parts=[
                TextPart(
                    "Art. 1º Norma válida.\n\n**CONFÚCIO AIRES MOURA**\nGovernador"
                    "\n\n---\n\n[EM BRANCO]"
                )
            ]
        )

    with ocr.agent.override(model=FunctionModel(respond_partial_blank)):
        out = await ocr.pdf(_pdf_with_pages(2))
    assert out == "Art. 1º Norma válida.\n\n**CONFÚCIO AIRES MOURA**\nGovernador"
    assert "[EM BRANCO]" not in out


async def test_ocr_strip_page_labeled_blank_sentinels_and_prompt_echo_retry() -> None:
    from legisbr.core.ocr import _strip_blank_sentinels

    # Page-labeled blank sentinel variants (including exact LC672.pdf leak format).
    assert (
        _strip_blank_sentinels(
            "será proporcional aos\n\n**Página 1** — [EM BRANCO]\n\nanos de serviço"
        )
        == "será proporcional aos\n\nanos de serviço"
    )
    for variant in (
        "**Página 1** — [EM BRANCO]",
        "Página 1 — [EM BRANCO]",
        "Página 1: [EM BRANCO]",
        "**Página 1:** [EM BRANCO]",
        "**Página 1**: [EM BRANCO]",
        "**Página 1 — [EM BRANCO]**",
        "## Página 2 — [EM BRANCO]",
        "### Página 2: *[em branco]*",
        "Página 2/5 - [EM BRANCO]",
        "Pág. 3 de 5: **[EM BRANCO]**",
        "[Página 1] — [EM BRANCO]",
    ):
        assert _strip_blank_sentinels(variant) == "", (
            f"Failed solo variant: {variant!r}"
        )
        assert (
            _strip_blank_sentinels(f"{variant}\n\n---\n\nArt. 1º Texto.")
            == "Art. 1º Texto."
        ), f"Failed leading variant: {variant!r}"
        assert (
            _strip_blank_sentinels(f"Art. 1º Texto.\n\n---\n\n{variant}")
            == "Art. 1º Texto."
        ), f"Failed trailing variant: {variant!r}"

    # Legitimate prose and non-blank headings are untouched.
    for keep in (
        "Página 1 do formulário: deixar o campo [em branco] para assinatura.",
        "## Página 1\n\nArt. 1º Texto válido.",
        "**Página 1** — [EM BRANCO] com texto adicional",
    ):
        assert _strip_blank_sentinels(keep) == keep

    # End-to-end: page-labeled sentinel alone alongside real text strips on attempt 1 (no retry).
    ocr = OCR("test", batch_size=5, concurrency=1)
    calls_clean = 0

    async def respond_labeled_blank(messages, info):
        nonlocal calls_clean
        calls_clean += 1
        return ModelResponse(
            parts=[TextPart("**Página 1** — [EM BRANCO]\n\nArt. 1º Vigente.")]
        )

    with ocr.agent.override(model=FunctionModel(respond_labeled_blank)):
        assert await ocr.pdf(_pdf_with_pages(2)) == "Art. 1º Vigente."
    assert calls_clean == 1

    # End-to-end: prompt-echo verso commentary triggers retry and recovers cleanly.
    calls_echo = 0

    async def respond_echo_then_clean(messages, info):
        nonlocal calls_echo
        calls_echo += 1
        if calls_echo == 1:
            return ModelResponse(
                parts=[
                    TextPart(
                        "Esta página contém apenas carimbos administrativos manuscritos "
                        '("PUBLICADO NO DIÁRIO OFICIAL"), sem conteúdo normativo a '
                        "transcrever. Conforme as regras, páginas com essas "
                        "características são ignoradas."
                    )
                ]
            )
        return ModelResponse(parts=[TextPart("[EM BRANCO]")])

    with ocr.agent.override(model=FunctionModel(respond_echo_then_clean)):
        assert await ocr.pdf(_pdf_with_pages(1)) == ""
    assert calls_echo == 2

    # End-to-end: LC664-style bracketed header-omitted echo triggers retry and recovers.
    calls_bracket = 0

    async def respond_bracket_then_clean(messages, info):
        nonlocal calls_bracket
        calls_bracket += 1
        if calls_bracket == 1:
            return ModelResponse(
                parts=[
                    TextPart(
                        "[Cabeçalho omitido — a página 2 é verso com carimbo e foi ignorada]"
                        "\n\n## LEI COMPLEMENTAR Nº 664"
                    )
                ]
            )
        return ModelResponse(parts=[TextPart("## LEI COMPLEMENTAR Nº 664")])

    with ocr.agent.override(model=FunctionModel(respond_bracket_then_clean)):
        assert await ocr.pdf(_pdf_with_pages(2)) == "## LEI COMPLEMENTAR Nº 664"
    assert calls_bracket == 2
