"""Unit tests for HTML image fast-path and single-flight bounded ImageCache."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from legisbr.core import images
from legisbr.core.images import ImageCache, inline_images_in_html

_PNG_HEADER = b"\x89PNG\r\n\x1a\n"
_IMG_BYTES = _PNG_HEADER + b"A" * 200
_SPACER_BYTES = b"GIF89a" + b"\x00" * 20


async def test_no_img_tag_fast_path_skips_beautifulsoup_and_fetch(monkeypatch):
    def fail_bs(*args, **kwargs):
        raise AssertionError("BeautifulSoup should not be called without <img>")

    monkeypatch.setattr(images, "BeautifulSoup", fail_bs)
    fetch = AsyncMock(side_effect=AssertionError("fetch should not be called"))
    html = "<html><body><p>Art. 1º Sem imagens.</p></body></html>"
    assert await inline_images_in_html(html, "https://example.org", fetch) == html
    fetch.assert_not_awaited()


async def test_single_flight_deduplicates_concurrent_fetches():
    cache = ImageCache()
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def fetch(url: str) -> bytes:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return _IMG_BYTES

    html = '<p><img src="/brasao.png"></p>'
    tasks = [
        asyncio.create_task(
            inline_images_in_html(html, "https://example.org", fetch, cache=cache)
        )
        for _ in range(8)
    ]
    await started.wait()
    await asyncio.sleep(0)
    release.set()
    results = await asyncio.gather(*tasks)

    assert calls == 1
    assert len(cache) == 1
    assert all("data:image/png;base64," in r for r in results)


async def test_spacer_image_is_cached_and_decomposed():
    cache = ImageCache()
    fetch = AsyncMock(return_value=_SPACER_BYTES)
    html = '<p><img src="/spacer.gif">Texto</p>'

    first = await inline_images_in_html(html, "https://example.org", fetch, cache=cache)
    second = await inline_images_in_html(
        html, "https://example.org", fetch, cache=cache
    )

    assert fetch.await_count == 1
    assert "https://example.org/spacer.gif" in cache
    assert cache.current_bytes == 0
    assert "<img" not in first and "<img" not in second


async def test_failed_and_empty_fetches_are_not_cached():
    cache = ImageCache()
    fetch = AsyncMock(side_effect=[RuntimeError("boom"), None, _IMG_BYTES])
    html = '<p><img src="/flaky.png"></p>'

    r1 = await inline_images_in_html(html, "https://example.org", fetch, cache=cache)
    assert "data:image/" not in r1 and len(cache) == 0

    r2 = await inline_images_in_html(html, "https://example.org", fetch, cache=cache)
    assert "data:image/" not in r2 and len(cache) == 0

    r3 = await inline_images_in_html(html, "https://example.org", fetch, cache=cache)
    assert "data:image/png;base64," in r3 and len(cache) == 1
    assert fetch.await_count == 3


async def test_lru_eviction_by_max_entries():
    cache = ImageCache(max_entries=2, max_bytes=1024 * 1024)
    fetch = AsyncMock(return_value=_IMG_BYTES)

    await inline_images_in_html(
        '<img src="/a.png">', "https://x.org", fetch, cache=cache
    )
    await inline_images_in_html(
        '<img src="/b.png">', "https://x.org", fetch, cache=cache
    )
    # Touch a.png so b.png becomes least-recently-used.
    await inline_images_in_html(
        '<img src="/a.png">', "https://x.org", fetch, cache=cache
    )
    await inline_images_in_html(
        '<img src="/c.png">', "https://x.org", fetch, cache=cache
    )

    assert fetch.await_count == 3
    assert "https://x.org/a.png" in cache
    assert "https://x.org/c.png" in cache
    assert "https://x.org/b.png" not in cache


async def test_lru_eviction_by_max_bytes_and_skips_oversized_entries():
    # max_bytes=1600 -> single-entry cap is 200 b64 bytes; max_entries=50 so only max_bytes triggers eviction.
    cache = ImageCache(max_entries=50, max_bytes=1600)
    small = _PNG_HEADER + b"X" * 112  # 120 raw bytes -> 160 b64 bytes (<= 200)
    oversized = _PNG_HEADER + b"Y" * 200  # 208 raw bytes -> 280 b64 bytes (> 200)

    fetch_small = AsyncMock(return_value=small)
    for i in range(12):
        await inline_images_in_html(
            f'<img src="/img{i}.png">', "https://x.org", fetch_small, cache=cache
        )
    assert cache.current_bytes == 1600
    assert len(cache) == 10
    assert "https://x.org/img0.png" not in cache
    assert "https://x.org/img1.png" not in cache
    assert "https://x.org/img11.png" in cache

    # Oversized entry (> max_bytes // 8) is still returned/inlined, but NOT cached.
    fetch_big = AsyncMock(return_value=oversized)
    rendered = await inline_images_in_html(
        '<img src="/huge.png">', "https://x.org", fetch_big, cache=cache
    )
    assert "data:image/png;base64," in rendered
    assert "https://x.org/huge.png" not in cache


def test_image_cache_validates_positive_limits():
    with pytest.raises(ValueError):
        ImageCache(max_entries=0)
    with pytest.raises(ValueError):
        ImageCache(max_bytes=0)


@pytest.mark.parametrize(
    "payload",
    [
        b"<!DOCTYPE html><html><body>404 Not Found</body></html>" + b"x" * 200,
        b"  \n<html><head><title>Login</title></head></html>" + b"x" * 200,
        b'{"error": "not found"}' + b" " * 200,
        b"BM25 plain text starting with BM" + b"x" * 200,
        b"RIFF\x00\x00\x00\x00WAVEfmt " + b"x" * 200,
        b'<?xml version="1.0"?><html><body><svg></svg></body></html>' + b" " * 200,
    ],
    ids=[
        "doctype-html",
        "html-tag",
        "json-error",
        "bm-plain-text",
        "riff-wav-not-webp",
        "xhtml-with-svg",
    ],
)
async def test_non_image_payload_is_never_encoded_as_data_uri(payload):
    cache = ImageCache()
    fetch = AsyncMock(return_value=payload)
    html = '<p><img src="/fake.gif">Art. 1º Texto.</p>'

    result = await inline_images_in_html(
        html, "https://example.org", fetch, cache=cache
    )
    second = await inline_images_in_html(
        html, "https://example.org", fetch, cache=cache
    )

    assert "data:image/" not in result
    assert result == html
    assert second == html
    assert fetch.await_count == 1
    assert "https://example.org/fake.gif" in cache
    assert cache.current_bytes == 0


@pytest.mark.parametrize(
    ("payload", "expected_mime"),
    [
        (_PNG_HEADER + b"A" * 200, "image/png"),
        (b"\xff\xd8\xff\xe0" + b"J" * 200, "image/jpeg"),
        (b"GIF89a" + b"G" * 200, "image/gif"),
        (b"RIFF\x00\x00\x00\x00WEBP" + b"W" * 200, "image/webp"),
        (
            b"BM\x36\x01\x00\x00\x00\x00\x00\x00\x36\x00\x00\x00" + b"B" * 200,
            "image/bmp",
        ),
        (b"II*\x00" + b"T" * 200, "image/tiff"),
        (b"MM\x00*" + b"T" * 200, "image/tiff"),
        (
            b'<svg xmlns="http://www.w3.org/2000/svg">' + b" " * 150 + b"</svg>",
            "image/svg+xml",
        ),
    ],
)
async def test_magic_bytes_override_misleading_url_extension(payload, expected_mime):
    fetch = AsyncMock(return_value=payload)
    html = '<p><img src="/asset.gif"></p>'

    result = await inline_images_in_html(html, "https://example.org", fetch)

    assert f"data:{expected_mime};base64," in result


async def test_relative_src_starting_with_http_resolves_via_urljoin():
    fetch = AsyncMock(return_value=_IMG_BYTES)
    html = '<p><img src="http_logo.png"></p>'

    result = await inline_images_in_html(
        html, "https://example.org/docs/lei.html", fetch
    )

    fetch.assert_awaited_once_with("https://example.org/docs/http_logo.png")
    assert "data:image/png;base64," in result


async def test_inflight_cancels_only_when_last_waiter_cancels():
    cache = ImageCache()
    started = asyncio.Event()
    release = asyncio.Event()
    cancelled = False

    async def slow_fetch(url: str) -> bytes:
        nonlocal cancelled
        started.set()
        try:
            await release.wait()
            return _IMG_BYTES
        except asyncio.CancelledError:
            cancelled = True
            raise

    # Two waiters: cancelling one keeps the fetch alive for the other.
    t1 = asyncio.create_task(cache.get_or_fetch("https://x.org/a.png", slow_fetch))
    t2 = asyncio.create_task(cache.get_or_fetch("https://x.org/a.png", slow_fetch))
    await started.wait()
    await asyncio.sleep(0)

    t1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t1
    assert cancelled is False
    release.set()
    assert await t2 is not None
    assert "https://x.org/a.png" in cache

    # Single waiter cancelled -> underlying fetch is cancelled and evicted from _inflight.
    started.clear()
    release.clear()
    cancelled = False
    solo = asyncio.create_task(cache.get_or_fetch("https://x.org/b.png", slow_fetch))
    await started.wait()
    await asyncio.sleep(0)
    solo.cancel()
    with pytest.raises(asyncio.CancelledError):
        await solo
    assert cancelled is True
    assert "https://x.org/b.png" not in cache._inflight


@pytest.mark.parametrize(
    ("base_url", "html"),
    [
        ("https://example.org/doc.html", '<img src="ftp://example.org/a.png">'),
        ("https://example.org/doc.html", '<img src="gopher://example.org/a.png">'),
        ("https://example.org/doc.html", '<img src="blob:https://example.org/id">'),
        ("file:///etc/passwd", '<img src="/logo.png">'),
        ("https://example.org/doc.html", '<img src="http:///nohost.png">'),
        ("https://example.org/doc.html", '<img src="https:///nohost.png">'),
    ],
    ids=["ftp", "gopher", "blob", "file-base", "no-host", "https-no-host"],
)
async def test_only_http_https_urls_with_hostname_are_fetched(base_url, html):
    fetch = AsyncMock(return_value=_IMG_BYTES)
    result = await inline_images_in_html(html, base_url, fetch)
    fetch.assert_not_awaited()
    assert "data:image/" not in result


@pytest.mark.parametrize(
    ("srcset", "expected"),
    [
        (
            "data:image/png;base64,iVBORw0KGgo= 1x, https://example.org/real.png 2x",
            "https://example.org/real.png",
        ),
        (
            "data:image/png;base64,iVBORw0KGgo=, https://example.org/real.png 2x",
            "https://example.org/real.png",
        ),
        ("data:image/png;base64,iVBORw0KGgo=", None),
        (
            "https://cdn.example.org/image/w_400,h_300,q_auto/photo.jpg 400w, "
            "https://cdn.example.org/image/w_800,h_600/photo.jpg 800w",
            "https://cdn.example.org/image/w_400,h_300,q_auto/photo.jpg",
        ),
    ],
    ids=["data-uri-with-desc", "data-uri-no-desc", "data-uri-only", "comma-in-cdn-url"],
)
def test_first_srcset_candidate_follows_html5_grammar(srcset, expected):
    assert images._first_srcset_candidate(srcset) == expected


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (b"<!-- comment --><svg width='10'></svg>", "image/svg+xml"),
        (
            b'\xef\xbb\xbf<?xml version="1.0"?>\n<!-- c -->\n'
            b'<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">\n'
            b'<svg xmlns="http://www.w3.org/2000/svg"></svg>',
            "image/svg+xml",
        ),
        (b"<svgx></svgx>", None),
        (b'<?xml version="1.0"?><error><svg></svg></error>', None),
        (b'<?xml version="1.0"?><response>not an svg</response>', None),
    ],
    ids=[
        "comment-svg",
        "full-xml-prolog-svg",
        "svgx-tag",
        "xml-error-with-svg",
        "xml-non-svg",
    ],
)
def test_detect_image_mime_svg_root_boundary(payload, expected):
    assert images._detect_image_mime(payload) == expected


async def test_max_image_bytes_cap_skips_oversized_images():
    cache = ImageCache()
    huge = _PNG_HEADER + b"Z" * 2048
    fetch = AsyncMock(return_value=huge)
    html = '<p><img src="/huge.png"></p>'

    result = await inline_images_in_html(
        html, "https://example.org", fetch, cache=cache, max_image_bytes=1024
    )

    assert "data:image/" not in result
    assert len(cache) == 0


@pytest.mark.parametrize("status", [404, 410])
async def test_permanent_404_410_errors_are_negative_cached_and_bounded(status):
    from legisbr.core.http import HttpError

    cache = ImageCache(max_entries=2)
    fetch = AsyncMock(
        side_effect=HttpError("https://example.org/missing.png", status, "gone")
    )
    html = '<p><img src="/missing.png">Texto</p>'

    r1 = await inline_images_in_html(html, "https://example.org", fetch, cache=cache)
    r2 = await inline_images_in_html(html, "https://example.org", fetch, cache=cache)
    assert r1 is html
    assert r2 is html
    assert fetch.await_count == 1
    assert "https://example.org/missing.png" in cache
    assert cache.current_bytes == 0
    assert await cache.get_or_fetch("https://example.org/missing.png", fetch) is None

    # Bounded by max_entries: adding 2 valid images evicts the negative entry.
    ok_fetch = AsyncMock(return_value=_IMG_BYTES)
    await inline_images_in_html(
        '<img src="/a.png">', "https://example.org", ok_fetch, cache=cache
    )
    await inline_images_in_html(
        '<img src="/b.png">', "https://example.org", ok_fetch, cache=cache
    )
    assert "https://example.org/missing.png" not in cache
    assert len(cache) == 2


@pytest.mark.parametrize(
    "exc",
    [
        TimeoutError("timed out"),
        ConnectionError("reset"),
    ],
)
async def test_transient_errors_and_5xx_are_never_negative_cached(exc):
    from legisbr.core.http import HttpError

    cache = ImageCache()
    fetch = AsyncMock(
        side_effect=[exc, HttpError("https://x.org/a.png", 503, "busy"), _IMG_BYTES]
    )
    html = '<p><img src="/a.png"></p>'

    r1 = await inline_images_in_html(html, "https://x.org", fetch, cache=cache)
    assert r1 is html and len(cache) == 0

    r2 = await inline_images_in_html(html, "https://x.org", fetch, cache=cache)
    assert r2 is html and len(cache) == 0

    r3 = await inline_images_in_html(html, "https://x.org", fetch, cache=cache)
    assert "data:image/png;base64," in r3 and len(cache) == 1
    assert fetch.await_count == 3


async def test_inline_images_returns_original_html_when_no_img_mutated():
    # Unwrapped fragment with already-inlined data URI: lxml would add <html><body> if re-serialized.
    html = (
        '<div class="norma"><img src="data:image/png;base64,AAAA"><p>Art. 1º</p></div>'
    )
    fetch = AsyncMock(side_effect=AssertionError("should not fetch data URI"))
    result = await inline_images_in_html(html, "https://example.org", fetch)
    assert result is html
    fetch.assert_not_awaited()


def test_detect_image_mime_svg_doctype_has_no_redos():
    import time

    from legisbr.core.images import _detect_image_mime

    for payload in (
        b"<!doctype svg " + b"[a]" * 200,
        b"<!doctype svg " + b"[" * 1000,
        b"<!doctype svg " + b"[a" * 500,
        b"<!doctype svg " + b"a" * 1000,
        b"<!doctype svg " + b"a" * 2034,
    ):
        t0 = time.perf_counter()
        assert _detect_image_mime(payload) is None
        assert time.perf_counter() - t0 < 0.1

    valid_with_dtd = (
        b'<?xml version="1.0"?>'
        b'<!DOCTYPE svg [<!ENTITY x "1">]>'
        b'<svg xmlns="http://www.w3.org/2000/svg"></svg>'
    )
    assert _detect_image_mime(valid_with_dtd) == "image/svg+xml"


async def test_oversized_response_too_large_error_skips_without_negative_caching():
    from legisbr.core.http import ResponseTooLargeError

    cache = ImageCache()
    fetch = AsyncMock(
        side_effect=[ResponseTooLargeError("too large"), _IMG_BYTES],
    )
    html = '<p><img src="/huge.png">Texto</p>'

    r1 = await inline_images_in_html(html, "https://example.org", fetch, cache=cache)
    assert r1 is html
    assert len(cache) == 0
    assert cache._inflight == {}

    # Not negative-cached: subsequent valid fetch succeeds.
    r2 = await inline_images_in_html(html, "https://example.org", fetch, cache=cache)
    assert "data:image/png;base64," in r2
    assert len(cache) == 1
    assert cache._inflight == {}
