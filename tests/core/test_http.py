from __future__ import annotations
import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest
from aiohttp_socks import ProxyConnectionError

from legisbr.core.http import HttpClient, HttpError, Response


def test_response_encoding_filename_and_json():
    response = Response(
        "url",
        200,
        {
            "content-type": "text/html; charset=iso-8859-1",
            "content-disposition": 'attachment; filename="lei.pdf"',
        },
        b"Legisla\xe7\xe3o",
    )
    assert response.text == "Legislação"
    assert response.filename == "lei.pdf"
    assert response.soup().text == "Legislação"
    assert Response("url", 200, {}, b'{"n":1}').json() == {"n": 1}


@pytest.mark.parametrize("label", ["iso-8859-1", "latin-1", "us-ascii"])
def test_latin1_labels_decode_as_windows_1252_like_browsers(label):
    # Ceará labels windows-1252 pages ISO-8859-1; \x96 is an en dash there.
    response = Response(
        "url", 200, {"content-type": f"text/html; charset={label}"}, b"Lei 1 \x96 Art."
    )
    assert response.text == "Lei 1 – Art."
    assert response.soup().text == "Lei 1 – Art."


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        # RS link pages: no charset anywhere; chardet guessed windows-1250 ("Resoluçăo").
        (
            b"<html><a href='Resolu\xe7\xe3o 001.pdf'>Texto</a></html>",
            "Resolução 001.pdf",
        ),
        (
            "<html><a href='Resolução 001.pdf'>x</a></html>".encode(),
            "Resolução 001.pdf",
        ),
        (
            b'<html><head><meta charset="windows-1250"></head>'
            b"<a href='Resolu\xe7\xe3o 001.pdf'>x</a></html>",
            "Resoluçăo 001.pdf",
        ),
    ],
    ids=["undeclared-latin", "undeclared-utf8", "meta-declared"],
)
@pytest.mark.parametrize("headers", [{"content-type": "text/html"}, {}])
def test_undeclared_charset_decodes_like_browsers(body, expected, headers):
    response = Response("url", 200, headers, body)
    assert response.soup().a["href"] == expected
    assert expected in response.text


def test_json_ignores_meta_charset_inside_strings():
    """Goiás embeds whole HTML documents (with <meta charset>) in UTF-8 JSON."""
    payload = """{"conteudo": "<meta charset='windows-1252'>Resolução"}""".encode()
    response = Response("url", 200, {"content-type": "application/json"}, payload)
    assert response.json()["conteudo"].endswith("Resolução")


def test_response_charset_slices_head_to_8kb_and_avoids_message_allocations(
    monkeypatch,
):
    from bs4.dammit import EncodingDetector
    from multidict import CIMultiDict

    import legisbr.core.http as http_mod

    bom_lengths: list[int] = []
    declared_lengths: list[int] = []
    real_strip_bom = EncodingDetector.strip_byte_order_mark
    real_find_declared = EncodingDetector.find_declared_encoding

    def spy_strip_bom(data: bytes):
        bom_lengths.append(len(data))
        return real_strip_bom(data)

    def spy_find_declared(markup, *args, **kwargs):
        declared_lengths.append(len(markup))
        return real_find_declared(markup, *args, **kwargs)

    monkeypatch.setattr(EncodingDetector, "strip_byte_order_mark", spy_strip_bom)
    monkeypatch.setattr(EncodingDetector, "find_declared_encoding", spy_find_declared)

    # Normal headers must never allocate email.message.Message().
    def fail_message(*args, **kwargs):
        raise AssertionError("Message() should not be allocated for standard headers")

    monkeypatch.setattr(http_mod, "Message", fail_message)

    # Meta charset at offset ~3000 (within 8KB head, past default 2KB) on a 200KB payload.
    padding = b" " * 3000
    body = (
        b"<html><head>"
        + padding
        + b'<meta charset="windows-1252"></head><body>Resolu\xe7\xe3o'
        + b"x" * 200_000
        + b"</body></html>"
    )
    resp = Response(
        "https://example.org",
        200,
        CIMultiDict(
            {
                "Content-Type": "text/html",
                "Content-Disposition": 'attachment; filename="norma.html"',
            }
        ),
        body,
    )
    assert resp.content_type == "text/html"
    assert resp.filename == "norma.html"
    assert resp.charset == "windows-1252"
    assert "Resolução" in resp.text
    assert bom_lengths == [8192]
    assert declared_lengths == [8192]

    # BOM on a large payload also inspects only the first 8KB slice and strips UTF-8 BOM.
    bom_lengths.clear()
    bom_resp = Response(
        "https://example.org", 200, {}, b"\xef\xbb\xbf" + b"a" * 100_000
    )
    assert bom_resp.charset == "utf-8-sig"
    assert bom_lengths == [8192]
    assert bom_resp.content_type == "text/plain"
    assert bom_resp.filename == "document"


def test_response_header_parsing_edge_cases():
    # RFC 2231 encoded filename* falls back cleanly to Message.
    r1 = Response(
        "u",
        200,
        {
            "Content-Type": 'TEXT/HTML; foo=bar; CHARSET="ISO-8859-1"',
            "Content-Disposition": "attachment; filename*=UTF-8''lei%20n%C2%BA%201.pdf",
        },
        b"Lei \x96 1",
    )
    assert r1.content_type == "text/html"
    assert r1.charset == "cp1252"
    assert r1.text == "Lei – 1"
    assert r1.filename == "lei nº 1.pdf"

    # Invalid/empty content-type defaults to text/plain like email.message.Message.
    r2 = Response("u", 200, {"Content-Type": "invalid"}, b"ok")
    assert r2.content_type == "text/plain"
    r3 = Response("u", 200, {"Content-Type": ""}, b"ok")
    assert r3.content_type == "text/plain"


@pytest.mark.parametrize("status", [400, 404, 503])
async def test_http_errors_raise_after_retry_budget(status):
    http = HttpClient(max_retries=1)
    response = MagicMock(status=status, reason="unavailable", url="url", headers={})
    response.read = AsyncMock(return_value=b"body")
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=response)
    context.__aexit__ = AsyncMock(return_value=False)
    session = MagicMock()
    session.request.return_value = context
    http._ensure_session = AsyncMock(return_value=session)
    with pytest.raises(HttpError) as exc:
        await http.request("url")
    assert exc.value.status == status
    context.__aexit__.assert_awaited_once()
    accepted = await http.request("url", ok_statuses=(status,))
    assert accepted.content == b"body"


async def test_body_read_is_inside_retry_and_response_is_released(monkeypatch):
    monkeypatch.setattr(HttpClient, "_retry_wait", lambda self, state: 0.0)
    http = HttpClient(rps=1000, max_retries=2)
    response = MagicMock(status=200, url="url", headers={})
    response.read = AsyncMock(
        side_effect=[aiohttp.ClientPayloadError("truncated"), b"complete"]
    )
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=response)
    context.__aexit__ = AsyncMock(return_value=False)
    session = MagicMock()
    session.request.return_value = context
    http._ensure_session = AsyncMock(return_value=session)
    assert (await http.request("url")).content == b"complete"
    assert context.__aexit__.await_count == 2
    assert http.stats == {"requests": 2, "retries": 1, "bytes": 8}


async def test_block_pause_holds_every_request_until_it_ends(monkeypatch):
    """Paraná answers 403 to a client that went too fast and blocks it for ~30 min."""
    monkeypatch.setattr(HttpClient, "_retry_wait", lambda self, state: 0.0)
    # 10 rps: the second request is still waiting on the limiter when the 403 lands.
    http = HttpClient(rps=10, max_retries=2, pause_on_403=0.3)
    sent: list[float] = []

    def respond(method, url, **kwargs):
        sent.append(asyncio.get_running_loop().time())
        status = 403 if len(sent) == 1 else 200
        response = MagicMock(status=status, reason="blocked", url=url, headers={})
        response.read = AsyncMock(return_value=b"ok")

        async def arrive() -> MagicMock:
            await asyncio.sleep(0.05 if status == 403 else 0)
            return response

        context = MagicMock()
        context.__aenter__ = AsyncMock(side_effect=arrive)
        context.__aexit__ = AsyncMock(return_value=False)
        return context

    session = MagicMock()
    session.request.side_effect = respond
    http._ensure_session = AsyncMock(return_value=session)

    await asyncio.gather(http.request("blocked"), http.request("other"))
    assert len(sent) == 3
    assert min(sent[1:]) - sent[0] >= 0.3


def _proxy_service(tmp_path, *proxies: str):
    from legisbr.core.proxy import ProxyService

    path = tmp_path / "proxies.txt"
    path.write_text("\n".join(proxies), encoding="utf-8")
    return ProxyService({"file_path": str(path)})


def _session(status: int = 200, error: Exception | None = None) -> MagicMock:
    response = MagicMock(status=status, reason="r", url="url", headers={})
    response.read = AsyncMock(return_value=b"ok")
    context = MagicMock()
    context.__aenter__ = AsyncMock(side_effect=error, return_value=response)
    context.__aexit__ = AsyncMock(return_value=False)
    session = MagicMock()
    session.request.return_value = context
    return session


async def test_proxies_rotate_and_failed_ones_rest_before_returning(tmp_path):
    service = _proxy_service(tmp_path, "http://a:1", "socks5://b:2", "c:3")
    assert [await service.get_proxy() for _ in range(4)] == [
        "http://a:1",
        "socks5://b:2",
        "http://c:3",
        "http://a:1",
    ]
    service.suspend("socks5://b:2", 0.1, "timeout")
    assert {await service.get_proxy() for _ in range(4)} == {"http://a:1", "http://c:3"}
    service.suspend("http://a:1", 60, "HTTP 403")
    service.suspend("http://c:3", 60, "HTTP 403")
    # With every proxy resting, requests go direct.
    assert await service.get_proxy() is None
    # Free proxies flap: a failed one comes back once its rest ends.
    await asyncio.sleep(0.15)
    assert await service.get_proxy() == "socks5://b:2"


async def test_each_proxy_has_its_own_rate_limit(tmp_path):
    """Paraná limits each IP; N proxies at 0.3 rps each fetch N times faster."""
    http = HttpClient(
        rps=1, proxy_service=_proxy_service(tmp_path, "http://a:1", "http://b:2")
    )
    http._ensure_session = AsyncMock(return_value=_session())
    loop = asyncio.get_running_loop()
    start = loop.time()
    await asyncio.gather(http.request("u1"), http.request("u2"))
    assert loop.time() - start < 0.5
    assert [c.args[0] for c in http._ensure_session.await_args_list] == [
        "http://a:1",
        "http://b:2",
    ]


@pytest.mark.parametrize(
    "failing",
    [
        _session(status=403),
        _session(error=ProxyConnectionError(111, "refused")),
        # Seen live: a proxy that hangs up mid SOCKS handshake.
        _session(error=asyncio.IncompleteReadError(b"", 2)),
    ],
    ids=["blocked", "dead", "hung-up"],
)
async def test_failed_proxy_rests_and_the_retry_uses_the_next(
    tmp_path, monkeypatch, failing
):
    monkeypatch.setattr(HttpClient, "_retry_wait", lambda self, state: 0.0)
    service = _proxy_service(tmp_path, "http://a:1", "http://b:2")
    http = HttpClient(rps=1000, max_retries=2, pause_on_403=600, proxy_service=service)
    sessions = {"http://a:1": failing, "http://b:2": _session(), None: _session()}
    http._ensure_session = AsyncMock(side_effect=lambda proxy: sessions[proxy])
    assert (await http.request("url")).content == b"ok"
    assert {await service.get_proxy() for _ in range(3)} == {"http://b:2"}
    # A 403 rests the proxy through the site's block; other failures more briefly.
    assert service._resting["http://a:1"] - time.monotonic() > 100
    # A proxy's block is not the client's: direct requests carry on without a pause.
    await asyncio.wait_for(http.request("url", use_proxy=False), 1)


async def test_direct_requests_skip_the_proxies(tmp_path):
    http = HttpClient(rps=1000, proxy_service=_proxy_service(tmp_path, "http://a:1"))
    http._ensure_session = AsyncMock(return_value=_session())
    await http.request("url", use_proxy=False)
    assert http._ensure_session.await_args.args == (None,)


async def test_proxied_connections_verify_certificates(monkeypatch):
    """Free proxies are untrusted; without verification one could rewrite documents."""
    import ssl

    import aiohttp_socks

    from_url = MagicMock(side_effect=lambda url, **kw: aiohttp.TCPConnector())
    monkeypatch.setattr(aiohttp_socks.ProxyConnector, "from_url", from_url)
    http = HttpClient(verify_ssl=False)
    await http._ensure_session("socks5://a:1")
    assert from_url.call_args.kwargs["ssl"].verify_mode == ssl.CERT_REQUIRED
    await http.close()


def test_http_client_verifies_ssl_by_default_and_honors_insecure_opt_in():
    import ssl

    secure = HttpClient()
    assert secure.verify_ssl is True
    assert secure._ssl_ctx.check_hostname is True
    assert secure._ssl_ctx.verify_mode == ssl.CERT_REQUIRED

    insecure = HttpClient(verify_ssl=False)
    assert insecure.verify_ssl is False
    assert insecure._ssl_ctx.check_hostname is False
    assert insecure._ssl_ctx.verify_mode == ssl.CERT_NONE


async def test_http_client_configures_tcp_connector_limits(monkeypatch):
    captured: dict = {}

    class SpyConnector(aiohttp.TCPConnector):
        def __init__(self, **kwargs):
            captured.update(kwargs)
            super().__init__(**kwargs)

    monkeypatch.setattr(aiohttp, "TCPConnector", SpyConnector)
    http = HttpClient(
        max_connections=64, max_connections_per_host=24, ttl_dns_cache=120
    )
    await http._ensure_session(None)
    assert captured["limit"] == 64
    assert captured["limit_per_host"] == 24
    assert captured["ttl_dns_cache"] == 120
    assert "enable_cleanup_closed" not in captured
    await http.close()


async def test_missing_aiohttp_socks_raises_proxy_install_hint(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "aiohttp_socks", None)
    service = _proxy_service(tmp_path, "socks5://a:1")
    http = HttpClient(rps=1000, max_retries=1, proxy_service=service)
    with pytest.raises(ImportError, match="legisbr\\[proxy\\]"):
        await http.request("https://example.org")


async def test_gcra_rate_limiter_enforces_burst_one_spacing_at_0_3_rps(monkeypatch):
    """Paraná requires strict burst=1 spacing at 0.3 rps (~3.333 s per slot)."""
    import legisbr.core.http as module
    from legisbr.core.http import RateLimiter

    clock = 100.0
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return clock

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(module.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(module.asyncio, "sleep", fake_sleep)

    limiter = RateLimiter(0.3)
    await asyncio.gather(*(limiter.acquire() for _ in range(4)))
    # First request fires immediately (0 sleep); subsequent ones wait 1/0.3, 2/0.3, 3/0.3.
    expected = [1 / 0.3, 2 / 0.3, 3 / 0.3]
    assert len(sleeps) == 3
    for actual, exp in zip(sleeps, expected, strict=True):
        assert actual == pytest.approx(exp, rel=1e-6)


async def test_gcra_rate_limiter_enforces_burst_one_spacing_at_100_rps(monkeypatch):
    import legisbr.core.http as module
    from legisbr.core.http import RateLimiter

    # Real wall-clock check using an interval (50 ms) safely above Windows's 15.6 ms
    # monotonic clock resolution so asyncio.sleep cannot fire early on coarse timers.
    real_limiter = RateLimiter(20)
    start = time.monotonic()
    for _ in range(4):
        await real_limiter.acquire()
    assert time.monotonic() - start >= 0.12

    # Deterministic virtual-clock check: exact 10 ms burst=1 spacing at 100 rps.
    clock = 100.0

    def fake_monotonic() -> float:
        return clock

    async def fake_sleep(delay: float) -> None:
        nonlocal clock
        clock += delay

    monkeypatch.setattr(module.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(module.asyncio, "sleep", fake_sleep)

    limiter = RateLimiter(100)
    stamps: list[float] = []
    for _ in range(6):
        await limiter.acquire()
        stamps.append(clock)
    gaps = [stamps[i + 1] - stamps[i] for i in range(len(stamps) - 1)]
    assert stamps[-1] - stamps[0] == pytest.approx(0.05, rel=1e-6)
    assert all(gap == pytest.approx(0.01, rel=1e-6) for gap in gaps)

    # Concurrent callers at 100 rps reserve strictly spaced slots with burst=1.
    clock = 200.0
    sleeps: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(module.asyncio, "sleep", record_sleep)
    concurrent_limiter = RateLimiter(100)
    await asyncio.gather(*(concurrent_limiter.acquire() for _ in range(6)))
    assert sleeps == pytest.approx([0.01, 0.02, 0.03, 0.04, 0.05], rel=1e-6)


async def test_gcra_rate_limiter_does_not_hold_lock_while_sleeping():
    from legisbr.core.http import RateLimiter

    limiter = RateLimiter(2)
    await limiter.acquire()
    waiter = asyncio.create_task(limiter.acquire())
    await asyncio.sleep(0.02)
    assert not limiter._lock.locked()
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert not limiter._lock.locked()


async def test_rotated_proxies_prune_retired_sessions_and_limiters(tmp_path):
    from legisbr.core.proxy import ProxyService

    path = tmp_path / "proxies.txt"
    path.write_text("http://a:1\nhttp://b:2\n", encoding="utf-8")
    service = ProxyService({"file_path": str(path), "ttl": 0})
    http = HttpClient(rps=1000, proxy_service=service)

    fake_sessions: dict[str, MagicMock] = {}

    async def make_session(proxy: str | None = None) -> MagicMock:
        assert proxy is not None
        if proxy not in fake_sessions:
            sess = _session()
            sess.closed = False
            sess.close = AsyncMock()
            fake_sessions[proxy] = sess
            http._proxy_sessions[proxy] = sess
        return fake_sessions[proxy]

    http._ensure_session = AsyncMock(side_effect=make_session)

    await http.request("https://example.org/1")
    await http.request("https://example.org/2")
    assert set(http._proxy_sessions) == {"http://a:1", "http://b:2"}
    assert set(http._proxy_limiters) == {"http://a:1", "http://b:2"}

    # Rotate out a:1 and b:2, replacing with c:3.
    path.write_text("http://c:3\n", encoding="utf-8")
    await http.request("https://example.org/3")

    assert set(http._proxy_sessions) == {"http://c:3"}
    assert set(http._proxy_limiters) == {"http://c:3"}
    fake_sessions["http://a:1"].close.assert_awaited_once()
    fake_sessions["http://b:2"].close.assert_awaited_once()
    fake_sessions["http://c:3"].close.assert_not_awaited()
    await http.close()


# --- Finding #2b: SSRF url_validator, manual redirect handling, private IP blocking ---


async def test_url_validator_blocks_initial_and_redirect_without_retry_or_proxy_suspend(
    tmp_path,
):
    def only_gov(u: str) -> None:
        if not u.startswith("https://portal.gov.br/"):
            raise ValueError(f"disallowed URL: {u}")

    service = _proxy_service(tmp_path, "http://a:1")
    http = HttpClient(
        rps=1000, max_retries=3, proxy_service=service, url_validator=only_gov
    )
    sess = _session()
    http._ensure_session = AsyncMock(return_value=sess)

    # Disallowed initial URL fails immediately without sending or suspending proxy.
    with pytest.raises(ValueError, match="disallowed URL"):
        await http.request("https://evil.example/secret")
    sess.request.assert_not_called()
    assert service._resting == {}
    assert http.stats["requests"] == 1

    # Redirect to disallowed host is caught before the second hop is sent.
    seen_calls: list[tuple[str, str, dict]] = []

    def respond(method, url, **kwargs):
        seen_calls.append((method, url, dict(kwargs)))
        if url == "https://portal.gov.br/start":
            resp = MagicMock(
                status=302,
                reason="Found",
                url=url,
                headers={"Location": "https://evil.example/leak"},
            )
            resp.read = AsyncMock(return_value=b"")
        else:
            raise AssertionError(f"Should not request {url}")
        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=resp)
        ctx.__aexit__ = AsyncMock(return_value=False)
        return ctx

    sess.request.side_effect = respond
    with pytest.raises(ValueError, match="disallowed URL"):
        await http.request("https://portal.gov.br/start")
    assert len(seen_calls) == 1
    assert seen_calls[0][2].get("allow_redirects") is False
    assert service._resting == {}


async def test_manual_redirects_follow_hops_convert_post_and_enforce_limit():
    seen: list[tuple[str, str, dict]] = []

    def only_allowed(u: str) -> None:
        if not u.startswith("https://portal.gov.br/"):
            raise ValueError("blocked")

    http = HttpClient(rps=1000, max_retries=1, url_validator=only_allowed)

    def respond(method, url, **kwargs):
        seen.append((method, url, dict(kwargs)))
        if url.endswith("/submit"):
            resp = MagicMock(
                status=302, reason="Found", url=url, headers={"Location": "/result"}
            )
            resp.read = AsyncMock(return_value=b"")
        elif url.endswith("/result"):
            resp = MagicMock(
                status=307, reason="Temp", url=url, headers={"Location": "/final"}
            )
            resp.read = AsyncMock(return_value=b"")
        else:
            resp = MagicMock(status=200, reason="OK", url=url, headers={})
            resp.read = AsyncMock(return_value=b"done")
        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=resp)
        ctx.__aexit__ = AsyncMock(return_value=False)
        return ctx

    sess = MagicMock()
    sess.request.side_effect = respond
    http._ensure_session = AsyncMock(return_value=sess)

    res = await http.request(
        "https://portal.gov.br/submit",
        method="POST",
        data={"k": "v"},
        json={"x": 1},
    )
    assert res.content == b"done"
    assert res.url == "https://portal.gov.br/final"
    assert [m for m, _, _ in seen] == ["POST", "GET", "GET"]
    assert "data" not in seen[1][2] and "json" not in seen[1][2]

    # Explicit allow_redirects=False stops at first 302.
    seen.clear()
    res_no_redir = await http.request(
        "https://portal.gov.br/submit", method="POST", allow_redirects=False
    )
    assert res_no_redir.status == 302
    assert len(seen) == 1

    # >10 redirects raises HttpError.
    def loop_respond(method, url, **kwargs):
        resp = MagicMock(
            status=302,
            reason="Loop",
            url=url,
            headers={"Location": "https://portal.gov.br/loop"},
        )
        resp.read = AsyncMock(return_value=b"")
        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=resp)
        ctx.__aexit__ = AsyncMock(return_value=False)
        return ctx

    sess.request.side_effect = loop_respond
    with pytest.raises(HttpError, match="redirect"):
        await http.request("https://portal.gov.br/loop")


async def test_block_private_ips_resolver_and_literal_ip_protection(monkeypatch):
    captured: dict = {}

    class SpyConnector(aiohttp.TCPConnector):
        def __init__(self, **kwargs):
            captured.update(kwargs)
            super().__init__(**kwargs)

    monkeypatch.setattr(aiohttp, "TCPConnector", SpyConnector)
    http = HttpClient(rps=1000, max_retries=2, block_private_ips=True)
    await http._ensure_session(None)
    resolver = captured.get("resolver")
    assert isinstance(resolver, aiohttp.abc.AbstractResolver)

    # Test resolver directly with fake inner resolver returning private/public IPs.
    fake_inner = MagicMock()
    fake_inner.close = AsyncMock()
    resolver._inner = fake_inner

    for bad_ip in (
        "127.0.0.1",
        "10.0.0.5",
        "169.254.169.254",
        "192.168.1.10",
        "0.0.0.0",
        "224.0.0.1",
        "::1",
        "fe80::1",
        "::ffff:127.0.0.1",
        "::ffff:169.254.169.254",
    ):
        fake_inner.resolve = AsyncMock(
            return_value=[{"hostname": "x.test", "host": bad_ip, "port": 80}]
        )
        with pytest.raises(ValueError, match="Blocked"):
            await resolver.resolve("x.test", 80)

    fake_inner.resolve = AsyncMock(
        return_value=[{"hostname": "example.com", "host": "93.184.216.34", "port": 443}]
    )
    assert (await resolver.resolve("example.com", 443))[0]["host"] == "93.184.216.34"

    # Literal private IPs in request() are rejected immediately (non-retryable) without hitting session.
    sess = _session()
    http._ensure_session = AsyncMock(return_value=sess)
    for bad_url in (
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
    ):
        with pytest.raises(ValueError, match="Blocked"):
            await http.request(bad_url)
    sess.request.assert_not_called()
    await http.close()


# --- Finding #11 + #27a: ProxyService durability, redaction, timeout, parsing, http session safety ---


async def test_proxy_service_monotonic_ttl_preserves_pool_on_failure_and_redacts_logs(
    monkeypatch, caplog
):
    import logging

    import legisbr.core.proxy as proxy_mod
    from legisbr.core.proxy import ProxyService

    clock = 1000.0
    monkeypatch.setattr(proxy_mod.time, "monotonic", lambda: clock)

    secret_url = "https://user:supersecret@proxy.example.com/private/path?token=XYZ999"
    service = ProxyService({"endpoint": secret_url, "ttl": 60})

    seen_timeouts: list[aiohttp.ClientTimeout | None] = []
    responses: list[tuple[int, str] | Exception] = [
        (200, '["a:1", "http://a:1", "# comment", "socks5://b:2", "ftp://bad:1"]'),
        RuntimeError(f"boom contacting {secret_url}"),
        (200, '{"proxies": ["http://c:3"]}'),
    ]

    def fake_get(url, **kwargs):
        seen_timeouts.append(kwargs.get("timeout"))
        nxt = responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        status, body = nxt
        resp = MagicMock(status=status)
        resp.text = AsyncMock(return_value=body)
        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=resp)
        ctx.__aexit__ = AsyncMock(return_value=False)
        return ctx

    fake_session = MagicMock(closed=False)
    fake_session.get.side_effect = fake_get
    fake_session.close = AsyncMock()
    service._session = fake_session

    # First load succeeds, normalizes + deduplicates, passes 15s timeout.
    p1 = await service.get_proxy()
    assert p1 == "http://a:1"
    assert service.proxies == ["http://a:1", "socks5://b:2"]
    assert seen_timeouts[0] == aiohttp.ClientTimeout(total=15)

    # Suspend a:1 (with bare host:port!) and expired entry.
    service.suspend("a:1", 5, "err")
    assert "http://a:1" in service._resting

    # Advance past 60s TTL; second load fails transiently -> previous pool preserved,
    # logs redact credentials/path/query, and backoff retries after 10s (not 60s).
    clock += 61.0
    with caplog.at_level(logging.ERROR, logger="legisbr.core.proxy"):
        p2 = await service.get_proxy()
    assert service.proxies == ["http://a:1", "socks5://b:2"]
    assert p2 in {"http://a:1", "socks5://b:2"}
    assert "supersecret" not in caplog.text
    assert "XYZ999" not in caplog.text
    assert "/private/path" not in caplog.text
    assert "proxy.example.com" in caplog.text

    # 5s later still within 10s backoff -> no reload yet.
    clock += 5.0
    await service.get_proxy()
    assert fake_session.get.call_count == 2

    # 6s later (11s after failure, well before 60s TTL) -> retries and succeeds,
    # pruning retired/expired entries from _resting.
    clock += 6.0
    p3 = await service.get_proxy()
    assert p3 == "http://c:3"
    assert service.proxies == ["http://c:3"]
    assert service._resting == {}
    await service.cleanup()


def test_parse_proxy_list_hardening(tmp_path):
    from legisbr.core.proxy import ProxyService, _parse_proxy_list

    assert _parse_proxy_list(
        "# comment\n\n  a:1 \nhttp://a:1\nftp://bad:1\nsocks5://b:2"
    ) == [
        "http://a:1",
        "socks5://b:2",
    ]
    assert _parse_proxy_list('["a:1", "http://a:1", 42, "javascript:alert(1)"]') == [
        "http://a:1"
    ]
    assert _parse_proxy_list('{"proxies": ["a:1", "socks5://b:2"]}') == [
        "http://a:1",
        "socks5://b:2",
    ]
    # Non-list "proxies" must NOT iterate characters or raise AttributeError.
    assert _parse_proxy_list('{"proxies": "http://a:1"}') == []
    assert _parse_proxy_list('{"proxies": {"host": "a:1"}}') == []
    assert _parse_proxy_list('{"proxies": 123}') == []

    # file_path also uses _parse_proxy_list (handles JSON and # comments).
    f = tmp_path / "proxies.json"
    f.write_text('{"proxies": ["a:1", "http://a:1", "socks5://b:2"]}', encoding="utf-8")
    svc = ProxyService({"file_path": str(f)})
    assert asyncio.run(svc.get_proxy()) == "http://a:1"
    assert svc.proxies == ["http://a:1", "socks5://b:2"]


async def test_http_invalid_url_and_malformed_proxy_and_shared_ssl_ctx(
    tmp_path, monkeypatch
):
    import ssl

    import aiohttp_socks

    monkeypatch.setattr(HttpClient, "_retry_wait", lambda self, state: 0.0)

    # 1. InvalidURL raises non-retryable HttpError without suspending healthy proxy.
    service = _proxy_service(tmp_path, "http://a:1")
    http = HttpClient(rps=1000, max_retries=3, proxy_service=service)
    sess = _session(error=aiohttp.InvalidURL("http://[bad"))
    http._ensure_session = AsyncMock(return_value=sess)
    with pytest.raises(HttpError):
        await http.request("http://[bad")
    assert http.stats["requests"] == 1
    assert service._resting == {}

    # 2. ProxyConnector.from_url raising ValueError suspends malformed proxy and rotates.
    service2 = _proxy_service(tmp_path, "http://bad:1", "http://good:2")
    http2 = HttpClient(rps=1000, max_retries=2, proxy_service=service2)
    good_sess = _session()

    async def ensure_side_effect(proxy):
        if proxy == "http://bad:1":
            raise ValueError("malformed proxy url")
        return good_sess

    http2._ensure_session = AsyncMock(side_effect=ensure_side_effect)
    res = await http2.request("https://example.org")
    assert res.content == b"ok"
    assert "http://bad:1" in service2._resting

    # 3. Multiple proxies share a single verified SSLContext instead of creating one per proxy.
    ssl_ctxs: list[ssl.SSLContext] = []

    def fake_from_url(url, **kw):
        ssl_ctxs.append(kw["ssl"])
        return aiohttp.TCPConnector()

    monkeypatch.setattr(aiohttp_socks.ProxyConnector, "from_url", fake_from_url)
    http3 = HttpClient(verify_ssl=False)
    await http3._ensure_session("socks5://a:1")
    await http3._ensure_session("socks5://b:2")
    assert len(ssl_ctxs) == 2
    assert ssl_ctxs[0] is ssl_ctxs[1]
    assert ssl_ctxs[0].verify_mode == ssl.CERT_REQUIRED
    await http3.close()


async def test_inflight_proxy_not_pruned_while_waiting_on_limiter(tmp_path):
    from legisbr.core.proxy import ProxyService

    path = tmp_path / "proxies.txt"
    path.write_text("http://a:1\n", encoding="utf-8")
    service = ProxyService({"file_path": str(path), "ttl": 0})
    http = HttpClient(rps=1000, proxy_service=service)

    sess_a = _session()
    sess_a.closed = False
    sess_a.close = AsyncMock()
    http._proxy_sessions["http://a:1"] = sess_a

    # First call uses a:1 while another task waits on a:1's limiter; rotating out a:1 must NOT close sess_a.
    in_acquire = asyncio.Event()
    release_acquire = asyncio.Event()

    class BlockingLimiter:
        async def acquire(self) -> None:
            in_acquire.set()
            await release_acquire.wait()

    http._proxy_limiters["http://a:1"] = BlockingLimiter()  # type: ignore[assignment]
    http._ensure_session = AsyncMock(return_value=sess_a)

    task = asyncio.create_task(http.request("https://example.org/1"))
    await asyncio.wait_for(in_acquire.wait(), timeout=2.0)

    # Rotate proxy list to b:2 and prune while task is still inside acquire() for a:1.
    path.write_text("http://b:2\n", encoding="utf-8")
    await service.get_proxy()
    await http._prune_retired_proxies("http://b:2")
    assert "http://a:1" in http._proxy_sessions
    assert "http://a:1" in http._proxy_limiters
    sess_a.close.assert_not_awaited()

    release_acquire.set()
    await task
    # After task finishes, pruning now closes sess_a.
    await http._prune_retired_proxies("http://b:2")
    sess_a.close.assert_awaited_once()


# --- Finding #12: RateLimiter validation & cancellation slot reclamation ---


def test_rate_limiter_rejects_non_finite_and_non_positive_rps():
    from legisbr.core.http import RateLimiter

    for bad in (0, -1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="positive"):
            RateLimiter(bad)


async def test_rate_limiter_reclaims_cancelled_tail_and_interior_slots(monkeypatch):
    import legisbr.core.http as module
    from legisbr.core.http import RateLimiter

    real_sleep = asyncio.sleep
    clock = 100.0
    monkeypatch.setattr(module.time, "monotonic", lambda: clock)

    # First: cancelling 63 waiting workers after 1st runs leaves ZERO artificial freeze!
    limiter = RateLimiter(0.3)
    await limiter.acquire()  # slot 100.0 (immediate)
    started = 0
    all_sleeping = asyncio.Event()

    async def slow_sleep(delay: float) -> None:
        nonlocal started
        started += 1
        if started == 63:
            all_sleeping.set()
        await asyncio.Future()  # wait until cancelled

    monkeypatch.setattr(module.asyncio, "sleep", slow_sleep)
    waiters = [asyncio.create_task(limiter.acquire()) for _ in range(63)]
    await asyncio.wait_for(all_sleeping.wait(), timeout=2.0)

    # Cancel in forward order (1..63) to stress full contiguous tail unwinding.
    for w in waiters:
        w.cancel()
    await asyncio.gather(*waiters, return_exceptions=True)

    # Next acquire at clock + 1/0.3 should sleep 1/0.3 (no 210s freeze!).
    next_sleeps: list[float] = []

    async def record_sleep(delay: float) -> None:
        next_sleeps.append(delay)

    monkeypatch.setattr(module.asyncio, "sleep", record_sleep)
    await limiter.acquire()
    assert next_sleeps == pytest.approx([1 / 0.3], rel=1e-6)

    # Second: interior cancellation hands out the reclaimed slot (>= now) without advancing _next_slot.
    limiter2 = RateLimiter(1.0)
    await limiter2.acquire()  # slot 100.0, next=101.0
    gates: list[asyncio.Event] = [asyncio.Event(), asyncio.Event()]
    delays: list[float] = []

    async def gated_sleep(delay: float) -> None:
        idx = len(delays)
        delays.append(delay)
        if idx < len(gates):
            await gates[idx].wait()

    monkeypatch.setattr(module.asyncio, "sleep", gated_sleep)
    t1 = asyncio.create_task(limiter2.acquire())  # slot 101.0
    t2 = asyncio.create_task(limiter2.acquire())  # slot 102.0
    await real_sleep(0)
    await real_sleep(0)

    # Cancel interior waiter t1 (101.0) while t2 (102.0) stays alive.
    t1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t1

    # New waiter t3 at clock=100.0 gets reclaimed interior slot 101.0 (delay=1.0), NOT 103.0!
    await limiter2.acquire()
    assert delays[-1] == pytest.approx(1.0, rel=1e-6)
    gates[1].set()
    await t2


# --- Finding #20b: Response.charset BOM, comma-joined header, invalid charset fallback ---


def test_response_charset_comma_header_invalid_fallback_and_utf8_bom_json():
    # Comma-joined Content-Type header strips trailing comma cleanly.
    r1 = Response(
        "u",
        200,
        {"Content-Type": "text/html; charset=utf-8, text/html"},
        "Resolução".encode(),
    )
    assert r1.charset == "utf-8"
    assert r1.text == "Resolução"

    # Invalid header charset falls through to <meta> / UTF-8 / cp1252.
    r2 = Response(
        "u",
        200,
        {"Content-Type": "text/html; charset=nonexistent-encoding-xyz"},
        b'<meta charset="windows-1252">Resolu\xe7\xe3o',
    )
    assert r2.charset == "windows-1252"
    assert "Resolução" in r2.text

    # UTF-8 BOM JSON decodes via utf-8-sig so .json() succeeds!
    r3 = Response(
        "u",
        200,
        {"Content-Type": "application/json; charset=utf-8"},
        b'\xef\xbb\xbf{"ok": true}',
    )
    assert r3.charset == "utf-8-sig"
    assert r3.json() == {"ok": True}


# --- Finding #33a: pause_on_403 validation and no unconditional 403 retries ---


async def test_pause_on_403_validation_and_403_retry_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(HttpClient, "_retry_wait", lambda self, state: 0.0)

    with pytest.raises(ValueError, match="pause_on_403"):
        HttpClient(pause_on_403=-1)

    # Direct request with pause_on_403=0 must NOT retry HTTP 403.
    http = HttpClient(rps=1000, max_retries=3, pause_on_403=0)
    http._ensure_session = AsyncMock(return_value=_session(status=403))
    with pytest.raises(HttpError) as exc:
        await http.request("https://example.org/forbidden")
    assert exc.value.status == 403
    assert http.stats["requests"] == 1

    # Proxied request with pause_on_403=0 DOES suspend proxy and retry on next proxy.
    service = _proxy_service(tmp_path, "http://a:1", "http://b:2")
    http_p = HttpClient(rps=1000, max_retries=2, pause_on_403=0, proxy_service=service)
    sessions = {"http://a:1": _session(status=403), "http://b:2": _session()}
    http_p._ensure_session = AsyncMock(side_effect=lambda p: sessions[p])
    res = await http_p.request("https://example.org/ok")
    assert res.content == b"ok"
    assert "http://a:1" in service._resting


# --- Core runtime optimizations: per-host limiters, socket timeouts, backoff, caching ---


async def test_per_host_rate_limiters_isolate_hosts_and_respect_custom_limiter():
    http = HttpClient(rps=1)
    http._ensure_session = AsyncMock(return_value=_session())

    loop = asyncio.get_running_loop()
    start = loop.time()
    # Two distinct hosts run concurrently without sharing a bucket.
    await asyncio.gather(
        http.request("https://api.example.org/1"),
        http.request("https://cdn.example.org/1"),
    )
    assert loop.time() - start < 0.5
    assert set(http._host_limiters) == {"api.example.org", "cdn.example.org"}
    # First host reuses self.limiter; second gets its own limiter with matching rps.
    assert http._host_limiters["api.example.org"] is http.limiter
    assert http._host_limiters["cdn.example.org"] is not http.limiter
    assert http._host_limiters["cdn.example.org"].requests_per_second == 1

    # Host matching is case-insensitive and uses the same bucket.
    assert http._direct_limiter("https://API.EXAMPLE.ORG/2") is http.limiter
    assert http._direct_limiter("relative-url") is http.limiter

    # Replacing http.limiter directly in tests overrides per-host buckets for all hosts.
    calls: list[str] = []

    class CustomLimiter:
        requests_per_second = 99

        async def acquire(self) -> None:
            calls.append("custom")

    http.limiter = CustomLimiter()  # type: ignore[assignment]
    await http.request("https://other.example.org/1")
    assert calls == ["custom"]


async def test_socket_timeouts_direct_vs_proxy():
    seen_timeouts: list[aiohttp.ClientTimeout] = []

    def make_spy_session() -> MagicMock:
        sess = _session()
        real_ctx = sess.request.return_value

        def capture(method, url, **kwargs):
            seen_timeouts.append(kwargs["timeout"])
            return real_ctx

        sess.request.side_effect = capture
        return sess

    http = HttpClient(rps=1000, proxy_timeout=17)
    http._ensure_session = AsyncMock(return_value=make_spy_session())

    await http.request("https://example.org/1", timeout=120)
    await http.request("https://example.org/2", timeout=10)
    await http.request("https://example.org/3", timeout=300)
    assert seen_timeouts[0] == aiohttp.ClientTimeout(
        total=120, sock_connect=15.0, sock_read=45.0
    )
    assert seen_timeouts[1] == aiohttp.ClientTimeout(
        total=10, sock_connect=10, sock_read=10
    )
    assert seen_timeouts[2] == aiohttp.ClientTimeout(
        total=300, sock_connect=15.0, sock_read=300.0
    )


async def test_socket_timeouts_preserve_proxy_connect_timeout(tmp_path):
    seen_timeouts: list[aiohttp.ClientTimeout] = []
    sess = _session()
    real_ctx = sess.request.return_value

    def capture(method, url, **kwargs):
        seen_timeouts.append(kwargs["timeout"])
        return real_ctx

    sess.request.side_effect = capture
    service = _proxy_service(tmp_path, "http://a:1")
    http = HttpClient(rps=1000, proxy_timeout=19, proxy_service=service)
    http._ensure_session = AsyncMock(return_value=sess)

    await http.request("https://example.org/1", timeout=120)
    assert seen_timeouts == [aiohttp.ClientTimeout(total=120, connect=19)]


async def test_retry_wait_jittered_backoff_retry_after_proxy_failover_and_debug_log(
    tmp_path, monkeypatch, caplog
):
    import logging

    import legisbr.core.http as module
    from legisbr.core.http import _RetryableError

    monkeypatch.setattr(module.random, "uniform", lambda a, b: 0.5)

    def make_state(attempt: int, exc: BaseException) -> MagicMock:
        outcome = MagicMock()
        outcome.exception.return_value = exc
        state = MagicMock(attempt_number=attempt, outcome=outcome)
        return state

    # 1. Direct jittered exponential backoff caps base at 30s + jitter.
    http = HttpClient(rps=1000, max_retries=6)
    expected_by_attempt = {1: 1.5, 2: 2.5, 3: 4.5, 4: 8.5, 5: 16.5, 6: 30.5}
    with caplog.at_level(logging.DEBUG, logger="legisbr.core.http"):
        for attempt, expected in expected_by_attempt.items():
            delay = http._retry_wait(
                make_state(attempt, _RetryableError("https://x.test/a", 503, "busy"))
            )
            assert delay == pytest.approx(expected)
    assert "https://x.test/a" in caplog.text

    # 2. Numeric Retry-After header is honored on 429/503 responses.
    recorded_delays: list[float] = []
    orig_retry_wait = HttpClient._retry_wait

    def spy_wait(self, state):
        d = orig_retry_wait(self, state)
        recorded_delays.append(d)
        return 0.0

    with monkeypatch.context() as m:
        clock = 100.0
        m.setattr(module.time, "monotonic", lambda: clock)

        async def fast_sleep(delay: float) -> None:
            nonlocal clock
            clock += delay

        m.setattr(module.asyncio, "sleep", fast_sleep)
        m.setattr(HttpClient, "_retry_wait", spy_wait)
        resp_429 = MagicMock(
            status=429,
            reason="Too Many Requests",
            url="https://x.test/rate",
            headers={"Retry-After": "7"},
        )
        resp_429.read = AsyncMock(return_value=b"")
        resp_503 = MagicMock(
            status=503,
            reason="Service Unavailable",
            url="https://y.test/busy",
            headers={"Retry-After": "7"},
        )
        resp_503.read = AsyncMock(return_value=b"")
        resp_ok_429 = MagicMock(
            status=200, reason="OK", url="https://x.test/rate", headers={}
        )
        resp_ok_429.read = AsyncMock(return_value=b"ok")
        resp_ok_503 = MagicMock(
            status=200, reason="OK", url="https://y.test/busy", headers={}
        )
        resp_ok_503.read = AsyncMock(return_value=b"ok503")
        ctxs = []
        for r in (resp_429, resp_ok_429, resp_503, resp_ok_503):
            c = MagicMock()
            c.__aenter__ = AsyncMock(return_value=r)
            c.__aexit__ = AsyncMock(return_value=False)
            ctxs.append(c)
        sess = MagicMock()
        sess.request.side_effect = ctxs
        http._ensure_session = AsyncMock(return_value=sess)
        assert (await http.request("https://x.test/rate")).content == b"ok"
        assert (await http.request("https://y.test/busy")).content == b"ok503"
        # 429 adds wave jitter (0.5 from mocked random.uniform) to Retry-After: 7; 503 uses exact 7.0.
        assert recorded_delays == pytest.approx([7.5, 7.0])

    # 3. Proxy failover returns 0.1s when another healthy proxy exists, else full backoff.
    service = _proxy_service(tmp_path, "http://a:1", "http://b:2")
    await service.get_proxy()  # load proxies
    http_p = HttpClient(rps=1000, max_retries=3, proxy_service=service)
    service.suspend("http://a:1", 60, "timeout")
    assert http_p._retry_wait(
        make_state(
            1,
            _RetryableError(
                "https://x.test/p", None, "timeout", failed_proxy="http://a:1"
            ),
        )
    ) == pytest.approx(0.1)

    # When all other proxies are resting, fall back to jittered exponential backoff.
    service.suspend("http://b:2", 60, "timeout")
    assert http_p._retry_wait(
        make_state(
            2,
            _RetryableError(
                "https://x.test/p", None, "timeout", failed_proxy="http://b:2"
            ),
        )
    ) == pytest.approx(2.5)


def test_response_text_is_cached_and_reuses_charset_utf8_decode():
    class CountingBytes(bytes):
        def __new__(cls, data: bytes):
            obj = super().__new__(cls, data)
            obj.decode_calls = 0
            return obj

        def decode(self, encoding: str = "utf-8", errors: str = "strict") -> str:
            self.decode_calls += 1
            return super().decode(encoding, errors)

    # Undeclared UTF-8: charset() decodes once and text reuses it without re-decoding.
    raw_utf8 = CountingBytes("Resolução nº 1".encode())
    resp_utf8 = Response("https://x.test", 200, {}, raw_utf8)
    assert resp_utf8.charset == "utf-8"
    t1 = resp_utf8.text
    t2 = resp_utf8.text
    assert t1 == "Resolução nº 1"
    assert t1 is t2
    assert raw_utf8.decode_calls == 1

    # Accessing text first on undeclared UTF-8 also decodes only once.
    raw_utf8_2 = CountingBytes("Lei nº 2".encode())
    resp_utf8_2 = Response("https://x.test", 200, {}, raw_utf8_2)
    assert resp_utf8_2.text == "Lei nº 2"
    assert resp_utf8_2.text is resp_utf8_2.text
    assert raw_utf8_2.decode_calls == 1

    # Declared charset decodes once and caches text.
    raw_cp = CountingBytes(b"Legisla\xe7\xe3o")
    resp_cp = Response(
        "https://x.test", 200, {"content-type": "text/html; charset=iso-8859-1"}, raw_cp
    )
    assert resp_cp.text == "Legislação"
    assert resp_cp.text is resp_cp.text
    assert raw_cp.decode_calls == 1


async def test_ensure_session_lock_free_fast_path():
    http = HttpClient()
    sess = await http._ensure_session(None)
    try:
        # Hold _session_lock: fast path must still return open _default_session without blocking!
        async with http._session_lock:
            fast = await asyncio.wait_for(http._ensure_session(None), timeout=0.5)
            assert fast is sess
    finally:
        await http.close()


def test_clean_reason_decodes_surrogateescaped_latin1_phrases():
    from legisbr.core.http import _clean_reason

    assert _clean_reason("P\udcc1GINA N\udcc3O EXISTENTE.") == "PÁGINA NÃO EXISTENTE."
    assert _clean_reason("Not Found") == "Not Found"
    assert _clean_reason("") == "Request failed"
    assert _clean_reason(None) == "Request failed"
    # Guaranteed valid UTF-8 for logging FileHandlers even with arbitrary surrogates.
    cleaned = _clean_reason("bad \ud800\udcc1")
    cleaned.encode("utf-8")
    assert cleaned == "bad \ufffdÁ"


def test_http_client_legacy_tls_ciphers_preserves_verification(monkeypatch):
    import ssl

    default_http = HttpClient()
    assert default_http.legacy_tls_ciphers is False
    assert default_http.verify_ssl is True
    assert default_http._ssl_ctx.verify_mode == ssl.CERT_REQUIRED
    assert default_http._ssl_ctx.check_hostname is True

    set_cipher_calls: list[str] = []

    class RecordingSSLContext(ssl.SSLContext):
        def set_ciphers(self, ciphers: str) -> None:  # type: ignore[override]
            set_cipher_calls.append(ciphers)
            super().set_ciphers(ciphers)

    def make_recording_ctx(*args, **kwargs):
        ctx = RecordingSSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = True
        ctx.verify_mode = ssl.CERT_REQUIRED
        return ctx

    monkeypatch.setattr(ssl, "create_default_context", make_recording_ctx)

    legacy_http = HttpClient(verify_ssl=True, legacy_tls_ciphers=True)
    assert legacy_http.verify_ssl is True
    assert legacy_http.legacy_tls_ciphers is True
    assert legacy_http._ssl_ctx.verify_mode == ssl.CERT_REQUIRED
    assert legacy_http._ssl_ctx.check_hostname is True
    assert legacy_http._ssl_ctx.security_level == 1
    assert legacy_http._proxy_ssl_ctx is legacy_http._ssl_ctx
    assert set_cipher_calls == ["DEFAULT@SECLEVEL=1"]


async def test_set_host_rps_overrides_survive_close_and_work_with_use_proxy_false(
    tmp_path,
):
    service = _proxy_service(tmp_path, "http://a:1")
    http = HttpClient(rps=0.3, proxy_service=service)
    http._ensure_session = AsyncMock(return_value=_session())

    with pytest.raises(ValueError, match="host"):
        http.set_host_rps("   ", 10)
    with pytest.raises(ValueError, match="positive"):
        http.set_host_rps("alep.pr.gov.br", 0)

    http.set_host_rps("  ALEP.PR.GOV.BR ", 20)
    assert http._direct_limiter("https://alep.pr.gov.br/1").requests_per_second == 20
    assert http._direct_limiter(
        "https://www.legislacao.pr.gov.br/1"
    ).requests_per_second == pytest.approx(0.3)

    # use_proxy=False skips ProxyService and uses the per-host 20 rps limiter.
    loop = asyncio.get_running_loop()
    start = loop.time()
    await asyncio.gather(
        http.request("https://alep.pr.gov.br/a", use_proxy=False),
        http.request("https://alep.pr.gov.br/b", use_proxy=False),
    )
    assert loop.time() - start < 0.5
    assert [c.args for c in http._ensure_session.await_args_list] == [(None,), (None,)]

    # close() clears active host limiters, while _host_rps_overrides rebuilds 20 rps cleanly.
    await http.close()
    assert http._host_limiters == {}
    rebuilt = http._direct_limiter("https://alep.pr.gov.br/c")
    assert rebuilt.requests_per_second == 20
    assert rebuilt is not http.limiter
    assert http._direct_limiter(
        "https://www.legislacao.pr.gov.br/2"
    ).requests_per_second == pytest.approx(0.3)


# --- Wave-3: Per-host 429 cooldown, AIMD, proxied 429 isolation, HTTP-date Retry-After ---


def test_parse_retry_after_numeric_and_rfc9110_http_date(monkeypatch):
    from datetime import UTC, datetime
    from email.utils import format_datetime

    import legisbr.core.http as module
    from legisbr.core.http import _parse_retry_after

    fixed_now = datetime(2026, 6, 15, 12, 0, 0, tzinfo=UTC).timestamp()
    monkeypatch.setattr(module.time, "time", lambda: fixed_now)

    # Numeric delta-seconds (header dict and raw string).
    assert _parse_retry_after({"Retry-After": "7"}) == 7.0
    assert _parse_retry_after("0") == 0.0
    assert _parse_retry_after("120") == 60.0
    assert _parse_retry_after("-5") is None
    assert _parse_retry_after("nan") is None
    assert _parse_retry_after("inf") is None
    assert _parse_retry_after("") is None
    assert _parse_retry_after(None) is None
    assert _parse_retry_after({}) is None

    # RFC 9110 IMF-fixdate in the future (+15s and +300s capped at 60s).
    future_15 = format_datetime(
        datetime.fromtimestamp(fixed_now + 15, tz=UTC), usegmt=True
    )
    future_300 = format_datetime(
        datetime.fromtimestamp(fixed_now + 300, tz=UTC), usegmt=True
    )
    past_date = format_datetime(
        datetime.fromtimestamp(fixed_now - 30, tz=UTC), usegmt=True
    )
    assert _parse_retry_after({"Retry-After": future_15}) == pytest.approx(15.0)
    assert _parse_retry_after(future_15) == pytest.approx(15.0)
    assert _parse_retry_after(future_300) == pytest.approx(60.0)
    assert _parse_retry_after(past_date) == 0.0

    # Naive ANSI C asctime() date treated as UTC.
    assert _parse_retry_after("Mon Jun 15 12:00:10 2026") == pytest.approx(10.0)
    assert _parse_retry_after("Sun Nov  6 08:49:37 1994") == 0.0

    # Unparseable values return None.
    assert _parse_retry_after("not-a-date") is None
    assert _parse_retry_after("Wed, 99 Xxx 2026 00:00:00 GMT") is None


async def test_rate_limiter_set_rate_and_safe_reclaim(monkeypatch):
    import legisbr.core.http as module
    from legisbr.core.http import RateLimiter

    clock = 100.0
    monkeypatch.setattr(module.time, "monotonic", lambda: clock)

    limiter = RateLimiter(10.0)
    for bad in (0, -2.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive"):
            limiter.set_rate(bad)

    await limiter.acquire()  # slot 100.0 -> _next_slot = 100.1

    entered = asyncio.Event()

    async def hold_sleep(delay: float) -> None:
        entered.set()
        await asyncio.Future()

    monkeypatch.setattr(module.asyncio, "sleep", hold_sleep)
    waiter = asyncio.create_task(limiter.acquire())  # slot 100.1 -> _next_slot = 100.2
    await asyncio.wait_for(entered.wait(), timeout=1.0)

    # Change rate dramatically while waiter is sleeping, then cancel it.
    limiter.set_rate(1.0)
    assert limiter.requests_per_second == 1.0
    assert limiter._interval == pytest.approx(1.0)

    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    # Tail slot reclaimed safely back to 100.1 despite interval change!
    assert limiter._next_slot == pytest.approx(100.1)

    recorded: list[float] = []

    async def record_sleep(delay: float) -> None:
        recorded.append(delay)

    monkeypatch.setattr(module.asyncio, "sleep", record_sleep)
    await limiter.acquire()  # slot 100.1 -> _next_slot = 101.1 (new 1.0s interval)
    await limiter.acquire()  # slot 101.1 -> _next_slot = 102.1
    assert recorded == pytest.approx([0.1, 1.1])


async def test_direct_429_shared_pause_wasted_slot_avoidance_and_wave_escalation(
    monkeypatch, caplog
):
    import logging

    import legisbr.core.http as module

    clock = 100.0
    sleeps: list[float] = []
    monkeypatch.setattr(module.time, "monotonic", lambda: clock)
    monkeypatch.setattr(module.random, "uniform", lambda a, b: 0.25)

    async def fake_sleep(delay: float) -> None:
        nonlocal clock
        sleeps.append(delay)
        clock += delay

    monkeypatch.setattr(module.asyncio, "sleep", fake_sleep)

    http = HttpClient(rps=10.0, max_retries=4)

    # Wave 1 (no Retry-After -> 2.0 + 0.25 = 2.25s), Wave 2 (-> 4.25s), Wave 3 (-> 8.25s), then 200.
    responses = [
        MagicMock(
            status=429,
            reason="Too Many Requests",
            url="https://slow.test/1",
            headers={},
        ),
        MagicMock(
            status=429,
            reason="Too Many Requests",
            url="https://slow.test/1",
            headers={},
        ),
        MagicMock(
            status=429,
            reason="Too Many Requests",
            url="https://slow.test/1",
            headers={},
        ),
        MagicMock(status=200, reason="OK", url="https://slow.test/1", headers={}),
    ]
    for r in responses:
        r.read = AsyncMock(return_value=b"ok")

    retry_waits: list[float] = []
    orig_retry_wait = HttpClient._retry_wait

    def spy_retry_wait(self, state):
        d = orig_retry_wait(self, state)
        retry_waits.append(d)
        return d

    monkeypatch.setattr(HttpClient, "_retry_wait", spy_retry_wait)

    ctxs = []
    for r in responses:
        c = MagicMock()
        c.__aenter__ = AsyncMock(return_value=r)
        c.__aexit__ = AsyncMock(return_value=False)
        ctxs.append(c)
    sess = MagicMock()
    sess.request.side_effect = ctxs
    http._ensure_session = AsyncMock(return_value=sess)

    with caplog.at_level(logging.WARNING, logger="legisbr.core.http"):
        res = await http.request("https://slow.test/1")
    assert res.content == b"ok"
    assert retry_waits == pytest.approx([2.25, 4.25, 8.25])
    # Tenacity retry wait aligns with shared pause — no double sleep on resume!
    assert clock == pytest.approx(100.0 + 2.25 + 4.25 + 8.25)
    warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warning_records) == 3

    # Verify a worker arriving during an active pause sleeps BEFORE calling acquire()
    # (no GCRA slot wasted), while a different host is completely unaffected.
    state = http._host_cooldowns["slow.test"]
    state.resume_at = clock + 5.0
    events: list[tuple[str, float]] = []
    host_limiter = http._direct_limiter("https://slow.test/2")
    orig_acquire = host_limiter.acquire

    async def spy_acquire() -> None:
        events.append(("acquire", clock))
        await orig_acquire()

    monkeypatch.setattr(host_limiter, "acquire", spy_acquire)

    async def sleep_record(delay: float) -> None:
        nonlocal clock
        events.append(("sleep", delay))
        clock += delay

    monkeypatch.setattr(module.asyncio, "sleep", sleep_record)
    http._ensure_session = AsyncMock(return_value=_session())

    # Different host runs immediately without pausing.
    start_fast = clock
    await http.request("https://fast.test/1")
    assert clock == start_fast

    # Paused host sleeps 5.0s BEFORE acquiring its GCRA slot.
    await http.request("https://slow.test/2")
    assert events[0] == ("sleep", pytest.approx(5.0))
    assert events[1][0] == "acquire"
    assert events[1][1] >= start_fast + 5.0


async def test_direct_429_inflight_sent_at_guard_prevents_cascade(monkeypatch, caplog):
    import logging

    import legisbr.core.http as module

    clock = 100.0
    monkeypatch.setattr(module.time, "monotonic", lambda: clock)
    monkeypatch.setattr(module.random, "uniform", lambda a, b: 0.0)

    http = HttpClient(rps=10.0, max_retries=1)
    direct_limiter = http._direct_limiter("https://api.test/1")

    # Simulate 3 concurrent requests all sent at t=100.0, responses arriving at t=100.1.
    sent_at = 100.0
    clock = 100.1
    with caplog.at_level(logging.WARNING, logger="legisbr.core.http"):
        # Request 1 triggers Wave 1: streak=1, rps 10.0 -> 6.0, resume_at = 102.1.
        wait1 = http._record_429("api.test", direct_limiter, sent_at, None)
        assert wait1 == pytest.approx(2.0)
        state = http._host_cooldowns["api.test"]
        assert state.streak == 1
        assert state.last_triggered == pytest.approx(100.1)
        assert http._direct_limiter(
            "https://api.test/1"
        ).requests_per_second == pytest.approx(6.0)

        # In-flight sibling #2 (sent_at=100.0 < 100.1) with no Retry-After:
        # must NOT bump streak, cut RPS again, or emit another warning.
        wait2 = http._record_429("api.test", direct_limiter, sent_at, None)
        assert wait2 == pytest.approx(2.0)
        assert state.streak == 1
        assert http._direct_limiter(
            "https://api.test/1"
        ).requests_per_second == pytest.approx(6.0)

        # In-flight sibling #3 with larger Retry-After=12s extends resume_at only.
        wait3 = http._record_429("api.test", direct_limiter, sent_at, 12.0)
        assert wait3 == pytest.approx(12.0)
        assert state.streak == 1
        assert state.resume_at == pytest.approx(112.1)
        assert http._direct_limiter(
            "https://api.test/1"
        ).requests_per_second == pytest.approx(6.0)

        # In-flight 200 from same pre-429 burst must NOT reset streak or count as recovery.
        http._record_ok("api.test", direct_limiter, sent_at)
        assert state.streak == 1
        assert state.ok_since_429 == 0

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1


async def test_direct_429_per_host_aimd_isolation_floor_and_recovery(monkeypatch):
    import legisbr.core.http as module

    clock = 100.0
    monkeypatch.setattr(module.time, "monotonic", lambda: clock)
    monkeypatch.setattr(module.random, "uniform", lambda a, b: 0.0)

    http = HttpClient(rps=10.0, max_retries=2)
    http._ensure_session = AsyncMock(return_value=_session())

    # First host initially reuses http.limiter.
    await http.request("https://a.test/init")
    assert http._host_limiters["a.test"] is http.limiter

    # Wave 1 429 on a.test clones a dedicated limiter for a.test so http.limiter & other hosts stay 10.0!
    clock = 101.0
    http._record_429("a.test", http._direct_limiter("https://a.test/1"), clock, None)
    assert http._host_limiters["a.test"] is not http.limiter
    assert http._direct_limiter(
        "https://a.test/1"
    ).requests_per_second == pytest.approx(6.0)
    assert http.limiter.requests_per_second == pytest.approx(10.0)
    assert http._direct_limiter(
        "https://b.test/1"
    ).requests_per_second == pytest.approx(10.0)

    # Wave 1 recovery: advance past cooldown and send OK responses.
    clock = 110.0
    for _ in range(49):
        await http.request("https://a.test/ok")
        clock += 1.0
    assert http._direct_limiter(
        "https://a.test/ok"
    ).requests_per_second == pytest.approx(6.0)
    assert http._host_cooldowns["a.test"].streak == 0
    assert http._host_cooldowns["a.test"].ok_since_429 == 49

    # 50th OK nudges RPS up by 1.1x (6.0 -> 6.6) and resets counter.
    await http.request("https://a.test/ok")
    clock += 1.0
    assert http._direct_limiter(
        "https://a.test/ok"
    ).requests_per_second == pytest.approx(6.6)
    assert http._host_cooldowns["a.test"].ok_since_429 == 0

    # Remaining 5 blocks of 50 OKs recover back to base_rps=10.0 and pop _host_cooldowns["a.test"]!
    for _ in range(250):
        await http.request("https://a.test/ok")
        clock += 1.0
    assert http._direct_limiter(
        "https://a.test/ok"
    ).requests_per_second == pytest.approx(10.0)
    assert "a.test" not in http._host_cooldowns
    assert http._host_cooldowns == {}

    # Repeated 429 waves respect floor of 0.25 rps (and never speed up a 0.1 rps client).
    for _ in range(20):
        clock += 100.0
        http._record_429(
            "a.test", http._direct_limiter("https://a.test/1"), clock, None
        )
    assert http._direct_limiter(
        "https://a.test/1"
    ).requests_per_second == pytest.approx(0.25)

    slow_http = HttpClient(rps=0.1, max_retries=1)
    slow_http._record_429(
        "tiny.test", slow_http._direct_limiter("https://tiny.test/1"), clock, None
    )
    assert slow_http._direct_limiter(
        "https://tiny.test/1"
    ).requests_per_second == pytest.approx(0.1)

    # close() clears _host_cooldowns.
    assert "a.test" in http._host_cooldowns
    await http.close()
    assert http._host_cooldowns == {}


async def test_proxied_429_suspends_only_proxy_and_never_touches_host_cooldowns(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(HttpClient, "_retry_wait", lambda self, state: 0.0)
    service = _proxy_service(tmp_path, "http://a:1", "http://b:2")
    http = HttpClient(rps=10.0, max_retries=2, proxy_service=service)

    resp_429 = MagicMock(
        status=429,
        reason="Too Many Requests",
        url="https://target.test/1",
        headers={"Retry-After": "12"},
    )
    resp_429.read = AsyncMock(return_value=b"")
    ctx_429 = MagicMock()
    ctx_429.__aenter__ = AsyncMock(return_value=resp_429)
    ctx_429.__aexit__ = AsyncMock(return_value=False)
    sess_a = MagicMock()
    sess_a.request.return_value = ctx_429

    sessions = {"http://a:1": sess_a, "http://b:2": _session()}
    http._ensure_session = AsyncMock(side_effect=lambda p: sessions[p])

    res = await http.request("https://target.test/1")
    assert res.content == b"ok"
    assert "http://a:1" in service._resting
    assert "http://b:2" not in service._resting
    remaining_a = service._resting["http://a:1"] - time.monotonic()
    assert 5.0 < remaining_a <= 12.5
    assert http._host_cooldowns == {}
    assert http._direct_limiter(
        "https://target.test/1"
    ).requests_per_second == pytest.approx(10.0)

    # Proxied 429 without Retry-After suspends proxy for 30s default.
    service2 = _proxy_service(tmp_path, "http://c:3", "http://d:4")
    http2 = HttpClient(rps=10.0, max_retries=2, proxy_service=service2)
    sessions2 = {"http://c:3": _session(status=429), "http://d:4": _session()}
    http2._ensure_session = AsyncMock(side_effect=lambda p: sessions2[p])
    res2 = await http2.request("https://target.test/2")
    assert res2.content == b"ok"
    remaining_c = service2._resting["http://c:3"] - time.monotonic()
    assert 20.0 < remaining_c <= 30.5
    assert http2._host_cooldowns == {}


async def test_set_host_rps_clears_aimd_cooldown_and_never_ramps_past_override(
    monkeypatch,
):
    import legisbr.core.http as module

    clock = 100.0
    monkeypatch.setattr(module.time, "monotonic", lambda: clock)
    monkeypatch.setattr(module.random, "uniform", lambda a, b: 0.0)

    http = HttpClient(rps=10.0, max_retries=1)
    http._ensure_session = AsyncMock(return_value=_session())

    # Trigger 429 on api.test so AIMD records base_rps=10.0 and drops to 6.0.
    http._record_429(
        "api.test", http._direct_limiter("https://api.test/1"), clock, None
    )
    assert "api.test" in http._host_cooldowns
    assert http._host_cooldowns["api.test"].base_rps == pytest.approx(10.0)
    assert http._direct_limiter(
        "https://api.test/1"
    ).requests_per_second == pytest.approx(6.0)

    # Explicit set_host_rps() override clears stale AIMD cooldown state.
    http.set_host_rps("  API.TEST ", 2.0)
    assert "api.test" not in http._host_cooldowns
    assert http._direct_limiter(
        "https://api.test/1"
    ).requests_per_second == pytest.approx(2.0)

    # Subsequent OK responses must never ramp the limiter back toward old base_rps=10.0.
    clock = 200.0
    for _ in range(120):
        await http.request("https://api.test/ok")
        clock += 1.0
    assert http._direct_limiter(
        "https://api.test/ok"
    ).requests_per_second == pytest.approx(2.0)
    assert "api.test" not in http._host_cooldowns


async def test_first_429_and_set_host_rps_limiter_swap_reacquires_active_limiter(
    monkeypatch,
):
    import legisbr.core.http as module

    clock = 100.0
    monkeypatch.setattr(module.time, "monotonic", lambda: clock)
    monkeypatch.setattr(module.random, "uniform", lambda a, b: 0.0)

    http = HttpClient(rps=2.0, max_retries=2)
    sess = _session()
    http._ensure_session = AsyncMock(return_value=sess)

    # Hold task2 inside default_limiter.acquire() until after a 429 swaps
    # _host_limiters["api.test"] AND the cooldown pause has already expired.
    task2_waiting = asyncio.Event()
    release_task2 = asyncio.Event()
    orig_acquire = http._default_limiter.acquire
    acquired_new: list[float] = []

    async def gated_default_acquire() -> None:
        await orig_acquire()
        task2_waiting.set()
        await release_task2.wait()

    http._default_limiter.acquire = gated_default_acquire  # type: ignore[method-assign]
    task2 = asyncio.create_task(http.request("https://api.test/2"))
    await task2_waiting.wait()

    # Trigger first 429 on api.test -> swaps _host_limiters["api.test"] from _default_limiter
    # to a fresh RateLimiter(1.2) and sets resume_at = 102.0.
    http._record_429("api.test", http._default_limiter, clock, None)
    new_limiter = http._host_limiters["api.test"]
    assert new_limiter is not http._default_limiter
    assert new_limiter.requests_per_second == pytest.approx(1.2)

    orig_new_acquire = new_limiter.acquire

    async def spy_new_acquire() -> None:
        acquired_new.append(clock)
        await orig_new_acquire()

    new_limiter.acquire = spy_new_acquire  # type: ignore[method-assign]

    # Advance clock past cooldown (resume_at=102.0 -> pause_remaining == 0.0) and release task2.
    # Task2 must still detect the swapped limiter and acquire new_limiter.
    clock = 105.0
    release_task2.set()
    resp = await task2
    assert resp.status == 200
    assert acquired_new == [105.0]

    # Also verify mid-flight set_host_rps() swaps force re-acquisition on the override limiter.
    task3_waiting = asyncio.Event()
    release_task3 = asyncio.Event()

    async def gated_second_acquire() -> None:
        task3_waiting.set()
        await release_task3.wait()

    new_limiter.acquire = gated_second_acquire  # type: ignore[method-assign]
    task3 = asyncio.create_task(http.request("https://api.test/3"))
    await task3_waiting.wait()

    http.set_host_rps("api.test", 0.5)
    override_limiter = http._host_limiters["api.test"]
    assert override_limiter is not new_limiter
    acquired_override: list[bool] = []
    orig_override_acquire = override_limiter.acquire

    async def spy_override_acquire() -> None:
        acquired_override.append(True)
        await orig_override_acquire()

    override_limiter.acquire = spy_override_acquire  # type: ignore[method-assign]
    release_task3.set()
    resp3 = await task3
    assert resp3.status == 200
    assert acquired_override == [True]


async def test_block_private_ips_rejects_proxy_service(tmp_path):
    service = _proxy_service(tmp_path, "http://127.0.0.1:8080")
    with pytest.raises(ValueError, match="block_private_ips"):
        HttpClient(proxy_service=service, block_private_ips=True)

    # Also blocked if proxy_service is attached post-init (never retried).
    http = HttpClient(rps=1000, max_retries=3, block_private_ips=True)
    http.proxy_service = service
    with pytest.raises(ValueError, match="block_private_ips"):
        await http.request("https://example.org/doc")
    assert http.stats["requests"] == 1
    assert http.stats["retries"] == 0


async def test_http_response_max_bytes_content_length_and_streaming_enforced():
    from legisbr.core.http import ResponseTooLargeError

    for bad in (0, -1, True, False):
        with pytest.raises(ValueError, match="max_response_bytes"):
            HttpClient(max_response_bytes=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_bytes"):
            await HttpClient().request("https://example.org", max_bytes=bad)  # type: ignore[arg-type]

    # 1. Content-Length pre-check aborts immediately, calls close(), and does not retry.
    resp_cl = MagicMock(
        status=200,
        reason="OK",
        url="https://example.org/huge.bin",
        headers={"Content-Length": "5000"},
    )
    resp_cl.read = AsyncMock(side_effect=AssertionError("must not buffer body"))
    resp_cl.close = MagicMock()
    ctx_cl = MagicMock()
    ctx_cl.__aenter__ = AsyncMock(return_value=resp_cl)
    ctx_cl.__aexit__ = AsyncMock(return_value=False)
    sess_cl = MagicMock(closed=False)
    sess_cl.request.return_value = ctx_cl

    http_cl = HttpClient(rps=1000, max_retries=3, max_response_bytes=1024)
    http_cl._ensure_session = AsyncMock(return_value=sess_cl)
    with pytest.raises(ResponseTooLargeError, match="Content-Length 5000"):
        await http_cl.request("https://example.org/huge.bin")
    resp_cl.close.assert_called_once()
    assert http_cl.stats["requests"] == 1
    assert http_cl.stats["retries"] == 0

    # 2. Chunked streaming response (no Content-Length) aborts mid-stream before trailing chunks.
    yielded_chunks = 0

    class FakeStream:
        async def iter_chunked(self, size: int):
            nonlocal yielded_chunks
            for chunk in (b"a" * 600, b"b" * 600, b"c" * 600):
                yielded_chunks += 1
                yield chunk

    resp_stream = MagicMock(
        status=200,
        reason="OK",
        url="https://example.org/stream.bin",
        headers={},
        content=FakeStream(),
    )
    resp_stream.close = MagicMock()
    ctx_stream = MagicMock()
    ctx_stream.__aenter__ = AsyncMock(return_value=resp_stream)
    ctx_stream.__aexit__ = AsyncMock(return_value=False)
    sess_stream = MagicMock(closed=False)
    sess_stream.request.return_value = ctx_stream

    http_stream = HttpClient(rps=1000, max_retries=3, max_response_bytes=2000)
    http_stream._ensure_session = AsyncMock(return_value=sess_stream)
    # Per-call max_bytes=1000 tightens the client-wide 2000-byte limit.
    with pytest.raises(ResponseTooLargeError, match="exceeded limit of 1000"):
        await http_stream.request("https://example.org/stream.bin", max_bytes=1000)
    assert yielded_chunks == 2
    resp_stream.close.assert_called_once()
    assert http_stream.stats["requests"] == 1

    # 3. Client-wide limit cannot be bypassed by a larger per-request max_bytes.
    http_tight = HttpClient(rps=1000, max_retries=1, max_response_bytes=500)
    sess_ok = _session()
    sess_ok.request.return_value.__aenter__.return_value.read = AsyncMock(
        return_value=b"x" * 700
    )
    http_tight._ensure_session = AsyncMock(return_value=sess_ok)
    with pytest.raises(ResponseTooLargeError, match="500"):
        await http_tight.request("https://example.org/med.bin", max_bytes=10_000)

    # 4. Within limit succeeds cleanly via streaming.
    class SmallStream:
        async def iter_chunked(self, size: int):
            yield b"hello "
            yield b"world"

    resp_small = MagicMock(
        status=200,
        reason="OK",
        url="https://example.org/ok.txt",
        headers={},
        content=SmallStream(),
    )
    ctx_small = MagicMock()
    ctx_small.__aenter__ = AsyncMock(return_value=resp_small)
    ctx_small.__aexit__ = AsyncMock(return_value=False)
    sess_small = MagicMock(closed=False)
    sess_small.request.return_value = ctx_small

    http_small = HttpClient(rps=1000, max_response_bytes=100)
    http_small._ensure_session = AsyncMock(return_value=sess_small)
    ok_resp = await http_small.request("https://example.org/ok.txt")
    assert ok_resp.content == b"hello world"


async def test_proxy_service_caps_oversized_endpoint_and_redacts_username(
    monkeypatch, caplog
):
    import logging

    import legisbr.core.proxy as proxy_mod
    from legisbr.core.proxy import ProxyService, _safe_endpoint_error

    # Redacts username as well as password/path/query.
    endpoint = "https://secret_api_user:toppass@proxy.example.com/list/v1?k=999"
    redacted = _safe_endpoint_error(
        RuntimeError("auth failed for secret_api_user with toppass at /list/v1?k=999"),
        endpoint,
        "proxy.example.com",
    )
    assert "secret_api_user" not in redacted
    assert "toppass" not in redacted
    assert "/list/v1" not in redacted
    assert "k=999" not in redacted

    # Oversized chunked endpoint response aborts early and preserves previous pool.
    monkeypatch.setattr(proxy_mod, "_MAX_ENDPOINT_BYTES", 64)
    service = ProxyService({"endpoint": "https://proxy.example.com/list", "ttl": 60})
    service.proxies = ["http://keep:8080"]
    service._loaded = False

    yielded = 0

    class HugeProxyStream:
        async def iter_chunked(self, size: int):
            nonlocal yielded
            for chunk in (
                b"http://a:1\n" * 4,
                b"http://b:2\n" * 4,
                b"http://c:3\n" * 4,
            ):
                yielded += 1
                yield chunk

    resp = MagicMock(status=200, headers={}, charset="utf-8", content=HugeProxyStream())
    resp.close = MagicMock()
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=resp)
    ctx.__aexit__ = AsyncMock(return_value=False)
    fake_session = MagicMock(closed=False)
    fake_session.get.return_value = ctx
    fake_session.close = AsyncMock()
    service._session = fake_session

    with caplog.at_level(logging.ERROR, logger="legisbr.core.proxy"):
        got = await service.get_proxy()
    assert got == "http://keep:8080"
    assert service.proxies == ["http://keep:8080"]
    assert yielded == 2
    resp.close.assert_called_once()
    assert "exceeded limit" in caplog.text
    await service.cleanup()


def test_response_charset_rejects_non_text_codecs_and_maps_latin1_aliases():
    # Non-text Python codecs (hex, base64, rot_13) must be rejected so fallback runs.
    for bogus in ("hex", "base64", "rot_13", "zlib"):
        resp = Response(
            "https://example.org",
            200,
            {"Content-Type": f"text/html; charset={bogus}"},
            b"<p>art.\x96\x93test\x94</p>",
        )
        assert resp.charset == "cp1252"
        assert resp.text == "<p>art.–“test”</p>"

    # IANA/Python Latin-1 & ASCII aliases normalize via codecs.lookup().name -> cp1252.
    for alias in ("iso8859-1", "latin_1", "l1", "csisolatin1"):
        resp = Response(
            "https://example.org",
            200,
            {"Content-Type": f"text/html; charset={alias}"},
            b"<p>art.\x96\x93test\x94</p>",
        )
        assert resp.charset == "cp1252"
        assert resp.text == "<p>art.–“test”</p>"


def test_backoff_and_429_streak_exponent_never_overflow():
    from legisbr.core.http import _HostCooldown, _retry_backoff

    delay = _retry_backoff(2000)
    assert 30.0 <= delay <= 31.5

    http = HttpClient(rps=2.0)
    http._host_cooldowns["slow.test"] = _HostCooldown(
        streak=1024, last_triggered=0.0, base_rps=2.0
    )
    wait = http._record_429("slow.test", http.limiter, sent_at=1.0, retry_after=None)
    assert 0.0 < wait <= 60.0
    assert http._host_cooldowns["slow.test"].streak == 1025


async def test_proxied_origin_5xx_honors_retry_after_and_backoff_without_fast_failover(
    tmp_path, monkeypatch
):
    import legisbr.core.http as module

    monkeypatch.setattr(module.random, "uniform", lambda a, b: 0.5)
    service = _proxy_service(tmp_path, "http://a:1", "http://b:2")
    await service.get_proxy()

    http = HttpClient(rps=1000, max_retries=3, proxy_service=service)
    recorded_waits: list[float] = []
    orig_wait = HttpClient._retry_wait

    def spy_wait(self, state):
        delay = orig_wait(self, state)
        recorded_waits.append(delay)
        return 0.0

    monkeypatch.setattr(HttpClient, "_retry_wait", spy_wait)

    # 1. Proxied 503 with Retry-After: 15 must honor 15.0s (not 0.1s failover) and not suspend proxies.
    resp_503 = MagicMock(
        status=503,
        reason="Service Unavailable",
        url="https://origin.test/a",
        headers={"Retry-After": "15"},
    )
    resp_503.read = AsyncMock(return_value=b"")
    ctx_503 = MagicMock()
    ctx_503.__aenter__ = AsyncMock(return_value=resp_503)
    ctx_503.__aexit__ = AsyncMock(return_value=False)
    sess_503 = MagicMock()
    sess_503.request.return_value = ctx_503
    http._ensure_session = AsyncMock(return_value=sess_503)

    with pytest.raises(HttpError) as exc:
        await http.request("https://origin.test/a")
    assert exc.value.status == 503
    assert recorded_waits[:2] == pytest.approx([15.0, 15.0])
    assert all(w == pytest.approx(15.0) for w in recorded_waits)
    assert service._resting == {}

    # 2. Proxied 500 without Retry-After uses exponential backoff (1.5s, 2.5s), not 0.1s.
    recorded_waits.clear()
    http._ensure_session = AsyncMock(return_value=_session(status=500))
    with pytest.raises(HttpError) as exc2:
        await http.request("https://origin.test/b")
    assert exc2.value.status == 500
    assert recorded_waits[:2] == pytest.approx([1.5, 2.5])
    assert all(w >= 1.0 for w in recorded_waits)
    assert service._resting == {}


@pytest.mark.parametrize(
    ("bom", "encoding", "expected_charset"),
    [
        (b"\xff\xfe", "utf-16-le", "utf-16"),
        (b"\xfe\xff", "utf-16-be", "utf-16"),
        (b"\xff\xfe\x00\x00", "utf-32-le", "utf-32"),
        (b"\x00\x00\xfe\xff", "utf-32-be", "utf-32"),
    ],
    ids=["utf16-le", "utf16-be", "utf32-le", "utf32-be"],
)
def test_response_utf16_utf32_bom_strips_bom_for_text_json_and_soup(
    bom, encoding, expected_charset
):
    json_payload = bom + '{"texto": "Resolução"}'.encode(encoding)
    r_json = Response(
        "https://x.test/data",
        200,
        {"Content-Type": "application/json"},
        json_payload,
    )
    assert r_json.charset == expected_charset
    assert not r_json.text.startswith("\ufeff")
    assert r_json.json() == {"texto": "Resolução"}

    html_payload = bom + "<html><body><p>Resolução</p></body></html>".encode(encoding)
    r_html = Response(
        "https://x.test/page",
        200,
        {"Content-Type": "text/html"},
        html_payload,
    )
    assert r_html.charset == expected_charset
    assert not r_html.text.startswith("\ufeff")
    assert r_html.soup().find("p").get_text() == "Resolução"


def test_same_tick_429_wave_guard_prevents_double_escalation_and_premature_reset(
    monkeypatch,
):
    import legisbr.core.http as module

    # Works even when monotonic clock is at 0.0 (last_triggered defaults to -inf).
    clock = 0.0
    monkeypatch.setattr(module.time, "monotonic", lambda: clock)
    monkeypatch.setattr(module.random, "uniform", lambda a, b: 0.0)

    http = HttpClient(rps=10.0)
    limiter = http._direct_limiter("https://coarse.test/1")

    http._record_429("coarse.test", limiter, sent_at=0.0, retry_after=None)
    state = http._host_cooldowns["coarse.test"]
    assert state.streak == 1
    assert http._direct_limiter(
        "https://coarse.test/1"
    ).requests_per_second == pytest.approx(6.0)

    # Second concurrent 429 on the exact same monotonic tick must NOT escalate wave or cut RPS again.
    http._record_429("coarse.test", limiter, sent_at=0.0, retry_after=None)
    assert state.streak == 1
    assert http._direct_limiter(
        "https://coarse.test/1"
    ).requests_per_second == pytest.approx(6.0)

    # Same-tick 200 OK must NOT reset streak or count toward recovery.
    http._record_ok("coarse.test", limiter, sent_at=0.0)
    assert state.streak == 1
    assert state.ok_since_429 == 0

    # Later request sent strictly after last_triggered DOES reset streak.
    clock = 5.0
    http._record_ok("coarse.test", limiter, sent_at=5.0)
    assert state.streak == 0
    assert state.ok_since_429 == 1


async def test_proxy_service_partial_reload_failure_retains_endpoint_pool_and_retries_sooner(
    tmp_path, monkeypatch
):
    import legisbr.core.proxy as proxy_mod
    from legisbr.core.proxy import ProxyService

    clock = 1000.0
    monkeypatch.setattr(proxy_mod.time, "monotonic", lambda: clock)

    file_path = tmp_path / "proxies.txt"
    file_path.write_text("http://file1:8080\n", encoding="utf-8")
    service = ProxyService(
        {
            "file_path": str(file_path),
            "endpoint": "https://proxy.example.com/list",
            "ttl": 60,
        }
    )
    assert not hasattr(service, "_last_loaded")
    assert not hasattr(service, "verbose")

    endpoint_outcomes: list[tuple[int, str] | Exception] = [
        (200, "http://ep1:9000\n"),
        RuntimeError("transient timeout"),
        (200, "http://ep2:9001\n"),
    ]

    def fake_get(url, **kwargs):
        nxt = endpoint_outcomes.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        status, body = nxt
        resp = MagicMock(status=status)
        resp.text = AsyncMock(return_value=body)
        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=resp)
        ctx.__aexit__ = AsyncMock(return_value=False)
        return ctx

    fake_session = MagicMock(closed=False)
    fake_session.get.side_effect = fake_get
    fake_session.close = AsyncMock()
    service._session = fake_session

    # Initial load combines both sources.
    assert await service.get_proxy() == "http://file1:8080"
    assert service.proxies == ["http://file1:8080", "http://ep1:9000"]

    # On reload: file becomes empty while endpoint transiently fails -> cached endpoint pool survives!
    file_path.write_text("# comment only\n", encoding="utf-8")
    clock += 61.0
    assert await service.get_proxy() == "http://ep1:9000"
    assert service.proxies == ["http://ep1:9000"]

    # Retries after 10s backoff (not 60s full TTL) and picks up refreshed endpoint pool.
    clock += 11.0
    assert await service.get_proxy() == "http://ep2:9001"
    assert service.proxies == ["http://ep2:9001"]
    await service.cleanup()
