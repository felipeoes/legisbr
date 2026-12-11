from __future__ import annotations
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "check_proxies", Path(__file__).parents[1] / "scripts" / "check_proxies.py"
)
check_proxies = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_proxies)


def test_candidates_keep_one_proxy_per_exit_ip_fastest_first():
    """Paraná limits each IP: two proxies behind one exit IP would share a budget."""
    alive = [
        ("http://a:1", "1.1.1.1", 5.0),
        ("http://b:2", "2.2.2.2", 1.0),
        ("http://c:3", "1.1.1.1", 2.0),
        ("http://d:4", "9.9.9.9", 0.5),  # exits through our own IP: no new budget
        ("http://e:5", None, 0.1),  # dead
    ]
    assert check_proxies.candidates(alive, own_ip="9.9.9.9") == [
        "http://b:2",
        "http://c:3",
    ]


async def test_check_proxies_atomic_write_and_hoisted_headers(tmp_path, monkeypatch):
    import sys
    from unittest.mock import AsyncMock, MagicMock

    source = tmp_path / "proxies.txt"
    source.write_text("http://a:1\nhttp://b:2\n", encoding="utf-8")
    out = tmp_path / "proxies.out.txt"

    # Verify _get reuses hoisted headers instead of instantiating HttpClient per call.
    init_calls = 0

    class SpyHttpClient:
        def __init__(self) -> None:
            nonlocal init_calls
            init_calls += 1
            self.headers = {"User-Agent": "spy-ua"}

    monkeypatch.setattr(check_proxies, "HttpClient", SpyHttpClient)
    if hasattr(check_proxies, "_HEADERS"):
        monkeypatch.setattr(check_proxies, "_HEADERS", None)

    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.read = AsyncMock(return_value=b"1.2.3.4")
    resp_ctx = MagicMock()
    resp_ctx.__aenter__ = AsyncMock(return_value=resp)
    resp_ctx.__aexit__ = AsyncMock(return_value=False)

    sess = MagicMock()
    sess.get = MagicMock(return_value=resp_ctx)
    sess_ctx = MagicMock()
    sess_ctx.__aenter__ = AsyncMock(return_value=sess)
    sess_ctx.__aexit__ = AsyncMock(return_value=False)

    monkeypatch.setattr(
        check_proxies.aiohttp, "ClientSession", MagicMock(return_value=sess_ctx)
    )
    monkeypatch.setattr(check_proxies.aiohttp, "TCPConnector", MagicMock())

    await check_proxies._get(None, check_proxies.ECHO_URL, 5)
    await check_proxies._get(None, check_proxies.ECHO_URL, 5)
    assert init_calls == 1

    # Verify main() writes atomically via .tmp + os.replace.
    replace_calls: list[tuple[Path, Path]] = []
    real_replace = check_proxies.os.replace if hasattr(check_proxies, "os") else None
    import os as _os

    def spy_replace(src, dst):
        replace_calls.append((Path(src), Path(dst)))
        (real_replace or _os.replace)(src, dst)

    monkeypatch.setattr(_os, "replace", spy_replace)
    monkeypatch.setattr(
        check_proxies,
        "_get",
        AsyncMock(
            side_effect=[
                (b"9.9.9.9", 0.1),  # own_ip
                (b"1.1.1.1", 0.2),  # a:1
                (b"2.2.2.2", 0.3),  # b:2
                (b"Paran ok", 0.2),  # reaches a:1
                (b"Paran ok", 0.3),  # reaches b:2
            ]
        ),
    )
    monkeypatch.setattr(sys, "argv", ["check_proxies.py", str(source), str(out)])
    rc = await check_proxies.main()

    assert rc == 0
    assert out.read_text(encoding="utf-8") == "http://a:1\nhttp://b:2\n"
    assert not out.with_name(out.name + ".tmp").exists()
    assert replace_calls == [(out.with_name(out.name + ".tmp"), out)]


async def test_check_proxies_skips_comments_validates_ips_and_creates_parent_dir(
    tmp_path, monkeypatch
):
    from unittest.mock import AsyncMock

    source = tmp_path / "proxies.txt"
    source.write_text(
        "# comment line\n\n  # indented comment\nhttp://a:1\ninvalid line with spaces\nhttp://b:2\n",
        encoding="utf-8",
    )
    out = tmp_path / "nested" / "dir" / "proxies.out.txt"

    async def fake_get(proxy, url, timeout):
        del timeout
        if proxy is None:
            return b"9.9.9.9\n", 0.05
        if url == check_proxies.ECHO_URL:
            if proxy == "http://a:1":
                return b"<html>Error 200</html>", 0.1
            return b"2.2.2.2", 0.2
        return b"Paran ok", 0.2

    monkeypatch.setattr(check_proxies, "_get", AsyncMock(side_effect=fake_get))
    rc = await check_proxies.main([str(source), str(out), "--count", "5"])

    assert rc == 0
    assert out.read_text(encoding="utf-8") == "http://b:2\n"


async def test_check_proxies_refuses_to_overwrite_non_empty_output_on_zero_hits(
    tmp_path, monkeypatch
):
    from unittest.mock import AsyncMock

    source = tmp_path / "proxies.txt"
    source.write_text("http://a:1\n", encoding="utf-8")
    out = tmp_path / "proxies.out.txt"
    out.write_text("http://existing:8080\n", encoding="utf-8")

    async def fake_get(proxy, url, timeout):
        del timeout
        if proxy is None:
            return b"9.9.9.9", 0.05
        if url == check_proxies.ECHO_URL:
            return b"1.1.1.1", 0.1
        return check_proxies.BLOCKED, 0.2

    monkeypatch.setattr(check_proxies, "_get", AsyncMock(side_effect=fake_get))

    # Default: refuse to wipe existing working pool and return exit code 1.
    rc = await check_proxies.main([str(source), str(out)])
    assert rc == 1
    assert out.read_text(encoding="utf-8") == "http://existing:8080\n"

    # Explicit --allow-empty permits overwriting with empty output.
    rc_allow = await check_proxies.main([str(source), str(out), "--allow-empty"])
    assert rc_allow == 0
    assert out.read_text(encoding="utf-8") == ""


async def test_check_proxies_rejects_non_positive_count_and_non_ip_own_ip(
    tmp_path, monkeypatch
):
    from unittest.mock import AsyncMock

    import pytest

    source = tmp_path / "proxies.txt"
    source.write_text("http://a:1\n", encoding="utf-8")
    out = tmp_path / "proxies.out.txt"

    with pytest.raises(SystemExit) as exc_info:
        await check_proxies.main([str(source), str(out), "--count", "0"])
    assert exc_info.value.code == 2

    with pytest.raises(SystemExit) as exc_info_neg:
        await check_proxies.main([str(source), str(out), "--count", "-1"])
    assert exc_info_neg.value.code == 2

    monkeypatch.setattr(
        check_proxies, "_get", AsyncMock(return_value=(b"not-an-ip", 0.1))
    )
    with pytest.raises(ValueError, match="non-IP"):
        await check_proxies.main([str(source), str(out)])


async def test_check_proxies_phase2_streams_and_cancels_hung_probes(
    tmp_path, monkeypatch
):
    import asyncio
    from unittest.mock import AsyncMock

    proxies = [f"http://p{i}:8080" for i in range(10)]
    source = tmp_path / "proxies.txt"
    source.write_text("\n".join(proxies) + "\n", encoding="utf-8")
    out = tmp_path / "proxies.out.txt"

    hung_started = asyncio.Event()
    hung_cancelled = asyncio.Event()
    site_probed: list[str] = []
    seen_timeouts: list[float] = []

    async def fake_get(proxy, url, timeout):
        if proxy is None:
            return b"9.9.9.9", 0.01
        if url == check_proxies.ECHO_URL:
            idx = int(proxy.split("http://p")[1].split(":")[0])
            return f"10.0.0.{idx + 1}".encode(), 0.01 * (idx + 1)
        site_probed.append(proxy)
        seen_timeouts.append(timeout)
        if proxy == "http://p0:8080":
            hung_started.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                hung_cancelled.set()
                raise
        if proxy in {"http://p1:8080", "http://p2:8080"}:
            await hung_started.wait()
            elapsed = 0.3 if proxy == "http://p1:8080" else 0.1
            return b"Paran ok", elapsed
        await asyncio.sleep(60)
        return b"Paran ok", 5.0

    monkeypatch.setattr(check_proxies, "_get", AsyncMock(side_effect=fake_get))
    rc = await asyncio.wait_for(
        check_proxies.main(
            [str(source), str(out), "--count", "2", "--concurrency", "4"]
        ),
        timeout=2.0,
    )

    assert rc == 0
    assert hung_cancelled.is_set()
    # Fastest Phase 2 response first (p2: 0.1s < p1: 0.3s).
    assert out.read_text(encoding="utf-8") == "http://p2:8080\nhttp://p1:8080\n"
    # Bounded window of 4 should not have started probes past the initial 4 slots.
    assert len(site_probed) == 4
    assert all(t == check_proxies.DEFAULT_SITE_TIMEOUT for t in seen_timeouts)


async def test_check_proxies_phase2_bounds_concurrency_and_custom_timeout(
    tmp_path, monkeypatch
):
    import asyncio
    from unittest.mock import AsyncMock

    import pytest

    proxies = [f"http://p{i}:8080" for i in range(8)]
    source = tmp_path / "proxies.txt"
    source.write_text("\n".join(proxies) + "\n", encoding="utf-8")
    out = tmp_path / "proxies.out.txt"

    active = 0
    max_active = 0
    site_timeouts: list[float] = []

    async def fake_get(proxy, url, timeout):
        nonlocal active, max_active
        if proxy is None:
            return b"9.9.9.9", 0.01
        if url == check_proxies.ECHO_URL:
            idx = int(proxy.split("http://p")[1].split(":")[0])
            return f"10.0.1.{idx + 1}".encode(), 0.01 * (idx + 1)
        site_timeouts.append(timeout)
        active += 1
        max_active = max(max_active, active)
        try:
            await asyncio.sleep(0.01)
            return b"Paran ok", 0.05
        finally:
            active -= 1

    monkeypatch.setattr(check_proxies, "_get", AsyncMock(side_effect=fake_get))
    rc = await check_proxies.main(
        [
            str(source),
            str(out),
            "--count",
            "8",
            "--concurrency",
            "3",
            "--timeout",
            "7.5",
        ]
    )

    assert rc == 0
    assert max_active == 3
    assert site_timeouts == [7.5] * 8
    assert out.read_text(encoding="utf-8").splitlines() == proxies

    for bad_args in (
        ["--timeout", "0"],
        ["--timeout", "-1"],
        ["--timeout", "nan"],
        ["--timeout", "inf"],
        ["--concurrency", "0"],
        ["--concurrency", "-2"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            await check_proxies.main([str(source), str(out), *bad_args])
        assert exc_info.value.code == 2
