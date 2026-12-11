"""Write the proxies that can reach Paraná: one per exit IP, fastest first.

    uv run scripts/check_proxies.py proxies.txt proxies.parana.txt --count 20

Free proxy lists are mostly dead (~12% alive) and churn within minutes. The scraper
re-reads PROXY_FILE_PATH every 60 s, so re-running this during a run refreshes the
pool. Prints counts only, never proxy addresses.
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import math
import os
import ssl
import sys
import time
from pathlib import Path

import aiohttp
from aiohttp_socks import ProxyConnector

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from legisbr.core.http import HttpClient  # noqa: E402  (needs the src root on the path)
from legisbr.core.proxy import _parse_proxy_list  # noqa: E402

ECHO_URL = "https://api.ipify.org"
SITE_URL = "https://www.legislacao.pr.gov.br/legislacao/pesquisarAto.do?action=exibir&codAto=342000"
BLOCKED = b"Acesso temporariamente bloqueado"
DEFAULT_SITE_TIMEOUT = 20.0
DEFAULT_SITE_CONCURRENCY = 16
_HEADERS: dict[str, str] | None = None
_SSL_CONTEXT: ssl.SSLContext | None = None


def _headers() -> dict[str, str]:
    global _HEADERS
    if _HEADERS is None:
        _HEADERS = HttpClient().headers
    return _HEADERS


def _ssl_context() -> ssl.SSLContext:
    global _SSL_CONTEXT
    if _SSL_CONTEXT is None:
        # Always verify TLS: an untrusted proxy must not be able to alter what it relays.
        _SSL_CONTEXT = ssl.create_default_context()
    return _SSL_CONTEXT


def _parse_ip(raw: bytes) -> str | None:
    text = raw.decode("utf-8", errors="strict").strip()
    try:
        return str(ipaddress.ip_address(text))
    except ValueError:
        return None


async def _get(proxy: str | None, url: str, timeout: float) -> tuple[bytes, float]:
    ctx = _ssl_context()
    connector = (
        ProxyConnector.from_url(proxy, ssl=ctx)
        if proxy
        else aiohttp.TCPConnector(ssl=ctx)
    )
    start = time.monotonic()
    async with aiohttp.ClientSession(
        connector=connector, headers=_headers()
    ) as session:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=timeout)) as r:
            r.raise_for_status()
            return await r.read(), time.monotonic() - start


async def _exit_ip(proxy: str, sem: asyncio.Semaphore) -> tuple[str, str | None, float]:
    async with sem:
        try:
            body, seconds = await _get(proxy, ECHO_URL, 15)
            return proxy, _parse_ip(body), seconds
        except Exception:
            return proxy, None, 0.0


async def _probe_site(
    proxy: str, timeout: float = DEFAULT_SITE_TIMEOUT
) -> tuple[bool, float]:
    try:
        body, seconds = await asyncio.wait_for(
            _get(proxy, SITE_URL, timeout), timeout=timeout
        )
    except Exception:
        return False, 0.0
    return (b"Paran" in body and BLOCKED not in body), seconds


async def _reaches_site(proxy: str, timeout: float = DEFAULT_SITE_TIMEOUT) -> bool:
    ok, _ = await _probe_site(proxy, timeout)
    return ok


async def _collect_working(
    pool: list[str],
    *,
    count: int,
    timeout: float = DEFAULT_SITE_TIMEOUT,
    concurrency: int = DEFAULT_SITE_CONCURRENCY,
) -> list[str]:
    """Stream site probes with bounded concurrency, stopping as soon as *count* succeed."""
    if count <= 0 or not pool:
        return []
    limit = max(1, concurrency)
    sem = asyncio.Semaphore(limit)
    pool_iter = enumerate(pool)
    in_flight: set[asyncio.Task[tuple[int, str, bool, float]]] = set()
    working: list[tuple[float, int, str]] = []

    async def _run_probe(idx: int, proxy: str) -> tuple[int, str, bool, float]:
        async with sem:
            ok, seconds = await _probe_site(proxy, timeout)
            return idx, proxy, ok, seconds

    def _fill_slots() -> None:
        while len(in_flight) < limit:
            nxt = next(pool_iter, None)
            if nxt is None:
                break
            idx, proxy = nxt
            in_flight.add(asyncio.create_task(_run_probe(idx, proxy)))

    try:
        _fill_slots()
        while in_flight and len(working) < count:
            done, pending = await asyncio.wait(
                in_flight, return_when=asyncio.FIRST_COMPLETED
            )
            in_flight = pending
            completed = [task.result() for task in done]
            completed.sort(key=lambda row: (row[3], row[0]))
            for idx, proxy, ok, seconds in completed:
                if ok and len(working) < count:
                    working.append((seconds, idx, proxy))
            if len(working) < count:
                _fill_slots()
    finally:
        for task in in_flight:
            task.cancel()
        if in_flight:
            await asyncio.gather(*in_flight, return_exceptions=True)

    working.sort(key=lambda row: (row[0], row[1]))
    return [proxy for _, _, proxy in working]


def candidates(alive: list[tuple[str, str | None, float]], own_ip: str) -> list[str]:
    """Live proxies, one per exit IP other than ours, fastest first."""
    seen = {own_ip}
    picked = []
    for proxy, ip, _ in sorted(alive, key=lambda row: row[2]):
        if ip and ip not in seen:
            seen.add(ip)
            picked.append(proxy)
    return picked


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_SITE_TIMEOUT,
        help="Per-proxy timeout in seconds for the Paraná site probe (default: 20.0)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_SITE_CONCURRENCY,
        help="Max concurrent Paraná site probes (default: 16)",
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Allow overwriting an existing non-empty output file when 0 proxies reach the site",
    )
    args = parser.parse_args(argv)
    if args.count <= 0:
        parser.error("--count must be a positive integer")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive finite number")
    if args.concurrency <= 0:
        parser.error("--concurrency must be a positive integer")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    proxies = _parse_proxy_list(args.source.read_text(encoding="utf-8"))
    own_body, _ = await _get(None, ECHO_URL, 30)
    own_ip = _parse_ip(own_body)
    if own_ip is None:
        raise ValueError("IP echo endpoint returned a non-IP response")
    sem = asyncio.Semaphore(400)
    alive = await asyncio.gather(*(_exit_ip(p, sem) for p in proxies))
    pool = candidates(alive, own_ip)
    print(f"{len(proxies)} proxies, {len(pool)} alive with distinct exit IPs")

    # Stream site probes through a bounded concurrency pool and cancel pending
    # probes as soon as enough working proxies have been collected.
    working = await _collect_working(
        pool,
        count=args.count,
        timeout=args.timeout,
        concurrency=args.concurrency,
    )
    if not working and not args.allow_empty:
        if args.out.is_file() and args.out.stat().st_size > 0:
            print(
                f"0 proxies reached the site; refusing to overwrite non-empty {args.out} "
                "(pass --allow-empty to override)",
                file=sys.stderr,
            )
            return 1
    tmp = args.out.with_name(args.out.name + ".tmp")
    tmp.write_text("".join(f"{p}\n" for p in working), encoding="utf-8")
    os.replace(tmp, args.out)
    print(f"{len(working)} reach the site; wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
