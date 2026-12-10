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


async def _reaches_site(proxy: str) -> bool:
    try:
        body, _ = await _get(proxy, SITE_URL, 60)
    except Exception:
        return False
    return b"Paran" in body and BLOCKED not in body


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
        "--allow-empty",
        action="store_true",
        help="Allow overwriting an existing non-empty output file when 0 proxies reach the site",
    )
    args = parser.parse_args(argv)
    if args.count <= 0:
        parser.error("--count must be a positive integer")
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

    # One page per proxy, a few at a time, until enough reach the site.
    working: list[str] = []
    for i in range(0, len(pool), 8):
        if len(working) >= args.count:
            break
        batch = pool[i : i + 8]
        ok = await asyncio.gather(*(_reaches_site(p) for p in batch))
        working += [p for p, good in zip(batch, ok, strict=True) if good]
    working = working[: args.count]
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
