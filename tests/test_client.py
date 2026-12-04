"""Unit tests for AsyncClient / Client runtime worker capping and configuration."""

from __future__ import annotations

from legisbr.client import AsyncClient, Client
from legisbr.registry import get_spec


async def test_async_client_caps_direct_ip_workers_for_needs_proxy_specs():
    pr = get_spec("pr")  # needs_proxy=True, rps=0.3, workers=64
    sp = get_spec("sp")  # needs_proxy=False

    # Without proxy config, PR direct-IP workers cap to min(workers, 16) = 16.
    async with AsyncClient() as client:
        assert client._effective_workers(pr) == 16
        assert client._build_scraper(pr, years=range(2025, 2026)).workers == 16
        assert client._effective_workers(sp) == sp.workers

    # Smaller explicit workers count is respected (not raised).
    async with AsyncClient(workers=1) as client:
        assert client._effective_workers(pr) == 1

    # With proxy_file or proxy_endpoint configured, full spec workers (64) apply.
    async with AsyncClient(proxy_file="proxies.txt") as client:
        assert client._effective_workers(pr) == pr.workers
    async with AsyncClient(proxy_endpoint="https://proxies.example.org/list") as client:
        assert client._effective_workers(pr) == pr.workers


def test_sync_client_forwards_direct_ip_worker_cap():
    pr = get_spec("pr")
    with Client() as client:
        assert client._async_client._effective_workers(pr) == 16
    with Client(proxy_file="proxies.txt") as client:
        assert client._async_client._effective_workers(pr) == pr.workers
