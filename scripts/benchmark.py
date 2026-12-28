"""Measures how much time the gateway adds to a request.

Run it with: uv run python -m scripts.benchmark

It starts its own mock and gateway, each in a separate process, with request logging to
PostgreSQL turned on. Each measurement is a pair: the same request sent straight to the mock
and through the gateway, one after the other. The overhead is the difference within a pair.
"""

import argparse
import asyncio
import os
import socket
import statistics
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx
from fastapi import FastAPI
from sqlalchemy import delete

from cheapskate.app import PRICES_PATH, create_app
from cheapskate.auth import generate_key, hash_key
from cheapskate.config import Settings
from cheapskate.db import DatabaseStore, create_engine, database_url, requests
from cheapskate.pricing import load_prices

TENANT = "benchmark"
TARGET_P99_MS = 5
WARM_UP_PAIRS = 100
PROMPT = "Explain how a gateway works. " * 70  # About 2 KB.


@dataclass(frozen=True)
class Scenario:
    name: str
    pairs: int
    stream: bool = False
    workers: int = 1
    provider_delay_ms: int = 0
    burst: bool = False  # Send all workers' requests at the same instant.


@dataclass(frozen=True)
class Pair:
    direct_ms: float
    gateway_ms: float


def gateway_app() -> FastAPI:
    """Runs in the gateway process."""
    settings = Settings.model_validate(
        {
            "mock_url": os.environ["BENCHMARK_MOCK_URL"],
            "tenants": {TENANT: {"key_hashes": [os.environ["BENCHMARK_KEY_HASH"]]}},
        }
    )
    return create_app(
        settings, load_prices(PRICES_PATH), DatabaseStore(create_engine(database_url()))
    )


@contextmanager
def run_process(app: str, *options: str, env: dict[str, str] | None = None) -> Iterator[str]:
    """Run a server in its own process, as in real use, and yield its URL."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [sys.executable, "-m", "uvicorn", app, *options]
    command += ["--port", str(port), "--log-level", "warning"]
    process = subprocess.Popen(command, env={**os.environ, **(env or {})})  # noqa: S603
    try:
        wait_until_ready(url, process)
        yield url
    finally:
        process.terminate()
        process.wait(timeout=15)


def wait_until_ready(url: str, process: subprocess.Popen[bytes]) -> None:
    for _ in range(150):
        if process.poll() is not None:
            break
        try:
            httpx.get(url)
            return
        except httpx.TransportError:
            time.sleep(0.1)
    raise RuntimeError("A server did not start")


async def time_call(client: httpx.AsyncClient, body: dict[str, object]) -> float:
    """Milliseconds until the full answer, or until the first data of a stream."""
    start = time.perf_counter()
    async with client.stream("POST", "/chat/completions", json=body) as response:
        response.raise_for_status()
        chunks = response.aiter_bytes()
        await anext(chunks)
        first_ms = (time.perf_counter() - start) * 1000
        async for _ in chunks:
            pass
    return first_ms if body["stream"] else (time.perf_counter() - start) * 1000


async def run_scenario(scenario: Scenario, mock_url: str, gateway_url: str, key: str) -> list[Pair]:
    body: dict[str, object] = {
        "model": "meta/muse-glimmer-1.5",
        "messages": [{"role": "user", "content": PROMPT}],
        "stream": scenario.stream,
    }
    auth = {"Authorization": f"Bearer {key}"}
    async with (
        httpx.AsyncClient(base_url=f"{mock_url}/v1", trust_env=False) as direct,
        httpx.AsyncClient(base_url=f"{gateway_url}/v1", headers=auth, trust_env=False) as gateway,
    ):
        script = {"default": {"delay_ms": scenario.provider_delay_ms}}
        (await direct.put(f"{mock_url}/mock/script", json=script)).raise_for_status()

        barrier = asyncio.Barrier(scenario.workers)

        async def call(client: httpx.AsyncClient) -> float:
            if scenario.burst:
                await barrier.wait()  # Until every worker is ready.
            return await time_call(client, body)

        async def worker(index: int, pairs: int) -> list[Pair]:
            if not scenario.burst:
                # Spread the workers out, or they would all start with one big burst.
                pair_seconds = 2 * scenario.provider_delay_ms / 1000
                await asyncio.sleep(pair_seconds * index / scenario.workers)
            results = []
            for number in range(pairs):
                # Take turns going first, so neither side always gets the warmer caches.
                if number % 2:
                    direct_ms = await call(direct)
                    gateway_ms = await call(gateway)
                else:
                    gateway_ms = await call(gateway)
                    direct_ms = await call(direct)
                results.append(Pair(direct_ms, gateway_ms))
            return results

        async def run(pairs: int) -> list[Pair]:
            each = pairs // scenario.workers
            groups = await asyncio.gather(*(worker(i, each) for i in range(scenario.workers)))
            return [pair for group in groups for pair in group]

        await run(WARM_UP_PAIRS)  # Opens the connections. Not counted.
        return await run(scenario.pairs)


def percentiles(values: list[float]) -> tuple[float, float, float]:
    """p50, p95 and p99."""
    cuts = statistics.quantiles(values, n=100, method="inclusive")
    return cuts[49], cuts[94], cuts[98]


def report(scenario: Scenario, pairs: list[Pair]) -> str:
    rows = {
        "Direct to the mock": [pair.direct_ms for pair in pairs],
        "Through the gateway": [pair.gateway_ms for pair in pairs],
        "**Overhead**": [pair.gateway_ms - pair.direct_ms for pair in pairs],
    }
    lines = [f"\n{scenario.name} ({len(pairs)} pairs)\n", "| ms | p50 | p95 | p99 |"]
    lines.append("| --- | --- | --- | --- |")
    for name, values in rows.items():
        lines.append(f"| {name} | " + " | ".join(f"{v:.2f}" for v in percentiles(values)) + " |")
    p99 = percentiles(rows["**Overhead**"])[2]
    verdict = "met" if p99 < TARGET_P99_MS else "MISSED"
    lines.append(f"\nTarget of p99 under {TARGET_P99_MS} ms: {verdict}")
    return "\n".join(lines)


async def delete_benchmark_rows() -> int:
    """Remove our rows from the request log and say how many there were."""
    engine = create_engine(database_url())
    try:
        async with engine.begin() as connection:
            result = await connection.execute(delete(requests).where(requests.c.tenant == TENANT))
            return result.rowcount
    finally:
        await engine.dispose()


def main(pairs: int) -> None:
    scenarios = [
        Scenario("One request at a time", pairs),
        Scenario("Streaming, time to first data", pairs, stream=True),
        Scenario("20 users, provider takes 200 ms", pairs, workers=20, provider_delay_ms=200),
        Scenario("Burst: 20 at the same instant", pairs, workers=20, burst=True),
    ]
    asyncio.run(delete_benchmark_rows())  # Leftovers, if an earlier run was interrupted.
    key = generate_key()
    sent = 0
    with run_process("mock_provider.app:app") as mock_url:
        env = {"BENCHMARK_MOCK_URL": f"{mock_url}/v1", "BENCHMARK_KEY_HASH": hash_key(key)}
        with run_process("scripts.benchmark:gateway_app", "--factory", env=env) as gateway_url:
            for scenario in scenarios:
                results = asyncio.run(run_scenario(scenario, mock_url, gateway_url, key))
                sent += WARM_UP_PAIRS + len(results)
                print(report(scenario, results), flush=True)
    # Proves that logging was really on while we measured.
    print(f"\nRequests logged to PostgreSQL: {asyncio.run(delete_benchmark_rows())} of {sent}")


if __name__ == "__main__":
    if not Path(PRICES_PATH).exists():
        sys.exit("Run this from the project folder.")
    parser = argparse.ArgumentParser(description="Measure the gateway's overhead.")
    parser.add_argument("--pairs", type=int, default=2000, help="per scenario, at least 100")
    main(max(100, parser.parse_args().pairs))
