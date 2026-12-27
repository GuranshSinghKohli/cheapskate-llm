"""Shared fixtures. Servers run on real local ports, because in-process test clients
can hide streaming and disconnect bugs."""

import socket
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import httpx
import openai
import pytest
import uvicorn
from fastapi import FastAPI
from pydantic import HttpUrl, SecretStr

from cheapskate.app import create_app as create_gateway
from cheapskate.auth import generate_key, hash_key
from cheapskate.config import CircuitBreakerSettings, Retries, Settings, Tenant, Timeouts
from cheapskate.pricing import ModelPrice, PriceList
from cheapskate.request_log import RecordStore, RequestRecord
from mock_provider.app import create_app as create_mock

FAST_RETRIES = Retries(max_retries=2, base_delay_seconds=0.01, max_delay_seconds=0.05)
OPENROUTER_KEY = "sk-or-fake-key-for-tests"
PRICES = PriceList(
    version="test", models={"test/model": ModelPrice(input=Decimal(1), output=Decimal(2))}
)
# Tests share a gateway, so failures in one test must not pause calls in the next.
BREAKER_OFF = CircuitBreakerSettings(failure_threshold=1_000_000)


def wait_until(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError("condition was not met in time")
        time.sleep(0.01)


@contextmanager
def run_server(app: FastAPI) -> Iterator[str]:
    """Run an app in a background thread on a free port and yield its URL."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        config = uvicorn.Config(app, log_level="critical", timeout_graceful_shutdown=1)
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            wait_until(lambda: server.started)
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            thread.join(timeout=5)


class MockProvider:
    """Controls a running mock provider from a test."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.base_url = f"{url}/v1"

    def script(
        self, *next_behaviors: dict[str, Any], default: dict[str, Any] | None = None
    ) -> None:
        body = {"default": default or {}, "next": list(next_behaviors)}
        httpx.put(f"{self.url}/mock/script", json=body).raise_for_status()

    def requests(self) -> list[dict[str, Any]]:
        received: list[dict[str, Any]] = httpx.get(f"{self.url}/mock/requests").json()
        return received


@pytest.fixture(scope="session")
def mock_server_url() -> Iterator[str]:
    with run_server(create_mock()) as url:
        yield url


@pytest.fixture
def mock_provider(mock_server_url: str) -> MockProvider:
    provider = MockProvider(mock_server_url)
    provider.script()  # Reset anything the previous test left behind.
    return provider


class MemoryStore:
    """Stands in for PostgreSQL in tests that aren't about the database."""

    def __init__(self) -> None:
        self.records: list[RequestRecord] = []

    async def write(self, records: Sequence[RequestRecord]) -> None:
        self.records.extend(records)

    async def close(self) -> None:
        pass


class GatewayServer:
    """A running gateway, plus keys for two tenants, "demo" and "other"."""

    def __init__(self, url: str, key: str, other_key: str) -> None:
        self.url = url
        self.base_url = f"{url}/v1"
        self.key = key
        self.other_key = other_key

    def sdk(self) -> openai.OpenAI:
        return openai.OpenAI(base_url=self.base_url, api_key=self.key, max_retries=0)

    def post(
        self, body: bytes, key: str | None = None, sample: str | None = None
    ) -> httpx.Response:
        headers = {"Authorization": f"Bearer {key or self.key}"}
        if sample is not None:
            headers["X-Cheapskate-Sample"] = sample
        return httpx.post(
            f"{self.base_url}/chat/completions",
            content=body,
            headers=headers,
        )


@contextmanager
def run_gateway(
    upstream_url: str,
    timeouts: Timeouts = Timeouts(),  # noqa: B008 - settings can't be modified
    retries: Retries = FAST_RETRIES,
    circuit_breaker: CircuitBreakerSettings = BREAKER_OFF,
    fallback_model: str | None = None,
    store: RecordStore | None = None,
    live_cap: str | None = None,
    recordings: Literal["record", "replay"] | None = None,
    recordings_folder: Path = Path("/nonexistent"),
) -> Iterator[GatewayServer]:
    """With `live_cap`, the gateway believes that the mock is OpenRouter."""
    key, other_key = generate_key(), generate_key()
    settings = Settings(
        upstream="openrouter" if live_cap else "mock",
        mock_url=HttpUrl(upstream_url),
        run_spend_cap_usd=Decimal(live_cap or 0),
        recordings=recordings,
        timeouts=timeouts,
        retries=retries,
        circuit_breaker=circuit_breaker,
        fallback_model=fallback_model,
        tenants={
            "demo": Tenant(key_hashes=[hash_key(key)]),
            "other": Tenant(key_hashes=[hash_key(other_key)]),
        },
    )
    app = create_gateway(
        settings,
        PRICES,
        store or MemoryStore(),
        SecretStr(OPENROUTER_KEY),
        upstream_url,
        recordings_folder,
    )
    with run_server(app) as url:
        yield GatewayServer(url, key, other_key)


@pytest.fixture(scope="session")
def gateway(mock_server_url: str) -> Iterator[GatewayServer]:
    with run_gateway(f"{mock_server_url}/v1") as server:
        yield server
