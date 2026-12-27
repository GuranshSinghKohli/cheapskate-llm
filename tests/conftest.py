"""Shared fixtures. Servers run on real local ports, because in-process test clients
can hide streaming and disconnect bugs."""

import socket
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi import FastAPI

from mock_provider.app import create_app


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
    with run_server(create_app()) as url:
        yield url


@pytest.fixture
def mock_provider(mock_server_url: str) -> MockProvider:
    provider = MockProvider(mock_server_url)
    provider.script()  # Reset anything the previous test left behind.
    return provider
