"""What gets recorded for each request, using an in-memory store."""

import asyncio
import logging
import time
from collections.abc import Iterator, Sequence
from decimal import Decimal
from typing import Any

import httpx
import pytest

from cheapskate import request_log
from cheapskate.config import Timeouts
from cheapskate.request_log import RequestLog, RequestRecord, clean_name
from tests.conftest import (
    GatewayServer,
    MemoryStore,
    MockProvider,
    run_gateway,
    wait_until,
)

BODY = b'{"model": "test/model", "messages": []}'
STREAM_BODY = b'{"model": "test/model", "messages": [], "stream": true}'
both_kinds = pytest.mark.parametrize("body", [BODY, STREAM_BODY], ids=["normal", "stream"])


@pytest.fixture
def store() -> MemoryStore:
    return MemoryStore()


@pytest.fixture
def logged_gateway(
    mock_server_url: str, mock_provider: MockProvider, store: MemoryStore
) -> Iterator[GatewayServer]:
    timeouts = Timeouts(idle_seconds=0.5, total_seconds=1.5)
    with run_gateway(f"{mock_server_url}/v1", timeouts=timeouts, store=store) as server:
        yield server


def only_record(store: MemoryStore) -> RequestRecord:
    wait_until(lambda: len(store.records) > 0)
    time.sleep(0.05)  # Would reveal a second record for the same request.
    [record] = store.records
    return record


@both_kinds
def test_records_a_successful_request(
    logged_gateway: GatewayServer, mock_provider: MockProvider, store: MemoryStore, body: bytes
) -> None:
    mock_provider.script({"prompt_tokens": 100, "completion_tokens": 20, "delay_ms": 50})

    logged_gateway.post(body)

    record = only_record(store)
    assert record.tenant == "demo"
    assert record.model_requested == record.model_used == "test/model"
    assert record.upstream == "mock"
    assert (record.tokens_in, record.tokens_out, record.cached_tokens) == (100, 20, 0)
    assert record.cost_usd == Decimal("0.00014")  # (100 x $1 + 20 x $2) per million
    assert 50 <= record.latency_ms < 1000
    assert record.strategies == []
    assert record.status == "ok"


@both_kinds
def test_provider_reported_cost_is_used(
    logged_gateway: GatewayServer, mock_provider: MockProvider, store: MemoryStore, body: bytes
) -> None:
    mock_provider.script({"reported_cost": 0.0042})

    logged_gateway.post(body)

    assert only_record(store).cost_usd == Decimal("0.0042")


@pytest.mark.parametrize(
    ("behavior", "body", "status", "cost"),
    [
        ({"error_status": 400}, BODY, "400", 0),
        ({"error_status": 503}, STREAM_BODY, "503", 0),
        ({"delay_ms": 10_000}, BODY, "request_timeout", None),
        ({"stream_failure": "drop"}, STREAM_BODY, "upstream_connection_lost", None),
        ({"stream_failure": "stall"}, STREAM_BODY, "upstream_timeout", None),
        ({"stream_failure": "error_event"}, STREAM_BODY, "upstream_stream_error", None),
    ],
    ids=["400", "503", "timeout", "dropped stream", "silent stream", "error event"],
)
def test_records_failures(
    logged_gateway: GatewayServer,
    mock_provider: MockProvider,
    store: MemoryStore,
    behavior: dict[str, Any],
    body: bytes,
    status: str,
    cost: int | None,
) -> None:
    mock_provider.script(default=behavior)

    logged_gateway.post(body)

    record = only_record(store)
    assert record.status == status
    # Rejected calls are free. The others may have been charged, so we don't know.
    assert record.cost_usd == cost


def test_records_a_client_that_leaves_mid_stream(
    logged_gateway: GatewayServer, mock_provider: MockProvider, store: MemoryStore
) -> None:
    mock_provider.script({"chunk_delay_ms": 400})
    url = f"{logged_gateway.base_url}/chat/completions"
    headers = {"Authorization": f"Bearer {logged_gateway.key}"}

    with httpx.stream("POST", url, content=STREAM_BODY, headers=headers) as response:
        next(response.iter_lines())

    record = only_record(store)
    assert record.status == "client_disconnected"
    assert record.model_used == "test/model"
    assert record.cost_usd is None  # Unknown, because the usage never arrived.


def test_records_a_client_that_leaves_before_the_answer(
    logged_gateway: GatewayServer, mock_provider: MockProvider, store: MemoryStore
) -> None:
    mock_provider.script({"delay_ms": 400})
    headers = {"Authorization": f"Bearer {logged_gateway.key}"}

    with pytest.raises(httpx.ReadTimeout):
        url = f"{logged_gateway.base_url}/chat/completions"
        httpx.post(url, content=BODY, headers=headers, timeout=0.1)

    assert only_record(store).status == "client_disconnected"


@both_kinds
def test_prompts_answers_and_keys_are_never_logged(
    logged_gateway: GatewayServer,
    mock_provider: MockProvider,
    store: MemoryStore,
    caplog: pytest.LogCaptureFixture,
    body: bytes,
) -> None:
    caplog.set_level(logging.INFO)
    mock_provider.script({"chunks": ["SECRET-ANSWER"]}, {"error_status": 400})
    prompt = b'"messages": [{"role": "user", "content": "SECRET-PROMPT"}]'
    body = body.replace(b'"messages": []', prompt)

    logged_gateway.post(body)
    logged_gateway.post(body)

    wait_until(lambda: len(store.records) == 2)
    everything = repr(store.records) + caplog.text
    assert "SECRET" not in everything
    assert logged_gateway.key not in everything


class BrokenStore(MemoryStore):
    async def write(self, records: Sequence[RequestRecord]) -> None:
        raise ConnectionError("SECRET-ROW-VALUES")


class StuckStore(MemoryStore):
    async def write(self, records: Sequence[RequestRecord]) -> None:
        await asyncio.sleep(3600)


@both_kinds
@pytest.mark.parametrize("broken_store", [BrokenStore(), StuckStore()], ids=["failing", "stuck"])
def test_a_logging_failure_does_not_affect_requests(
    mock_server_url: str,
    mock_provider: MockProvider,
    monkeypatch: pytest.MonkeyPatch,
    broken_store: MemoryStore,
    body: bytes,
) -> None:
    monkeypatch.setattr(request_log, "SHUTDOWN_SECONDS", 0.2)
    with run_gateway(f"{mock_server_url}/v1", store=broken_store) as gateway:
        responses = [gateway.post(body) for _ in range(5)]

    assert [response.status_code for response in responses] == [200] * 5


def test_warnings_do_not_contain_row_values(caplog: pytest.LogCaptureFixture) -> None:
    async def run() -> None:
        async with RequestLog(BrokenStore()) as log:
            log.start("demo", "test/model", "mock").finish("ok")

    asyncio.run(run())

    assert "Could not save 1 request records: ConnectionError" in caplog.text
    assert "SECRET" not in caplog.text


def test_a_full_queue_drops_records_instead_of_waiting(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(request_log, "MAX_QUEUED", 10)
    monkeypatch.setattr(request_log, "SHUTDOWN_SECONDS", 0.1)

    async def run() -> int:
        async with RequestLog(StuckStore()) as log:
            for _ in range(15):
                log.start("demo", "test/model", "mock").finish("ok")
            return log.dropped

    assert asyncio.run(run()) == 5
    assert "Request log is full" in caplog.text


def test_queued_records_are_saved_at_shutdown() -> None:
    store = MemoryStore()

    async def run() -> None:
        async with RequestLog(store) as log:
            for _ in range(1200):
                log.start("demo", "test/model", "mock").finish("ok")

    asyncio.run(run())

    assert len(store.records) == 1200


def test_names_the_database_cannot_store_are_cleaned() -> None:
    assert clean_name("a\x00b") == "ab"
    assert clean_name("a\ud800b") == "a?b"
    assert len(clean_name("x" * 5000)) == 200
