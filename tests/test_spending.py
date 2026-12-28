"""The spending cap and the OpenRouter connection.

No test calls OpenRouter. The mock takes its place, so nothing here can cost money.
"""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import HttpUrl

from cheapskate.app import create_app
from cheapskate.config import CircuitBreakerSettings, Retries, Settings, Tenant, Timeouts
from cheapskate.errors import GatewayError
from cheapskate.model_calls import CallContext, ModelCaller
from cheapskate.recordings import saved_answer
from cheapskate.request_log import RequestLog
from cheapskate.spending import SpendingCap
from tests.conftest import (
    OPENROUTER_KEY,
    PRICES,
    GatewayServer,
    MemoryStore,
    MockProvider,
    run_gateway,
    wait_until,
)

BODY = b'{"model": "test/model", "messages": []}'
STREAM_BODY = b'{"model": "test/model", "messages": [], "stream": true}'
NO_RETRIES = Retries(max_retries=0)
both_kinds = pytest.mark.parametrize("body", [BODY, STREAM_BODY], ids=["normal", "stream"])


def assert_blocked(response: httpx.Response) -> None:
    assert response.status_code == 402
    assert response.json()["error"]["code"] == "spending_cap_reached"
    assert response.headers["x-should-retry"] == "false"


@both_kinds
def test_live_calls_stop_at_the_cap(mock_provider: MockProvider, body: bytes) -> None:
    mock_provider.script(default={"reported_cost": 0.06})
    store = MemoryStore()

    with run_gateway(mock_provider.base_url, store=store, live_cap="0.10") as gateway:
        for count in (1, 2):
            assert gateway.post(body).status_code == 200
            wait_until(lambda count=count: len(store.records) == count)  # type: ignore[misc]
        assert_blocked(gateway.post(body))
        wait_until(lambda: len(store.records) == 3)

    assert len(mock_provider.requests()) == 2
    assert [record.status for record in store.records] == ["ok", "ok", "spending_cap_reached"]
    assert {record.upstream for record in store.records} == {"openrouter"}


def test_all_tenants_share_the_cap(mock_provider: MockProvider) -> None:
    mock_provider.script(default={"reported_cost": 0.10})

    with run_gateway(mock_provider.base_url, live_cap="0.10") as gateway:
        assert gateway.post(BODY).status_code == 200
        assert_blocked(gateway.post(BODY, key=gateway.other_key))


def test_a_cap_of_zero_blocks_every_live_call(mock_provider: MockProvider) -> None:
    with run_gateway(mock_provider.base_url, live_cap="0") as gateway:
        assert_blocked(gateway.post(BODY))

    assert mock_provider.requests() == []


def test_the_mock_has_no_cap(mock_provider: MockProvider) -> None:
    mock_provider.script(default={"reported_cost": 100})

    with run_gateway(mock_provider.base_url) as gateway:  # Its cap is set to $0.
        assert [gateway.post(BODY).status_code for _ in range(3)] == [200] * 3


@pytest.mark.parametrize(
    ("behavior", "body", "counts"),
    [
        ({"include_usage": False}, BODY, True),
        ({"delay_ms": 5000}, BODY, True),
        ({"error_in_body": 502}, BODY, True),
        ({"stream_failure": "drop", "fail_after_chunks": 0}, STREAM_BODY, True),
        ({"stream_failure": "drop"}, STREAM_BODY, True),
        ({"error_status": 503}, BODY, False),
        ({"error_status": 400}, STREAM_BODY, False),
    ],
    ids=[
        "no usage reported",
        "timed out",
        "error inside a 200",
        "dropped before the first chunk",
        "dropped mid-stream",
        "503",
        "400",
    ],
)
def test_calls_with_an_unknown_cost_count_but_rejected_calls_do_not(
    mock_provider: MockProvider, behavior: dict[str, Any], body: bytes, counts: bool
) -> None:
    mock_provider.script(behavior)
    store = MemoryStore()
    timeouts = Timeouts(idle_seconds=0.3)

    # The cap equals the flat amount for one unknown call, so one is enough to reach it.
    with run_gateway(
        mock_provider.base_url, timeouts, NO_RETRIES, store=store, live_cap="0.01"
    ) as gateway:
        gateway.post(body)
        wait_until(lambda: len(store.records) == 1)
        second = gateway.post(BODY)

    # The guess never reaches the log. A rejected call is known to be free.
    assert store.records[0].cost_usd == (None if counts else 0)
    if counts:
        assert_blocked(second)
    else:
        assert second.status_code == 200


def test_a_client_that_leaves_still_counts(mock_provider: MockProvider) -> None:
    mock_provider.script({"chunk_delay_ms": 5000})
    store = MemoryStore()

    with run_gateway(mock_provider.base_url, store=store, live_cap="0.01") as gateway:
        url = f"{gateway.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {gateway.key}"}
        with httpx.stream("POST", url, content=STREAM_BODY, headers=headers) as response:
            next(response.iter_lines())
        wait_until(lambda: len(store.records) == 1)
        assert_blocked(gateway.post(BODY))


def test_retries_are_checked_too(mock_provider: MockProvider) -> None:
    mock_provider.script(default={"delay_ms": 5000})

    with run_gateway(
        mock_provider.base_url, Timeouts(idle_seconds=0.2), live_cap="0.01"
    ) as gateway:
        assert_blocked(gateway.post(BODY))

    assert len(mock_provider.requests()) == 1


def test_simultaneous_calls_cannot_rush_past_the_cap(mock_provider: MockProvider) -> None:
    mock_provider.script(default={"delay_ms": 1000, "reported_cost": 0.01})

    with (
        run_gateway(mock_provider.base_url, live_cap="0.05") as gateway,
        ThreadPoolExecutor(20) as pool,
    ):
        statuses = [r.status_code for r in pool.map(gateway.post, [BODY] * 20)]

    assert sorted(statuses) == [200] * 5 + [402] * 15
    assert len(mock_provider.requests()) == 5


def test_settling_replaces_the_guess_exactly() -> None:
    cap = SpendingCap(Decimal(1))
    known, unknown = cap.start_charge(), cap.start_charge()
    assert cap.spent == Decimal("0.02")

    known.settle(Decimal("0.0000123"))
    unknown.settle(None)

    assert cap.spent == Decimal("0.0100123")


def test_reaching_the_cap_does_not_close_an_open_circuit() -> None:
    settings = settings_for("openrouter").model_copy(
        update={
            "retries": NO_RETRIES,
            "circuit_breaker": CircuitBreakerSettings(failure_threshold=1, open_seconds=0.01),
        }
    )
    cap = SpendingCap(Decimal(1))
    caller = ModelCaller(settings, PRICES, cap, httpx.AsyncClient(), Path())

    async def broken(body: bytes) -> httpx.Response:
        raise GatewayError(503, "down", type="upstream_error", retryable=True)

    async def run() -> None:
        deadline = asyncio.get_running_loop().time() + 5
        record = RequestLog(MemoryStore()).start("demo", "m", "openrouter")
        context = CallContext("demo", 0, deadline, record)
        with pytest.raises(GatewayError, match="down"):
            await caller.call(broken, saved_answer, "m", BODY, context)
        await asyncio.sleep(0.02)  # The next call would be the trial.
        cap.spent = Decimal(1)
        with pytest.raises(GatewayError, match="spending cap"):
            await caller.call(broken, saved_answer, "m", BODY, context)

    asyncio.run(run())

    assert "m" in caller.breaker.circuits


def settings_for(upstream: str) -> Settings:
    return Settings.model_validate(
        {
            "upstream": upstream,
            "mock_url": HttpUrl("http://127.0.0.1:1/v1"),
            "tenants": {"demo": Tenant(key_hashes=["a" * 64])},
        }
    )


def test_openrouter_needs_a_key_at_startup() -> None:
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        create_app(settings_for("openrouter"), PRICES, MemoryStore())


@both_kinds
def test_openrouter_gets_its_own_key_and_the_body_untouched(
    mock_provider: MockProvider, caplog: pytest.LogCaptureFixture, body: bytes
) -> None:
    caplog.set_level(logging.DEBUG)

    with run_gateway(mock_provider.base_url, live_cap="1") as gateway:
        assert gateway.post(body).status_code == 200

    [request] = mock_provider.requests()
    assert request["authorization"] == f"Bearer {OPENROUTER_KEY}"
    assert request["body"] == body.decode()
    assert "Live calls are ON, up to $1 this run" in caplog.text
    assert OPENROUTER_KEY not in caplog.text
    assert gateway.key not in caplog.text


def test_the_mock_never_gets_the_openrouter_key(
    gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    gateway.post(BODY)

    assert mock_provider.requests()[0]["authorization"] is None


def test_an_error_inside_a_200_is_retried(
    gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    mock_provider.script({"error_in_body": 502})

    response = gateway.post(BODY)

    assert response.status_code == 200
    assert response.json()["choices"]
    assert len(mock_provider.requests()) == 2


def test_an_error_inside_a_200_becomes_a_real_error(
    gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    mock_provider.script(default={"error_in_body": 429})

    response = gateway.post(BODY)

    assert response.status_code == 429
    assert response.json()["error"]["message"] == "Mock provider failed late"
