"""One client request that needs several model calls.

The cascade will work this way. Today the only example is the fallback model, so some of
these tests use ModelCaller directly.
"""

import asyncio
import json
from collections.abc import Awaitable, Callable
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import httpx
import pytest
from pydantic import HttpUrl

from cheapskate.config import Settings, Tenant, Timeouts
from cheapskate.model_calls import CallContext, ModelCaller
from cheapskate.pricing import ModelPrice, PriceList
from cheapskate.request_log import RequestLog, RequestRecord
from cheapskate.spending import SpendingCap
from cheapskate.usage import Usage
from tests.conftest import (
    BREAKER_OFF,
    FAST_RETRIES,
    MemoryStore,
    MockProvider,
    run_gateway,
    wait_until,
)

CHEAP = b'{"model": "cheap/model", "messages": []}'
STRONG = b'{"model": "strong/model", "messages": []}'
PRICES = PriceList(
    version="test",
    models={
        "cheap/model": ModelPrice(input=Decimal(1), output=Decimal(1)),
        "strong/model": ModelPrice(input=Decimal(10), output=Decimal(10)),
    },
)
DOWN: dict[str, Any] = {"error_status": 503}

type Steps = Callable[[ModelCaller, CallContext], Awaitable[None]]


def log_one_request(
    mock: MockProvider,
    steps: Steps,
    folder: Path = Path("/nonexistent"),
    recordings: Literal["record", "replay"] | None = None,
) -> RequestRecord:
    """Run several model calls as one client request, and return its row in the log."""
    settings = Settings(
        mock_url=HttpUrl(mock.base_url),
        recordings=recordings,
        retries=FAST_RETRIES,
        circuit_breaker=BREAKER_OFF,
        tenants={"demo": Tenant(key_hashes=["a" * 64])},
    )
    store = MemoryStore()

    async def run() -> None:
        async with (
            RequestLog(store) as log,
            httpx.AsyncClient(base_url=mock.base_url, timeout=0.5) as http,
        ):
            caller = ModelCaller(settings, PRICES, SpendingCap(None), http, folder)
            record = log.start("demo", "strong/model", "mock")
            deadline = asyncio.get_running_loop().time() + 10
            await steps(caller, CallContext("demo", 0, deadline, record))
            record.finish("ok")

    asyncio.run(run())
    [row] = store.records
    return row


async def cheap_then_strong(caller: ModelCaller, context: CallContext) -> None:
    await caller.complete("cheap/model", CHEAP, context)
    await caller.complete("strong/model", STRONG, context)


def test_the_cost_of_every_call_is_counted(mock_provider: MockProvider) -> None:
    mock_provider.script(
        {"prompt_tokens": 100, "completion_tokens": 20, "reasoning_tokens": 5},
        {"prompt_tokens": 100, "completion_tokens": 30, "reasoning_tokens": 10},
    )

    row = log_one_request(mock_provider, cheap_then_strong)

    # Cheap: 120 tokens at $1 per million. Strong: 130 tokens at $10 per million.
    assert row.cost_usd == Decimal("0.00012") + Decimal("0.0013")
    assert (row.tokens_in, row.tokens_out, row.reasoning_tokens) == (200, 50, 15)
    assert row.model_used == "strong/model"  # The one that gave the final answer.
    assert row.provider == "Mock"


def test_one_unknown_cost_makes_the_total_unknown(mock_provider: MockProvider) -> None:
    # The first attempt times out, and may have been charged. Its retry works.
    mock_provider.script({"delay_ms": 5000})

    row = log_one_request(mock_provider, cheap_then_strong)

    assert row.status == "ok"
    assert row.cost_usd is None


def test_a_rejected_attempt_adds_nothing(mock_provider: MockProvider) -> None:
    mock_provider.script(DOWN)

    row = log_one_request(mock_provider, cheap_then_strong)

    assert row.cost_usd == Decimal("0.000015") + Decimal("0.00015")


def test_one_call_can_be_replayed_while_another_is_new(
    mock_provider: MockProvider, tmp_path: Path
) -> None:
    async def strong_only(caller: ModelCaller, context: CallContext) -> None:
        await caller.complete("strong/model", STRONG, context)

    # The baseline run records the strong model. The cascade then reuses that answer.
    baseline = log_one_request(mock_provider, strong_only, tmp_path, "record")
    mock_provider.script()
    cascade = log_one_request(mock_provider, cheap_then_strong, tmp_path, "record")
    mock_provider.script()
    again = log_one_request(mock_provider, cheap_then_strong, tmp_path, "replay")

    assert baseline.cost_usd == Decimal("0.00015")
    assert cascade.cost_usd == again.cost_usd == Decimal("0.000165")
    assert (baseline.upstream, cascade.upstream, again.upstream) == ("mock", "mock", "replay")
    assert mock_provider.requests() == []


def test_the_cascade_only_calls_the_model_it_has_not_recorded(
    mock_provider: MockProvider, tmp_path: Path
) -> None:
    async def strong_only(caller: ModelCaller, context: CallContext) -> None:
        await caller.complete("strong/model", STRONG, context)

    log_one_request(mock_provider, strong_only, tmp_path, "record")
    mock_provider.script()

    log_one_request(mock_provider, cheap_then_strong, tmp_path, "record")

    assert [request["body"] for request in mock_provider.requests()] == [CHEAP.decode()]


@pytest.mark.parametrize("stream", [False, True], ids=["normal", "stream"])
def test_a_fallback_answer_is_recorded_as_the_fallback_models(
    mock_provider: MockProvider, tmp_path: Path, stream: bool
) -> None:
    def body(model: str) -> bytes:
        return json.dumps({"model": model, "messages": [], "stream": stream}).encode()

    mock_provider.script(DOWN, DOWN, DOWN)
    store = MemoryStore()

    with run_gateway(
        mock_provider.base_url,
        fallback_model="backup/model",
        recordings="record",
        recordings_folder=tmp_path,
        store=store,
    ) as gateway:
        assert "backup/model" in gateway.post(body("main/model")).text
        wait_until(lambda: len(store.records) == 1)
        mock_provider.script()

        # The main model is healthy again, so it must be asked, not given the backup's answer.
        assert "main/model" in gateway.post(body("main/model")).text
        assert len(mock_provider.requests()) == 1
        # The backup's answer is saved under the backup's own request.
        assert "backup/model" in gateway.post(body("backup/model")).text
        assert len(mock_provider.requests()) == 1


def test_a_timed_out_attempt_leaves_the_cost_unknown_for_real_requests(
    mock_provider: MockProvider,
) -> None:
    mock_provider.script({"delay_ms": 5000})
    store = MemoryStore()

    with run_gateway(mock_provider.base_url, Timeouts(idle_seconds=0.2), store=store) as gateway:
        assert gateway.post(b'{"model": "test/model", "messages": []}').status_code == 200

    [row] = store.records
    assert row.cost_usd is None
    assert (row.tokens_in, row.tokens_out) == (10, 5)


def test_adding_usage_keeps_what_is_known() -> None:
    first = Usage("a", 1, 2, None, reasoning_tokens=3, provider="One")
    second = Usage("b", 10, None, None, reasoning_tokens=30)

    assert first.plus(second) == Usage("b", 11, 2, None, reasoning_tokens=33, provider="One")
    assert Usage().plus(first) == first
