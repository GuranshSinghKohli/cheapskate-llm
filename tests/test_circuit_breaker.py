import asyncio
import time

import pytest

from cheapskate.circuit_breaker import CircuitBreaker, CircuitOpenError
from cheapskate.config import CircuitBreakerSettings
from cheapskate.errors import GatewayError
from tests.conftest import MockProvider, run_gateway

BODY = b'{"model": "test/model", "messages": []}'


class FakeClock:
    """Lets tests skip ahead instead of really waiting."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def breaker(clock: FakeClock) -> CircuitBreaker:
    return CircuitBreaker(CircuitBreakerSettings(failure_threshold=3, open_seconds=30), clock)


def fail(breaker: CircuitBreaker, model: str = "a", status: int = 503) -> None:
    error = GatewayError(status, "failed", type="upstream_error", retryable=status >= 429)
    with pytest.raises(GatewayError) as caught, breaker.watch(model):
        raise error
    assert caught.value is error, "the circuit was already open"


def succeed(breaker: CircuitBreaker, model: str = "a") -> None:
    with breaker.watch(model):
        pass


def is_open(breaker: CircuitBreaker, model: str = "a") -> bool:
    try:
        with breaker.watch(model):
            raise asyncio.CancelledError  # Teaches the breaker nothing.
    except CircuitOpenError:
        return True
    except asyncio.CancelledError:
        return False


def test_opens_after_enough_failures_in_a_row(breaker: CircuitBreaker) -> None:
    fail(breaker)
    fail(breaker)
    assert not is_open(breaker)
    fail(breaker)
    assert is_open(breaker)


def test_a_success_resets_the_count(breaker: CircuitBreaker) -> None:
    for _ in range(5):
        fail(breaker)
        fail(breaker)
        succeed(breaker)
    assert not is_open(breaker)


def test_models_are_independent(breaker: CircuitBreaker) -> None:
    for _ in range(3):
        fail(breaker, "a")
    assert is_open(breaker, "a")
    assert not is_open(breaker, "b")


@pytest.mark.parametrize("status", [400, 404, 429])
def test_errors_that_do_not_mean_an_outage_are_not_counted(
    breaker: CircuitBreaker, status: int
) -> None:
    for _ in range(10):
        fail(breaker, status=status)
    assert not is_open(breaker)


def test_only_one_trial_call_at_a_time(breaker: CircuitBreaker, clock: FakeClock) -> None:
    for _ in range(3):
        fail(breaker)
    clock.now = 29
    assert is_open(breaker)
    clock.now = 30

    with breaker.watch("a"):
        assert is_open(breaker)  # Everyone else waits for the trial's result.

    assert not is_open(breaker)


def test_failed_trial_opens_the_circuit_again(breaker: CircuitBreaker, clock: FakeClock) -> None:
    for _ in range(3):
        fail(breaker)
    clock.now = 30
    fail(breaker)
    clock.now = 59
    assert is_open(breaker)
    clock.now = 60
    assert not is_open(breaker)


@pytest.mark.parametrize("error", [asyncio.CancelledError(), RuntimeError("bug")])
def test_an_interrupted_trial_does_not_block_the_model_forever(
    breaker: CircuitBreaker, clock: FakeClock, error: BaseException
) -> None:
    for _ in range(3):
        fail(breaker)
    clock.now = 30
    with pytest.raises(type(error)), breaker.watch("a"):
        raise error

    succeed(breaker)
    assert not is_open(breaker)


def test_healthy_models_use_no_memory(breaker: CircuitBreaker) -> None:
    for number in range(100):
        succeed(breaker, f"model-{number}")
    assert breaker.circuits == {}


def test_gateway_stops_calling_a_failing_model_then_recovers(
    mock_server_url: str, mock_provider: MockProvider
) -> None:
    mock_provider.script(default={"error_status": 503})
    settings = CircuitBreakerSettings(failure_threshold=3, open_seconds=1)

    with run_gateway(f"{mock_server_url}/v1", circuit_breaker=settings) as gateway:
        gateway.post(BODY)  # Three attempts, so three failures.
        blocked = gateway.post(BODY)
        calls_while_failing = len(mock_provider.requests())

        mock_provider.script()  # The provider is healthy again.
        time.sleep(1.1)
        recovered = gateway.post(BODY)

    assert blocked.status_code == 503
    assert blocked.json()["error"]["code"] == "circuit_open"
    assert blocked.headers["retry-after"] == "1"
    assert calls_while_failing == 3
    assert recovered.status_code == 200
