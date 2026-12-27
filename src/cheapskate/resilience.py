"""Handles failed provider calls: limited retries, then an optional fallback model."""

import asyncio
import json
import random
from collections.abc import Awaitable, Callable

from cheapskate.circuit_breaker import CircuitBreaker, CircuitOpenError
from cheapskate.config import Retries, Settings
from cheapskate.errors import GatewayError


class ResilientCaller:
    """Makes provider calls. Shared by every request, so they all see the same circuits."""

    def __init__(self, settings: Settings) -> None:
        self.retries = settings.retries
        self.fallback_model = settings.fallback_model
        self.breaker = CircuitBreaker(settings.circuit_breaker)

    async def call[T](
        self, call: Callable[[bytes], Awaitable[T]], model: str, body: bytes, deadline: float
    ) -> T:
        """Try the requested model, then the fallback if there is one."""
        try:
            return await self.call_model(call, model, body, deadline)
        except GatewayError as error:
            # Don't bother with errors like 400: another model wouldn't fix the request.
            fallback_could_help = error.retryable or isinstance(error, CircuitOpenError)
            fallback = self.fallback_model
            if fallback is None or fallback == model or not fallback_could_help:
                raise
            try:
                fallback_body = replace_model(body, fallback)
                return await self.call_model(call, fallback, fallback_body, deadline)
            except GatewayError:
                # Report the problem with the model the client actually asked for.
                raise error from None

    async def call_model[T](
        self, call: Callable[[bytes], Awaitable[T]], model: str, body: bytes, deadline: float
    ) -> T:
        async def attempt() -> T:
            with self.breaker.watch(model):
                return await call(body)

        return await call_with_retries(attempt, self.retries, deadline)


def replace_model(body: bytes, model: str) -> bytes:
    """The only case where the gateway changes a request."""
    return json.dumps({**json.loads(body), "model": model}).encode()


def backoff_seconds(retry_number: int, retries: Retries) -> float:
    """A random wait whose upper limit doubles each time: 0.5 s, 1 s, 2 s...

    The randomness (jitter) stops many clients from retrying at the same moment and
    knocking over a provider that is just recovering.
    """
    limit = min(retries.max_delay_seconds, retries.base_delay_seconds * 2**retry_number)
    return random.uniform(0, limit)  # noqa: S311 - timing, not security


async def call_with_retries[T](
    attempt: Callable[[], Awaitable[T]], retries: Retries, deadline: float
) -> T:
    """Call `attempt` until it works, can't be retried, or runs out of retries or time.

    `attempt` must not have sent anything to the client, or a retry would repeat it.
    """
    try:
        async with asyncio.timeout_at(deadline):
            retry_number = 0
            while True:
                try:
                    return await attempt()
                except GatewayError as error:
                    if not error.retryable or retry_number >= retries.max_retries:
                        raise
                    delay = backoff_seconds(retry_number, retries)
                    if error.retry_after is not None:
                        if error.retry_after > retries.max_delay_seconds:
                            # Too long to keep the client waiting. Let it decide.
                            error.client_may_retry = True
                            raise
                        delay = max(delay, error.retry_after)
                    if asyncio.get_running_loop().time() + delay >= deadline:
                        raise
                await asyncio.sleep(delay)
                retry_number += 1
    except TimeoutError as exc:
        raise total_timeout_error() from exc


def total_timeout_error() -> GatewayError:
    return GatewayError(
        504,
        "The request took longer than the gateway allows.",
        type="upstream_error",
        code="request_timeout",
    )
