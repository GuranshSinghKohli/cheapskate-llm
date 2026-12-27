"""Retries failed provider calls, within limits."""

import asyncio
import random
from collections.abc import Awaitable, Callable

from cheapskate.config import Retries
from cheapskate.errors import GatewayError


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
