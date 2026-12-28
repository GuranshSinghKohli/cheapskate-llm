"""Makes model calls. One client request may need several, for example a fallback.

Each call goes through the same steps: use a recording if there is one, check the spending
cap and the circuit, call the provider with retries, then count the cost.
"""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from decimal import Decimal
from functools import partial
from pathlib import Path

import httpx

from cheapskate.circuit_breaker import CircuitBreaker, CircuitOpenError
from cheapskate.config import Settings
from cheapskate.errors import GatewayError
from cheapskate.pricing import PriceList, cost_of
from cheapskate.recordings import (
    Recording,
    load_recording,
    missing_recording_error,
    record_stream,
    recording_path,
    save_recording,
    saved_answer,
    saved_stream,
)
from cheapskate.request_log import PendingRecord
from cheapskate.resilience import call_with_retries
from cheapskate.spending import Charge, SpendingCap
from cheapskate.upstream import UpstreamStream, open_stream, send
from cheapskate.usage import Usage, read_usage


@dataclass(frozen=True)
class CallContext:
    """What all the model calls for one client request share."""

    tenant: str
    sample: int
    deadline: float
    record: PendingRecord


@dataclass(frozen=True)
class Call[T]:
    """A call that was answered. Its charge must be settled once the usage is known."""

    answer: T
    charge: Charge
    save_to: Path | None = None


class ModelCaller:
    """Shared by every request, so they also share circuits and the spending cap."""

    def __init__(
        self,
        settings: Settings,
        prices: PriceList,
        cap: SpendingCap,
        http: httpx.AsyncClient,
        recordings_folder: Path,
    ) -> None:
        self.settings = settings
        self.prices = prices
        self.cap = cap
        self.http = http
        self.recordings_folder = recordings_folder
        self.breaker = CircuitBreaker(settings.circuit_breaker)

    async def complete(self, model: str, body: bytes, context: CallContext) -> httpx.Response:
        """Get a whole answer."""
        call = await self.call(partial(send, self.http), saved_answer, model, body, context)
        response = call.answer
        self.settle(call.charge, read_usage(response.content), context)
        if call.save_to is not None:
            save_recording(call.save_to, response.headers.get("content-type", ""), response.content)
        return response

    async def open_stream(
        self, model: str, body: bytes, context: CallContext
    ) -> tuple[UpstreamStream, Callable[[str, Usage], None]]:
        """Start a stream. Call the returned function when it ends, to count and log it."""
        call = await self.call(partial(open_stream, self.http), saved_stream, model, body, context)

        def on_finish(status: str, usage: Usage) -> None:
            self.settle(call.charge, usage, context)
            context.record.finish(status)

        if call.save_to is not None:
            return record_stream(call.answer, call.save_to, on_finish)
        return call.answer, on_finish

    def settle(self, charge: Charge, usage: Usage, context: CallContext) -> None:
        # Without a model name there is nothing to price.
        charge.settle(cost_of(usage, self.prices) if usage.model else None)
        context.record.add_usage(usage)

    async def call[T](
        self,
        send: Callable[[bytes], Awaitable[T]],
        from_recording: Callable[[Recording], T],
        model: str,
        body: bytes,
        context: CallContext,
    ) -> Call[T]:
        """Try the requested model, then the fallback if there is one."""
        try:
            return await self.call_model(send, from_recording, model, body, context)
        except GatewayError as error:
            # Don't bother with errors like 400: another model wouldn't fix the request.
            fallback_could_help = error.retryable or isinstance(error, CircuitOpenError)
            fallback = self.settings.fallback_model
            if fallback is None or fallback == model or not fallback_could_help:
                raise
            try:
                fallback_body = replace_model(body, fallback)
                return await self.call_model(send, from_recording, fallback, fallback_body, context)
            except GatewayError:
                # Report the problem with the model the client actually asked for.
                raise error from None

    async def call_model[T](
        self,
        send: Callable[[bytes], Awaitable[T]],
        from_recording: Callable[[Recording], T],
        model: str,
        body: bytes,
        context: CallContext,
    ) -> Call[T]:
        save_to = None
        if self.settings.recordings is not None:
            # Match on what we are about to send, not on what the client sent. Otherwise a
            # strategy that changes the request would get back an answer made without it.
            path = recording_path(self.recordings_folder, context.tenant, body, context.sample)
            recording = load_recording(path)
            if recording is not None:
                return Call(from_recording(recording), context.record.add_replay())
            if self.settings.recordings == "replay":
                raise missing_recording_error(context.sample)
            save_to = path

        async def attempt() -> Call[T]:
            # Every provider call passes through here, including retries and fallbacks.
            # Check outside the breaker: hitting the cap says nothing about the model.
            self.cap.check()
            with self.breaker.watch(model):
                charge = context.record.add_call(self.cap)
                try:
                    return Call(await send(body), charge, save_to)
                except GatewayError as error:
                    if not error.may_be_charged:
                        charge.settle(Decimal(0))
                    raise

        return await call_with_retries(attempt, self.settings.retries, context.deadline)


def replace_model(body: bytes, model: str) -> bytes:
    """The only case where the gateway changes a request."""
    return json.dumps({**json.loads(body), "model": model}).encode()
