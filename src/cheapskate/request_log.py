"""Records what each request used and cost, without slowing it down.

Finished requests go into a queue in memory, and a background task saves them in batches.
If saving fails, the records are lost and a warning is logged. The client never notices.
"""

import asyncio
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Protocol, Self
from uuid import UUID, uuid4

from cheapskate.spending import Charge, SpendingCap
from cheapskate.usage import Usage

logger = logging.getLogger(__name__)

MAX_QUEUED = 10_000
MAX_BATCH = 500
SHUTDOWN_SECONDS = 5.0
MAX_NAME_LENGTH = 200


@dataclass(frozen=True)
class RequestRecord:
    """One row in the requests table."""

    id: UUID
    tenant: str
    created_at: datetime
    model_requested: str
    model_used: str | None
    provider: str | None
    upstream: str
    tokens_in: int | None
    tokens_out: int | None
    cached_tokens: int | None
    reasoning_tokens: int | None
    cost_usd: Decimal | None
    latency_ms: float
    status: str
    strategies: list[str] = field(default_factory=list)


class RecordStore(Protocol):
    async def write(self, records: Sequence[RequestRecord]) -> None: ...

    async def close(self) -> None: ...


class RequestLog:
    """Use as `async with`, so that queued records are saved at shutdown."""

    def __init__(self, store: RecordStore) -> None:
        self.store = store
        self.queue: asyncio.Queue[RequestRecord] = asyncio.Queue(MAX_QUEUED)
        self.dropped = 0

    async def __aenter__(self) -> Self:
        self.writer = asyncio.create_task(self.write_forever())
        return self

    async def __aexit__(self, *_: object) -> None:
        try:
            async with asyncio.timeout(SHUTDOWN_SECONDS):
                await self.queue.join()
        except TimeoutError:
            logger.warning("Shut down before every request record was saved")
        self.writer.cancel()
        await asyncio.gather(self.writer, return_exceptions=True)
        await self.store.close()

    def start(self, tenant: str, model: str, upstream: str) -> "PendingRecord":
        return PendingRecord(self, tenant, model, upstream)

    def add(self, record: RequestRecord) -> None:
        try:
            self.queue.put_nowait(record)
        except asyncio.QueueFull:
            self.dropped += 1
            if self.dropped % 1000 == 1:  # Don't flood the log during an outage.
                logger.warning("Request log is full: %d records dropped so far", self.dropped)

    async def write_forever(self) -> None:
        while True:
            batch = [await self.queue.get()]
            while len(batch) < MAX_BATCH and not self.queue.empty():
                batch.append(self.queue.get_nowait())
            try:
                await self.store.write(batch)
            except Exception as exc:
                # Log only the kind of error, because the message could contain row values.
                logger.warning(
                    "Could not save %d request records: %s", len(batch), type(exc).__name__
                )
            finally:
                for _ in batch:
                    self.queue.task_done()


class PendingRecord:
    """A request in progress. Call finish() once, however the request ends.

    It may take several model calls, so tokens and costs are added up as they happen.
    """

    def __init__(self, log: RequestLog, tenant: str, model: str, upstream: str) -> None:
        self.log = log
        self.tenant = tenant
        self.model = model
        self.upstream = upstream
        self.created_at = datetime.now(UTC)
        self.started = time.perf_counter()
        self.usage = Usage()
        self.charges: list[Charge] = []
        self.called_provider = False
        self.replayed = False

    def add_call(self, cap: SpendingCap) -> Charge:
        """Note a call to the provider, just before it is made."""
        self.called_provider = True
        return self.add_charge(cap)

    def add_replay(self) -> Charge:
        """Note a recorded answer. We log its original cost, but it isn't spent again."""
        self.replayed = True
        return self.add_charge(SpendingCap(None))

    def add_charge(self, cap: SpendingCap) -> Charge:
        charge = cap.start_charge()
        self.charges.append(charge)
        return charge

    def add_usage(self, usage: Usage) -> None:
        self.usage = self.usage.plus(usage)

    def total_cost(self) -> Decimal | None:
        """Zero if nothing was charged. None if any call's cost is unknown."""
        costs = [charge.cost for charge in self.charges]
        known = [cost for cost in costs if cost is not None]
        return sum(known, Decimal(0)) if len(known) == len(costs) else None

    def finish(self, status: str) -> None:
        latency_ms = (time.perf_counter() - self.started) * 1000
        usage = self.usage
        only_replayed = self.replayed and not self.called_provider
        try:
            self.log.add(
                RequestRecord(
                    id=uuid4(),
                    tenant=self.tenant,
                    created_at=self.created_at,
                    model_requested=clean_name(self.model),
                    model_used=clean_name(usage.model) if usage.model else None,
                    provider=clean_name(usage.provider) if usage.provider else None,
                    upstream="replay" if only_replayed else self.upstream,
                    tokens_in=usage.tokens_in,
                    tokens_out=usage.tokens_out,
                    cached_tokens=usage.cached_tokens,
                    reasoning_tokens=usage.reasoning_tokens,
                    cost_usd=self.total_cost(),
                    latency_ms=latency_ms,
                    status=status,
                )
            )
        except Exception as exc:
            # The client's answer matters more than our accounting.
            logger.error("Could not record a request: %s", type(exc).__name__)


def clean_name(name: str) -> str:
    """Remove what PostgreSQL can't store. One bad name would lose the whole batch."""
    return name.encode("utf-8", "replace").decode().replace("\x00", "")[:MAX_NAME_LENGTH]
