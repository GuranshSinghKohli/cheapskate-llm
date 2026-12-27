"""Stops work nobody is waiting for any more."""

import asyncio
from collections.abc import Coroutine
from typing import Any

from fastapi import Request

from cheapskate.errors import GatewayError


async def wait_for_disconnect(request: Request) -> None:
    """Return when the client goes away. The request body must already be read."""
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def cancel_on_disconnect[T](request: Request, work: Coroutine[Any, Any, T]) -> T:
    """Run `work`, but cancel it if the client disconnects first."""
    task = asyncio.create_task(work)
    watcher = asyncio.create_task(wait_for_disconnect(request))
    try:
        await asyncio.wait({task, watcher}, return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            return task.result()
        # Nobody will read this error, but it ends the request in the usual way.
        raise GatewayError(
            499,
            "The client closed the connection.",
            type="client_error",
            code="client_disconnected",
        )
    finally:
        task.cancel()
        watcher.cancel()
        await asyncio.gather(task, watcher, return_exceptions=True)
