"""Reads the model name, token counts and cost from a provider's answer."""

import json
from dataclasses import dataclass
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class Usage:
    """What the provider told us. None means it didn't say."""

    model: str | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    cached_tokens: int | None = None
    reported_cost: Decimal | None = None


def read_usage(answer: bytes) -> Usage:
    """Read a complete JSON answer, or one event from a stream.

    Anything missing or malformed becomes None. Bad accounting data must never break
    an answer that the client could still use.
    """
    try:
        # parse_float=Decimal keeps the cost exactly as written.
        data = json.loads(answer, parse_float=Decimal)
    except ValueError:
        return Usage()
    data = as_dict(data)
    usage = as_dict(data.get("usage"))
    details = as_dict(usage.get("prompt_tokens_details"))
    model = data.get("model")
    return Usage(
        model=model if isinstance(model, str) and model else None,
        tokens_in=as_count(usage.get("prompt_tokens")),
        tokens_out=as_count(usage.get("completion_tokens")),
        cached_tokens=as_count(details.get("cached_tokens")),
        reported_cost=as_cost(usage.get("cost")),
    )


class StreamUsageReader:
    """Watches a stream go past and picks out the usage, without changing or delaying it."""

    def __init__(self) -> None:
        self.usage = Usage()
        self.unfinished_line = b""

    def feed(self, chunk: bytes) -> None:
        """Take the next bytes. A chunk can end anywhere, even in the middle of a word."""
        lines = (self.unfinished_line + chunk).split(b"\n")
        self.unfinished_line = lines.pop()
        for line in lines:
            if not line.startswith(b"data:"):
                continue
            # Parsing every event would waste time. The first gives the model name, which
            # we still want if the client leaves early. The usage comes near the end.
            if self.usage.model is None or b'"usage"' in line:
                found = read_usage(line.removeprefix(b"data:"))
                if self.usage.model is None or found.tokens_out is not None:
                    self.usage = found


def as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def as_count(value: Any) -> int | None:
    # In Python, True counts as an int, so exclude it.
    is_count = isinstance(value, int) and not isinstance(value, bool) and value >= 0
    return value if is_count else None


def as_cost(value: Any) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, int | Decimal) or value < 0:
        return None
    return Decimal(value)
