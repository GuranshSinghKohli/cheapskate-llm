import json
from decimal import Decimal
from typing import Any

import pytest

from cheapskate.usage import StreamUsageReader, Usage, read_usage
from tests.conftest import GatewayServer, MockProvider

BODY = b'{"model": "test/model", "messages": []}'
STREAM_BODY = b'{"model": "test/model", "messages": [], "stream": true}'
BEHAVIOR = {
    "prompt_tokens": 100,
    "completion_tokens": 20,
    "cached_tokens": 40,
    "reported_cost": 0.000123,
    "reasoning_tokens": 15,
}
EXPECTED = Usage("test/model", 100, 20, 40, Decimal("0.000123"), 15, "Mock")


def read_stream(stream: bytes, chunk_size: int) -> Usage:
    reader = StreamUsageReader()
    for start in range(0, len(stream), chunk_size):
        reader.feed(stream[start : start + chunk_size])
    return reader.usage


def test_reads_a_normal_answer(gateway: GatewayServer, mock_provider: MockProvider) -> None:
    mock_provider.script(BEHAVIOR)

    assert read_usage(gateway.post(BODY).content) == EXPECTED


@pytest.mark.parametrize("chunk_size", [1, 7, 100, 1_000_000])
def test_reads_a_stream_however_it_is_split(
    gateway: GatewayServer, mock_provider: MockProvider, chunk_size: int
) -> None:
    mock_provider.script({**BEHAVIOR, "keepalive_comments": 2})

    assert read_stream(gateway.post(STREAM_BODY).content, chunk_size) == EXPECTED


def test_unfinished_stream_still_gives_the_model_name() -> None:
    stream = b': comment\n\ndata: {"model": "a/b", "choices": []}\n\ndata: {"model": "a/b", "cho'

    assert read_stream(stream, 10) == Usage(model="a/b")


def test_accepts_windows_line_endings_and_no_space_after_data() -> None:
    event = b'data:{"model": "a/b", "usage": {"prompt_tokens": 1, "completion_tokens": 2}}'

    assert read_stream(event + b"\r\n\r\ndata: [DONE]\r\n\r\n", 5) == Usage("a/b", 1, 2)


def test_a_later_empty_usage_does_not_erase_the_real_one() -> None:
    events: list[dict[str, Any]] = [
        {"model": "a/b", "usage": None},
        {"model": "a/b", "usage": {"prompt_tokens": 1, "completion_tokens": 2}},
        {"model": "a/b", "usage": None},
    ]
    stream = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)

    assert read_stream(stream, 50) == Usage("a/b", 1, 2)


def test_an_answer_that_mentions_usage_is_not_mistaken_for_it() -> None:
    text = 'Set "usage": {"prompt_tokens": 999, "completion_tokens": 999}'
    event = {"model": "a/b", "choices": [{"delta": {"content": text}}]}

    stream = b"data: " + json.dumps(event).encode() + b"\n\n"

    assert read_stream(stream + stream, 50) == Usage(model="a/b")


@pytest.mark.parametrize(
    "answer",
    [
        b"",
        b"not json",
        b"[]",
        b'{"usage": 5}',
        b'{"model": 5, "usage": {"prompt_tokens": "10", "completion_tokens": -1, "cost": NaN}}',
        b'{"usage": {"prompt_tokens": true, "prompt_tokens_details": null, "cost": -0.5}}',
    ],
)
def test_malformed_answers_give_unknown_instead_of_crashing(answer: bytes) -> None:
    assert read_usage(answer) == Usage()


def test_cost_keeps_every_digit() -> None:
    usage = read_usage(b'{"usage": {"cost": 0.1234567890123456789}}')

    assert usage.reported_cost == Decimal("0.1234567890123456789")
