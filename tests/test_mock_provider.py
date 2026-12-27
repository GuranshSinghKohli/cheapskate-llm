"""Every other test relies on the mock, so check that it behaves as promised."""

import json
import time
from typing import Any

import httpx
import openai
import pytest

from tests.conftest import MockProvider, wait_until

REQUEST: dict[str, Any] = {
    "model": "test/model",
    "messages": [{"role": "user", "content": "Hi"}],
}
STREAM_REQUEST = {**REQUEST, "stream": True}


def sdk_client(mock: MockProvider) -> openai.OpenAI:
    return openai.OpenAI(base_url=mock.base_url, api_key="test-key", max_retries=0)


def post(mock: MockProvider, body: dict[str, Any], timeout: float = 5.0) -> httpx.Response:
    return httpx.post(f"{mock.base_url}/chat/completions", json=body, timeout=timeout)


def test_sdk_reads_a_normal_response(mock_provider: MockProvider) -> None:
    mock_provider.script({"prompt_tokens": 100, "completion_tokens": 20, "cached_tokens": 40})

    response = sdk_client(mock_provider).chat.completions.create(
        model="test/model", messages=[{"role": "user", "content": "Hi"}]
    )

    assert response.model == "test/model"
    assert response.choices[0].message.content == "Hello from the mock."
    assert response.usage is not None
    assert response.usage.prompt_tokens == 100
    assert response.usage.completion_tokens == 20
    assert response.usage.prompt_tokens_details is not None
    assert response.usage.prompt_tokens_details.cached_tokens == 40


def test_sdk_reads_a_stream(mock_provider: MockProvider) -> None:
    mock_provider.script({"keepalive_comments": 2, "completion_tokens": 7})

    stream = sdk_client(mock_provider).chat.completions.create(
        model="test/model", messages=[{"role": "user", "content": "Hi"}], stream=True
    )
    chunks = list(stream)

    text = "".join(chunk.choices[0].delta.content or "" for chunk in chunks)
    assert text == "Hello from the mock."
    assert [chunk.usage is not None for chunk in chunks].count(True) == 1
    assert chunks[-1].usage is not None
    assert chunks[-1].usage.completion_tokens == 7


def test_stream_ends_with_done(mock_provider: MockProvider) -> None:
    response = post(mock_provider, STREAM_REQUEST)

    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.endswith("data: [DONE]\n\n")


def test_stream_chunks_arrive_one_at_a_time(mock_provider: MockProvider) -> None:
    mock_provider.script({"chunks": ["a", "b", "c"], "chunk_delay_ms": 100})

    arrivals = []
    url = f"{mock_provider.base_url}/chat/completions"
    with httpx.stream("POST", url, json=STREAM_REQUEST) as response:
        for line in response.iter_lines():
            if line.startswith("data: {"):
                arrivals.append(time.monotonic())

    # Two 100 ms gaps separate the first chunk from the third.
    assert arrivals[2] - arrivals[0] >= 0.15


def test_error_status_and_retry_after(mock_provider: MockProvider) -> None:
    mock_provider.script({"error_status": 429, "retry_after_seconds": 3})

    response = post(mock_provider, REQUEST)

    assert response.status_code == 429
    assert response.headers["retry-after"] == "3"
    assert response.json()["error"]["code"] == 429


def test_next_behaviors_run_in_order_then_default_applies(mock_provider: MockProvider) -> None:
    mock_provider.script({"error_status": 500}, {"error_status": 503})

    statuses = [post(mock_provider, REQUEST).status_code for _ in range(4)]

    assert statuses == [500, 503, 200, 200]


def test_slow_response_causes_a_timeout_and_is_marked_cancelled(
    mock_provider: MockProvider,
) -> None:
    mock_provider.script({"delay_ms": 10_000})

    with pytest.raises(httpx.ReadTimeout):
        post(mock_provider, REQUEST, timeout=0.2)

    wait_until(lambda: mock_provider.requests()[0]["cancelled"])


def test_client_disconnect_mid_stream_is_marked_cancelled(mock_provider: MockProvider) -> None:
    mock_provider.script({"chunk_delay_ms": 10_000})

    url = f"{mock_provider.base_url}/chat/completions"
    with httpx.stream("POST", url, json=STREAM_REQUEST) as response:
        next(response.iter_lines())

    wait_until(lambda: mock_provider.requests()[0]["cancelled"])


def test_finished_requests_are_not_marked_cancelled(mock_provider: MockProvider) -> None:
    post(mock_provider, REQUEST)
    post(mock_provider, STREAM_REQUEST)

    assert [request["cancelled"] for request in mock_provider.requests()] == [False, False]


def test_error_event_mid_stream(mock_provider: MockProvider) -> None:
    mock_provider.script({"stream_failure": "error_event", "fail_after_chunks": 2})

    response = post(mock_provider, STREAM_REQUEST)

    events = [json.loads(line[6:]) for line in response.text.splitlines() if line]
    assert len(events) == 3
    assert events[-1]["error"]["code"] == 502
    assert events[-1]["choices"][0]["finish_reason"] == "error"


def test_dropped_connection_mid_stream(mock_provider: MockProvider) -> None:
    mock_provider.script({"stream_failure": "drop"})

    with pytest.raises(httpx.RemoteProtocolError):
        post(mock_provider, STREAM_REQUEST)


def test_stalled_stream(mock_provider: MockProvider) -> None:
    mock_provider.script({"stream_failure": "stall"})

    with pytest.raises(httpx.ReadTimeout):
        post(mock_provider, STREAM_REQUEST, timeout=0.2)


def test_records_exactly_what_it_received(mock_provider: MockProvider) -> None:
    raw_body = b'{"model":"test/model",  "messages":[], "made_up_field":1.50}'

    httpx.post(
        f"{mock_provider.base_url}/chat/completions",
        content=raw_body,
        headers={"Authorization": "Bearer test-key"},
    )

    [received] = mock_provider.requests()
    assert received["body"] == raw_body.decode()
    assert received["authorization"] == "Bearer test-key"


def test_misspelled_setting_is_rejected(mock_provider: MockProvider) -> None:
    body = {"default": {"dellay_ms": 100}}

    response = httpx.put(f"{mock_provider.url}/mock/script", json=body)

    assert response.status_code == 422
