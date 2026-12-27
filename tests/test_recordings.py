"""Recording answers and replaying them."""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import httpx
import pytest

from cheapskate.app import create_app
from cheapskate.config import Settings
from cheapskate.recordings import record_stream
from cheapskate.upstream import UpstreamStream
from cheapskate.usage import Usage
from tests.conftest import (
    OPENROUTER_KEY,
    PRICES,
    GatewayServer,
    MemoryStore,
    MockProvider,
    run_gateway,
    wait_until,
)

BODY = b'{"model": "test/model", "messages": [{"role": "user", "content": "SECRET-PROMPT"}]}'
STREAM_BODY = BODY.replace(b"{", b'{"stream": true, ', 1)
both_kinds = pytest.mark.parametrize("body", [BODY, STREAM_BODY], ids=["normal", "stream"])

type RunGateway = Callable[..., AbstractContextManager[GatewayServer]]


@pytest.fixture
def run(mock_provider: MockProvider, tmp_path: Path) -> RunGateway:
    """Start a gateway in the given mode. All of them share one recordings folder."""

    def start(mode: str | None, **options: Any) -> AbstractContextManager[GatewayServer]:
        return run_gateway(
            mock_provider.base_url,
            recordings=mode,  # type: ignore[arg-type]
            recordings_folder=tmp_path,
            **options,
        )

    return start


def saved_files(folder: Path) -> list[Path]:
    return [path for path in folder.rglob("*") if path.is_file()]


def assert_not_recorded(response: httpx.Response) -> None:
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "recording_not_found"
    assert response.headers["x-should-retry"] == "false"


@both_kinds
def test_replay_gives_the_same_answer_without_calling_the_provider(
    run: RunGateway, mock_provider: MockProvider, body: bytes
) -> None:
    store = MemoryStore()
    with run("record", store=store) as gateway:
        original = gateway.post(body)
    mock_provider.script(default={"chunks": ["A different answer"]})  # Also forgets requests.

    with run("replay", store=store) as gateway:
        replayed = gateway.post(body)

    assert replayed.status_code == 200
    assert replayed.content == original.content
    assert replayed.headers["content-type"] == original.headers["content-type"]
    assert mock_provider.requests() == []
    first, second = store.records
    assert (first.upstream, second.upstream) == ("mock", "replay")
    assert first.cost_usd is not None
    assert (first.model_used, first.tokens_in, first.tokens_out, first.cost_usd) == (
        second.model_used,
        second.tokens_in,
        second.tokens_out,
        second.cost_usd,
    )


def test_replay_works_with_the_openai_sdk(run: RunGateway) -> None:
    def ask(gateway: GatewayServer) -> tuple[str | None, str]:
        chat = gateway.sdk().chat.completions
        answer = chat.create(model="test/model", messages=[{"role": "user", "content": "Hi"}])
        stream = chat.create(
            model="test/model", messages=[{"role": "user", "content": "Hi"}], stream=True
        )
        text = "".join(chunk.choices[0].delta.content or "" for chunk in stream)
        return answer.choices[0].message.content, text

    with run("record") as gateway:
        ask(gateway)
    with run("replay") as gateway:
        assert ask(gateway) == ("Hello from the mock.", "Hello from the mock.")


@both_kinds
@pytest.mark.parametrize("live_cap", [None, "1"], ids=["mock", "openrouter"])
def test_a_missing_recording_is_an_error_and_never_a_call(
    run: RunGateway, mock_provider: MockProvider, live_cap: str | None, body: bytes
) -> None:
    store = MemoryStore()
    with run("replay", live_cap=live_cap, store=store) as gateway:
        assert_not_recorded(gateway.post(body))

    assert mock_provider.requests() == []
    assert [(r.upstream, r.status) for r in store.records] == [("replay", "recording_not_found")]


def test_replaying_openrouter_needs_no_key(tmp_path: Path) -> None:
    settings = Settings.model_validate(
        {
            "upstream": "openrouter",
            "recordings": "replay",
            "mock_url": "http://127.0.0.1:1/v1",
            "tenants": {"demo": {"key_hashes": ["a" * 64]}},
        }
    )

    create_app(settings, PRICES, MemoryStore(), recordings_folder=tmp_path)


def test_mock_answers_are_never_replayed_as_openrouter_answers(run: RunGateway) -> None:
    with run("record") as gateway:
        gateway.post(BODY)

    with run("replay", live_cap="1") as gateway:
        assert_not_recorded(gateway.post(BODY))


def test_tenants_cannot_see_each_others_recordings(run: RunGateway) -> None:
    with run("record") as gateway:
        gateway.post(BODY)

    with run("replay") as gateway:
        assert gateway.post(BODY).status_code == 200
        assert_not_recorded(gateway.post(BODY, key=gateway.other_key))


def test_each_sample_has_its_own_answer(run: RunGateway, mock_provider: MockProvider) -> None:
    mock_provider.script({"chunks": ["first"]}, {"chunks": ["second"]})
    with run("record") as gateway:
        gateway.post(BODY)
        gateway.post(BODY, sample="1")

    with run("replay") as gateway:
        assert "first" in gateway.post(BODY, sample="0").text  # 0 is the default.
        assert "second" in gateway.post(BODY, sample="1").text
        assert_not_recorded(gateway.post(BODY, sample="2"))


@pytest.mark.parametrize("sample", ["-1", "1.5", "../../x", "", "1234567"])
def test_a_bad_sample_number_is_rejected(gateway: GatewayServer, sample: str) -> None:
    response = gateway.post(BODY, sample=sample)

    assert response.status_code == 400
    assert "X-Cheapskate-Sample" in response.json()["error"]["message"]


def test_any_change_to_the_request_needs_a_new_recording(run: RunGateway) -> None:
    with run("record") as gateway:
        gateway.post(BODY)

    with run("replay") as gateway:
        assert_not_recorded(gateway.post(BODY.replace(b"{", b'{"temperature": 0, ', 1)))
        assert_not_recorded(gateway.post(STREAM_BODY))


@both_kinds
def test_record_mode_pays_only_once(
    run: RunGateway, mock_provider: MockProvider, body: bytes
) -> None:
    mock_provider.script(default={"reported_cost": 0.05})
    store = MemoryStore()

    # The cap allows one call. Replays aren't charged, so they still work after it.
    with run("record", live_cap="0.05", store=store) as gateway:
        for count in range(1, 4):
            assert gateway.post(body).status_code == 200
            wait_until(lambda count=count: len(store.records) == count)  # type: ignore[misc]
        assert gateway.post(body, sample="1").status_code == 402

    assert len(mock_provider.requests()) == 1
    assert [r.upstream for r in store.records] == ["openrouter", "replay", "replay", "openrouter"]


@pytest.mark.parametrize(
    ("behavior", "body"),
    [
        ({"error_status": 400}, BODY),
        ({"error_in_body": 400}, BODY),
        ({"error_status": 400}, STREAM_BODY),
        ({"stream_failure": "drop"}, STREAM_BODY),
        ({"stream_failure": "error_event"}, STREAM_BODY),
    ],
    ids=["error", "error inside a 200", "stream refused", "stream dropped", "error event"],
)
def test_failures_are_not_recorded(
    run: RunGateway,
    mock_provider: MockProvider,
    tmp_path: Path,
    behavior: dict[str, Any],
    body: bytes,
) -> None:
    mock_provider.script(default=behavior)

    with run("record") as gateway:
        gateway.post(body)

    assert saved_files(tmp_path) == []


def test_a_stream_the_client_abandoned_is_not_recorded(
    run: RunGateway, mock_provider: MockProvider, tmp_path: Path
) -> None:
    mock_provider.script({"chunk_delay_ms": 300})
    store = MemoryStore()

    with run("record", store=store) as gateway:
        url = f"{gateway.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {gateway.key}"}
        with httpx.stream("POST", url, content=STREAM_BODY, headers=headers) as response:
            next(response.iter_lines())
        wait_until(lambda: len(store.records) == 1)

    assert saved_files(tmp_path) == []


@pytest.mark.parametrize(("ending", "saved"), [(b"data: [DONE]\n\n", True), (b"", False)])
def test_a_stream_without_its_ending_is_not_recorded(
    tmp_path: Path, ending: bytes, saved: bool
) -> None:
    async def rest() -> AsyncIterator[bytes]:
        yield b"data: {}\n\n"
        yield ending

    async def run() -> None:
        stream = UpstreamStream(httpx.Response(200), b"data: {}\n\n", rest())
        stream, on_finish = record_stream(stream, tmp_path / "0.json", lambda *_: None)
        async for _ in stream.other_chunks:
            pass
        on_finish("ok", Usage())

    asyncio.run(run())

    assert bool(saved_files(tmp_path)) == saved


def test_recording_is_off_by_default(run: RunGateway, tmp_path: Path) -> None:
    with run(None) as gateway:
        gateway.post(BODY)

    assert list(tmp_path.iterdir()) == []


@both_kinds
def test_recordings_contain_the_answer_but_no_prompt_or_key(
    run: RunGateway, tmp_path: Path, body: bytes
) -> None:
    with run("record", live_cap="1") as gateway:
        gateway.post(body)

    [file] = saved_files(tmp_path)
    text = file.read_text()
    assert file.relative_to(tmp_path).parts[:2] == ("openrouter", "demo")
    assert "mock" in text
    assert "SECRET-PROMPT" not in text
    assert OPENROUTER_KEY not in text
    assert gateway.key not in text


@both_kinds
def test_a_full_disk_does_not_break_the_answer(
    run: RunGateway, tmp_path: Path, caplog: pytest.LogCaptureFixture, body: bytes
) -> None:
    with run("record") as gateway:
        (tmp_path / "mock").chmod(0o500)  # Read-only.
        response = gateway.post(body)
    (tmp_path / "mock").chmod(0o700)

    assert response.status_code == 200
    assert "Could not save a recording: PermissionError" in caplog.text


@pytest.mark.parametrize("mode", ["record", "replay"])
def test_a_damaged_recording_is_an_error_and_not_a_new_call(
    run: RunGateway, mock_provider: MockProvider, tmp_path: Path, mode: str
) -> None:
    with run("record") as gateway:
        gateway.post(BODY)
    [file] = saved_files(tmp_path)
    file.write_text('{"body": "cut off')
    mock_provider.script()

    with run(mode) as gateway:
        response = gateway.post(BODY)

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "recording_unreadable"
    assert mock_provider.requests() == []
