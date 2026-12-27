"""Checks keys and errors over real HTTP, using a tiny app in place of the gateway."""

from collections.abc import Iterator

import httpx
import openai
import pytest
from fastapi import FastAPI, Request
from pydantic import HttpUrl

from cheapskate.auth import authenticate, generate_key, hash_key, tenants_by_key_hash
from cheapskate.config import Settings, Tenant
from cheapskate.errors import install_error_handlers
from tests.conftest import run_server

ALICE_KEY = generate_key()
BOB_OLD_KEY = generate_key()
BOB_NEW_KEY = generate_key()


@pytest.fixture(scope="module")
def url() -> Iterator[str]:
    settings = Settings(
        mock_url=HttpUrl("http://127.0.0.1:9100/v1"),
        tenants={
            "alice": Tenant(key_hashes=[hash_key(ALICE_KEY)]),
            "bob": Tenant(key_hashes=[hash_key(BOB_OLD_KEY), hash_key(BOB_NEW_KEY)]),
        },
    )
    tenants = tenants_by_key_hash(settings)
    app = FastAPI()
    install_error_handlers(app)

    @app.get("/whoami")
    async def whoami(request: Request) -> str:
        return authenticate(request.headers.get("authorization"), tenants)

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> str:
        return authenticate(request.headers.get("authorization"), tenants)

    @app.get("/crash")
    async def crash() -> None:
        raise RuntimeError("private detail")

    with run_server(app) as server_url:
        yield server_url


@pytest.mark.parametrize(
    ("key", "tenant"),
    [(ALICE_KEY, "alice"), (BOB_OLD_KEY, "bob"), (BOB_NEW_KEY, "bob")],
    ids=["alice", "bob old key", "bob new key"],
)
def test_each_key_maps_to_its_own_tenant(url: str, key: str, tenant: str) -> None:
    response = httpx.get(f"{url}/whoami", headers={"Authorization": f"Bearer {key}"})

    assert response.status_code == 200
    assert response.json() == tenant


@pytest.mark.parametrize(
    "header",
    [None, "", "Bearer", f"Basic {ALICE_KEY}", ALICE_KEY],
    ids=["no header", "empty", "no key", "wrong scheme", "no scheme"],
)
def test_missing_key(url: str, header: str | None) -> None:
    headers = {} if header is None else {"Authorization": header}

    response = httpx.get(f"{url}/whoami", headers=headers)

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "missing_api_key"


def test_wrong_key_is_not_repeated_back(url: str) -> None:
    response = httpx.get(f"{url}/whoami", headers={"Authorization": "Bearer wrong-key"})

    assert response.status_code == 401
    assert response.json() == {
        "error": {
            "message": "Incorrect API key.",
            "type": "invalid_request_error",
            "param": None,
            "code": "invalid_api_key",
        }
    }


def test_a_key_hash_does_not_work_as_a_key(url: str) -> None:
    headers = {"Authorization": f"Bearer {hash_key(ALICE_KEY)}"}

    assert httpx.get(f"{url}/whoami", headers=headers).status_code == 401


def test_sdk_understands_our_errors(url: str) -> None:
    client = openai.OpenAI(base_url=f"{url}/v1", api_key="wrong-key", max_retries=0)

    with pytest.raises(openai.AuthenticationError) as caught:
        client.chat.completions.create(model="m", messages=[{"role": "user", "content": "Hi"}])

    assert caught.value.code == "invalid_api_key"


def test_unknown_path_uses_the_same_format(url: str) -> None:
    response = httpx.get(f"{url}/nope")

    assert response.status_code == 404
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_unexpected_crash_hides_the_details(url: str) -> None:
    response = httpx.get(f"{url}/crash")

    assert response.status_code == 500
    assert response.json()["error"]["type"] == "server_error"
    assert "private detail" not in response.text
