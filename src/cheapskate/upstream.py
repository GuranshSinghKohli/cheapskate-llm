"""Talks to the model provider."""

import json

import httpx

from cheapskate.errors import GatewayError

TIMEOUT = httpx.Timeout(60.0, connect=5.0)
LIMITS = httpx.Limits(max_connections=1000, max_keepalive_connections=100)


def create_client(base_url: str) -> httpx.AsyncClient:
    # trust_env=False: ignore proxy settings and saved logins from the machine we run on.
    return httpx.AsyncClient(base_url=base_url, timeout=TIMEOUT, limits=LIMITS, trust_env=False)


async def send(client: httpx.AsyncClient, body: bytes) -> httpx.Response:
    """Send the request body exactly as received. Raise a GatewayError if it fails.

    The client's own headers are not forwarded, because they contain its gateway key.
    """
    try:
        response = await client.post(
            "/chat/completions", content=body, headers={"Content-Type": "application/json"}
        )
    except (httpx.ReadTimeout, httpx.WriteTimeout) as exc:
        raise GatewayError(
            504,
            "The model provider took too long to respond.",
            type="upstream_error",
            code="upstream_timeout",
        ) from exc
    except httpx.TransportError as exc:
        # Includes connection timeouts: the provider never received the request.
        raise GatewayError(
            502,
            "Could not reach the model provider.",
            type="upstream_error",
            code="upstream_unavailable",
        ) from exc
    if response.is_error:
        raise error_from_upstream(response)
    return response


def error_from_upstream(response: httpx.Response) -> GatewayError:
    """Convert a provider error into OpenAI's format."""
    status = response.status_code
    if status in (401, 402):
        # The gateway's own key or credit is the problem. Passing on a 401 would make
        # the client think its gateway key is wrong.
        return GatewayError(
            502,
            "The model provider rejected the gateway's account.",
            type="upstream_error",
            code="upstream_account_error",
        )
    if status == 429:
        error_type = "rate_limit_error"
    elif status < 500:
        error_type = "invalid_request_error"
    else:
        error_type = "upstream_error"
    return GatewayError(status, upstream_message(response), type=error_type, code=str(status))


def upstream_message(response: httpx.Response) -> str:
    try:
        return str(response.json()["error"]["message"])
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError):
        return f"The model provider returned an error ({response.status_code})."
