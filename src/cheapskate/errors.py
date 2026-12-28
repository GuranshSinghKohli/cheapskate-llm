"""Errors in the format OpenAI clients expect."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException


class GatewayError(Exception):
    """A failure the client should be told about."""

    def __init__(
        self,
        status: int,
        message: str,
        *,
        type: str,
        code: str | None = None,
        param: str | None = None,
        retryable: bool = False,
        retry_after: float | None = None,
        may_be_charged: bool = False,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after
        self.may_be_charged = may_be_charged  # The provider may bill us despite the failure.
        self.client_may_retry = False
        self.status = status
        self.message = message
        self.type = type
        self.code = code
        self.param = param

    def body(self) -> dict[str, dict[str, str | None]]:
        return {
            "error": {
                "message": self.message,
                "type": self.type,
                "param": self.param,
                "code": self.code,
            }
        }

    def headers(self) -> dict[str, str]:
        headers = {}
        if self.retry_after is not None:
            headers["Retry-After"] = f"{self.retry_after:g}"
        if not self.client_may_retry:
            # The OpenAI SDK obeys this. The gateway has already retried whatever was worth
            # retrying, and 3 attempts here times 3 in the SDK would make 9 calls.
            headers["x-should-retry"] = "false"
        return headers


def total_timeout_error() -> GatewayError:
    return GatewayError(
        504,
        "The request took longer than the gateway allows.",
        type="upstream_error",
        code="request_timeout",
    )


def error_response(error: GatewayError) -> JSONResponse:
    return JSONResponse(error.body(), status_code=error.status, headers=error.headers())


async def handle_gateway_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, GatewayError)  # noqa: S101 - narrows the type for mypy
    return error_response(exc)


async def handle_http_exception(request: Request, exc: Exception) -> JSONResponse:
    """Unknown paths and wrong methods."""
    assert isinstance(exc, HTTPException)  # noqa: S101 - narrows the type for mypy
    error = GatewayError(exc.status_code, str(exc.detail), type="invalid_request_error")
    return error_response(error)


async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    """A bug on our side. Say nothing about the details, which could be private."""
    return error_response(GatewayError(500, "Internal gateway error.", type="server_error"))


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(GatewayError, handle_gateway_error)
    app.add_exception_handler(HTTPException, handle_http_exception)
    app.add_exception_handler(Exception, handle_unexpected_error)
