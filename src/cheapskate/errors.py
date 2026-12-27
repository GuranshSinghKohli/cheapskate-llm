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
    ) -> None:
        super().__init__(message)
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


def error_response(error: GatewayError) -> JSONResponse:
    return JSONResponse(error.body(), status_code=error.status)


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
