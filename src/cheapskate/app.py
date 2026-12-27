"""Builds the gateway.

Run it with: uv run uvicorn cheapskate.app:from_config --factory --port 8000
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from cheapskate.auth import tenants_by_key_hash
from cheapskate.chat import Gateway, router
from cheapskate.config import Settings, load_settings
from cheapskate.errors import install_error_handlers
from cheapskate.resilience import ResilientCaller
from cheapskate.upstream import create_client

CONFIG_PATH = Path("config/gateway.yaml")


def create_app(settings: Settings) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # One shared client keeps connections open, so requests skip the setup cost.
        async with create_client(str(settings.mock_url), settings.timeouts) as http:
            app.state.gateway = Gateway(
                settings=settings,
                tenants=tenants_by_key_hash(settings),
                http=http,
                caller=ResilientCaller(settings),
            )
            yield

    app = FastAPI(title="Cheapskate", lifespan=lifespan, docs_url=None, redoc_url=None)
    install_error_handlers(app)
    app.include_router(router)
    return app


def from_config() -> FastAPI:
    return create_app(load_settings(CONFIG_PATH))
