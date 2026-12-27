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
from cheapskate.db import DatabaseStore, create_engine, database_url
from cheapskate.errors import install_error_handlers
from cheapskate.pricing import PriceList, load_prices
from cheapskate.request_log import RecordStore, RequestLog
from cheapskate.resilience import ResilientCaller
from cheapskate.upstream import create_client

CONFIG_PATH = Path("config/gateway.yaml")
PRICES_PATH = Path("config/prices.yaml")


def create_app(settings: Settings, prices: PriceList, store: RecordStore) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # One shared client keeps connections open, so requests skip the setup cost.
        async with (
            RequestLog(store, prices) as request_log,
            create_client(str(settings.mock_url), settings.timeouts) as http,
        ):
            app.state.gateway = Gateway(
                settings=settings,
                tenants=tenants_by_key_hash(settings),
                http=http,
                caller=ResilientCaller(settings),
                request_log=request_log,
            )
            yield

    app = FastAPI(title="Cheapskate", lifespan=lifespan, docs_url=None, redoc_url=None)
    install_error_handlers(app)
    app.include_router(router)
    return app


def from_config() -> FastAPI:
    store = DatabaseStore(create_engine(database_url()))
    return create_app(load_settings(CONFIG_PATH), load_prices(PRICES_PATH), store)
