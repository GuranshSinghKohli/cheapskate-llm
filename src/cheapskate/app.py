"""Builds the gateway.

Run it with: uv run uvicorn cheapskate.app:from_config --factory --port 8000
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import SecretStr

from cheapskate.auth import tenants_by_key_hash
from cheapskate.chat import Gateway, router
from cheapskate.config import Secrets, Settings, load_settings
from cheapskate.db import DatabaseStore, create_engine, database_url
from cheapskate.errors import install_error_handlers
from cheapskate.pricing import PriceList, load_prices
from cheapskate.request_log import RecordStore, RequestLog
from cheapskate.resilience import ResilientCaller
from cheapskate.spending import SpendingCap
from cheapskate.upstream import OPENROUTER_URL, create_client

logger = logging.getLogger(__name__)

CONFIG_PATH = Path("config/gateway.yaml")
PRICES_PATH = Path("config/prices.yaml")


def create_app(
    settings: Settings,
    prices: PriceList,
    store: RecordStore,
    openrouter_key: SecretStr = SecretStr(""),  # noqa: B008 - can't be modified
    openrouter_url: str = OPENROUTER_URL,
) -> FastAPI:
    if settings.upstream == "openrouter":
        if not openrouter_key.get_secret_value():
            raise ValueError("Set OPENROUTER_API_KEY in .env, or use 'upstream: mock'")
        logger.warning("Live calls are ON, up to $%s this run", settings.run_spend_cap_usd)
        cap = SpendingCap(settings.run_spend_cap_usd)
        url, key = openrouter_url, openrouter_key
    else:
        cap = SpendingCap(None)
        url, key = str(settings.mock_url), None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # One shared client keeps connections open, so requests skip the setup cost.
        async with (
            RequestLog(store) as request_log,
            create_client(url, settings.timeouts, key) as http,
        ):
            app.state.gateway = Gateway(
                settings=settings,
                prices=prices,
                tenants=tenants_by_key_hash(settings),
                http=http,
                caller=ResilientCaller(settings, cap),
                request_log=request_log,
            )
            yield

    app = FastAPI(title="Cheapskate", lifespan=lifespan, docs_url=None, redoc_url=None)
    install_error_handlers(app)
    app.include_router(router)
    return app


def from_config() -> FastAPI:
    return create_app(
        load_settings(CONFIG_PATH),
        load_prices(PRICES_PATH),
        DatabaseStore(create_engine(database_url())),
        Secrets().openrouter_api_key,
    )
