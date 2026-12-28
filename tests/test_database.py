"""The request log in real PostgreSQL. Start it with: docker compose up -d --wait

These tests use their own database, so they never touch your real request log.
"""

import asyncio
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import URL, inspect, select, text

from cheapskate.db import DatabaseStore, create_engine, database_url, requests
from tests.conftest import MockProvider, run_gateway

ALEMBIC_INI = Path(__file__).parent.parent / "alembic.ini"
TEST_DATABASE = "cheapskate_test"


async def recreate_test_database() -> None:
    engine = create_engine(database_url()).execution_options(isolation_level="AUTOCOMMIT")
    async with engine.connect() as connection:
        await connection.execute(text(f"DROP DATABASE IF EXISTS {TEST_DATABASE} WITH (FORCE)"))
        await connection.execute(text(f"CREATE DATABASE {TEST_DATABASE}"))
    await engine.dispose()


@pytest.fixture(scope="module")
def alembic_config() -> Iterator[Config]:
    """An empty test database with every migration applied."""
    asyncio.run(recreate_test_database())
    config = Config(ALEMBIC_INI)
    config.attributes["url"] = database_url(TEST_DATABASE)
    command.upgrade(config, "head")
    yield config


@pytest.fixture
def test_url(alembic_config: Config) -> URL:
    url: URL = alembic_config.attributes["url"]
    return url


async def read_rows(url: URL) -> list[dict[str, Any]]:
    engine = create_engine(url)
    async with engine.connect() as connection:
        rows = (await connection.execute(select(requests))).mappings().all()
    await engine.dispose()
    return [dict(row) for row in rows]


def test_requests_are_saved(
    test_url: URL, mock_server_url: str, mock_provider: MockProvider
) -> None:
    mock_provider.script(
        {
            "prompt_tokens": 7,
            "completion_tokens": 3,
            "reasoning_tokens": 2,
            "reported_cost": 0.000000123456789,
        },
        {"error_status": 400},
    )
    store = DatabaseStore(create_engine(test_url))

    with run_gateway(f"{mock_server_url}/v1", store=store) as gateway:
        gateway.post(b'{"model": "test/model", "messages": [], "stream": true}')
        gateway.post(b'{"model": "bad\\u0000name\\ud800", "messages": []}')
    # Leaving the block shuts the gateway down, which saves whatever is queued.

    rows = {row["status"]: row for row in asyncio.run(read_rows(test_url))}
    assert set(rows) == {"ok", "400"}
    ok = rows["ok"]
    assert ok["tenant"] == "demo"
    assert ok["created_at"].tzinfo is not None
    assert (ok["tokens_in"], ok["tokens_out"], ok["cached_tokens"]) == (7, 3, 0)
    assert ok["cost_usd"] == Decimal("0.000000123456789")
    assert ok["strategies"] == []
    assert (ok["provider"], ok["reasoning_tokens"]) == ("Mock", 2)
    assert rows["400"]["model_requested"] == "badname?"
    assert rows["400"]["model_used"] is None
    assert rows["400"]["cost_usd"] == 0  # A rejected call is free.


def test_migrations_match_the_code(alembic_config: Config) -> None:
    command.check(alembic_config)  # Raises if a migration is missing.


def test_there_is_nowhere_to_store_private_text(test_url: URL) -> None:
    async def read_columns() -> set[str]:
        engine = create_engine(test_url)
        async with engine.connect() as connection:
            columns = await connection.run_sync(lambda sync: inspect(sync).get_columns("requests"))
        await engine.dispose()
        return {column["name"] for column in columns}

    assert asyncio.run(read_columns()) == {
        "id",
        "tenant",
        "created_at",
        "model_requested",
        "model_used",
        "upstream",
        "tokens_in",
        "tokens_out",
        "cached_tokens",
        "cost_usd",
        "latency_ms",
        "strategies",
        "status",
        "provider",
        "reasoning_tokens",
    }


def test_gateway_works_when_the_database_is_down(
    mock_server_url: str, mock_provider: MockProvider, caplog: pytest.LogCaptureFixture
) -> None:
    nothing_here = database_url().set(port=1)

    with run_gateway(
        f"{mock_server_url}/v1", store=DatabaseStore(create_engine(nothing_here))
    ) as gateway:
        response = gateway.post(b'{"model": "test/model", "messages": []}')

    assert response.status_code == 200
    assert "Could not save 1 request records" in caplog.text


def test_migration_can_be_undone_and_redone(alembic_config: Config) -> None:
    command.downgrade(alembic_config, "base")
    command.upgrade(alembic_config, "head")
