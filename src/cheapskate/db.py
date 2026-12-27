"""The PostgreSQL table for request logs."""

from collections.abc import Sequence
from dataclasses import asdict

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import (
    ARRAY,
    URL,
    BigInteger,
    Column,
    DateTime,
    Double,
    Index,
    MetaData,
    Numeric,
    Table,
    Text,
    Uuid,
    insert,
)
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from cheapskate.request_log import RequestRecord

metadata = MetaData()

# There is deliberately no column for prompts, answers or keys.
requests = Table(
    "requests",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("tenant", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("model_requested", Text, nullable=False),
    Column("model_used", Text),
    Column("upstream", Text, nullable=False),
    Column("tokens_in", BigInteger),
    Column("tokens_out", BigInteger),
    Column("cached_tokens", BigInteger),
    Column("cost_usd", Numeric),  # No fixed precision, so nothing is rounded.
    Column("latency_ms", Double, nullable=False),
    Column("strategies", ARRAY(Text), nullable=False),
    Column("status", Text, nullable=False),
    Index("ix_requests_tenant_created_at", "tenant", "created_at"),
)


class DatabaseSecrets(BaseSettings):
    """Read from environment variables, or from .env."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    postgres_password: SecretStr = SecretStr("cheapskate")


def database_url(database: str = "cheapskate") -> URL:
    """The container from docker-compose.yml."""
    return URL.create(
        "postgresql+asyncpg",
        username="cheapskate",
        password=DatabaseSecrets().postgres_password.get_secret_value(),
        host="127.0.0.1",
        port=5434,
        database=database,
    )


def create_engine(url: URL) -> AsyncEngine:
    return create_async_engine(
        url,
        hide_parameters=True,  # Keep row values out of error messages.
        connect_args={"timeout": 5, "command_timeout": 10},
    )


class DatabaseStore:
    """Saves request records to PostgreSQL."""

    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine

    async def write(self, records: Sequence[RequestRecord]) -> None:
        async with self.engine.begin() as connection:
            await connection.execute(insert(requests), [asdict(record) for record in records])

    async def close(self) -> None:
        await self.engine.dispose()
