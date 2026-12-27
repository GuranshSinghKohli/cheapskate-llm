"""Runs migrations. Usage: uv run alembic upgrade head"""

import asyncio

from alembic import context
from sqlalchemy import Connection

from cheapskate.db import create_engine, database_url, metadata


def run_migrations(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=metadata)
    with context.begin_transaction():
        context.run_migrations()


async def main() -> None:
    # Tests set "url" to use a separate database.
    engine = create_engine(context.config.attributes.get("url") or database_url())
    async with engine.connect() as connection:
        await connection.run_sync(run_migrations)
        await connection.commit()
    await engine.dispose()


asyncio.run(main())
