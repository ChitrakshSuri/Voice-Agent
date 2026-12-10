"""Alembic environment (async, asyncpg). The database URL comes from DATABASE_URL, never from a file.
`config.attributes["schema"]` (tests, shared databases) puts the tables and the version table in that schema."""
import asyncio
import os

from alembic import context
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

config = context.config
target_metadata = None  # raw-SQL migrations: no ORM models, so no autogenerate


def _url() -> str:
    url = config.attributes.get("url") or os.environ.get("DATABASE_URL", "")
    if not url:
        raise RuntimeError("DATABASE_URL is not set")
    return url.replace("postgresql://", "postgresql+asyncpg://", 1)


def _run(connection) -> None:
    schema = config.attributes.get("schema")
    if schema:
        connection.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))
        connection.execute(text(f'SET search_path TO "{schema}", public'))
    connection.execute(text("SELECT pg_advisory_lock(727274)"))  # two app instances must not migrate at once
    try:
        context.configure(connection=connection, target_metadata=target_metadata, version_table_schema=schema or None)
        with context.begin_transaction():
            context.run_migrations()
    finally:
        connection.execute(text("SELECT pg_advisory_unlock(727274)"))


async def _main() -> None:
    engine = create_async_engine(_url(), poolclass=NullPool)
    async with engine.connect() as conn:
        await conn.run_sync(_run)
        await conn.commit()
    await engine.dispose()


asyncio.run(_main())
