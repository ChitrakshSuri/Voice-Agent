"""Connection pool + migrations. The pool is created lazily on first use, so the voice agent starts and runs
even when PostgreSQL is down or slow, and picks the database up as soon as it is reachable."""
import asyncio
import time
from pathlib import Path

import asyncpg

from app.utils.logging import get_logger

log = get_logger("knowledge.db")
ROOT = Path(__file__).resolve().parents[2]  # the directory holding alembic.ini and alembic/
RETRY_COOLDOWN_S = 5.0


def upgrade_head(url: str, schema: str | None = None) -> None:
    from alembic import command
    from alembic.config import Config
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "alembic"))
    cfg.attributes.update(url=url, schema=schema)
    command.upgrade(cfg, "head")
    log.info("knowledge_migrations_up_to_date")


class Database:
    def __init__(self, url: str, schema: str | None = None, pool_max: int = 5, connect_timeout_s: float = 3.0) -> None:
        self.url, self.schema, self.pool_max, self.connect_timeout_s = url, schema, pool_max, connect_timeout_s
        self._pool: asyncpg.Pool | None = None
        self._lock = asyncio.Lock()
        self._failed_at = 0.0

    @property
    def configured(self) -> bool:
        return bool(self.url)

    async def pool(self) -> asyncpg.Pool:
        if self._pool is not None:
            return self._pool
        async with self._lock:
            if self._pool is not None:
                return self._pool
            if time.monotonic() - self._failed_at < RETRY_COOLDOWN_S:
                raise ConnectionError("knowledge database unavailable (recent connection failure)")
            try:
                search_path = f"{self.schema},public" if self.schema else None
                settings = {"search_path": search_path} if search_path else None
                pool = await asyncpg.create_pool(
                    self.url, min_size=1, max_size=self.pool_max, timeout=self.connect_timeout_s,
                    server_settings=settings, command_timeout=10)
                await self._migrate(pool)
            except (OSError, asyncpg.PostgresError, asyncio.TimeoutError) as e:
                self._failed_at = time.monotonic()
                log.warning("knowledge_db_unavailable", extra={"error": type(e).__name__})
                raise ConnectionError("knowledge database unavailable") from e
            self._pool = pool
            log.info("knowledge_db_ready")
            return pool

    async def _migrate(self, pool: asyncpg.Pool) -> None:
        """`alembic upgrade head`, run in a worker thread (Alembic is synchronous and starts its own event loop)."""
        await asyncio.to_thread(upgrade_head, self.url, self.schema)

    async def close(self) -> None:
        pool, self._pool = self._pool, None
        if pool is not None:
            await pool.close()
