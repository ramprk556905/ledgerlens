"""Readiness checks for the health endpoints.

Performs only safe, read-only checks and never calls an external provider over
the network. Database checks run under a timeout so a slow or unreachable
database cannot hang the readiness probe. Provider readiness is reported purely
from configuration (a lazily-buildable client), so no embedding or answer API
call is made.
"""

import asyncio
import os

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.logging import get_logger
from app.services.answer_client import build_answer_client
from app.services.embedding_client import build_embedding_client

logger = get_logger(__name__)


class HealthService:
    """Runs readiness checks against the database, filesystem, and config."""

    def __init__(self, session: AsyncSession, settings: Settings) -> None:
        self.session = session
        self.settings = settings

    async def readiness(self) -> tuple[bool, dict[str, str]]:
        """Return ``(ready, checks)`` describing each readiness dimension."""
        checks: dict[str, str] = {}

        is_postgres = self.session.bind is not None and (
            self.session.bind.dialect.name == "postgresql"
        )

        database_ok = await self._check_database()
        checks["database"] = "ok" if database_ok else "error"

        upload_ok = self._check_upload_directory()
        checks["upload_directory"] = "ok" if upload_ok else "error"

        pgvector_ok = True
        if is_postgres:
            pgvector_ok = await self._check_pgvector()
            checks["pgvector"] = "ok" if pgvector_ok else "error"
            checks["migration"] = await self._check_migration()
        else:
            checks["pgvector"] = "skipped"

        checks["embedding_provider"] = (
            "configured" if build_embedding_client(self.settings) is not None else "not_configured"
        )
        checks["answer_provider"] = (
            "configured" if build_answer_client(self.settings) is not None else "not_configured"
        )

        migration_ok = checks.get("migration", "ok") != "mismatch"
        ready = database_ok and upload_ok and pgvector_ok and migration_ok
        return ready, checks

    async def _check_database(self) -> bool:
        try:
            await asyncio.wait_for(
                self.session.execute(text("SELECT 1")),
                timeout=self.settings.health_database_timeout_seconds,
            )
            return True
        except Exception:  # noqa: BLE001 - readiness must never raise
            logger.warning("readiness database check failed")
            return False

    async def _check_pgvector(self) -> bool:
        try:
            result = await asyncio.wait_for(
                self.session.execute(
                    text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
                ),
                timeout=self.settings.health_database_timeout_seconds,
            )
            return result.scalar_one_or_none() == "vector"
        except Exception:  # noqa: BLE001 - readiness must never raise
            logger.warning("readiness pgvector check failed")
            return False

    async def _check_migration(self) -> str:
        try:
            result = await asyncio.wait_for(
                self.session.execute(text("SELECT version_num FROM alembic_version")),
                timeout=self.settings.health_database_timeout_seconds,
            )
            revision = result.scalar_one_or_none()
        except Exception:  # noqa: BLE001 - table may be absent; treat as unknown
            return "unknown"
        if revision is None:
            return "unknown"
        return "ok" if revision == self.settings.expected_migration_revision else "mismatch"

    def _check_upload_directory(self) -> bool:
        directory = self.settings.upload_directory
        return os.path.isdir(directory) and os.access(directory, os.W_OK)
