"""Live PostgreSQL + pgvector integration tests.

Marked ``postgres`` so they can be selected with ``pytest -m postgres`` in CI and
excluded with ``pytest -m "not postgres"`` locally. Each test skips cleanly when
PostgreSQL is not reachable or the schema has not been migrated, so the default
offline test run is unaffected. CI applies ``alembic upgrade head`` before
running these.
"""

from collections.abc import AsyncIterator

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

pytestmark = pytest.mark.postgres


@pytest.fixture()
async def pg_engine() -> AsyncIterator[AsyncEngine]:
    """Yield an engine bound to a migrated PostgreSQL database, or skip."""
    from app.config import get_settings

    settings = get_settings()
    if make_url(settings.database_url).get_backend_name() != "postgresql":
        pytest.skip("DATABASE_URL is not PostgreSQL")

    engine = create_async_engine(settings.database_url)
    try:
        async with engine.connect() as conn:
            has_schema = await conn.execute(text("SELECT to_regclass('public.text_chunks')"))
            if has_schema.scalar_one_or_none() is None:
                pytest.skip("PostgreSQL schema not migrated")
    except Exception:  # noqa: BLE001 - unreachable database -> skip, never fail
        await engine.dispose()
        pytest.skip("PostgreSQL is not reachable")
    yield engine
    await engine.dispose()


async def test_pgvector_extension_installed(pg_engine: AsyncEngine) -> None:
    async with pg_engine.connect() as conn:
        result = await conn.execute(
            text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
        )
    assert result.scalar_one_or_none() == "vector"


async def test_embedding_vector_columns_exist(pg_engine: AsyncEngine) -> None:
    async with pg_engine.connect() as conn:
        result = await conn.execute(
            text(
                "SELECT udt_name FROM information_schema.columns "
                "WHERE table_name = 'text_chunks' AND column_name = 'embedding'"
            )
        )
    assert result.scalar_one_or_none() == "vector"


async def test_search_vector_tsvector_columns_exist(pg_engine: AsyncEngine) -> None:
    async with pg_engine.connect() as conn:
        result = await conn.execute(
            text(
                "SELECT udt_name FROM information_schema.columns "
                "WHERE table_name = 'table_summaries' AND column_name = 'search_vector'"
            )
        )
    assert result.scalar_one_or_none() == "tsvector"


async def test_vector_and_gin_indexes_exist(pg_engine: AsyncEngine) -> None:
    async with pg_engine.connect() as conn:
        result = await conn.execute(
            text("SELECT indexname FROM pg_indexes WHERE schemaname = 'public'")
        )
        index_names = {row[0] for row in result}
    assert "ix_text_chunks_embedding" in index_names
    assert "ix_text_chunks_search_vector" in index_names
    assert "ix_table_summaries_search_vector" in index_names


async def test_full_text_query_compiles_and_runs(pg_engine: AsyncEngine) -> None:
    async with pg_engine.connect() as conn:
        result = await conn.execute(
            text(
                "SELECT count(*) FROM text_chunks "
                "WHERE search_vector @@ websearch_to_tsquery('english', :q)"
            ),
            {"q": "revenue"},
        )
    assert result.scalar_one() >= 0
