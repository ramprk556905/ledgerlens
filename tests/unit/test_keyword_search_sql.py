"""Compilation tests for the PostgreSQL keyword-search SQL.

These tests do not require a live PostgreSQL server. They drive the repository
with a fake session that reports the ``postgresql`` dialect, capture the
SQLAlchemy statements it builds, and compile them with the PostgreSQL dialect to
assert the expected full-text constructs are present. Live full-text behaviour
is intentionally not asserted here.
"""

from uuid import uuid4

from sqlalchemy.dialects import postgresql

from app.repositories.keyword_search_repository import (
    KeywordSearchFilters,
    KeywordSearchRepository,
)
from app.services.keyword_query import normalize_query, parse_query


class _FakeResult:
    def all(self):
        return []


class _FakeDialect:
    name = "postgresql"


class _FakeBind:
    dialect = _FakeDialect()


class _CapturingSession:
    """Minimal async-session stand-in that records executed statements."""

    def __init__(self) -> None:
        self.bind = _FakeBind()
        self.statements: list[object] = []

    async def execute(self, statement):
        self.statements.append(statement)
        return _FakeResult()


def _compiled(statement) -> str:
    return str(
        statement.compile(
            dialect=postgresql.dialect(),
            compile_kwargs={"literal_binds": False},
        )
    )


async def _capture(query: str) -> list[str]:
    session = _CapturingSession()
    repo = KeywordSearchRepository(session)  # type: ignore[arg-type]
    await repo.search(
        parse_query(normalize_query(query)),
        filters=KeywordSearchFilters(document_id=uuid4()),
        language="english",
        limit=10,
    )
    return [_compiled(statement).lower() for statement in session.statements]


async def test_pg_sql_uses_full_text_constructs() -> None:
    compiled = await _capture("net income")
    assert compiled, "expected at least one statement to be built"
    combined = "\n".join(compiled)
    assert "websearch_to_tsquery" in combined
    assert "ts_rank_cd" in combined
    assert "@@" in combined
    assert "search_vector" in combined


async def test_pg_sql_filters_by_document_and_limits() -> None:
    compiled = await _capture("revenue")
    combined = "\n".join(compiled)
    assert "document_id" in combined
    assert "limit" in combined


async def test_pg_sql_parameterizes_query_text() -> None:
    # The user query must never be inlined; it is passed as a bound parameter.
    compiled = await _capture("net income")
    combined = "\n".join(compiled)
    assert "net income" not in combined
