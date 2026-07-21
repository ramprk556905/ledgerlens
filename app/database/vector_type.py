"""Portable embedding-vector column type.

Provides a column type that maps to a pgvector ``vector(dim)`` column on
PostgreSQL and to a portable JSON column elsewhere (for example the in-memory
SQLite database used by the test suite). Storing the vector as a JSON list on
SQLite keeps schema creation and round-tripping working without pgvector, while
production continues to use the native vector type and its similarity
operators.
"""

from pgvector.sqlalchemy import Vector
from sqlalchemy.types import JSON, TypeEngine


def embedding_column_type(dimension: int) -> TypeEngine:
    """Return a vector column type of the given dimension.

    Uses pgvector's ``Vector`` on PostgreSQL and a JSON list on other dialects
    so the same model definition works against both PostgreSQL and SQLite.
    """
    return Vector(dimension).with_variant(JSON(), "sqlite")
