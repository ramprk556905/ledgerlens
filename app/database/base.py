"""Declarative base for all SQLAlchemy ORM models.

Models across the project inherit from :class:`Base` so that a single
``MetaData`` object drives migrations and schema creation.
"""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Shared declarative base for ORM models."""
