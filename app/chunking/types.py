"""Chunking data structures and configuration."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ChunkingConfig:
    """Validated token budgets that govern chunk creation.

    Attributes:
        target_tokens: Preferred chunk size; accumulation stops once reached.
        overlap_tokens: Tokens of trailing context carried into the next chunk.
        max_tokens: Upper bound per chunk (except a single indivisible unit).
        min_tokens: Minimum size below which a trailing chunk is merged back.
    """

    target_tokens: int
    overlap_tokens: int
    max_tokens: int
    min_tokens: int


@dataclass(frozen=True)
class Chunk:
    """A single generated chunk with offsets into the source paragraph text."""

    chunk_index: int
    text: str
    search_text: str
    start_char: int
    end_char: int
    token_count: int
