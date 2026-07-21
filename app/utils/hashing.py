"""File hashing helpers.

Provides incremental SHA-256 hashing so large files can be hashed while being
streamed to disk without loading the entire file into memory.
"""

import hashlib


def compute_sha256(data: bytes) -> str:
    """Return the hexadecimal SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def new_sha256() -> "hashlib._Hash":
    """Return a fresh SHA-256 hasher for incremental updates."""
    return hashlib.sha256()
