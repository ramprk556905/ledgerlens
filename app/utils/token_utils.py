"""Token-counting helpers.

Delegates to the deterministic default tokenizer in :mod:`app.chunking.tokenizer`
so paragraph metadata and chunk budgeting share a single, consistent token
definition. The default tokenizer is an offline, dependency-free approximation.
"""

from app.chunking.tokenizer import get_default_tokenizer


def estimate_tokens(text: str) -> int:
    """Return the token count for ``text`` using the default tokenizer."""
    if not text:
        return 0
    return get_default_tokenizer().count(text)
