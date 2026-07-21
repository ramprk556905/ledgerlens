"""Sentence-aware overlap selection.

Given the units that formed a chunk, determine the index of the first unit to
carry into the next chunk so that trailing context (up to the configured
overlap budget) is repeated. Progress is always guaranteed to avoid infinite
loops.
"""


def overlap_start_index(
    unit_tokens: list[int],
    chosen: list[int],
    overlap_tokens: int,
    current_start: int,
    next_index: int,
) -> int:
    """Return the index at which the next chunk should begin.

    Args:
        unit_tokens: Token count for every unit, indexed by unit position.
        chosen: Indices of the units that formed the current chunk.
        overlap_tokens: Configured overlap budget in tokens.
        current_start: Index the current chunk started at (for progress guard).
        next_index: Index immediately after the current chunk (no-overlap case).

    Returns:
        The starting unit index for the next chunk. Always greater than
        ``current_start`` to guarantee forward progress.
    """
    if overlap_tokens <= 0 or not chosen:
        return next_index

    accumulated = 0
    start_index = next_index
    for index in reversed(chosen):
        tokens = unit_tokens[index]
        if accumulated + tokens > overlap_tokens:
            break
        accumulated += tokens
        start_index = index

    # Guarantee forward progress: never restart at or before the current start.
    if start_index <= current_start:
        start_index = current_start + 1
    return start_index
