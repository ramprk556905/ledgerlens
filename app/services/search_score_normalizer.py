"""Score normalization for hybrid search.

Semantic (cosine-based) and keyword (lexical) scores live on different scales,
so they cannot be combined directly without letting one system dominate purely
because of its raw range. This module maps a candidate set's raw scores into a
comparable ``[0, 1]`` range before fusion.

Two deterministic, offline methods are provided:

* ``min_max`` (default): rescales scores linearly within the candidate set.
* ``rank``: reciprocal-rank scoring, robust to score-distribution outliers.

All functions are pure and independent of any database or provider.
"""

from typing import TypeVar

MIN_MAX = "min_max"
RANK = "rank"

# Reciprocal-rank smoothing constant (RRF-style); keeps early ranks well
# separated while damping the long tail.
_RANK_CONSTANT = 60

_K = TypeVar("_K")


def normalize_scores(scores: list[float], *, mode: str = MIN_MAX) -> list[float]:
    """Return ``scores`` normalized into ``[0, 1]`` using the given ``mode``.

    Edge cases are handled deterministically:

    * An empty input returns an empty list.
    * A single candidate, or a set whose scores are all equal, maps to ``1.0``
      when the shared value is positive and ``0.0`` otherwise (never dividing by
      zero).
    * ``min_max`` is order-independent; ``rank`` depends only on relative order.
    """
    if mode == RANK:
        return _rank_normalize(scores)
    return _min_max_normalize(scores)


def _min_max_normalize(scores: list[float]) -> list[float]:
    if not scores:
        return []
    lowest = min(scores)
    highest = max(scores)
    span = highest - lowest
    if span <= 0.0:
        # All scores are equal: positive shared value ranks top, else bottom.
        fill = 1.0 if highest > 0.0 else 0.0
        return [fill for _ in scores]
    return [(score - lowest) / span for score in scores]


def _rank_normalize(scores: list[float]) -> list[float]:
    if not scores:
        return []
    # Rank by descending score; ties share the position of their first
    # occurrence so equal scores receive equal normalized values.
    order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    rank_by_index: dict[int, int] = {}
    previous_score: float | None = None
    current_rank = 0
    for position, index in enumerate(order, start=1):
        score = scores[index]
        if previous_score is None or score != previous_score:
            current_rank = position
            previous_score = score
        rank_by_index[index] = current_rank
    return [1.0 / (_RANK_CONSTANT + rank_by_index[index]) for index in range(len(scores))]


def normalize_by_key(raw_by_key: dict[_K, float], *, mode: str = MIN_MAX) -> dict[_K, float]:
    """Normalize a mapping of ``key -> raw score`` into ``key -> [0, 1] score``.

    The candidate set is normalized as a whole; iteration order does not affect
    the resulting values for a given key.
    """
    if not raw_by_key:
        return {}
    keys = list(raw_by_key.keys())
    normalized = normalize_scores([raw_by_key[key] for key in keys], mode=mode)
    return dict(zip(keys, normalized, strict=True))
