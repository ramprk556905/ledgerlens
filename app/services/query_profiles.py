"""Centralized retrieval profiles and section aliases for query-aware search.

Each :class:`QueryType` maps to a :class:`RetrievalProfile` describing how
hybrid retrieval should be biased (semantic/keyword weighting, preferred result
type, and whether the numeric-table bonus applies). Keeping these values in one
place avoids scattering weight constants across services. Section aliases are
also centralized here so section-match scoring recognizes common financial
statement sections regardless of phrasing.
"""

from dataclasses import dataclass

from app.repositories.search_repository import TABLE_SUMMARY, TEXT_CHUNK
from app.services.query_classifier import QueryType


@dataclass(frozen=True)
class RetrievalProfile:
    """How retrieval and re-ranking should be biased for a query type."""

    semantic_weight: float
    keyword_weight: float
    preferred_result_type: str | None
    table_bonus_enabled: bool


PROFILES: dict[QueryType, RetrievalProfile] = {
    QueryType.NARRATIVE: RetrievalProfile(0.70, 0.30, TEXT_CHUNK, False),
    QueryType.TABLE_LOOKUP: RetrievalProfile(0.35, 0.65, TABLE_SUMMARY, True),
    QueryType.COMPARISON: RetrievalProfile(0.45, 0.55, TABLE_SUMMARY, True),
    QueryType.CALCULATION: RetrievalProfile(0.35, 0.65, TABLE_SUMMARY, True),
    QueryType.TREND: RetrievalProfile(0.60, 0.40, TABLE_SUMMARY, True),
    QueryType.DEFINITION: RetrievalProfile(0.75, 0.25, TEXT_CHUNK, False),
    QueryType.RISK_ANALYSIS: RetrievalProfile(0.65, 0.35, TEXT_CHUNK, False),
    QueryType.SUMMARY: RetrievalProfile(0.75, 0.25, TEXT_CHUNK, False),
}

# Canonical section -> alias phrases (lowercase). Used for section-match scoring
# and to detect when a query strongly implies a particular section.
SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "risk factors": ("risk factors", "risks", "risk"),
    "liquidity": ("liquidity", "liquidity and capital resources"),
    "management discussion and analysis": (
        "md&a",
        "management discussion",
        "management discussion and analysis",
        "management's discussion and analysis",
    ),
    "financial statements": (
        "financial statements",
        "consolidated statements",
        "income statement",
        "balance sheet",
        "statement of operations",
    ),
    "notes": ("notes", "notes to the financial statements"),
    "business": ("business", "business overview"),
    "cash flow": ("cash flow", "cash flows", "statement of cash flows"),
    "debt": ("debt", "long-term debt", "borrowings"),
    "revenue recognition": ("revenue recognition",),
}


def get_profile(query_type: QueryType) -> RetrievalProfile:
    """Return the retrieval profile for a query type (narrative as fallback)."""
    return PROFILES.get(query_type, PROFILES[QueryType.NARRATIVE])


def effective_weights(profile: RetrievalProfile) -> tuple[float, float]:
    """Return ``(semantic, keyword)`` profile weights normalized to sum 1.0."""
    total = profile.semantic_weight + profile.keyword_weight
    if total <= 0:
        # Defensive: profiles are defined with positive weights, but never divide
        # by zero if that ever changes.
        return (0.5, 0.5)
    return (profile.semantic_weight / total, profile.keyword_weight / total)
