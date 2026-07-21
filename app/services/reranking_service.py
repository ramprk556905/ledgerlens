"""Deterministic re-ranking of hybrid-search candidates.

Consumes already-retrieved hybrid candidates and re-scores them using
explainable financial-document signals: exact-year matches, financial-term
matches, a numeric-table bonus, section and title matches, a result-type
preference, and page proximity. It is pure — no database, embedding, LLM, or
network access — and every bonus weight comes from configuration rather than
being hardcoded in the scoring logic.
"""

import re
from dataclasses import dataclass

from app.config import Settings
from app.repositories.search_repository import TABLE_SUMMARY
from app.services.hybrid_fusion import HybridCandidate
from app.services.query_classifier import QueryClassification
from app.services.query_profiles import SECTION_ALIASES, RetrievalProfile

_PROXIMITY_FACTORS = {0: 1.0, 1: 0.5, 2: 0.25}


@dataclass(frozen=True)
class RankingSignals:
    """Explainable per-result ranking contributions."""

    exact_year_match: float = 0.0
    financial_term_match: float = 0.0
    numeric_table_bonus: float = 0.0
    section_match: float = 0.0
    title_match: float = 0.0
    result_type_bonus: float = 0.0
    page_proximity: float = 0.0


@dataclass(frozen=True)
class RerankedCandidate:
    """A hybrid candidate with its re-rank score and signal breakdown."""

    candidate: HybridCandidate
    rerank_score: float
    ranking_signals: RankingSignals


class ReRankingService:
    """Re-scores and re-orders hybrid candidates using deterministic signals."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def rerank(
        self,
        classification: QueryClassification,
        candidates: list[HybridCandidate],
        *,
        profile: RetrievalProfile,
        query_text: str,
        top_k: int,
        minimum_score: float,
    ) -> list[RerankedCandidate]:
        """Return up to ``top_k`` re-ranked candidates in stable order."""
        if not candidates:
            return []

        implied_sections = self._implied_sections(query_text.lower())
        year_patterns = [(year, re.compile(rf"\b{year}\b")) for year in classification.years]
        # Page-proximity anchor: the page of the top pre-rerank (highest-hybrid)
        # candidate. Candidates arrive ordered by hybrid score.
        anchor_page = candidates[0].page_number

        scored = [
            self._score(c, classification, profile, implied_sections, year_patterns, anchor_page)
            for c in candidates
        ]
        scored = [item for item in scored if item.rerank_score >= minimum_score]
        scored.sort(
            key=lambda item: (
                -item.rerank_score,
                -item.candidate.hybrid_score,
                -item.ranking_signals.exact_year_match,
                -item.ranking_signals.financial_term_match,
                item.candidate.page_number if item.candidate.page_number is not None else 1_000_000,
                item.candidate.result_type,
                str(item.candidate.source_id),
            )
        )
        return scored[:top_k]

    def _score(
        self,
        candidate: HybridCandidate,
        classification: QueryClassification,
        profile: RetrievalProfile,
        implied_sections: list[str],
        year_patterns: list[tuple[int, re.Pattern[str]]],
        anchor_page: int | None,
    ) -> RerankedCandidate:
        settings = self.settings
        title_lower = (candidate.title or "").lower()
        section_lower = (candidate.section_title or "").lower()
        combined = f"{candidate.content} {title_lower} {section_lower}".lower()

        signals = RankingSignals(
            exact_year_match=self._year_signal(year_patterns, combined),
            financial_term_match=self._term_signal(
                classification.financial_terms, combined, settings.rerank_financial_term_bonus
            ),
            numeric_table_bonus=self._numeric_table_signal(candidate, classification, profile),
            section_match=self._section_signal(implied_sections, f"{section_lower} {title_lower}"),
            title_match=self._term_signal(
                classification.financial_terms, title_lower, settings.rerank_title_match_bonus
            ),
            result_type_bonus=(
                settings.rerank_result_type_bonus
                if profile.preferred_result_type == candidate.result_type
                else 0.0
            ),
            page_proximity=self._proximity_signal(candidate.page_number, anchor_page),
        )
        raw = candidate.hybrid_score * settings.rerank_hybrid_base_weight + (
            signals.exact_year_match
            + signals.financial_term_match
            + signals.numeric_table_bonus
            + signals.section_match
            + signals.title_match
            + signals.result_type_bonus
            + signals.page_proximity
        )
        return RerankedCandidate(
            candidate=candidate,
            rerank_score=min(1.0, max(0.0, raw)),
            ranking_signals=signals,
        )

    def _year_signal(self, year_patterns: list[tuple[int, re.Pattern[str]]], text: str) -> float:
        if not year_patterns:
            return 0.0
        matched = sum(1 for _, pattern in year_patterns if pattern.search(text))
        return (matched / len(year_patterns)) * self.settings.rerank_exact_year_bonus

    @staticmethod
    def _term_signal(terms: tuple[str, ...], text: str, bonus: float) -> float:
        if not terms or not text:
            return 0.0
        matched = sum(1 for term in terms if term in text)
        return (matched / len(terms)) * bonus

    def _numeric_table_signal(
        self,
        candidate: HybridCandidate,
        classification: QueryClassification,
        profile: RetrievalProfile,
    ) -> float:
        if not profile.table_bonus_enabled or candidate.result_type != TABLE_SUMMARY:
            return 0.0
        has_numeric_signal = bool(
            classification.years
            or classification.numbers
            or classification.percentages
            or classification.currency_values
            or classification.financial_terms
        )
        return self.settings.rerank_numeric_table_bonus if has_numeric_signal else 0.0

    def _section_signal(self, implied_sections: list[str], haystack: str) -> float:
        if not implied_sections or not haystack.strip():
            return 0.0
        for canonical in implied_sections:
            if any(alias in haystack for alias in SECTION_ALIASES[canonical]):
                return self.settings.rerank_section_match_bonus
        return 0.0

    def _proximity_signal(self, page_number: int | None, anchor_page: int | None) -> float:
        if page_number is None or anchor_page is None:
            return 0.0
        factor = _PROXIMITY_FACTORS.get(abs(page_number - anchor_page), 0.0)
        return factor * self.settings.rerank_page_proximity_bonus

    @staticmethod
    def _implied_sections(query_lower: str) -> list[str]:
        return [
            canonical
            for canonical, aliases in SECTION_ALIASES.items()
            if any(alias in query_lower for alias in aliases)
        ]
