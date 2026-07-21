"""Result fusion and result-type balancing for hybrid search.

Combines independently retrieved semantic and keyword candidates into a single
ranked list. Fusion is a pure, deterministic transformation: it normalizes each
candidate set's scores, merges duplicate sources by ``(result_type, source_id)``,
computes a weighted hybrid score, and (optionally) reserves slots for each
requested result type without ever altering the underlying scores.

This module performs no database or provider access; the hybrid service feeds it
already-retrieved candidates.
"""

from dataclasses import dataclass, field
from uuid import UUID

from app.core.logging import get_logger
from app.repositories.search_repository import TABLE_SUMMARY, TEXT_CHUNK
from app.services.search_score_normalizer import normalize_by_key

logger = get_logger(__name__)


@dataclass(frozen=True)
class ComponentHit:
    """A single candidate from one retrieval system, with provenance."""

    result_type: str
    source_id: UUID
    document_id: UUID
    page_id: UUID | None
    page_number: int | None
    paragraph_id: UUID | None
    table_id: UUID | None
    section_title: str | None
    title: str | None
    content: str
    raw_score: float
    matched_terms: list[str] = field(default_factory=list)
    match_type: str | None = None


@dataclass
class HybridCandidate:
    """A fused hybrid-search candidate carrying both component scores."""

    result_type: str
    source_id: UUID
    document_id: UUID
    page_id: UUID | None
    page_number: int | None
    paragraph_id: UUID | None
    table_id: UUID | None
    section_title: str | None
    title: str | None
    content: str
    raw_semantic_score: float
    raw_keyword_score: float
    normalized_semantic_score: float
    normalized_keyword_score: float
    hybrid_score: float
    matched_terms: list[str]
    match_type: str | None
    has_semantic: bool
    has_keyword: bool


def _key(hit: ComponentHit) -> tuple[str, UUID]:
    return (hit.result_type, hit.source_id)


def _check_provenance(semantic: ComponentHit, keyword: ComponentHit) -> None:
    """Log a safe warning if a merged source's provenance disagrees."""
    fields = (
        "document_id",
        "page_id",
        "page_number",
        "paragraph_id",
        "table_id",
        "section_title",
    )
    conflicts = [name for name in fields if getattr(semantic, name) != getattr(keyword, name)]
    if conflicts:
        logger.warning(
            "hybrid provenance mismatch on merged source",
            extra={
                "result_type": semantic.result_type,
                "conflicting_fields": conflicts,
            },
        )


def fuse(
    semantic: list[ComponentHit],
    keyword: list[ComponentHit],
    *,
    semantic_weight: float,
    keyword_weight: float,
    normalization_mode: str,
    both_match_bonus: float = 0.0,
) -> list[HybridCandidate]:
    """Merge and score semantic and keyword candidates into hybrid candidates.

    Scores are normalized within each candidate set before weighting, so neither
    system dominates because of its raw scale. A source missing from one system
    contributes a normalized component score of ``0`` for that system rather than
    being discarded.
    """
    semantic_raw = {_key(hit): hit.raw_score for hit in semantic}
    keyword_raw = {_key(hit): hit.raw_score for hit in keyword}
    semantic_norm = normalize_by_key(semantic_raw, mode=normalization_mode)
    keyword_norm = normalize_by_key(keyword_raw, mode=normalization_mode)

    semantic_by_key = {_key(hit): hit for hit in semantic}
    keyword_by_key = {_key(hit): hit for hit in keyword}

    candidates: list[HybridCandidate] = []
    for key in {*semantic_by_key, *keyword_by_key}:
        sem = semantic_by_key.get(key)
        kw = keyword_by_key.get(key)
        if sem is not None and kw is not None:
            _check_provenance(sem, kw)

        # Prefer the keyword hit for display fields (it carries title, matched
        # terms, and match type); fall back to the semantic hit's provenance.
        primary = kw or sem
        assert primary is not None  # union guarantees at least one is present

        norm_sem = semantic_norm.get(key, 0.0)
        norm_kw = keyword_norm.get(key, 0.0)
        hybrid = norm_sem * semantic_weight + norm_kw * keyword_weight
        if sem is not None and kw is not None and both_match_bonus > 0.0:
            hybrid += both_match_bonus
        hybrid = min(1.0, max(0.0, hybrid))

        candidates.append(
            HybridCandidate(
                result_type=primary.result_type,
                source_id=primary.source_id,
                document_id=primary.document_id,
                page_id=primary.page_id,
                page_number=primary.page_number,
                paragraph_id=primary.paragraph_id,
                table_id=primary.table_id,
                section_title=primary.section_title,
                title=(kw.title if kw is not None else sem.title if sem else None),
                content=primary.content,
                raw_semantic_score=sem.raw_score if sem is not None else 0.0,
                raw_keyword_score=kw.raw_score if kw is not None else 0.0,
                normalized_semantic_score=norm_sem,
                normalized_keyword_score=norm_kw,
                hybrid_score=hybrid,
                matched_terms=list(kw.matched_terms) if kw is not None else [],
                match_type=kw.match_type if kw is not None else None,
                has_semantic=sem is not None,
                has_keyword=kw is not None,
            )
        )
    return candidates


def order_candidates(candidates: list[HybridCandidate]) -> list[HybridCandidate]:
    """Return candidates in the deterministic hybrid ranking order."""
    return sorted(
        candidates,
        key=lambda c: (
            -c.hybrid_score,
            0 if (c.has_semantic and c.has_keyword) else 1,
            -max(c.normalized_semantic_score, c.normalized_keyword_score),
            c.page_number if c.page_number is not None else 1_000_000,
            c.result_type,
            str(c.source_id),
        ),
    )


def balance_candidates(
    ordered: list[HybridCandidate],
    *,
    top_k: int,
    requested_types: set[str],
    min_text: int,
    min_table: int,
    enabled: bool,
) -> list[HybridCandidate]:
    """Select up to ``top_k`` candidates, reserving slots per result type.

    Balancing affects selection only; it never changes hybrid scores and never
    includes a candidate that was already filtered out. The returned list stays
    in hybrid ranking order. Reservation applies only when both result types are
    requested and ``top_k`` can accommodate the minimums.
    """
    if len(ordered) <= top_k:
        return list(ordered)

    both_requested = TEXT_CHUNK in requested_types and TABLE_SUMMARY in requested_types
    if not (enabled and both_requested) or top_k < (min_text + min_table):
        return ordered[:top_k]

    selected: list[HybridCandidate] = []
    selected_keys: set[tuple[str, UUID]] = set()

    def take(candidate: HybridCandidate) -> None:
        selected.append(candidate)
        selected_keys.add((candidate.result_type, candidate.source_id))

    # Reserve the minimum slots for each type from the top of the ranked list.
    text_reserved = 0
    table_reserved = 0
    for candidate in ordered:
        if len(selected) >= top_k:
            break
        if candidate.result_type == TEXT_CHUNK and text_reserved < min_text:
            take(candidate)
            text_reserved += 1
        elif candidate.result_type == TABLE_SUMMARY and table_reserved < min_table:
            take(candidate)
            table_reserved += 1

    # Fill remaining slots by overall rank, skipping already-selected sources.
    for candidate in ordered:
        if len(selected) >= top_k:
            break
        if (candidate.result_type, candidate.source_id) in selected_keys:
            continue
        take(candidate)

    return order_candidates(selected)
