"""Citation extraction and validation for grounded answers.

Turns ``[SOURCE n]`` markers (and any structured source numbers returned by the
provider) into validated citation objects. Every citation must map to a source
that was actually placed in the context and must belong to the requested
document; unknown, out-of-range, or wrong-document markers are dropped. Citations
are de-duplicated and ordered by first appearance in the answer. The service
never fabricates a citation for evidence the answer did not cite.
"""

import re
from dataclasses import dataclass
from uuid import UUID

from app.core.logging import get_logger
from app.services.context_builder import ContextSource

logger = get_logger(__name__)

_MARKER_RE = re.compile(r"\[SOURCE\s+(\d+)\]", re.IGNORECASE)


@dataclass(frozen=True)
class Citation:
    """A validated citation referencing one context source."""

    source_type: str
    source_id: UUID
    page_number: int | None
    section_title: str | None
    title: str | None
    evidence_excerpt: str
    source_marker: str


class CitationService:
    """Extracts and validates answer citations against the built context."""

    def extract_markers(self, text: str) -> list[int]:
        """Return cited source numbers in first-appearance order (de-duplicated)."""
        seen: set[int] = set()
        ordered: list[int] = []
        for match in _MARKER_RE.finditer(text):
            number = int(match.group(1))
            if number not in seen:
                seen.add(number)
                ordered.append(number)
        return ordered

    def build_citations(
        self,
        *,
        answer_text: str,
        provider_numbers: list[int],
        sources: list[ContextSource],
        document_id: UUID,
    ) -> list[Citation]:
        """Return validated, ordered citations for the answer.

        Numbers cited in the answer prose take priority (first-appearance order);
        any additional provider-reported numbers are appended in ascending order.
        Each number is validated against the context sources and the requested
        document before becoming a citation.
        """
        by_number = {source.source_number: source for source in sources}

        ordered_numbers = self.extract_markers(answer_text)
        for number in sorted(set(provider_numbers)):
            if number not in ordered_numbers:
                ordered_numbers.append(number)

        citations: list[Citation] = []
        for number in ordered_numbers:
            source = by_number.get(number)
            if source is None:
                logger.warning("dropping citation for unknown source marker")
                continue
            evidence = source.evidence
            if evidence.document_id != document_id:
                logger.warning("dropping citation for a source from another document")
                continue
            citations.append(
                Citation(
                    source_type=evidence.evidence_type,
                    source_id=evidence.source_id,
                    page_number=evidence.page_number,
                    section_title=evidence.section_title,
                    title=evidence.title,
                    evidence_excerpt=source.excerpt,
                    source_marker=f"SOURCE {number}",
                )
            )
        return citations
