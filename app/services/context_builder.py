"""Evidence expansion and token-budgeted context assembly for answering.

Small chunks drive retrieval, but the answer generator must receive complete
paragraphs and complete structured tables. This builder expands reranked
candidates into full-paragraph and full-table evidence (bulk-fetched to avoid
N+1 queries), deduplicates by paragraph/table identity, and formats the evidence
into ``[SOURCE n]`` blocks within a deterministic token budget. It never calls
the LLM and never alters financial values: truncation is sentence-aware for
paragraphs and row-aware (headers always kept, query-relevant rows preferred,
explicit marker) for tables.
"""

from dataclasses import dataclass, field
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chunking.sentence_splitter import split_sentences
from app.chunking.tokenizer import get_default_tokenizer
from app.config import Settings
from app.core.logging import get_logger
from app.models.table import Table
from app.repositories.paragraph_repository import ParagraphRepository
from app.repositories.search_repository import TABLE_SUMMARY, TEXT_CHUNK
from app.repositories.table_repository import TableRepository
from app.services.query_classifier import QueryClassification
from app.services.reranking_service import RerankedCandidate

logger = get_logger(__name__)

PARAGRAPH = "paragraph"
TABLE = "table"

_TRUNCATION_SUFFIX = " […]"


@dataclass
class Evidence:
    """A single expanded evidence item (full paragraph or full table)."""

    evidence_type: str
    source_id: UUID
    document_id: UUID
    page_id: UUID | None
    page_number: int | None
    section_title: str | None
    title: str | None
    rerank_score: float
    hybrid_score: float
    matched_terms: list[str]
    paragraph_text: str | None = None
    table: Table | None = None


@dataclass(frozen=True)
class ContextSource:
    """An evidence item selected into the context under a stable source marker."""

    source_number: int
    evidence: Evidence
    excerpt: str
    truncated: bool


@dataclass(frozen=True)
class ContextResult:
    """The assembled context text and the sources it contains."""

    context_text: str
    sources: list[ContextSource] = field(default_factory=list)


class ContextBuilder:
    """Expands, deduplicates, and formats evidence within a token budget."""

    def __init__(self, session: AsyncSession, settings: Settings) -> None:
        self.settings = settings
        self.paragraphs = ParagraphRepository(session)
        self.tables = TableRepository(session)
        self.tokenizer = get_default_tokenizer()

    async def build(
        self,
        *,
        document_id: UUID,
        candidates: list[RerankedCandidate],
        classification: QueryClassification,
        system_tokens: int,
        question_tokens: int,
    ) -> ContextResult:
        """Return token-budgeted context and its ordered sources."""
        evidence = await self._expand(document_id, candidates)
        if not evidence:
            return ContextResult(context_text="", sources=[])

        available = (
            self.settings.answer_context_max_tokens
            - system_tokens
            - question_tokens
            - self.settings.answer_reserved_output_tokens
        )
        relevance = self._relevance_tokens(classification)

        sources: list[ContextSource] = []
        blocks: list[str] = []
        used = 0
        for item in evidence:
            if len(sources) >= self.settings.answer_max_evidence_items:
                break
            remaining = available - used
            if remaining <= 0:
                break
            source_number = len(sources) + 1
            formatted = self._format(item, source_number, remaining, relevance)
            if formatted is None:
                continue
            block, truncated = formatted
            used += self.tokenizer.count(block)
            blocks.append(block)
            sources.append(
                ContextSource(
                    source_number=source_number,
                    evidence=item,
                    excerpt=self._excerpt(item),
                    truncated=truncated,
                )
            )

        return ContextResult(context_text="\n\n".join(blocks), sources=sources)

    async def _expand(
        self, document_id: UUID, candidates: list[RerankedCandidate]
    ) -> list[Evidence]:
        """Deduplicate candidates by paragraph/table id and bulk-fetch sources."""
        order: list[tuple[str, UUID, RerankedCandidate]] = []
        seen: set[tuple[str, UUID]] = set()
        merged_terms: dict[tuple[str, UUID], list[str]] = {}

        for reranked in candidates:
            candidate = reranked.candidate
            if candidate.result_type == TEXT_CHUNK and candidate.paragraph_id is not None:
                key = (PARAGRAPH, candidate.paragraph_id)
            elif candidate.result_type == TABLE_SUMMARY and candidate.table_id is not None:
                key = (TABLE, candidate.table_id)
            else:
                continue
            if key in seen:
                for term in candidate.matched_terms:
                    if term not in merged_terms[key]:
                        merged_terms[key].append(term)
                continue
            seen.add(key)
            merged_terms[key] = list(candidate.matched_terms)
            order.append((key[0], key[1], reranked))

        paragraph_ids = [source_id for kind, source_id, _ in order if kind == PARAGRAPH]
        table_ids = [source_id for kind, source_id, _ in order if kind == TABLE]
        paragraphs = {p.id: p for p in await self.paragraphs.get_many_by_ids(paragraph_ids)}
        tables = {t.id: t for t in await self.tables.get_many_by_ids(table_ids)}

        evidence: list[Evidence] = []
        for kind, source_id, reranked in order:
            candidate = reranked.candidate
            terms = merged_terms[(kind, source_id)]
            if kind == PARAGRAPH:
                paragraph = paragraphs.get(source_id)
                if paragraph is None or paragraph.document_id != document_id:
                    logger.warning("skipping unresolved paragraph evidence")
                    continue
                evidence.append(
                    Evidence(
                        evidence_type=PARAGRAPH,
                        source_id=paragraph.id,
                        document_id=paragraph.document_id,
                        page_id=paragraph.page_id,
                        page_number=candidate.page_number,
                        section_title=paragraph.section_title,
                        title=None,
                        rerank_score=reranked.rerank_score,
                        hybrid_score=candidate.hybrid_score,
                        matched_terms=terms,
                        paragraph_text=paragraph.full_text,
                    )
                )
            else:
                table = tables.get(source_id)
                if table is None or table.document_id != document_id:
                    logger.warning("skipping unresolved table evidence")
                    continue
                evidence.append(
                    Evidence(
                        evidence_type=TABLE,
                        source_id=table.id,
                        document_id=table.document_id,
                        page_id=table.page_id,
                        page_number=table.source_page_number,
                        section_title=table.section_title,
                        title=table.table_title,
                        rerank_score=reranked.rerank_score,
                        hybrid_score=candidate.hybrid_score,
                        matched_terms=terms,
                        table=table,
                    )
                )
        return evidence

    def _format(
        self,
        evidence: Evidence,
        source_number: int,
        remaining_tokens: int,
        relevance: set[str],
    ) -> tuple[str, bool] | None:
        """Format one evidence block within ``remaining_tokens``, or ``None``."""
        header = self._header(evidence, source_number)
        header_tokens = self.tokenizer.count(header)
        content_budget = remaining_tokens - header_tokens - 1
        if content_budget <= 0:
            return None

        if evidence.evidence_type == PARAGRAPH:
            content, truncated = self._paragraph_content(
                evidence.paragraph_text or "", content_budget, relevance
            )
        else:
            assert evidence.table is not None
            result = self._table_content(evidence.table, content_budget, relevance)
            if result is None:
                return None
            content, truncated = result

        if not content.strip():
            return None
        return f"{header}\n\n{content}", truncated

    def _header(self, evidence: Evidence, source_number: int) -> str:
        type_label = "Table" if evidence.evidence_type == TABLE else "Paragraph"
        lines = [f"[SOURCE {source_number}]", f"Type: {type_label}"]
        if evidence.page_number is not None:
            lines.append(f"Page: {evidence.page_number}")
        if evidence.section_title:
            lines.append(f"Section: {evidence.section_title}")
        if evidence.title:
            lines.append(f"Title: {evidence.title}")
        lines.append(f"Source ID: {evidence.source_id}")
        return "\n".join(lines)

    def _paragraph_content(
        self, full_text: str, content_budget: int, relevance: set[str]
    ) -> tuple[str, bool]:
        """Return paragraph text within budget, truncated by whole sentences."""
        if self.tokenizer.count(full_text) <= content_budget:
            return full_text, False

        spans = split_sentences(full_text)
        if not spans:
            return self._safe_char_truncate(full_text, content_budget)

        anchor = self._anchor_sentence(full_text, spans, relevance)
        start = max(0, anchor - 1)
        selected_end = start
        used = 0
        for index in range(start, len(spans)):
            sentence = full_text[spans[index][0] : spans[index][1]]
            sentence_tokens = self.tokenizer.count(sentence) + 1
            if used + sentence_tokens > content_budget and index > start:
                break
            used += sentence_tokens
            selected_end = index + 1
            if used >= content_budget:
                break

        text = full_text[spans[start][0] : spans[selected_end - 1][1]].strip()
        truncated = start > 0 or selected_end < len(spans)
        if self.tokenizer.count(text) > content_budget:
            text, _ = self._safe_char_truncate(text, content_budget)
            truncated = True
        if truncated and not text.endswith("]"):
            text = text.rstrip() + _TRUNCATION_SUFFIX
        return text, truncated

    def _anchor_sentence(
        self, full_text: str, spans: list[tuple[int, int]], relevance: set[str]
    ) -> int:
        """Return the index of the first sentence containing a query signal."""
        if not relevance:
            return 0
        for index, (start, end) in enumerate(spans):
            lowered = full_text[start:end].lower()
            if any(token in lowered for token in relevance):
                return index
        return 0

    def _safe_char_truncate(self, text: str, content_budget: int) -> tuple[str, bool]:
        """Truncate at a whitespace boundary so numbers are never split."""
        spans = self.tokenizer.token_spans(text)
        if len(spans) <= content_budget:
            return text, False
        cut_char = spans[max(0, content_budget - 1)][1]
        boundary = text.rfind(" ", 0, cut_char)
        if boundary <= 0:
            boundary = cut_char
        return text[:boundary].rstrip() + _TRUNCATION_SUFFIX, True

    def _table_content(
        self, table: Table, content_budget: int, relevance: set[str]
    ) -> tuple[str, bool] | None:
        """Return table markdown within budget: headers always, relevant rows first."""
        headers = self._table_headers(table)
        rows = [[self._cap_cell(str(cell)) for cell in row] for row in (table.rows_json or [])]
        total_rows = len(rows)

        ordering = self._row_priority_order(rows, relevance)
        header_block = self._render_table(headers, [], table, total_rows, total_rows)
        if self.tokenizer.count(header_block) > content_budget:
            return None

        selected_indices: list[int] = []
        for index in ordering:
            if len(selected_indices) >= self.settings.answer_max_table_rows:
                break
            trial = sorted([*selected_indices, index])
            block = self._render_table(
                headers, [rows[i] for i in trial], table, len(trial), total_rows
            )
            if self.tokenizer.count(block) > content_budget:
                continue
            selected_indices = trial

        rendered = self._render_table(
            headers,
            [rows[i] for i in selected_indices],
            table,
            len(selected_indices),
            total_rows,
        )
        truncated = len(selected_indices) < total_rows
        return rendered, truncated

    def _render_table(
        self,
        headers: list[str],
        rows: list[list[str]],
        table: Table,
        included: int,
        total: int,
    ) -> str:
        lines: list[str] = []
        if headers:
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("| " + " | ".join("---" for _ in headers) + " |")
        for row in rows:
            lines.append("| " + " | ".join(row) + " |")
        if included < total:
            lines.append(f"[Table truncated: {included} of {total} rows included]")
        meta = []
        if table.units:
            meta.append(f"Units: {table.units}")
        if table.currency:
            meta.append(f"Currency: {table.currency}")
        if meta:
            lines.append(" ".join(meta))
        return "\n".join(lines)

    def _table_headers(self, table: Table) -> list[str]:
        headers = table.headers_json or {}
        flattened = headers.get("flattened_headers") or []
        if flattened:
            return [self._cap_cell(str(h)) for h in flattened]
        header_rows = headers.get("header_rows") or []
        if header_rows:
            return [self._cap_cell(str(h)) for h in header_rows[0]]
        return []

    def _row_priority_order(self, rows: list[list[str]], relevance: set[str]) -> list[int]:
        """Return row indices ordered by query relevance, preserving row order."""
        if not relevance:
            return list(range(len(rows)))
        relevant: list[int] = []
        others: list[int] = []
        for index, row in enumerate(rows):
            joined = " ".join(row).lower()
            (relevant if any(token in joined for token in relevance) else others).append(index)
        return relevant + others

    def _cap_cell(self, text: str) -> str:
        """Cap a cell to the configured length; never split without a marker."""
        limit = self.settings.answer_max_cell_length
        cleaned = text.replace("|", "/").replace("\n", " ").strip()
        if len(cleaned) <= limit:
            return cleaned
        return cleaned[:limit].rstrip() + "…"

    def _relevance_tokens(self, classification: QueryClassification) -> set[str]:
        tokens: set[str] = set()
        tokens.update(str(year) for year in classification.years)
        tokens.update(number.lower() for number in classification.numbers)
        tokens.update(term.lower() for term in classification.financial_terms)
        tokens.update(pct.rstrip("%").lower() for pct in classification.percentages)
        return {token for token in tokens if token}

    def _excerpt(self, evidence: Evidence) -> str:
        if evidence.evidence_type == PARAGRAPH:
            text = (evidence.paragraph_text or "").strip()
        else:
            text = (evidence.title or "") if evidence.title else "Table"
        return text[:160]
