"""Token-aware, sentence-first paragraph chunker.

Splits a single paragraph's ``full_text`` into ordered chunks that:

* prefer complete sentence boundaries,
* stay within the configured target and maximum token budgets,
* fall back to secondary boundaries then fixed token windows for a single
  oversized sentence,
* carry configured sentence-aware overlap into the following chunk, and
* expose exact character offsets so ``full_text[start:end] == chunk.text``.
"""

from app.chunking.overlap import overlap_start_index
from app.chunking.sentence_splitter import split_secondary, split_sentences
from app.chunking.tokenizer import Tokenizer
from app.chunking.types import Chunk, ChunkingConfig
from app.utils.text_utils import build_search_text

Span = tuple[int, int]


def _window_split(
    text: str, start: int, end: int, window_tokens: int, tokenizer: Tokenizer
) -> list[Span]:
    """Split ``text[start:end]`` into contiguous spans of ~``window_tokens``.

    Character order is preserved and no text is lost: each window ends exactly
    where the next begins, and the final window extends to ``end``.
    """
    relative = tokenizer.token_spans(text[start:end])
    if not relative:
        return [(start, end)]
    absolute = [(start + s, start + e) for (s, e) in relative]

    spans: list[Span] = []
    step = max(1, window_tokens)
    for k in range(0, len(absolute), step):
        window_start = start if k == 0 else absolute[k][0]
        window_end = absolute[k + step][0] if k + step < len(absolute) else end
        spans.append((window_start, window_end))
    return spans


def _split_oversized(
    text: str, start: int, end: int, config: ChunkingConfig, tokenizer: Tokenizer
) -> list[Span]:
    """Break a single oversized sentence into acceptable sub-units."""
    units: list[Span] = []
    for clause_start, clause_end in split_secondary(text, start, end):
        if tokenizer.count(text[clause_start:clause_end]) > config.max_tokens:
            units.extend(
                _window_split(text, clause_start, clause_end, config.max_tokens, tokenizer)
            )
        else:
            units.append((clause_start, clause_end))
    return units or [(start, end)]


def _build_units(
    text: str, config: ChunkingConfig, tokenizer: Tokenizer
) -> tuple[list[Span], list[int]]:
    """Return sentence-like unit spans and their token counts."""
    units: list[Span] = []
    for start, end in split_sentences(text):
        if tokenizer.count(text[start:end]) > config.max_tokens:
            units.extend(_split_oversized(text, start, end, config, tokenizer))
        else:
            units.append((start, end))
    unit_tokens = [tokenizer.count(text[s:e]) for (s, e) in units]
    return units, unit_tokens


def chunk_paragraph(full_text: str, config: ChunkingConfig, tokenizer: Tokenizer) -> list[Chunk]:
    """Chunk a single paragraph into ordered :class:`Chunk` objects.

    Args:
        full_text: The complete source paragraph text.
        config: Token budgets governing chunking.
        tokenizer: Tokenizer used for all token counts.

    Returns:
        Chunks with stable sequential indexes and exact character offsets.
        Returns an empty list only when ``full_text`` has no textual content.
    """
    if not full_text or not full_text.strip():
        return []

    units, unit_tokens = _build_units(full_text, config, tokenizer)
    if not units:
        return []

    # Accumulate units into (start, end) chunk ranges by the target budget.
    ranges: list[Span] = []
    i = 0
    n = len(units)
    while i < n:
        chosen: list[int] = []
        tokens = 0
        j = i
        while j < n:
            unit_tok = unit_tokens[j]
            if chosen and tokens + unit_tok > config.target_tokens:
                break
            chosen.append(j)
            tokens += unit_tok
            j += 1

        ranges.append((units[chosen[0]][0], units[chosen[-1]][1]))
        i = overlap_start_index(
            unit_tokens, chosen, config.overlap_tokens, current_start=i, next_index=j
        )

    _merge_small_tail(full_text, ranges, config, tokenizer)
    return _materialize(full_text, ranges, tokenizer)


def _merge_small_tail(
    full_text: str, ranges: list[Span], config: ChunkingConfig, tokenizer: Tokenizer
) -> None:
    """Merge a below-minimum trailing chunk into its predecessor in place."""
    if len(ranges) < 2:
        return
    last_start, last_end = ranges[-1]
    if tokenizer.count(full_text[last_start:last_end]) >= config.min_tokens:
        return
    prev_start, _ = ranges[-2]
    merged = full_text[prev_start:last_end]
    if tokenizer.count(merged) <= config.max_tokens:
        ranges[-2] = (prev_start, last_end)
        ranges.pop()


def _materialize(full_text: str, ranges: list[Span], tokenizer: Tokenizer) -> list[Chunk]:
    """Convert contiguous ranges into indexed, non-empty chunks."""
    chunks: list[Chunk] = []
    index = 0
    for start, end in ranges:
        text = full_text[start:end]
        if not text.strip():
            continue
        chunks.append(
            Chunk(
                chunk_index=index,
                text=text,
                search_text=build_search_text(text),
                start_char=start,
                end_char=end,
                token_count=tokenizer.count(text),
            )
        )
        index += 1
    return chunks
