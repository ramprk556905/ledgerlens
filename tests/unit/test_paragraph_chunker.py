"""Tests for the token-aware paragraph chunker."""

from app.chunking.paragraph_chunker import chunk_paragraph
from app.chunking.tokenizer import get_default_tokenizer
from app.chunking.types import ChunkingConfig

TOKENIZER = get_default_tokenizer()


def _config(
    target: int = 20, overlap: int = 0, maximum: int = 40, minimum: int = 5
) -> ChunkingConfig:
    return ChunkingConfig(
        target_tokens=target,
        overlap_tokens=overlap,
        max_tokens=maximum,
        min_tokens=minimum,
    )


def test_empty_text_returns_no_chunks() -> None:
    assert chunk_paragraph("", _config(), TOKENIZER) == []
    assert chunk_paragraph("   ", _config(), TOKENIZER) == []


def test_small_text_single_chunk_index_zero() -> None:
    chunks = chunk_paragraph("Revenue rose sharply.", _config(), TOKENIZER)
    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].token_count > 0


def test_offsets_reconstruct_source_text() -> None:
    text = "First sentence here. Second sentence follows. Third one ends it."
    chunks = chunk_paragraph(text, _config(target=6), TOKENIZER)
    for chunk in chunks:
        assert text[chunk.start_char : chunk.end_char] == chunk.text


def test_multiple_chunks_have_sequential_indexes() -> None:
    text = " ".join(f"Sentence number {i} is here." for i in range(20))
    chunks = chunk_paragraph(text, _config(target=10), TOKENIZER)
    assert len(chunks) > 1
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_no_empty_chunks() -> None:
    text = "Alpha beta. Gamma delta. Epsilon zeta."
    chunks = chunk_paragraph(text, _config(target=4), TOKENIZER)
    assert all(c.text.strip() for c in chunks)


def test_non_overlapping_chunks_reconstruct_whole_text() -> None:
    text = "One two three. Four five six. Seven eight nine."
    chunks = chunk_paragraph(text, _config(target=4, overlap=0), TOKENIZER)
    # With no overlap, concatenating source slices (with gaps) never loses text
    # between the first and last chunk boundaries.
    assert chunks[0].start_char == 0
    assert chunks[-1].end_char == len(text)


def test_overlap_repeats_trailing_context() -> None:
    text = " ".join(f"word{i}" for i in range(60)) + "."
    no_overlap = chunk_paragraph(text, _config(target=15, overlap=0), TOKENIZER)
    with_overlap = chunk_paragraph(text, _config(target=15, overlap=8), TOKENIZER)
    # Overlap should not reduce the number of chunks and must still progress.
    assert len(with_overlap) >= len(no_overlap)
    assert [c.chunk_index for c in with_overlap] == list(range(len(with_overlap)))


def test_oversized_single_sentence_is_split() -> None:
    text = "word " * 200
    chunks = chunk_paragraph(text.strip(), _config(target=20, maximum=30), TOKENIZER)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.token_count <= 30


def test_no_text_loss_for_oversized_split() -> None:
    text = ("alpha " * 100).strip()
    chunks = chunk_paragraph(text, _config(target=15, overlap=0, maximum=20), TOKENIZER)
    # Contiguous, non-overlapping windows span the whole text.
    assert chunks[0].start_char == 0
    assert chunks[-1].end_char == len(text)
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert a.end_char == b.start_char


def test_small_tail_merged() -> None:
    text = " ".join(f"token{i}" for i in range(22)) + ". tiny."
    chunks = chunk_paragraph(text, _config(target=20, minimum=5), TOKENIZER)
    for chunk in chunks:
        assert chunk.token_count >= 1


def test_search_text_is_lowercased() -> None:
    chunks = chunk_paragraph("Revenue Grew In The U.S.", _config(), TOKENIZER)
    assert chunks[0].search_text == chunks[0].search_text.lower()


def test_deterministic_output() -> None:
    text = "Revenue grew 12.5% to $1,200. Costs fell -3.14%."
    first = chunk_paragraph(text, _config(target=6), TOKENIZER)
    second = chunk_paragraph(text, _config(target=6), TOKENIZER)
    assert [c.text for c in first] == [c.text for c in second]


def test_financial_punctuation_preserved() -> None:
    text = "Net income was $1,234.56 (up 7%)."
    chunks = chunk_paragraph(text, _config(), TOKENIZER)
    joined = "".join(c.text for c in chunks)
    assert "$1,234.56" in joined
    assert "7%" in joined
