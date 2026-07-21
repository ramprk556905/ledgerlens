"""Deterministic, offset-preserving sentence and clause splitting.

All functions return absolute ``(start, end)`` character spans into the input
text so that callers can slice the original text exactly. Primary sentence
boundaries are ``.``, ``!``, and ``?``. Secondary (fallback) boundaries used
for oversized sentences are ``;``, ``:``, ``,``, and closing parentheses.

The splitter avoids breaking common financial abbreviations, enumerators such
as ``Item 1A.``, and decimal numbers such as ``3.14`` or ``12.5%``.
"""

import re

Span = tuple[int, int]

# Lowercased abbreviations that must not end a sentence when followed by a dot.
_ABBREVIATIONS = frozenset(
    {
        "u.s",
        "u.k",
        "inc",
        "corp",
        "co",
        "ltd",
        "llc",
        "no",
        "nos",
        "e.g",
        "i.e",
        "etc",
        "vs",
        "fig",
        "al",
        "dr",
        "mr",
        "mrs",
        "ms",
        "jr",
        "sr",
        "prof",
        "st",
        "mt",
        "approx",
        "dept",
        "est",
        "ave",
    }
)

_PRIMARY_TERMINATORS = frozenset({".", "!", "?"})
_SECONDARY_TERMINATORS = frozenset({";", ":", ",", ")"})
_CLOSERS = "\"')]"

# A trailing token immediately before a dot (letters/digits, keeping dots).
_TRAILING_TOKEN_RE = re.compile(r"([A-Za-z][A-Za-z.]*|\d+[A-Za-z]?)$")


def _is_decimal_dot(text: str, index: int) -> bool:
    """Return whether the dot at ``index`` sits between two digits."""
    return 0 < index < len(text) - 1 and text[index - 1].isdigit() and text[index + 1].isdigit()


def _is_abbreviation_before(text: str, dot_index: int) -> bool:
    """Return whether the dot at ``index`` follows an abbreviation/enumerator."""
    prefix = text[:dot_index]
    match = _TRAILING_TOKEN_RE.search(prefix)
    if not match:
        return False
    token = match.group(0).lower().rstrip(".")
    if not token:
        return False
    # Known abbreviation (e.g. "inc", "u.s") — not a sentence boundary.
    if token in _ABBREVIATIONS:
        return True
    # Single-letter or short enumerators like "Item 1", "1", "A", "1A".
    if len(token) <= 2 and (token.isalpha() or token[0].isdigit()):
        return True
    return False


def _emit(spans: list[Span], text: str, start: int, end: int) -> None:
    """Append ``(start, end)`` to ``spans`` when it contains non-space text."""
    if text[start:end].strip():
        spans.append((start, end))


def _split(text: str, terminators: frozenset[str], guard_dots: bool) -> list[Span]:
    """Split ``text`` at ``terminators`` into contiguous non-empty spans."""
    spans: list[Span] = []
    seg_start = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in terminators:
            if guard_dots and ch == ".":
                if _is_decimal_dot(text, i) or _is_abbreviation_before(text, i):
                    i += 1
                    continue
            j = i + 1
            while j < n and text[j] in _CLOSERS:
                j += 1
            if j >= n or text[j].isspace():
                _emit(spans, text, seg_start, j)
                k = j
                while k < n and text[k].isspace():
                    k += 1
                seg_start = k
                i = k
                continue
        i += 1
    if seg_start < n:
        _emit(spans, text, seg_start, n)
    return spans


def split_sentences(text: str) -> list[Span]:
    """Split ``text`` into sentence spans on ``.``, ``!``, and ``?``."""
    spans = _split(text, _PRIMARY_TERMINATORS, guard_dots=True)
    if not spans and text.strip():
        # Whole text is a single unit with no terminator.
        return [(0, len(text))]
    return spans


def split_secondary(text: str, start: int, end: int) -> list[Span]:
    """Split ``text[start:end]`` at secondary boundaries, returning abs spans."""
    segment = text[start:end]
    relative = _split(segment, _SECONDARY_TERMINATORS, guard_dots=False)
    if not relative:
        return [(start, end)]
    return [(start + s, start + e) for (s, e) in relative]
