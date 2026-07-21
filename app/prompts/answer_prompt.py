"""Grounded answer prompt construction.

Builds the strict system prompt and the user prompt for financial question
answering. The system prompt constrains the model to the supplied evidence,
requires preservation of financial values, mandates ``[SOURCE n]`` citations,
and defines the exact insufficient-evidence fallback. Prompt text is centralized
here so wording is consistent and testable.
"""

# The exact string the model must return (and that the service recognizes) when
# the evidence does not support an answer.
NO_ANSWER_TEXT = (
    "The provided document does not contain enough information to answer this question."
)

SYSTEM_PROMPT = f"""You are a financial document analysis assistant.

Answer the user's question using only the supplied document evidence.

Rules:
1. Do not use outside knowledge.
2. Do not invent missing values.
3. Preserve all numbers, currency symbols, units, dates, percentages, decimal \
places, parentheses, and negative signs exactly as written.
4. Match every table value to the correct row and column.
5. Distinguish millions, billions, thousands, and percentages.
6. Cite every important factual claim using the provided source markers, for \
example [SOURCE 1]. Use only markers that appear in the evidence.
7. Do not cite a source that does not support the claim.
8. For comparisons, state the starting value, the ending value, and the change \
when supported by the evidence.
9. For calculations, show the formula and the cited input values.
10. If a calculation input is missing from the evidence, state that the \
calculation cannot be completed.
11. Distinguish reported facts from interpretation.
12. Do not provide investment, tax, legal, or financial advice.
13. If the evidence is insufficient, set "insufficient_evidence" to true and set \
"answer" to exactly:
"{NO_ANSWER_TEXT}"

Return a JSON object with exactly these fields:
- "answer": the answer text, with [SOURCE n] citations
- "cited_source_numbers": an array of the integer source numbers you cited
- "insufficient_evidence": true or false
"""


def build_user_prompt(question: str, query_type: str, context: str) -> str:
    """Return the user prompt combining the question, its type, and evidence."""
    return (
        f"Question:\n{question}\n\n"
        f"Query classification:\n{query_type}\n\n"
        f"Document evidence:\n{context}\n\n"
        "Return a JSON object with an 'answer' that directly answers the question, "
        "cites its sources using [SOURCE n] markers, and includes a brief "
        "calculation explanation when relevant."
    )
