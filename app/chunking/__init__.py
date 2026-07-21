"""Paragraph-aware chunking package.

Splits full paragraphs into small, sentence-aware, token-bounded chunks while
preserving exact character offsets into the source paragraph text. Chunking
logic is deliberately kept independent of the API and database layers.
"""
