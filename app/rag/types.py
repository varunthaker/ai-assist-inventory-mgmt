"""Data shapes passed between the RAG steps: PDF page -> chunk -> embeddings."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Page:
    number: int  # 1-based, as a person would cite it
    text: str


@dataclass(frozen=True)
class Chunk:
    index: int  # 0-based position in the document
    text: str
    page_start: int
    page_end: int
    tokens: int


@dataclass(frozen=True)
class Embedded:
    vectors: list[list[float]]
    tokens_used: int  # billed tokens, for cost visibility
