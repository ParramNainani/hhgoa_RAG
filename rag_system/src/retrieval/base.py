"""
Abstract base class for all retrieval strategies.

Every retriever exposes a uniform ``retrieve(query, k)`` interface so that
the pipeline orchestrator and evaluation harness can treat them
interchangeably during ablation studies.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class RetrievedChunk:
    """A single retrieval result carrying the chunk text plus provenance.

    Attributes:
        chunk_id: The unique identifier of the retrieved chunk.
        text:     The chunk content.
        score:    Retriever-specific relevance score (higher = more relevant).
        metadata: Arbitrary metadata forwarded from the index.
    """

    chunk_id: str
    text: str
    score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseRetriever(ABC):
    """Interface that every retrieval strategy must implement."""

    @abstractmethod
    def retrieve(self, query: str, k: int = 5) -> List[RetrievedChunk]:
        """Return the top-*k* chunks most relevant to *query*.

        Args:
            query: The user or reformulated query string.
            k:     Number of chunks to return.

        Returns:
            An ordered list of ``RetrievedChunk`` objects, best-first.
        """
        ...

    @abstractmethod
    def index(self, chunk_ids: List[str], texts: List[str], metadatas: List[Dict[str, Any]] | None = None) -> None:
        """Add chunks to the retriever's backing index.

        Args:
            chunk_ids: Unique identifiers for each chunk.
            texts:     The text content of each chunk.
            metadatas: Optional per-chunk metadata dicts.
        """
        ...
