"""
Abstract base class for all chunking strategies.

Defines the `Document` and `Chunk` data classes along with the `BaseChunker`
interface that every chunking implementation must satisfy. This enables
clean ablation studies by making chunkers interchangeable.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class Document:
    """Represents a raw input document before chunking."""

    doc_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.doc_id:
            self.doc_id = str(uuid.uuid4())


@dataclass
class Chunk:
    """Represents a chunk produced by a chunking strategy.

    Attributes:
        chunk_id:  Unique identifier for this chunk.
        doc_id:    ID of the source document.
        text:      The chunk content.
        metadata:  Arbitrary metadata (e.g. parent_id for parent-child chunking).
    """

    chunk_id: str
    doc_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.chunk_id:
            self.chunk_id = str(uuid.uuid4())


class BaseChunker(ABC):
    """Abstract base class that every chunking strategy must implement."""

    @abstractmethod
    def chunk(self, document: Document) -> List[Chunk]:
        """Split a single document into a list of chunks.

        Args:
            document: The source document to chunk.

        Returns:
            An ordered list of Chunk objects produced from the document.
        """
        ...

    def chunk_many(self, documents: List[Document]) -> List[Chunk]:
        """Convenience method to chunk multiple documents.

        Args:
            documents: A list of source documents.

        Returns:
            A flat list of all chunks from all documents, in order.
        """
        all_chunks: List[Chunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk(doc))
        return all_chunks
