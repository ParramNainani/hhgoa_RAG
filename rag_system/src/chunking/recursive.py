"""
Recursive character text splitting strategy.

Wraps LangChain's `RecursiveCharacterTextSplitter` to provide a chunking
strategy that tries a hierarchy of separators (paragraphs → sentences →
words → characters) and falls back to the next separator when a chunk
exceeds the configured size.
"""

from __future__ import annotations

import uuid
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .base import BaseChunker, Chunk, Document


class RecursiveChunker(BaseChunker):
    """Chunker that uses LangChain's RecursiveCharacterTextSplitter.

    Args:
        chunk_size:    Maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters between consecutive chunks.
        separators:    Ordered list of separator strings to try. Defaults to
                       LangChain's built-in hierarchy (``\\n\\n``, ``\\n``, `` ``, ``""``).
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: List[str] | None = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators or ["\n\n", "\n", " ", ""],
            length_function=len,
        )

    def chunk(self, document: Document) -> List[Chunk]:
        """Split *document* into fixed-size chunks with overlap.

        Args:
            document: The source document.

        Returns:
            A list of Chunk objects, each with metadata recording
            its ordinal position within the document.
        """
        texts = self._splitter.split_text(document.text)
        chunks: List[Chunk] = []
        for idx, text in enumerate(texts):
            chunks.append(
                Chunk(
                    chunk_id=str(uuid.uuid4()),
                    doc_id=document.doc_id,
                    text=text,
                    metadata={
                        **document.metadata,
                        "chunk_index": idx,
                        "chunker": "recursive",
                        "chunk_size": self.chunk_size,
                        "chunk_overlap": self.chunk_overlap,
                    },
                )
            )
        return chunks
