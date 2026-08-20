"""
Parent-child chunking strategy.

Produces a two-tier hierarchy:

* **Parent chunks** — larger, context-rich passages stored for final LLM context.
* **Child chunks** — smaller, more precise sub-passages used for retrieval.

Each child's metadata carries a ``parent_id`` so that at retrieval time the
system can optionally promote the full parent chunk into the LLM context
(the "small-to-big" retrieval pattern).
"""

from __future__ import annotations

import uuid
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .base import BaseChunker, Chunk, Document


class ParentChildChunker(BaseChunker):
    """Hierarchical chunker that emits both parent and child chunks.

    Args:
        parent_chunk_size:    Character limit for parent chunks.
        parent_chunk_overlap: Overlap for parent chunks.
        child_chunk_size:     Character limit for child chunks.
        child_chunk_overlap:  Overlap for child chunks.
    """

    def __init__(
        self,
        parent_chunk_size: int = 2000,
        parent_chunk_overlap: int = 200,
        child_chunk_size: int = 400,
        child_chunk_overlap: int = 50,
    ):
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=parent_chunk_overlap,
        )
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=child_chunk_overlap,
        )

    def chunk(self, document: Document) -> List[Chunk]:
        """Produce parent and child chunks for *document*.

        Child chunks carry ``parent_id`` and ``is_child=True`` in metadata;
        parent chunks carry ``is_parent=True``.

        Args:
            document: The source document.

        Returns:
            A list beginning with all parent chunks followed by all child
            chunks (ordering is deterministic within each tier).
        """
        parent_texts = self.parent_splitter.split_text(document.text)

        parent_chunks: List[Chunk] = []
        child_chunks: List[Chunk] = []

        for p_idx, p_text in enumerate(parent_texts):
            parent_id = str(uuid.uuid4())
            parent_chunks.append(
                Chunk(
                    chunk_id=parent_id,
                    doc_id=document.doc_id,
                    text=p_text,
                    metadata={
                        **document.metadata,
                        "chunk_index": p_idx,
                        "chunker": "parent_child",
                        "is_parent": True,
                        "is_child": False,
                    },
                )
            )

            # Sub-split the parent into smaller child chunks.
            child_texts = self.child_splitter.split_text(p_text)
            for c_idx, c_text in enumerate(child_texts):
                child_chunks.append(
                    Chunk(
                        chunk_id=str(uuid.uuid4()),
                        doc_id=document.doc_id,
                        text=c_text,
                        metadata={
                            **document.metadata,
                            "parent_id": parent_id,
                            "child_index": c_idx,
                            "chunker": "parent_child",
                            "is_parent": False,
                            "is_child": True,
                        },
                    )
                )

        # Parents first so the ingestion pipeline can store them before children
        # reference them.
        return parent_chunks + child_chunks
