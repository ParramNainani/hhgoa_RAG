"""
Semantic chunking strategy.

Splits text on sentence boundaries where the **embedding similarity** between
consecutive sentences drops below a percentile-based threshold, so that each
resulting chunk covers a coherent sub-topic.

Algorithm
---------
1. Sentence-tokenise the document.
2. Embed every sentence with a ``sentence-transformers`` model.
3. Compute cosine similarity between each pair of consecutive embeddings.
4. Set a breakpoint threshold at the configured percentile (default 95th)
   of the similarity distribution — a *low* similarity relative to neighbours
   indicates a topic shift.
5. Split wherever similarity falls **below** that threshold.
"""

from __future__ import annotations

import re
import uuid
from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from .base import BaseChunker, Chunk, Document


def _sentence_tokenize(text: str) -> List[str]:
    """Lightweight regex sentence tokenizer.

    Splits on sentence-ending punctuation followed by whitespace while
    keeping the terminating character attached to the sentence.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip()]


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors."""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


class SemanticChunker(BaseChunker):
    """Chunker that detects topic breaks via sentence-embedding similarity.

    Args:
        model_name:          Sentence-transformer model to use for embeddings.
        breakpoint_percentile: Percentile (0–100) of the similarity distribution
                               *below which* a break is inserted.  A higher
                               value means fewer, larger chunks.
        min_chunk_sentences:  Minimum number of sentences per chunk.  Adjacent
                              chunks smaller than this are merged.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        breakpoint_percentile: float = 95.0,
        min_chunk_sentences: int = 2,
    ):
        self.model_name = model_name
        self.breakpoint_percentile = breakpoint_percentile
        self.min_chunk_sentences = min_chunk_sentences
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the embedding model so import time stays fast."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def chunk(self, document: Document) -> List[Chunk]:
        """Semantically chunk *document* by detecting topic shifts.

        Args:
            document: The source document.

        Returns:
            A list of semantically coherent chunks.
        """
        sentences = _sentence_tokenize(document.text)

        # Edge case: very short documents become a single chunk.
        if len(sentences) <= self.min_chunk_sentences:
            return [
                Chunk(
                    chunk_id=str(uuid.uuid4()),
                    doc_id=document.doc_id,
                    text=document.text,
                    metadata={**document.metadata, "chunker": "semantic"},
                )
            ]

        # ── 1. Embed all sentences ──────────────────────────────────────
        embeddings = self.model.encode(sentences, show_progress_bar=False)

        # ── 2. Cosine similarity between consecutive sentences ──────────
        similarities = [
            _cosine_similarity(embeddings[i], embeddings[i + 1])
            for i in range(len(embeddings) - 1)
        ]

        # ── 3. Determine the breakpoint threshold ───────────────────────
        # We break where similarity is *unusually low*, i.e. below
        # the (100 - percentile)-th percentile of the similarity values.
        threshold = float(
            np.percentile(similarities, 100 - self.breakpoint_percentile)
        )

        # ── 4. Identify split indices ───────────────────────────────────
        break_indices = [
            i + 1
            for i, sim in enumerate(similarities)
            if sim < threshold
        ]

        # ── 5. Build chunks from sentence groups ────────────────────────
        groups: List[List[str]] = []
        prev = 0
        for brk in break_indices:
            groups.append(sentences[prev:brk])
            prev = brk
        groups.append(sentences[prev:])

        # Merge any group smaller than min_chunk_sentences into its neighbour.
        merged: List[List[str]] = []
        for group in groups:
            if merged and len(group) < self.min_chunk_sentences:
                merged[-1].extend(group)
            else:
                merged.append(group)

        # ── 6. Emit Chunk objects ───────────────────────────────────────
        chunks: List[Chunk] = []
        for idx, group in enumerate(merged):
            chunks.append(
                Chunk(
                    chunk_id=str(uuid.uuid4()),
                    doc_id=document.doc_id,
                    text=" ".join(group),
                    metadata={
                        **document.metadata,
                        "chunk_index": idx,
                        "chunker": "semantic",
                        "num_sentences": len(group),
                    },
                )
            )
        return chunks
