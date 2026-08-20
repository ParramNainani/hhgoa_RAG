"""
Sparse retriever using BM25 (Best Matching 25).

BM25 is a probabilistic, bag-of-words ranking function that scores documents
by term frequency / inverse document frequency.  It excels at exact keyword
matching and is a strong baseline that complements dense retrievers.

This implementation uses the ``rank-bm25`` library and keeps the corpus
in-memory for fast prototyping.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from rank_bm25 import BM25Okapi

from .base import BaseRetriever, RetrievedChunk


def _tokenize(text: str) -> List[str]:
    """Lowercased whitespace + punctuation tokenizer."""
    return re.findall(r"\w+", text.lower())


class BM25Retriever(BaseRetriever):
    """Sparse keyword retriever backed by BM25Okapi.

    The index is stored in-memory.  Call :meth:`index` to populate it
    before calling :meth:`retrieve`.
    """

    def __init__(self):
        self._corpus_ids: List[str] = []
        self._corpus_texts: List[str] = []
        self._corpus_metadatas: List[Dict[str, Any]] = []
        self._tokenized_corpus: List[List[str]] = []
        self._bm25: Optional[BM25Okapi] = None

    # ── Index management ────────────────────────────────────────────────
    def index(
        self,
        chunk_ids: List[str],
        texts: List[str],
        metadatas: List[Dict[str, Any]] | None = None,
    ) -> None:
        """Add chunks to the BM25 index.

        Calling this multiple times *appends* to the existing corpus and
        rebuilds the BM25 model incrementally.

        Args:
            chunk_ids: Unique identifiers.
            texts:     Chunk text content.
            metadatas: Optional metadata dicts.
        """
        if metadatas is None:
            metadatas = [{} for _ in texts]

        self._corpus_ids.extend(chunk_ids)
        self._corpus_texts.extend(texts)
        self._corpus_metadatas.extend(metadatas)
        self._tokenized_corpus.extend([_tokenize(t) for t in texts])

        # Rebuild the BM25 model over the full corpus.
        self._bm25 = BM25Okapi(self._tokenized_corpus)

    # ── Retrieval ───────────────────────────────────────────────────────
    def retrieve(self, query: str, k: int = 5) -> List[RetrievedChunk]:
        """Return the top-*k* BM25-scored chunks for *query*.

        Args:
            query: The search query string.
            k:     Number of results to return.

        Returns:
            A list of ``RetrievedChunk`` objects, best-first.

        Raises:
            RuntimeError: If ``index()`` has not been called yet.
        """
        if self._bm25 is None:
            raise RuntimeError(
                "BM25 index is empty. Call `index()` before `retrieve()`."
            )

        tokenized_query = _tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)

        # Argsort descending and take top-k.
        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:k]

        results: List[RetrievedChunk] = []
        for idx in top_indices:
            results.append(
                RetrievedChunk(
                    chunk_id=self._corpus_ids[idx],
                    text=self._corpus_texts[idx],
                    score=float(scores[idx]),
                    metadata=self._corpus_metadatas[idx],
                )
            )
        return results
