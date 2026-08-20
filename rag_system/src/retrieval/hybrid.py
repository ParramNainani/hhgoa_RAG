"""
Hybrid retriever using Reciprocal Rank Fusion (RRF).

Combines the ranked result lists from **multiple heterogeneous retrievers**
(e.g. BM25 + Dense) into a single unified ranking using the RRF formula:

    Score(d) = Σ  1 / (k + rankᵢ(d))

where the sum runs over all retrievers *i* that returned document *d*, and
*k* is a smoothing constant (default 60).

Individual retrievers are called **in parallel** using
``concurrent.futures.ThreadPoolExecutor``.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

from .base import BaseRetriever, RetrievedChunk


class HybridRetriever(BaseRetriever):
    """Merge results from multiple retrievers via Reciprocal Rank Fusion.

    Args:
        retrievers: A list of ``BaseRetriever`` instances to fan-out to.
        rrf_k:      The ranking constant in the RRF formula.  Higher values
                    dampen rank differences; 60 is the standard default from
                    the original RRF paper (Cormack et al., 2009).
    """

    def __init__(
        self,
        retrievers: List[BaseRetriever],
        rrf_k: int = 60,
    ):
        if not retrievers:
            raise ValueError("HybridRetriever requires at least one sub-retriever.")
        self.retrievers = retrievers
        self.rrf_k = rrf_k

    # ── Index management (delegates to sub-retrievers) ──────────────────
    def index(self, chunk_ids, texts, metadatas=None) -> None:
        """Index into **all** sub-retrievers.

        This is a convenience pass-through; in production you would usually
        index each retriever independently during ingestion.
        """
        for retriever in self.retrievers:
            retriever.index(chunk_ids, texts, metadatas)

    # ── Retrieval with RRF fusion ───────────────────────────────────────
    def retrieve(self, query: str, k: int = 5) -> List[RetrievedChunk]:
        """Fan out to all sub-retrievers in parallel and fuse with RRF.

        Args:
            query: The search query.
            k:     Number of final results to return.

        Returns:
            A list of ``RetrievedChunk`` objects ranked by RRF score.
        """
        # Ask each retriever for more results than the caller needs so that
        # the fusion has enough candidates to work with.
        retriever_k = k * 3

        # ── 1. Parallel retrieval ───────────────────────────────────────
        per_retriever_results: List[List[RetrievedChunk]] = []
        with ThreadPoolExecutor(max_workers=len(self.retrievers)) as pool:
            futures = {
                pool.submit(r.retrieve, query, retriever_k): i
                for i, r in enumerate(self.retrievers)
            }
            # Pre-fill with empty lists so ordering is deterministic.
            per_retriever_results = [[] for _ in self.retrievers]
            for future in as_completed(futures):
                idx = futures[future]
                per_retriever_results[idx] = future.result()

        # ── 2. Reciprocal Rank Fusion ───────────────────────────────────
        rrf_scores: Dict[str, float] = defaultdict(float)
        chunk_lookup: Dict[str, RetrievedChunk] = {}

        for ranked_list in per_retriever_results:
            for rank, chunk in enumerate(ranked_list, start=1):
                rrf_scores[chunk.chunk_id] += 1.0 / (self.rrf_k + rank)
                # Keep the first occurrence's text/metadata (arbitrary but
                # deterministic).
                if chunk.chunk_id not in chunk_lookup:
                    chunk_lookup[chunk.chunk_id] = chunk

        # ── 3. Sort by fused score and return top-k ─────────────────────
        sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:k]

        fused_results: List[RetrievedChunk] = []
        for cid in sorted_ids:
            original = chunk_lookup[cid]
            fused_results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=original.text,
                    score=rrf_scores[cid],
                    metadata=original.metadata,
                )
            )
        return fused_results
