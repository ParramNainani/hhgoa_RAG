"""
Dense vector retriever using ChromaDB.

Embeds both chunks and queries with a ``sentence-transformers`` model and
performs approximate nearest-neighbour search via ChromaDB's built-in HNSW
index.  ChromaDB is used in *persistent* mode so that the index survives
across process restarts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from .base import BaseRetriever, RetrievedChunk


class DenseRetriever(BaseRetriever):
    """Dense embedding retriever backed by ChromaDB.

    Args:
        collection_name:  Name of the ChromaDB collection.
        persist_directory: Filesystem path for ChromaDB persistence.
                           If ``None``, an ephemeral in-memory client is used.
        embedding_model:   Sentence-transformer model name for query/document
                           embeddings.
    """

    def __init__(
        self,
        collection_name: str = "rag_chunks",
        persist_directory: str | None = None,
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model
        self._encoder: Optional[SentenceTransformer] = None

        # Initialise ChromaDB client.
        if persist_directory:
            Path(persist_directory).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=persist_directory,
                settings=Settings(anonymized_telemetry=False),
            )
        else:
            self._client = chromadb.EphemeralClient(
                settings=Settings(anonymized_telemetry=False),
            )

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def encoder(self) -> SentenceTransformer:
        """Lazy-load the sentence-transformer model."""
        if self._encoder is None:
            self._encoder = SentenceTransformer(self.embedding_model_name)
        return self._encoder

    # ── Index management ────────────────────────────────────────────────
    def index(
        self,
        chunk_ids: List[str],
        texts: List[str],
        metadatas: List[Dict[str, Any]] | None = None,
    ) -> None:
        """Embed and upsert chunks into the ChromaDB collection.

        Args:
            chunk_ids: Unique chunk identifiers.
            texts:     Chunk text content.
            metadatas: Optional per-chunk metadata dicts.  ChromaDB requires
                       metadata values to be str/int/float/bool; complex
                       values are converted to strings automatically.
        """
        embeddings = self.encoder.encode(texts, show_progress_bar=False).tolist()

        # Sanitise metadata for ChromaDB (only primitive values allowed).
        clean_metadatas: List[Dict[str, Any]] = []
        if metadatas:
            for md in metadatas:
                clean: Dict[str, Any] = {}
                for k, v in md.items():
                    if isinstance(v, (str, int, float, bool)):
                        clean[k] = v
                    else:
                        clean[k] = str(v)
                clean_metadatas.append(clean)
        else:
            clean_metadatas = [{} for _ in texts]

        # Upsert in batches to avoid hitting ChromaDB's per-call limit.
        batch_size = 5000
        for start in range(0, len(chunk_ids), batch_size):
            end = start + batch_size
            self._collection.upsert(
                ids=chunk_ids[start:end],
                embeddings=embeddings[start:end],
                documents=texts[start:end],
                metadatas=clean_metadatas[start:end],
            )

    # ── Retrieval ───────────────────────────────────────────────────────
    def retrieve(self, query: str, k: int = 5) -> List[RetrievedChunk]:
        """Embed *query* and return the top-*k* nearest chunks.

        Args:
            query: The search query.
            k:     Number of results to return.

        Returns:
            A list of ``RetrievedChunk`` objects sorted by cosine similarity
            (highest first).
        """
        query_embedding = self.encoder.encode([query], show_progress_bar=False).tolist()

        results = self._collection.query(
            query_embeddings=query_embedding,
            n_results=min(k, self._collection.count() or 1),
            include=["documents", "metadatas", "distances"],
        )

        chunks: List[RetrievedChunk] = []
        if results and results["ids"] and results["ids"][0]:
            for idx, chunk_id in enumerate(results["ids"][0]):
                # ChromaDB returns *distances*; for cosine space
                # similarity = 1 - distance.
                distance = results["distances"][0][idx] if results["distances"] else 0.0
                chunks.append(
                    RetrievedChunk(
                        chunk_id=chunk_id,
                        text=results["documents"][0][idx] if results["documents"] else "",
                        score=1.0 - distance,
                        metadata=results["metadatas"][0][idx] if results["metadatas"] else {},
                    )
                )
        return chunks
