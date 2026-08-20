#!/usr/bin/env python3
"""
Data ingestion script.

Loads documents from a source directory (plain text or JSON-lines), applies a
configurable chunking strategy, and indexes the resulting chunks into both
the BM25 (sparse) and ChromaDB (dense) retrieval stores.

Usage
-----
    python -m scripts.ingest \
        --source  data/documents/ \
        --chunker recursive \
        --chunk-size 1000 \
        --chunk-overlap 200 \
        --persist-dir ./chroma_index

Run ``python -m scripts.ingest --help`` for full option descriptions.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import sys
from pathlib import Path
from typing import List

# Ensure the project root is on sys.path so relative imports work when
# running with ``python -m scripts.ingest`` from the repo root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.chunking import (
    BaseChunker,
    Chunk,
    Document,
    ParentChildChunker,
    RecursiveChunker,
    SemanticChunker,
)
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("ingest")


# ── Document loaders ───────────────────────────────────────────────────

def load_text_files(source_dir: Path) -> List[Document]:
    """Load every ``.txt`` file under *source_dir* as a ``Document``."""
    docs: List[Document] = []
    for path in sorted(source_dir.rglob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="replace")
        docs.append(
            Document(
                doc_id=path.stem,
                text=text,
                metadata={"source": str(path)},
            )
        )
    logger.info("Loaded %d .txt documents from %s", len(docs), source_dir)
    return docs


def load_jsonl_file(path: Path) -> List[Document]:
    """Load a JSON-lines file where each line has ``id`` and ``text`` fields."""
    docs: List[Document] = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("Skipping line %d in %s: %s", lineno, path, exc)
                continue
            docs.append(
                Document(
                    doc_id=obj.get("id", f"doc_{lineno}"),
                    text=obj["text"],
                    metadata={k: v for k, v in obj.items() if k not in ("id", "text")},
                )
            )
    logger.info("Loaded %d documents from %s", len(docs), path)
    return docs


def load_documents(source: str) -> List[Document]:
    """Auto-detect source type and load documents."""
    source_path = Path(source)
    if source_path.is_dir():
        return load_text_files(source_path)
    elif source_path.suffix == ".jsonl":
        return load_jsonl_file(source_path)
    else:
        raise ValueError(
            f"Unsupported source: {source}. Provide a directory of .txt files "
            "or a .jsonl file."
        )


# ── Chunker factory ────────────────────────────────────────────────────

def make_chunker(
    strategy: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    child_chunk_size: int = 400,
    child_chunk_overlap: int = 50,
    embedding_model: str = "all-MiniLM-L6-v2",
    breakpoint_percentile: float = 95.0,
) -> BaseChunker:
    """Instantiate a chunker from a strategy name string."""
    strategy = strategy.lower()
    if strategy == "recursive":
        return RecursiveChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    elif strategy == "semantic":
        return SemanticChunker(
            model_name=embedding_model,
            breakpoint_percentile=breakpoint_percentile,
        )
    elif strategy == "parent_child":
        return ParentChildChunker(
            parent_chunk_size=chunk_size,
            parent_chunk_overlap=chunk_overlap,
            child_chunk_size=child_chunk_size,
            child_chunk_overlap=child_chunk_overlap,
        )
    else:
        raise ValueError(
            f"Unknown chunking strategy: {strategy!r}. "
            "Choose from: recursive, semantic, parent_child."
        )


# ── Indexing ────────────────────────────────────────────────────────────

def index_chunks(
    chunks: List[Chunk],
    persist_dir: str,
    embedding_model: str,
    collection_name: str,
) -> None:
    """Index chunks into both the BM25 and Dense (ChromaDB) stores.

    The BM25 index is serialised to ``<persist_dir>/bm25_index.pkl``.
    """
    chunk_ids = [c.chunk_id for c in chunks]
    texts = [c.text for c in chunks]
    metadatas = [c.metadata for c in chunks]

    # ── Dense index (ChromaDB) ──────────────────────────────────────────
    logger.info("Indexing %d chunks into ChromaDB (%s) …", len(chunks), persist_dir)
    dense = DenseRetriever(
        collection_name=collection_name,
        persist_directory=persist_dir,
        embedding_model=embedding_model,
    )
    dense.index(chunk_ids, texts, metadatas)
    logger.info("ChromaDB indexing complete.")

    # ── Sparse index (BM25) ────────────────────────────────────────────
    logger.info("Building BM25 index …")
    bm25 = BM25Retriever()
    bm25.index(chunk_ids, texts, metadatas)

    bm25_path = Path(persist_dir) / "bm25_index.pkl"
    bm25_path.parent.mkdir(parents=True, exist_ok=True)
    with open(bm25_path, "wb") as fh:
        pickle.dump(bm25, fh)
    logger.info("BM25 index saved to %s", bm25_path)


# ── CLI ─────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest documents into the RAG system's retrieval stores.",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Path to a directory of .txt files or a single .jsonl file.",
    )
    parser.add_argument(
        "--chunker",
        choices=["recursive", "semantic", "parent_child"],
        default="recursive",
        help="Chunking strategy to apply (default: recursive).",
    )
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--chunk-overlap", type=int, default=200)
    parser.add_argument("--child-chunk-size", type=int, default=400)
    parser.add_argument("--child-chunk-overlap", type=int, default=50)
    parser.add_argument(
        "--embedding-model",
        default="all-MiniLM-L6-v2",
        help="Sentence-transformer model for dense embeddings.",
    )
    parser.add_argument(
        "--breakpoint-percentile",
        type=float,
        default=95.0,
        help="Percentile threshold for semantic chunking.",
    )
    parser.add_argument(
        "--persist-dir",
        default="./chroma_index",
        help="Directory for persisted ChromaDB + BM25 index.",
    )
    parser.add_argument(
        "--collection-name",
        default="rag_chunks",
        help="ChromaDB collection name.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # 1. Load
    documents = load_documents(args.source)
    if not documents:
        logger.error("No documents loaded — aborting.")
        sys.exit(1)

    # 2. Chunk
    chunker = make_chunker(
        strategy=args.chunker,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        child_chunk_size=args.child_chunk_size,
        child_chunk_overlap=args.child_chunk_overlap,
        embedding_model=args.embedding_model,
        breakpoint_percentile=args.breakpoint_percentile,
    )
    chunks = chunker.chunk_many(documents)
    logger.info(
        "Produced %d chunks using '%s' strategy.", len(chunks), args.chunker
    )

    # 3. Index
    index_chunks(
        chunks,
        persist_dir=args.persist_dir,
        embedding_model=args.embedding_model,
        collection_name=args.collection_name,
    )

    logger.info("✅  Ingestion complete.")


if __name__ == "__main__":
    main()
