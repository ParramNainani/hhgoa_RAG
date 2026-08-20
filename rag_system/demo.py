#!/usr/bin/env python3
"""
Interactive RAG Demo - runs entirely locally, no API key needed.

This script demonstrates all the core components of the RAG system:
1. Document loading & chunking (3 strategies)
2. Retrieval (BM25, Dense, Hybrid RRF)
3. Interactive query mode
4. Evaluation harness

Usage:
    python demo.py
"""

from __future__ import annotations

import io
import os
import sys
import pickle
import textwrap
import warnings
from pathlib import Path

# Fix Windows console encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Suppress noisy warnings for clean demo output
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.chunking import RecursiveChunker, SemanticChunker, ParentChildChunker, Document, Chunk
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever


# -- Pretty printing helpers ------------------------------------------------

def banner(text: str):
    width = 70
    print(f"\n{'=' * width}")
    print(f"  {text}")
    print(f"{'=' * width}\n")


def section(text: str):
    print(f"\n-- {text} {'-' * max(0, 55 - len(text))}\n")


def success(text: str):
    print(f"  [OK] {text}")


def info(text: str):
    print(f"  [i] {text}")


def result_card(rank: int, chunk_id: str, score: float, text: str):
    wrapped = textwrap.fill(text[:250], width=64, initial_indent="    ", subsequent_indent="    ")
    print(f"  #{rank}  Score: {score:.4f}  ID: {chunk_id[:16]}...")
    print(f"{wrapped}")
    if len(text) > 250:
        print(f"    ... ({len(text)} chars total)")
    print()


# -- Demo functions ----------------------------------------------------------

def demo_chunking():
    """Demonstrate all 3 chunking strategies side by side."""
    banner("CHUNKING STRATEGIES DEMO")

    sample_text = (
        "Albert Einstein was a German-born theoretical physicist who is widely "
        "regarded as one of the greatest physicists of all time. He was born on "
        "March 14, 1879, in Ulm, Germany. Einstein is best known for developing "
        "the theory of relativity, which includes both special relativity, "
        "published in 1905, and general relativity, published in 1915. His famous "
        "equation E=mc2 demonstrates the equivalence of mass and energy.\n\n"
        "Photosynthesis is the biological process by which green plants, algae, "
        "and certain bacteria convert light energy into chemical energy stored in "
        "glucose. The process takes place primarily in the chloroplasts of plant "
        "cells. During photosynthesis, plants absorb carbon dioxide and water, "
        "using sunlight to convert them into glucose and oxygen.\n\n"
        "Python is a high-level programming language created by Guido van Rossum "
        "and first released in 1991. Python emphasises code readability and "
        "supports multiple programming paradigms including object-oriented and "
        "functional programming."
    )

    doc = Document(doc_id="demo_doc", text=sample_text)

    strategies = [
        ("1. Recursive (chunk_size=200)", RecursiveChunker(chunk_size=200, chunk_overlap=30)),
        ("2. Semantic (embedding-based)", SemanticChunker(breakpoint_percentile=95.0)),
        ("3. Parent-Child (hierarchical)", ParentChildChunker(parent_chunk_size=500, child_chunk_size=150)),
    ]

    for name, chunker in strategies:
        section(name)
        chunks = chunker.chunk(doc)
        for i, chunk in enumerate(chunks):
            label = ""
            if chunk.metadata.get("is_parent"):
                label = " [PARENT]"
            elif chunk.metadata.get("is_child"):
                parent_short = chunk.metadata.get("parent_id", "")[:8]
                label = f" [CHILD -> {parent_short}...]"

            preview = chunk.text[:120].replace("\n", " ")
            print(f"  Chunk {i+1}{label}: \"{preview}...\"")
        print()
        success(f"{len(chunks)} chunks produced")


def demo_retrieval_interactive(bm25: BM25Retriever, dense: DenseRetriever, hybrid: HybridRetriever):
    """Interactive query loop across all retrievers."""
    banner("INTERACTIVE RETRIEVAL DEMO")

    print("  Type a question and see results from all 3 retrievers.")
    print("  Type 'quit' to go back to menu.\n")

    sample_queries = [
        "What is the capital of France?",
        "Who created Python programming language?",
        "Explain photosynthesis",
        "What is E=mc2?",
        "laws of thermodynamics",
    ]

    print("  Sample queries you can try (type the number):")
    for i, q in enumerate(sample_queries, 1):
        print(f"    {i}. {q}")
    print()

    while True:
        try:
            query = input("  Query > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            break

        # If user typed a number, use the sample query
        if query.isdigit() and 1 <= int(query) <= len(sample_queries):
            query = sample_queries[int(query) - 1]
            print(f"  -> Using: \"{query}\"")

        k = 3

        retrievers_list = [
            ("BM25 (Sparse)", bm25),
            ("Dense (Embeddings)", dense),
            ("Hybrid (RRF)", hybrid),
        ]

        for name, retriever in retrievers_list:
            section(f"{name} -- top {k} results")
            results = retriever.retrieve(query, k=k)
            if not results:
                print(f"  No results found.")
            for rank, r in enumerate(results, 1):
                result_card(rank, r.chunk_id, r.score, r.text)

        print(f"  {'-' * 60}\n")


def demo_evaluation():
    """Run a quick evaluation and print results."""
    banner("EVALUATION HARNESS DEMO")

    info("Running ablation study across all retrievers with k=3 and k=5...")
    print()

    from scripts.evaluate import load_eval_dataset, build_retrievers, run_ablation, EvalConfig

    dataset_path = PROJECT_ROOT / "data" / "sample.jsonl"
    persist_dir = str(PROJECT_ROOT / "chroma_index")

    dataset = load_eval_dataset(str(dataset_path))
    retrievers = build_retrievers(persist_dir, "all-MiniLM-L6-v2", "rag_chunks")

    configs = []
    for k in [3, 5]:
        for name, retriever in retrievers.items():
            configs.append(EvalConfig(name=f"{name}@k={k}", retriever=retriever, k=k))

    results_df = run_ablation(configs, dataset)

    print(f"\n  ABLATION STUDY RESULTS\n")
    print(results_df.to_markdown(index=False))
    print()
    success("Evaluation complete!")


def demo_single_query(bm25, dense, hybrid):
    """Run a predefined set of queries non-interactively for demo/recording."""
    banner("AUTOMATED QUERY DEMO")

    queries = [
        "What is the capital of France?",
        "Explain photosynthesis",
        "Who developed the theory of relativity?",
    ]

    for query in queries:
        section(f"Query: \"{query}\"")

        retrievers_list = [
            ("BM25 (Sparse)", bm25),
            ("Dense (Embeddings)", dense),
            ("Hybrid (RRF)", hybrid),
        ]

        for name, retriever in retrievers_list:
            results = retriever.retrieve(query, k=2)
            print(f"  [{name}]")
            for rank, r in enumerate(results, 1):
                preview = r.text[:150].replace("\n", " ")
                print(f"    #{rank} (score={r.score:.4f}): {preview}...")
            print()


# -- Main --------------------------------------------------------------------

def main():
    banner("RAG SYSTEM -- INTERACTIVE DEMO")
    print("  This demo runs entirely locally. No API key required.\n")

    # -- Step 1: Ensure index exists -----------------------------------------
    section("Step 1: Check / Build Index")

    persist_dir = str(PROJECT_ROOT / "chroma_index")
    bm25_path = Path(persist_dir) / "bm25_index.pkl"

    if not bm25_path.exists():
        info("Index not found. Running ingestion first...")
        os.system(
            f'python -m scripts.ingest --source data/documents/ '
            f'--chunker recursive --persist-dir {persist_dir}'
        )
    else:
        success("Index already exists -- skipping ingestion.")

    # -- Step 2: Load retrievers ---------------------------------------------
    section("Step 2: Loading Retrievers")

    dense = DenseRetriever(
        collection_name="rag_chunks",
        persist_directory=persist_dir,
        embedding_model="all-MiniLM-L6-v2",
    )
    success(f"Dense retriever loaded ({dense._collection.count()} chunks in ChromaDB)")

    with open(bm25_path, "rb") as fh:
        bm25: BM25Retriever = pickle.load(fh)
    success(f"BM25 retriever loaded ({len(bm25._corpus_ids)} chunks in index)")

    hybrid = HybridRetriever(retrievers=[bm25, dense], rrf_k=60)
    success("Hybrid (RRF) retriever ready")

    # -- Step 3: Demo menu ---------------------------------------------------
    while True:
        section("DEMO MENU")
        print("  1. Interactive Retrieval (type queries, see results)")
        print("  2. Chunking Strategies Comparison")
        print("  3. Run Evaluation Harness (ablation study)")
        print("  4. Automated Query Demo (non-interactive)")
        print("  5. Exit")
        print()

        try:
            choice = input("  Select [1-5] > ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if choice == "1":
            demo_retrieval_interactive(bm25, dense, hybrid)
        elif choice == "2":
            demo_chunking()
        elif choice == "3":
            demo_evaluation()
        elif choice == "4":
            demo_single_query(bm25, dense, hybrid)
        elif choice == "5":
            break
        else:
            print("  Invalid choice. Try 1-5.")

    banner("DEMO COMPLETE -- Thanks for exploring!")


if __name__ == "__main__":
    main()
