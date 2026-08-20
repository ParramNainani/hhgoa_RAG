#!/usr/bin/env python3
"""
Evaluation harness for RAG ablation studies.

Loads a ground-truth dataset, runs each configured retrieval strategy against
every evaluation question, computes retrieval quality metrics, and prints a
comparative markdown report table.

Ground-truth file format (JSON-lines)
-------------------------------------
Each line must be a JSON object with:

    {
        "question": "...",
        "ground_truth_context_ids": ["chunk_id_1", "chunk_id_2"],
        "ground_truth_answer": "..."
    }

Metrics implemented
-------------------
* **Recall@k** — fraction of queries where ≥ 1 relevant document appears
  in the top-k results.
* **MRR (Mean Reciprocal Rank)** — average of 1/rank of the first relevant
  document across all queries.
* **nDCG@k (Normalized Discounted Cumulative Gain)** — rank-aware metric
  that rewards placing relevant documents higher.

Usage
-----
    python -m scripts.evaluate \
        --dataset data/sample.jsonl \
        --persist-dir ./chroma_index \
        --embedding-model all-MiniLM-L6-v2

Run ``python -m scripts.evaluate --help`` for full options.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Set

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.base import BaseRetriever, RetrievedChunk
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("evaluate")


# ═══════════════════════════════════════════════════════════════════════
#  Data structures
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class EvalSample:
    """A single ground-truth evaluation record."""

    question: str
    ground_truth_context_ids: Set[str]
    ground_truth_answer: str


@dataclass
class EvalConfig:
    """Describes one experimental configuration for the ablation loop."""

    name: str
    retriever: BaseRetriever
    k: int = 5


@dataclass
class MetricResult:
    """Aggregate metric scores for a single configuration."""

    config_name: str
    k: int
    recall_at_k: float = 0.0
    mrr: float = 0.0
    ndcg_at_k: float = 0.0


# ═══════════════════════════════════════════════════════════════════════
#  Metric implementations
# ═══════════════════════════════════════════════════════════════════════

def recall_at_k(
    retrieved_ids: List[str],
    relevant_ids: Set[str],
    k: int,
) -> float:
    """Binary recall: 1.0 if *any* relevant ID appears in the top-k, else 0.0."""
    top_k = set(retrieved_ids[:k])
    return 1.0 if top_k & relevant_ids else 0.0


def reciprocal_rank(
    retrieved_ids: List[str],
    relevant_ids: Set[str],
) -> float:
    """Reciprocal of the rank of the first relevant result (0 if none)."""
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant_ids:
            return 1.0 / rank
    return 0.0


def _dcg(relevances: List[float], k: int) -> float:
    """Discounted Cumulative Gain for a relevance vector truncated at *k*."""
    dcg = 0.0
    for i, rel in enumerate(relevances[:k]):
        dcg += rel / math.log2(i + 2)  # i+2 because rank starts at 1
    return dcg


def ndcg_at_k(
    retrieved_ids: List[str],
    relevant_ids: Set[str],
    k: int,
) -> float:
    """Normalised Discounted Cumulative Gain at *k*.

    Treats relevance as binary (1 if the chunk ID is in the ground-truth
    set, 0 otherwise).
    """
    # Actual relevance vector.
    actual_rels = [1.0 if rid in relevant_ids else 0.0 for rid in retrieved_ids[:k]]
    actual_dcg = _dcg(actual_rels, k)

    # Ideal relevance vector: all relevant docs at the top.
    ideal_rels = sorted(actual_rels, reverse=True)
    ideal_dcg = _dcg(ideal_rels, k)

    if ideal_dcg == 0.0:
        return 0.0
    return actual_dcg / ideal_dcg


# ═══════════════════════════════════════════════════════════════════════
#  Data loading
# ═══════════════════════════════════════════════════════════════════════

def load_eval_dataset(path: str | Path) -> List[EvalSample]:
    """Parse the ground-truth JSON-lines file."""
    samples: List[EvalSample] = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("Skipping line %d: %s", lineno, exc)
                continue

            samples.append(
                EvalSample(
                    question=obj["question"],
                    ground_truth_context_ids=set(obj["ground_truth_context_ids"]),
                    ground_truth_answer=obj.get("ground_truth_answer", ""),
                )
            )
    logger.info("Loaded %d evaluation samples from %s", len(samples), path)
    return samples


# ═══════════════════════════════════════════════════════════════════════
#  Retriever factory
# ═══════════════════════════════════════════════════════════════════════

def build_retrievers(
    persist_dir: str,
    embedding_model: str,
    collection_name: str,
) -> Dict[str, BaseRetriever]:
    """Instantiate all retriever variants from the persisted indexes.

    Returns a mapping of ``{retriever_name: retriever_instance}``.
    """
    retrievers: Dict[str, BaseRetriever] = {}

    # Dense retriever (ChromaDB)
    dense = DenseRetriever(
        collection_name=collection_name,
        persist_directory=persist_dir,
        embedding_model=embedding_model,
    )
    retrievers["dense"] = dense

    # Sparse retriever (BM25)
    bm25_path = Path(persist_dir) / "bm25_index.pkl"
    if bm25_path.exists():
        with open(bm25_path, "rb") as fh:
            bm25: BM25Retriever = pickle.load(fh)
        retrievers["bm25"] = bm25
    else:
        logger.warning("BM25 index not found at %s — skipping BM25.", bm25_path)

    # Hybrid (BM25 + Dense with RRF)
    if "bm25" in retrievers:
        retrievers["hybrid_rrf"] = HybridRetriever(
            retrievers=[retrievers["bm25"], dense],
            rrf_k=60,
        )

    return retrievers


# ═══════════════════════════════════════════════════════════════════════
#  Evaluation loop
# ═══════════════════════════════════════════════════════════════════════

def evaluate_config(
    config: EvalConfig,
    dataset: List[EvalSample],
) -> MetricResult:
    """Run a single retrieval configuration against the full dataset."""
    recalls: List[float] = []
    mrrs: List[float] = []
    ndcgs: List[float] = []

    for sample in dataset:
        results: List[RetrievedChunk] = config.retriever.retrieve(
            sample.question, k=config.k
        )
        retrieved_ids = [r.chunk_id for r in results]

        recalls.append(recall_at_k(retrieved_ids, sample.ground_truth_context_ids, config.k))
        mrrs.append(reciprocal_rank(retrieved_ids, sample.ground_truth_context_ids))
        ndcgs.append(ndcg_at_k(retrieved_ids, sample.ground_truth_context_ids, config.k))

    n = len(dataset) or 1
    return MetricResult(
        config_name=config.name,
        k=config.k,
        recall_at_k=sum(recalls) / n,
        mrr=sum(mrrs) / n,
        ndcg_at_k=sum(ndcgs) / n,
    )


def run_ablation(
    configs: List[EvalConfig],
    dataset: List[EvalSample],
) -> pd.DataFrame:
    """Execute the full ablation loop and return a DataFrame of results."""
    rows: List[Dict[str, Any]] = []

    for config in configs:
        logger.info("Evaluating configuration: %s (k=%d) …", config.name, config.k)
        result = evaluate_config(config, dataset)
        rows.append(
            {
                "Configuration": result.config_name,
                "k": result.k,
                "Recall@k": f"{result.recall_at_k:.4f}",
                "MRR": f"{result.mrr:.4f}",
                "nDCG@k": f"{result.ndcg_at_k:.4f}",
            }
        )
        logger.info(
            "  → Recall@%d=%.4f  MRR=%.4f  nDCG@%d=%.4f",
            result.k, result.recall_at_k,
            result.mrr,
            result.k, result.ndcg_at_k,
        )

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run retrieval ablation studies on a ground-truth dataset.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to the ground-truth .jsonl evaluation file.",
    )
    parser.add_argument(
        "--persist-dir",
        default="./chroma_index",
        help="Directory containing persisted ChromaDB + BM25 indexes.",
    )
    parser.add_argument(
        "--embedding-model",
        default="all-MiniLM-L6-v2",
        help="Sentence-transformer model used during indexing.",
    )
    parser.add_argument(
        "--collection-name",
        default="rag_chunks",
        help="ChromaDB collection name.",
    )
    parser.add_argument(
        "--k-values",
        nargs="+",
        type=int,
        default=[3, 5, 10],
        help="List of k values to evaluate (default: 3 5 10).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── Load dataset ────────────────────────────────────────────────────
    dataset = load_eval_dataset(args.dataset)
    if not dataset:
        logger.error("Empty evaluation dataset — aborting.")
        sys.exit(1)

    # ── Build retrievers ────────────────────────────────────────────────
    retrievers = build_retrievers(
        persist_dir=args.persist_dir,
        embedding_model=args.embedding_model,
        collection_name=args.collection_name,
    )
    if not retrievers:
        logger.error("No retrievers could be initialised — aborting.")
        sys.exit(1)

    # ── Build ablation configurations ───────────────────────────────────
    configs: List[EvalConfig] = []
    for k in args.k_values:
        for name, retriever in retrievers.items():
            configs.append(EvalConfig(name=f"{name}@k={k}", retriever=retriever, k=k))

    # ── Run the ablation loop ───────────────────────────────────────────
    results_df = run_ablation(configs, dataset)

    # ── Print the final report ──────────────────────────────────────────
    print("\n" + "=" * 72)
    print("  ABLATION STUDY RESULTS")
    print("=" * 72 + "\n")
    print(results_df.to_markdown(index=False))
    print()

    # Optionally save to CSV.
    csv_path = Path(args.persist_dir) / "ablation_results.csv"
    results_df.to_csv(csv_path, index=False)
    logger.info("Results saved to %s", csv_path)


if __name__ == "__main__":
    main()
