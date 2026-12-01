"""
Retrieval evaluation for the German QA RAG pipeline.

Computes Recall@k and MRR@k by checking whether the gold passage for each
question is among the top-k results. GermanQuAD is extractive QA: every answer
is a span from a known context, so "correct retrieval" = that exact passage.

Modes:
  --mode closed (default)
      Temporary in-memory index from the eval questions' own unique passages
      (102 for the first 500 test questions). Isolates the embedding model's
      discrimination ability from index completeness.
  --mode open
      Queries the persistent ChromaDB built by data/build_index.py (all 3,014
      passages). Measures the pipeline as deployed.
      With --store azure_search: the Azure AI Search index (scripts/build_search_index.py,
      same 3,014 passages and te3-small vectors) in --search-mode vector | text | hybrid.

Usage:
    python evaluate/retrieval_metrics.py --embedder sbert --mode closed --save
    python evaluate/retrieval_metrics.py --embedder azure --mode open --save
    python evaluate/retrieval_metrics.py --embedder azure --mode open --store azure_search --search-mode hybrid --save
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate.metrics import recall_at_k, reciprocal_rank
from qa.config import Settings
from qa.data import load_germanquad, passage_id, unique_passages
from qa.pipeline import RAGPipeline, build_embedder, build_store
from qa.stores import ChromaStore, collection_name

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = str(SCRIPT_DIR.parent / "chroma_db")
RESULTS_FILE = SCRIPT_DIR / "retrieval_results.json"
KS = (1, 3, 5)


def evaluate_retrieval(embedder_name: str, mode: str, db_path: str, split: str,
                       n_samples: int | None, top_k: int, store_name: str = "chroma",
                       search_mode: str = "hybrid") -> dict:
    print("Loading GermanQuAD ...")
    data = list(load_germanquad(split))
    if n_samples:
        data = data[:n_samples]
    print(f"  {len(data)} questions from split='{split}'")

    embedder = build_embedder(Settings(embedder=embedder_name))
    name = collection_name(embedder.key)

    if mode == "closed":
        passages = unique_passages(data)
        print(f"Building in-memory index ({len(passages)} unique passages) with {embedder.key} ...")
        store = ChromaStore.create(name)
        store.add(passages, embedder.embed([p.text for p in passages]))
    elif store_name == "azure_search":
        settings = Settings(store="azure_search", search_mode=search_mode)
        print(f"Opening Azure AI Search index '{settings.azure_search_index}' ({search_mode})")
        store = build_store(settings, embedder.key)
    else:
        print(f"Opening ChromaDB collection '{name}' at {db_path}")
        store = ChromaStore.open(db_path, name)
    print(f"  Index contains {store.count():,} passages")

    pipeline = RAGPipeline(embedder, store, top_k=top_k)
    start = time.time()
    results = pipeline.retrieve_many([row["question"] for row in data], k=top_k)
    query_seconds = time.time() - start

    recalls = {k: 0.0 for k in KS if k <= top_k}
    mrr = 0.0
    for row, retrieved in zip(data, results):
        gold = passage_id(row["context"])
        ids = [p.id for p in retrieved]
        for k in recalls:
            recalls[k] += recall_at_k(ids, gold, k)
        mrr += reciprocal_rank(ids, gold)

    n = len(data)
    summary = {
        "embedder": embedder.key,
        "mode": mode,
        "store": store_name if mode == "open" else "chroma",
        **({"search_mode": search_mode} if store_name == "azure_search" else {}),
        "split": split,
        "n_samples": n,
        "index_size": store.count(),
        **{f"recall@{k}": v / n for k, v in recalls.items()},
        f"mrr@{top_k}": mrr / n,
        "query_seconds_total": round(query_seconds, 1),
    }
    if hasattr(embedder, "tokens_used"):
        summary["embedding_tokens"] = embedder.tokens_used
    return summary


def save(summary: dict) -> None:
    """Results file holds one entry per (embedder, mode); re-runs overwrite their entry."""
    existing = json.loads(RESULTS_FILE.read_text()) if RESULTS_FILE.exists() else {}
    if "mode" in existing:  # old single-result format (SBERT closed)
        existing = {f"sbert/{existing['mode']}": {"embedder": "sbert", **existing}}
    key = f"{summary['embedder']}/{summary['mode']}"
    if summary.get("search_mode"):
        key += f"/search-{summary['search_mode']}"
    existing[key] = summary
    RESULTS_FILE.write_text(json.dumps(existing, indent=2))
    print(f"\nSaved to {RESULTS_FILE}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval on GermanQuAD",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage:")[1],
    )
    parser.add_argument("--embedder", default="sbert", choices=["sbert", "azure"])
    parser.add_argument("--mode", default="closed", choices=["closed", "open"])
    parser.add_argument("--store", default="chroma", choices=["chroma", "azure_search"], help="open mode only")
    parser.add_argument("--search-mode", default="hybrid", choices=["vector", "text", "hybrid"])
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH, help="ChromaDB directory (open mode)")
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument("--n-samples", type=int, default=500, help="0 = full split")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--save", action="store_true", help=f"Save to {RESULTS_FILE.name}")
    args = parser.parse_args()
    if args.store == "azure_search" and args.mode != "open":
        parser.error("--store azure_search needs --mode open")

    r = evaluate_retrieval(args.embedder, args.mode, args.db_path, args.split,
                           args.n_samples or None, args.top_k, args.store, args.search_mode)

    print(f"\nRetrieval eval: {r['embedder']}, {r['mode']} mode, {r['store']} {r.get('search_mode', '')}")
    print(f"  split={r['split']}  n={r['n_samples']}  index={r['index_size']:,}  top-{args.top_k}")
    print("-" * 55)
    for key, val in r.items():
        if key.startswith(("recall@", "mrr@")):
            print(f"  {key:<10} {val:.3f}")
    if args.save:
        save(r)


if __name__ == "__main__":
    main()
