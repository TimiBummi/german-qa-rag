"""
Retrieval evaluation for the German QA RAG pipeline.

Computes Recall@k and MRR@k by checking whether the gold Wikipedia passage
for each question is recovered among the top-k results.

GermanQuad is extractive QA: every answer is a span from a known Wikipedia
context, so "correct retrieval" means the system returned that exact passage.

Two evaluation modes:

  --mode closed (default)
      Builds a temporary in-memory index from the evaluation split's own
      unique passages. Every gold context is guaranteed to be indexed — this
      isolates retrieval quality from index completeness and gives a clean,
      reproducible metric for the embedding model's discrimination ability.

  --mode open
      Queries the persistent ChromaDB on disk (built by data/build_index.py).
      Measures end-to-end pipeline recall as actually deployed.
      Requires a fully built index (run: python data/build_index.py).

Usage:
    # Closed eval — self-contained, no prior index needed:
    python evaluate/retrieval_metrics.py

    # Open eval — measures the deployed pipeline:
    python evaluate/retrieval_metrics.py --mode open --db-path ./chroma_db

    # With options:
    python evaluate/retrieval_metrics.py --n-samples 500 --top-k 5 --save
"""

import argparse
import json
import hashlib
from pathlib import Path

from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import chromadb
from tqdm import tqdm


EMBED_MODEL     = "paraphrase-multilingual-mpnet-base-v2"
COLLECTION_NAME = "germanquad"

SCRIPT_DIR      = Path(__file__).parent
DEFAULT_DB_PATH = str(SCRIPT_DIR.parent / "chroma_db")
RESULTS_FILE    = SCRIPT_DIR / "retrieval_results.json"


def md5(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


# ── Metric helpers ──────────────────────────────────────────────────────────

def recall_at_k(retrieved: list[str], gold: str, k: int) -> float:
    """1 if the gold passage is among the top-k retrieved results, else 0."""
    gold_norm = gold.strip()
    return float(any(doc.strip() == gold_norm for doc in retrieved[:k]))


def reciprocal_rank(retrieved: list[str], gold: str) -> float:
    """1/rank of the first correct result; 0 if not found in the list."""
    gold_norm = gold.strip()
    for rank, doc in enumerate(retrieved, start=1):
        if doc.strip() == gold_norm:
            return 1.0 / rank
    return 0.0


# ── Index helpers ────────────────────────────────────────────────────────────

def build_temp_index(
    passages: list[dict],
    embed_model: SentenceTransformer,
) -> chromadb.Collection:
    """
    Build an in-memory ChromaDB collection from a list of passage dicts.

    Each dict must have keys: id, text, title.
    Returns the populated collection.
    """
    client     = chromadb.EphemeralClient()
    collection = client.create_collection(
        name     = COLLECTION_NAME,
        metadata = {"hnsw:space": "cosine"},
    )

    texts      = [p["text"]  for p in passages]
    ids        = [p["id"]    for p in passages]
    metadatas  = [{"title": p["title"]} for p in passages]

    BATCH = 256
    for i in range(0, len(passages), BATCH):
        batch_texts = texts[i : i + BATCH]
        embeddings  = embed_model.encode(batch_texts, show_progress_bar=False).tolist()
        collection.add(
            ids        = ids[i : i + BATCH],
            embeddings = embeddings,
            documents  = batch_texts,
            metadatas  = metadatas[i : i + BATCH],
        )

    return collection


def extract_unique_passages(rows: list[dict]) -> list[dict]:
    """Deduplicate context passages; preserves insertion order."""
    seen, result = set(), []
    for row in rows:
        ctx = row["context"].strip()
        key = md5(ctx)
        if key not in seen:
            seen.add(key)
            result.append({
                "id":    key,
                "text":  ctx,
                "title": row.get("title", ""),
            })
    return result


# ── Main evaluation loop ─────────────────────────────────────────────────────

def evaluate_retrieval(
    mode: str,
    db_path: str,
    split: str,
    n_samples: int | None,
    top_k: int,
) -> dict:
    # --- Load dataset ---
    print("Loading GermanQuad ...")
    dataset = load_dataset("deepset/germanquad", trust_remote_code=True)
    data = list(dataset[split])
    if n_samples:
        data = data[:n_samples]
    print(f"  {len(data)} questions from split='{split}'")

    # --- Embedding model ---
    print(f"Loading embedding model: {EMBED_MODEL}")
    embed_model = SentenceTransformer(EMBED_MODEL)

    # --- Index ---
    if mode == "closed":
        passages = extract_unique_passages(data)
        print(f"Building temporary in-memory index ({len(passages)} unique passages) ...")
        collection = build_temp_index(passages, embed_model)
    else:
        print(f"Connecting to on-disk ChromaDB: {db_path}")
        client     = chromadb.PersistentClient(path=db_path)
        collection = client.get_collection(COLLECTION_NAME)
    print(f"  Index contains {collection.count():,} passages")

    # --- Evaluation loop ---
    recalls  = {1: [], 3: [], 5: []}
    mrr_list = []

    for row in tqdm(data, desc="Evaluating"):
        question     = row["question"]
        gold_context = row["context"].strip()

        query_vec = embed_model.encode([question]).tolist()
        results   = collection.query(
            query_embeddings = query_vec,
            n_results        = top_k,
            include          = ["documents"],
        )
        retrieved = results["documents"][0]

        for k in [1, 3, 5]:
            if k <= top_k:
                recalls[k].append(recall_at_k(retrieved, gold_context, k))
        mrr_list.append(reciprocal_rank(retrieved, gold_context))

    # --- Aggregate ---
    n = len(data)
    unique_passages = len(extract_unique_passages(data)) if mode == "closed" else None
    summary = {
        "mode":             mode,
        "split":            split,
        "n_samples":        n,
        "index_size":       collection.count(),
        "unique_passages":  unique_passages,
        "recall@1":         sum(recalls[1]) / n,
        "recall@3":         sum(recalls[3]) / n,
        "recall@5":         sum(recalls[5]) / n,
        "mrr@5":            sum(mrr_list)   / n,
    }
    return summary


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval pipeline on GermanQuad",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage:")[1],
    )
    parser.add_argument("--mode",      default="closed", choices=["closed", "open"],
                        help="'closed': temp index from eval split; 'open': use on-disk ChromaDB")
    parser.add_argument("--db-path",   default=DEFAULT_DB_PATH,
                        help="Path to ChromaDB directory (open mode only)")
    parser.add_argument("--split",     default="test",
                        choices=["train", "validation", "test"],
                        help="Dataset split to evaluate (default: test)")
    parser.add_argument("--n-samples", type=int, default=500,
                        help="Questions to evaluate; None = full split (default: 500)")
    parser.add_argument("--top-k",     type=int, default=5,
                        help="Passages to retrieve per question (default: 5)")
    parser.add_argument("--save",      action="store_true",
                        help=f"Save results to {RESULTS_FILE}")
    args = parser.parse_args()

    results = evaluate_retrieval(
        mode=args.mode,
        db_path=args.db_path,
        split=args.split,
        n_samples=args.n_samples,
        top_k=args.top_k,
    )

    sep = "─" * 55
    print(f"\nRetrieval evaluation ({results['mode']} mode)")
    print(f"  Split: {results['split']}  |  n={results['n_samples']}  "
          f"|  index: {results['index_size']:,} passages  |  top-{args.top_k}")
    print(sep)
    print(f"  Recall@1    {results['recall@1']:.3f}")
    print(f"  Recall@3    {results['recall@3']:.3f}")
    print(f"  Recall@5    {results['recall@5']:.3f}")
    print(f"  MRR@5       {results['mrr@5']:.3f}")

    if args.save:
        RESULTS_FILE.write_text(json.dumps(results, indent=2))
        print(f"\nSaved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
