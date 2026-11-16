"""
Build the RAG index for German QA.

Loads GermanQuAD, deduplicates context passages (3,014 unique), embeds them with
the chosen embedder and stores them in a local ChromaDB collection
(one collection per embedder, see qa.stores.collection_name).

Usage:
    python data/build_index.py                       # SBERT (local)
    python data/build_index.py --embedder azure      # Azure OpenAI text-embedding-3-small
    python data/build_index.py --limit 200           # quick test

Re-running is idempotent: the collection is deleted and rebuilt.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm import tqdm

from qa.config import Settings
from qa.data import all_unique_passages, load_germanquad
from qa.pipeline import build_embedder
from qa.stores import ChromaStore, collection_name

DEFAULT_DB_PATH = str(Path(__file__).resolve().parent.parent / "chroma_db")


def build_index(embedder_name: str, db_path: str, batch_size: int, limit: int | None) -> None:
    print("Loading GermanQuAD ...")
    passages = all_unique_passages(load_germanquad())
    print(f"  {len(passages):,} unique passages across all splits")
    if limit:
        passages = passages[:limit]
        print(f"  Limiting to {limit:,} passages (--limit)")

    embedder = build_embedder(Settings(embedder=embedder_name))
    name = collection_name(embedder.key)
    print(f"\nEmbedder: {embedder.key}  ->  collection '{name}' at {db_path}")
    store = ChromaStore.create(name, path=db_path)

    start = time.time()
    for i in tqdm(range(0, len(passages), batch_size), unit="batch"):
        chunk = passages[i : i + batch_size]
        store.add(chunk, embedder.embed([p.text for p in chunk]))

    print(f"\nDone in {time.time() - start:.0f}s. Collection '{name}' has {store.count():,} passages.")
    if hasattr(embedder, "tokens_used"):
        print(f"Embedding tokens used: {embedder.tokens_used:,}")


def main():
    parser = argparse.ArgumentParser(description="Build ChromaDB index from GermanQuAD passages")
    parser.add_argument("--embedder", default="sbert", choices=["sbert", "azure"])
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH, help="ChromaDB directory")
    parser.add_argument("--batch-size", type=int, default=64, help="Embedding batch size")
    parser.add_argument("--limit", type=int, default=None, help="Index only the first N passages")
    args = parser.parse_args()
    build_index(args.embedder, args.db_path, args.batch_size, args.limit)


if __name__ == "__main__":
    main()
