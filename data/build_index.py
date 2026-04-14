"""
Build RAG index for German QA.

Loads the GermanQuad dataset, deduplicates context passages, embeds them
with a multilingual sentence transformer, and stores them in a local
ChromaDB collection.

Usage:
    python data/build_index.py
    python data/build_index.py --db-path ./chroma_db --batch-size 64 --limit 500

Output:
    A ChromaDB collection at --db-path named "germanquad".
    Re-running is idempotent: existing collections are deleted and rebuilt.
"""

import argparse
import hashlib
from pathlib import Path

from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import chromadb
from tqdm import tqdm


COLLECTION_NAME = "germanquad"
EMBED_MODEL     = "paraphrase-multilingual-mpnet-base-v2"


def deduplicate_passages(dataset) -> list[dict]:
    """
    Extract unique context passages across all splits.

    GermanQuad has ~14k questions but far fewer unique contexts —
    many questions share the same Wikipedia passage. We index passages,
    not questions, so deduplication avoids redundant embeddings and
    inflated retrieval results.

    Returns a list of dicts: {id, text, title}
    """
    seen   = set()
    result = []

    for split in ("train", "validation", "test"):
        if split not in dataset:
            continue
        for row in dataset[split]:
            context = row["context"].strip()
            key     = hashlib.md5(context.encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            result.append({
                "id":    key,
                "text":  context,
                "title": row.get("title", ""),
            })

    return result


def batch(items: list, size: int):
    """Yield successive chunks of `size` from `items`."""
    for i in range(0, len(items), size):
        yield items[i : i + size]


def build_index(db_path: str, batch_size: int, limit: int | None) -> None:
    # --- Load dataset ---
    print("Loading GermanQuad ...")
    dataset = load_dataset("deepset/germanquad", trust_remote_code=True)

    passages = deduplicate_passages(dataset)
    print(f"  {len(passages):,} unique passages across all splits")

    if limit:
        passages = passages[:limit]
        print(f"  Limiting to {limit:,} passages (--limit flag)")

    # --- Load embedding model ---
    print(f"\nLoading embedding model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)
    
    # Robustly get embedding dimension (handle deprecation and missing method)
    if hasattr(model, "get_embedding_dimension"):
        emb_dim = model.get_embedding_dimension()
    elif hasattr(model, "get_sentence_embedding_dimension"):
        emb_dim = model.get_sentence_embedding_dimension()
    elif hasattr(model, "get_sentence_embedding_model"):
        emb_dim = model.get_sentence_embedding_model().get_word_embedding_dimension()
    else:
        emb_dim = "unknown"
    print(f"  Embedding dim: {emb_dim}")

    # --- Set up ChromaDB ---
    print(f"\nInitialising ChromaDB at: {db_path}")
    client     = chromadb.PersistentClient(path=db_path)

    # Delete existing collection so re-runs are clean
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        print(f"  Deleting existing collection '{COLLECTION_NAME}'")
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name     = COLLECTION_NAME,
        metadata = {"hnsw:space": "cosine"},   # cosine similarity
    )

    # --- Embed and insert in batches ---
    print(f"\nEmbedding and indexing {len(passages):,} passages (batch size {batch_size}) ...")
    for chunk in tqdm(list(batch(passages, batch_size)), unit="batch"):
        texts     = [p["text"]  for p in chunk]
        ids       = [p["id"]    for p in chunk]
        metadatas = [{"title": p["title"]} for p in chunk]

        embeddings = model.encode(texts, show_progress_bar=False).tolist()

        collection.add(
            ids        = ids,
            embeddings = embeddings,
            documents  = texts,
            metadatas  = metadatas,
        )

    print(f"\nDone. Collection '{COLLECTION_NAME}' has {collection.count():,} passages.")
    print(f"Index saved at: {Path(db_path).resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Build ChromaDB index from GermanQuad passages")
    parser.add_argument("--db-path",    default="./chroma_db",
                        help="Directory for ChromaDB storage (default: ./chroma_db)")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Embedding batch size (default: 64)")
    parser.add_argument("--limit",      type=int, default=None,
                        help="Index only the first N passages — useful for quick tests")
    args = parser.parse_args()

    build_index(args.db_path, args.batch_size, args.limit)


if __name__ == "__main__":
    main()
