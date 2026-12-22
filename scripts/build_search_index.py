"""
Create the Azure AI Search index and fill it from the local Chroma collection.

The passages were already embedded with text-embedding-3-small for Chroma (Day 2), so the
vectors are copied instead of re-embedded: no Azure OpenAI cost, and Chroma and AI Search
hold exactly the same vectors (a vector-mode eval must then reproduce the Chroma numbers).

Index schema:
  id             key (MD5 of the passage text, same IDs as Chroma)
  title          searchable, German analyzer (de.microsoft: stemming, compound words)
  content        searchable, German analyzer → keyword (BM25) half of hybrid search
  contentVector  1536 floats, HNSW, cosine → vector half

Needs the role "Search Index Data Contributor" on the search service (keyless).

Usage:
    python scripts/build_search_index.py            # create if missing, upload
    python scripts/build_search_index.py --recreate # delete + create, upload
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qa.config import Settings
from qa.stores import collection_name

DIMENSIONS = 1536  # text-embedding-3-small


def index_definition(name: str):
    from azure.search.documents.indexes.models import (
        HnswAlgorithmConfiguration,
        HnswParameters,
        SearchableField,
        SearchField,
        SearchFieldDataType,
        SearchIndex,
        SimpleField,
        VectorSearch,
        VectorSearchProfile,
    )

    return SearchIndex(
        name=name,
        fields=[
            SimpleField(name="id", type=SearchFieldDataType.String, key=True),
            SearchableField(name="title", type=SearchFieldDataType.String, analyzer_name="de.microsoft"),
            SearchableField(name="content", type=SearchFieldDataType.String, analyzer_name="de.microsoft"),
            SearchField(
                name="contentVector",
                type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                searchable=True,
                vector_search_dimensions=DIMENSIONS,
                vector_search_profile_name="hnsw-cosine",
            ),
        ],
        vector_search=VectorSearch(
            algorithms=[HnswAlgorithmConfiguration(name="hnsw", parameters=HnswParameters(metric="cosine"))],
            profiles=[VectorSearchProfile(name="hnsw-cosine", algorithm_configuration_name="hnsw")],
        ),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recreate", action="store_true", help="delete the index first")
    ap.add_argument("--batch", type=int, default=100, help="documents per upload request (~30 KB each)")
    args = ap.parse_args()

    import chromadb
    from azure.identity import DefaultAzureCredential
    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient

    s = Settings()
    if not s.azure_search_endpoint:
        sys.exit("AZURE_SEARCH_ENDPOINT is not set (see .env)")
    cred = DefaultAzureCredential()
    admin = SearchIndexClient(s.azure_search_endpoint, cred)

    existing = list(admin.list_index_names())
    if args.recreate and s.azure_search_index in existing:
        admin.delete_index(s.azure_search_index)
        print(f"Deleted index {s.azure_search_index}")
    if args.recreate or s.azure_search_index not in existing:
        admin.create_index(index_definition(s.azure_search_index))
        print(f"Created index {s.azure_search_index}")

    col = chromadb.PersistentClient(path=s.chroma_path).get_collection(collection_name("azure-te3small"))
    data = col.get(include=["documents", "metadatas", "embeddings"])
    docs = [
        {"id": i, "title": (m or {}).get("title", ""), "content": d, "contentVector": [float(x) for x in e]}
        for i, d, m, e in zip(data["ids"], data["documents"], data["metadatas"], data["embeddings"])
    ]
    print(f"Read {len(docs)} passages + vectors from Chroma '{col.name}'")

    client = SearchClient(s.azure_search_endpoint, s.azure_search_index, cred)
    # Rerun-safe: re-uploading over a complete index fails on the Free tier ("Storage quota has been exceeded",
    # 50 MB): overwritten documents still count until Search compacts them (seen on a redeploy, 22.12.2026).
    if not args.recreate and client.get_document_count() == len(docs):
        print(f"Index {s.azure_search_index} already holds all {len(docs)} documents, skipping the upload")
        return
    t0 = time.time()
    for i in range(0, len(docs), args.batch):
        results = client.merge_or_upload_documents(docs[i : i + args.batch])
        failed = [r.key for r in results if not r.succeeded]
        if failed:
            sys.exit(f"Upload failed for {len(failed)} docs, e.g. {failed[:3]}")
    print(f"Uploaded {len(docs)} documents in {time.time() - t0:.0f} s")

    # The document count is updated asynchronously; wait until the index has caught up.
    for _ in range(30):
        n = client.get_document_count()
        if n == len(docs):
            break
        time.sleep(2)
    stats = admin.get_index_statistics(s.azure_search_index)
    print(f"Index: {n} documents, {stats['storageSize'] / 1e6:.1f} MB storage, "
          f"{stats['vectorIndexSize'] / 1e6:.1f} MB vector index")


if __name__ == "__main__":
    main()
