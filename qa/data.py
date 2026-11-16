"""GermanQuAD loading and passage deduplication."""

import hashlib
from dataclasses import dataclass

DATASET_NAME = "deepset/germanquad"
# The dataset's loading script downloads from a dead S3 URL. The Hub keeps an
# auto-converted parquet copy (same 11,518 train / 2,204 test rows) on this ref.
DATASET_REVISION = "refs/convert/parquet"
DATASET_DATA_DIR = "plain_text"


@dataclass
class Passage:
    id: str
    text: str
    title: str
    score: float | None = None  # similarity, set by stores on search


def load_germanquad(split: str | None = None):
    """Load GermanQuAD (DatasetDict, or a single split if `split` is given)."""
    from datasets import load_dataset

    return load_dataset(
        DATASET_NAME, revision=DATASET_REVISION, data_dir=DATASET_DATA_DIR, split=split
    )


def passage_id(context: str) -> str:
    """Stable passage ID: MD5 of the stripped context text (same as the original index)."""
    return hashlib.md5(context.strip().encode()).hexdigest()


def title_of(context: str) -> str:
    """GermanQuAD has no title column; the article title is the first line of the context."""
    return context.strip().split("\n", 1)[0].strip()


def unique_passages(rows) -> list[Passage]:
    """Deduplicate context passages, preserving first-seen order.

    GermanQuAD has ~14k questions but only 3,014 unique contexts. We index passages,
    not questions, so duplicates would waste embeddings and inflate retrieval scores.
    """
    seen: set[str] = set()
    result: list[Passage] = []
    for row in rows:
        ctx = row["context"].strip()
        pid = passage_id(ctx)
        if pid not in seen:
            seen.add(pid)
            result.append(Passage(id=pid, text=ctx, title=title_of(ctx)))
    return result


def all_unique_passages(dataset) -> list[Passage]:
    """Unique passages across all splits of a DatasetDict (the full 'open' index)."""
    rows = (row for split in ("train", "validation", "test") if split in dataset for row in dataset[split])
    return unique_passages(rows)
