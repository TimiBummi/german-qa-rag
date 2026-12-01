"""Evaluation metrics, shared by the notebook and the CLI eval scripts.

Generation: Exact Match and Token F1 (moved unchanged from evaluate.ipynb).
Retrieval:  Recall@k and reciprocal rank over passage IDs.
"""

import re
from collections import Counter
from typing import Sequence


# ── Generation ───────────────────────────────────────────────────────────────

def normalize(text: str) -> str:
    """Lowercase, strip punctuation and extra whitespace."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize(pred) == normalize(gold))


def token_f1(pred: str, gold: str) -> float:
    pred_tokens = normalize(pred).split()
    gold_tokens = normalize(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    n_common = sum(common.values())
    if n_common == 0:
        return 0.0
    precision = n_common / len(pred_tokens)
    recall = n_common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def token_recall(pred: str, gold: str) -> float:
    """Share of gold tokens that appear in the prediction. Ignores extra words, so it
    doesn't punish full-sentence answers (but rewards pasting the whole passage)."""
    pred_tokens = normalize(pred).split()
    gold_tokens = normalize(gold).split()
    if not gold_tokens:
        return float(not pred_tokens)
    return sum((Counter(pred_tokens) & Counter(gold_tokens)).values()) / len(gold_tokens)


def max_over_refs(metric, pred: str, golds: Sequence[str]) -> float:
    """SQuAD-style: best score against any of the reference answers."""
    return max(metric(pred, g) for g in golds)


# ── Retrieval ────────────────────────────────────────────────────────────────

def recall_at_k(retrieved_ids: Sequence[str], gold_id: str, k: int) -> float:
    """1 if the gold passage is among the top-k retrieved results, else 0."""
    return float(gold_id in retrieved_ids[:k])


def reciprocal_rank(retrieved_ids: Sequence[str], gold_id: str) -> float:
    """1/rank of the gold passage; 0 if it was not retrieved."""
    for rank, pid in enumerate(retrieved_ids, start=1):
        if pid == gold_id:
            return 1.0 / rank
    return 0.0
