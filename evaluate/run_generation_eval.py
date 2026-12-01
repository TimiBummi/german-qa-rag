"""
Generation evaluation against Azure OpenAI (no GPU needed).

Same protocol as evaluate.ipynb (first N GermanQuAD test questions, first gold answer,
top-3 passages joined by blank lines, EM / Token F1 / BERTScore with lang='de'), so the
rows are comparable with the Mistral numbers in the README.

Configs:
  gpt-norag-A      no retrieval, prompt A                 (vs. Mistral baseline / fine-tuned)
  gpt-rag-sbert-A  SBERT retrieval (same as Mistral RAG)  (isolates the generator)
  gpt-rag-te3-A    text-embedding-3-small retrieval       (isolates retrieval, vs. the row above)
  gpt-rag-te3-B    te3 retrieval, extractive prompt B     (answer style vs. metric)

Requests are throttled client-side (--rpm). The deployment allows 1 request/min per 1k TPM,
and Azure reserves prompt + max_tokens against the TPM when it admits a request, so
8 unthrottled threads hit 429s within seconds (first full run, 27.11.).

Every answer is appended to evaluate/predictions/<config>.jsonl as soon as it arrives.
A rerun only asks Azure for questions that aren't in the file yet, so a crash, or a
20-question trial followed by the full run, never pays for a question twice.

Usage:
    python evaluate/run_generation_eval.py --config gpt-rag-te3-A --n 20 --no-bertscore
    python evaluate/run_generation_eval.py --config gpt-rag-te3-A --save
"""

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate.metrics import exact_match, max_over_refs, token_f1, token_recall
from qa.config import Settings
from qa.data import load_germanquad, passage_id
from qa.pipeline import build_generator, build_pipeline, format_context

SCRIPT_DIR = Path(__file__).resolve().parent
PRED_DIR = SCRIPT_DIR / "predictions"
RESULTS_FILE = SCRIPT_DIR / "generation_results.json"

CONFIGS = {
    "gpt-norag-A": {"embedder": None, "prompt": "A"},
    "gpt-rag-sbert-A": {"embedder": "sbert", "prompt": "A"},
    "gpt-rag-te3-A": {"embedder": "azure", "prompt": "A"},
    "gpt-rag-te3-B": {"embedder": "azure", "prompt": "B"},
}


# ── Throttle ─────────────────────────────────────────────────────────────────

class Throttle:
    """Spaces calls evenly across threads: at most `per_minute` starts per minute."""

    def __init__(self, per_minute: float):
        self.interval = 60.0 / per_minute
        self.next_slot = time.monotonic()
        self.lock = threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            slot = max(self.next_slot, now)
            self.next_slot = slot + self.interval
        time.sleep(max(0.0, slot - now))


# ── Prediction cache ─────────────────────────────────────────────────────────

def load_cache(path: Path) -> dict[str, dict]:
    """Predictions already on disk, keyed by question id. Ignores a half-written last line."""
    cache: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            cache[rec["id"]] = rec
    return cache


# ── Run ──────────────────────────────────────────────────────────────────────

def predict(config: str, rows: list[dict], workers: int, rpm: float) -> list[dict]:
    spec = CONFIGS[config]
    path = PRED_DIR / f"{config}.jsonl"
    PRED_DIR.mkdir(exist_ok=True)
    cache = load_cache(path)
    todo = [r for r in rows if str(r["id"]) not in cache]
    print(f"{config}: {len(rows) - len(todo)} cached, {len(todo)} to ask Azure")

    if todo:
        settings = Settings(generator="azure", prompt_variant=spec["prompt"])
        generator = build_generator(settings)

        contexts: list[list] = [[] for _ in todo]
        if spec["embedder"]:
            print(f"Retrieving top-{settings.top_k} with {spec['embedder']} ...")
            pipeline = build_pipeline(Settings(embedder=spec["embedder"]), with_generator=False)
            contexts = pipeline.retrieve_many([r["question"] for r in todo])

        lock = threading.Lock()
        throttle = Throttle(rpm)

        def ask(row, passages):
            throttle.wait()
            c = generator.complete(row["question"], format_context(passages) if passages else "")
            gold_pid = passage_id(row["context"])
            return {
                "id": str(row["id"]),
                "question": row["question"],
                "gold": row["answers"]["text"],
                "pred": c.text,
                "retrieved_ids": [p.id for p in passages],
                "gold_retrieved": gold_pid in {p.id for p in passages} if passages else None,
                "prompt_tokens": c.prompt_tokens,
                "completion_tokens": c.completion_tokens,
                "finish_reason": c.finish_reason,
                "filtered": c.filtered,
            }

        t0 = time.time()
        with path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as pool:
            futures = [pool.submit(ask, r, ctx) for r, ctx in zip(todo, contexts)]
            for i, fut in enumerate(as_completed(futures), 1):
                rec = fut.result()
                with lock:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                cache[rec["id"]] = rec
                if i % 50 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)}  ({time.time() - t0:.0f} s)")

    return [cache[str(r["id"])] for r in rows]


def summarize(config: str, recs: list[dict], bertscore: bool) -> dict:
    preds = [r["pred"] for r in recs]
    golds = [r["gold"][0] for r in recs]  # first reference, as in the notebook
    n = len(recs)
    mean = lambda xs: sum(xs) / len(xs) if xs else None

    f1s = [token_f1(p, g) for p, g in zip(preds, golds)]
    out = {
        "config": config,
        "n": n,
        "exact_match": mean([exact_match(p, g) for p, g in zip(preds, golds)]),
        "token_f1": mean(f1s),
        "token_recall": mean([token_recall(p, g) for p, g in zip(preds, golds)]),
        "exact_match_max_refs": mean([max_over_refs(exact_match, r["pred"], r["gold"]) for r in recs]),
        "token_f1_max_refs": mean([max_over_refs(token_f1, r["pred"], r["gold"]) for r in recs]),
        "bertscore_f1": None,
        "avg_answer_words": mean([len(p.split()) for p in preds]),
        "content_filtered": sum(r["filtered"] for r in recs),
        "truncated": sum(r["finish_reason"] == "length" for r in recs),
        "prompt_tokens": sum(r["prompt_tokens"] for r in recs),
        "completion_tokens": sum(r["completion_tokens"] for r in recs),
    }
    if recs and recs[0]["gold_retrieved"] is not None:
        hit = [f for f, r in zip(f1s, recs) if r["gold_retrieved"]]
        miss = [f for f, r in zip(f1s, recs) if not r["gold_retrieved"]]
        out["gold_passage_in_context"] = len(hit) / n
        out["token_f1_if_gold_retrieved"] = mean(hit)
        out["token_f1_if_gold_missed"] = mean(miss)
    if bertscore:
        from bert_score import score as bert_score

        # Empty answers (prompt blocked by the content filter) score 0, like EM/F1 do.
        # bert_score can't take them anyway: its empty-string path calls a tokenizer
        # method that transformers 5 removed.
        idx = [i for i, p in enumerate(preds) if p.strip()]
        _, _, f = bert_score([preds[i] for i in idx], [golds[i] for i in idx], lang="de", verbose=False)
        out["bertscore_f1"] = f.sum().item() / n
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", choices=CONFIGS, required=True)
    ap.add_argument("--n", type=int, default=500, help="first N test questions (notebook used 500)")
    ap.add_argument("--workers", type=int, default=8, help="parallel requests")
    ap.add_argument("--rpm", type=float, default=60, help="max requests per minute (deployment: 1 RPM per 1k TPM)")
    ap.add_argument("--no-bertscore", action="store_true", help="skip BERTScore (downloads a ~700 MB model)")
    ap.add_argument("--save", action="store_true", help=f"store the summary in {RESULTS_FILE.name}")
    args = ap.parse_args()

    rows = list(load_germanquad("test"))[: args.n]
    recs = predict(args.config, rows, args.workers, args.rpm)
    summary = summarize(args.config, recs, bertscore=not args.no_bertscore)

    print(f"\nGeneration eval: {args.config}  (n={summary['n']})")
    print("-" * 55)
    for k, v in summary.items():
        if k not in ("config", "n"):
            print(f"  {k:28s} {v:.3f}" if isinstance(v, float) else f"  {k:28s} {v}")

    if args.save:
        results = json.loads(RESULTS_FILE.read_text()) if RESULTS_FILE.exists() else {}
        results[args.config] = summary
        RESULTS_FILE.write_text(json.dumps(results, indent=2))
        print(f"\nSaved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
