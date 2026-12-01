"""
LLM-as-judge evaluation of the cached Azure predictions with Azure AI Foundry's built-in evaluators.

Why: EM / Token F1 penalise correct full-sentence answers (see README). The judge asks instead:
  similarity    (1-5) Does the answer mean the same as the gold answer?    → correctness
  groundedness  (1-5) Is every claim in the answer supported by the passages? → hallucination
                      (RAG configs only; needs the retrieved passages)

Judge = gpt-4.1-mini, the same model that wrote the answers, so it may favour its own style.
Validate with a human spot-check (--sample writes evaluate/judge_check.md).

Two steps, so a crash never pays twice and the portal upload costs no model calls:
  1. judge   Each (config, answer, evaluator) result is appended to evaluate/judgments/<config>.jsonl,
             throttled (--rpm per evaluator; the evaluators' own prompts are ~1k-2.4k tokens).
  2. upload  evaluate() with pass-through evaluators that read the cached scores → results appear
             in the Foundry project (portal: Evaluation tab). Needs the "Foundry User" role.

Usage:
    python evaluate/run_judge_eval.py judge --config gpt-rag-te3-B --n 5
    python evaluate/run_judge_eval.py judge --config all
    python evaluate/run_judge_eval.py summary --save
    python evaluate/run_judge_eval.py upload --config all
    python evaluate/run_judge_eval.py sample --k 25
"""

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate.metrics import token_f1
from evaluate.run_generation_eval import CONFIGS, PRED_DIR, Throttle, load_cache

SCRIPT_DIR = Path(__file__).resolve().parent
JUDGE_DIR = SCRIPT_DIR / "judgments"
RESULTS_FILE = SCRIPT_DIR / "judge_results.json"
CHECK_FILE = SCRIPT_DIR / "judge_check.md"
PROJECT_ENDPOINT = "https://german-qa.services.ai.azure.com/api/projects/german-qa-proj"
RPM = {"similarity": 45, "groundedness": 28}  # ~1.8k / ~3.2k tokens reserved per call at 100k TPM


def evaluators_for(config: str) -> list[str]:
    return ["similarity", "groundedness"] if CONFIGS[config]["embedder"] else ["similarity"]


def load_predictions(config: str) -> list[dict]:
    path = PRED_DIR / f"{config}.jsonl"
    return list(load_cache(path).values())


def load_judgments(config: str) -> dict[tuple[str, str], dict]:
    out = {}
    path = JUDGE_DIR / f"{config}.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                j = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[(j["id"], j["evaluator"])] = j
    return out


def passage_texts() -> dict[str, str]:
    from qa.data import all_unique_passages, load_germanquad

    return {p.id: p.text for p in all_unique_passages(load_germanquad())}


def make_evaluator(name: str):
    from azure.ai.evaluation import AzureOpenAIModelConfiguration, GroundednessEvaluator, SimilarityEvaluator
    from azure.identity import DefaultAzureCredential

    from qa.config import Settings

    s = Settings()
    cfg = AzureOpenAIModelConfiguration(
        azure_endpoint=s.azure_openai_endpoint, azure_deployment=s.azure_chat_deployment,
        api_version=s.azure_openai_api_version,
    )
    cls = {"similarity": SimilarityEvaluator, "groundedness": GroundednessEvaluator}[name]
    return cls(cfg, credential=DefaultAzureCredential())


def call_with_retry(fn, tries: int = 6):
    for attempt in range(tries):
        try:
            return fn()
        except Exception as e:  # 429s / dropped connections surface as different exception types per layer
            msg = str(e).lower()
            transient = any(s in msg for s in ("429", "rate limit", "connection error", "timeout", "timed out"))
            if attempt == tries - 1 or not transient:
                raise
            time.sleep(15 * (attempt + 1))


# ── 1. judge ─────────────────────────────────────────────────────────────────

def judge(config: str, n: int | None, workers: int):
    preds = sorted(load_predictions(config), key=lambda r: r["id"])[:n] if n else load_predictions(config)
    done = load_judgments(config)
    texts = passage_texts() if CONFIGS[config]["embedder"] else {}
    JUDGE_DIR.mkdir(exist_ok=True)
    path = JUDGE_DIR / f"{config}.jsonl"

    for ev_name in evaluators_for(config):
        todo = [r for r in preds if (r["id"], ev_name) not in done]
        print(f"{config} / {ev_name}: {len(preds) - len(todo)} cached, {len(todo)} to judge")
        if not todo:
            continue
        ev, throttle = make_evaluator(ev_name), Throttle(RPM[ev_name])

        def run(r):
            base = {"id": r["id"], "evaluator": ev_name}
            if not r["pred"].strip():  # prompt was blocked → no answer → worst score, no call
                return {**base, "score": 1.0, "reason": "empty answer (content filter)", "skipped": True}
            kwargs = {"query": r["question"], "response": r["pred"]}
            if ev_name == "similarity":
                kwargs["ground_truth"] = r["gold"][0]
            else:
                kwargs["context"] = "\n\n".join(texts[i] for i in r["retrieved_ids"])
            throttle.wait()
            res = call_with_retry(lambda: ev(**kwargs))
            props = res.get(f"{ev_name}_properties", {})
            return {**base, "score": res.get(ev_name), "reason": res.get(f"{ev_name}_reason"),
                    "prompt_tokens": props.get("prompt_tokens", 0),
                    "completion_tokens": props.get("completion_tokens", 0)}

        t0 = time.time()
        with path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as pool:
            futures = [pool.submit(run, r) for r in todo]
            for i, fut in enumerate(as_completed(futures), 1):
                j = fut.result()
                f.write(json.dumps(j, ensure_ascii=False) + "\n")
                f.flush()
                if i % 50 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)}  ({time.time() - t0:.0f} s)")


# ── 2. summary / upload / sample ─────────────────────────────────────────────

def summarize(config: str) -> dict:
    preds = {r["id"]: r for r in load_predictions(config)}
    js = load_judgments(config)
    out = {"config": config}
    for ev_name in evaluators_for(config):
        scores = [js[(i, ev_name)]["score"] for i in preds if (i, ev_name) in js]
        scores = [s for s in scores if s is not None]
        if not scores:
            continue
        out[f"{ev_name}_n"] = len(scores)
        out[f"{ev_name}_mean"] = sum(scores) / len(scores)
        out[f"{ev_name}_pass_rate"] = sum(s >= 3 for s in scores) / len(scores)  # SDK default threshold
        out[f"{ev_name}_score5_rate"] = sum(s >= 5 for s in scores) / len(scores)
        out[f"{ev_name}_tokens_in"] = sum(js[(i, ev_name)].get("prompt_tokens", 0) for i in preds if (i, ev_name) in js)
        out[f"{ev_name}_tokens_out"] = sum(js[(i, ev_name)].get("completion_tokens", 0) for i in preds if (i, ev_name) in js)
    return out


def upload(config: str):
    """Pass-through evaluators: the scores are already cached, so this costs no model calls."""
    import os
    import tempfile

    from azure.ai.evaluation import evaluate
    from azure.identity import DefaultAzureCredential

    preds = load_predictions(config)
    js = load_judgments(config)
    names = evaluators_for(config)
    rows = []
    for r in preds:
        row = {"query": r["question"], "response": r["pred"], "ground_truth": r["gold"][0],
               "token_f1": token_f1(r["pred"], r["gold"][0])}
        for n in names:
            j = js.get((r["id"], n), {})
            row[f"{n}_cached"], row[f"{n}_reason_cached"] = j.get("score"), j.get("reason")
        rows.append(row)

    # evaluate() inspects parameter names to map data columns, so no **kwargs here.
    def passthrough(name):
        def fn(score, reason):
            return {name: score, f"{name}_reason": reason}
        return fn

    def f1(value):
        return {"token_f1": value}

    evaluators = {n: passthrough(n) for n in names} | {"token_f1": f1}
    config_map = {
        n: {"column_mapping": {"score": "${data.%s_cached}" % n, "reason": "${data.%s_reason_cached}" % n}}
        for n in names
    } | {"token_f1": {"column_mapping": {"value": "${data.token_f1}"}}}

    with tempfile.TemporaryDirectory() as tmp:
        data = os.path.join(tmp, f"{config}.jsonl")
        with open(data, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        res = evaluate(data=data, evaluators=evaluators, evaluator_config=config_map,
                       evaluation_name=f"german-qa {config}", azure_ai_project=PROJECT_ENDPOINT,
                       credential=DefaultAzureCredential())
    print(f"{config}: uploaded. {res.get('studio_url', '')}")


def sample(k: int, seed: int = 0):
    """Human spot-check: half from 'judge and F1 disagree', half random, from the two te3 configs."""
    rng = random.Random(seed)
    items = []
    for config in ("gpt-rag-te3-A", "gpt-rag-te3-B"):
        preds = {r["id"]: r for r in load_predictions(config)}
        js = load_judgments(config)
        for i, r in preds.items():
            j = js.get((i, "similarity"))
            if j and not j.get("skipped"):
                items.append((config, r, j))
    disagree = [x for x in items if (x[2]["score"] >= 4) != (token_f1(x[1]["pred"], x[1]["gold"][0]) >= 0.5)]
    picked = rng.sample(disagree, min(k // 2, len(disagree)))
    rest = [x for x in items if x not in picked]
    picked += rng.sample(rest, k - len(picked))
    lines = ["# Judge spot-check (Similarity, 1-5)", "",
             "For each row: would *you* call the answer correct given the gold answer? Fill in the last column (y/n).",
             "Half the rows are cases where the judge and Token F1 disagree.", "",
             "| # | Config | Question | Gold | Answer | F1 | Judge | Judge's reason | You: correct? |",
             "|---|---|---|---|---|---|---|---|---|"]
    esc = lambda t: str(t).replace("|", "/").replace("\n", " ")
    for n, (config, r, j) in enumerate(picked, 1):
        lines.append(f"| {n} | {config[-1]} | {esc(r['question'])} | {esc(r['gold'][0])} | {esc(r['pred'])} | "
                     f"{token_f1(r['pred'], r['gold'][0]):.2f} | {j['score']:.0f} | {esc(j['reason'])} |  |")
    CHECK_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(picked)} rows to {CHECK_FILE} ({min(k // 2, len(disagree))} judge/F1 disagreements)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["judge", "summary", "upload", "sample"])
    ap.add_argument("--config", default="all", choices=["all", *CONFIGS])
    ap.add_argument("--n", type=int, default=None, help="judge only the first N answers (trial)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--k", type=int, default=25, help="rows for the spot-check sample")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    configs = list(CONFIGS) if args.config == "all" else [args.config]

    if args.step == "judge":
        for c in configs:
            judge(c, args.n, args.workers)
    elif args.step == "summary":
        results = {c: summarize(c) for c in configs}
        for c, s in results.items():
            print(c, {k: round(v, 3) if isinstance(v, float) else v for k, v in s.items() if k != "config"})
        if args.save:
            RESULTS_FILE.write_text(json.dumps(results, indent=2))
    elif args.step == "upload":
        for c in configs:
            upload(c)
    else:
        sample(args.k)


if __name__ == "__main__":
    main()
