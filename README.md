# German QA RAG — Fine-tuned Mistral-7B + Multilingual Retrieval

A retrieval-augmented QA system for German, combining a QLoRA fine-tuned Mistral-7B with a multilingual SBERT retrieval pipeline over the GermanQuad corpus.

Built as a portfolio project demonstrating end-to-end NLP engineering: dataset curation, embedding-based IR with measurable retrieval quality, parameter-efficient fine-tuning, and generation evaluation.

---

## Results

### Retrieval pipeline (paraphrase-multilingual-mpnet-base-v2 + ChromaDB)

Evaluated on 500 GermanQuad test questions. Closed eval: temporary index built from the test split's own unique passages (102 contexts), isolating embedding model quality from index completeness.

| Metric   | Score |
|----------|-------|
| Recall@1 | 0.856 |
| Recall@3 | 0.946 |
| Recall@5 | 0.966 |
| MRR@5    | 0.902 |

Reproduce: `python evaluate/retrieval_metrics.py --n-samples 500 --top-k 5 --save`

#### SBERT vs. Azure OpenAI `text-embedding-3-small`

Same 500 test questions. **Closed** = 102 passages of the eval questions; **open** = all 3,014 unique passages (the index the RAG pipeline actually uses).

| Embedder | Mode | Recall@1 | Recall@3 | Recall@5 | MRR@5 |
|---|---|---|---|---|---|
| SBERT (mpnet, local) | closed | 0.856 | 0.946 | 0.966 | 0.902 |
| `text-embedding-3-small` (Azure) | closed | **0.952** | **0.984** | **0.994** | **0.969** |
| SBERT (mpnet, local) | open | 0.564 | 0.714 | 0.786 | 0.648 |
| `text-embedding-3-small` (Azure) | open | **0.740** | **0.904** | **0.924** | **0.821** |

Much of the gap comes from passage length: SBERT truncates input at 128 tokens, and 97% of GermanQuAD passages are longer (median 273 tokens). It only embeds the first part of each passage. `text-embedding-3-small` takes up to 8,191 tokens. Embedding all 3,014 passages cost ~1.2M tokens (≈ $0.02).

Reproduce: `python data/build_index.py --embedder azure`, then `python evaluate/retrieval_metrics.py --embedder azure --mode open --save`

#### Azure AI Search: vector vs. keyword vs. hybrid

Same 500 questions, open mode (3,014 passages). The AI Search index holds the same `text-embedding-3-small` vectors as
Chroma (copied, not re-embedded), plus the passage text with the German analyzer (`de.microsoft`) for keyword search.

| Store / mode | Recall@1 | Recall@3 | Recall@5 | MRR@5 |
|---|---|---|---|---|
| Chroma, vector | 0.740 | 0.904 | 0.924 | 0.821 |
| AI Search, vector (HNSW, cosine) | 0.740 | 0.904 | 0.924 | 0.821 |
| AI Search, keyword only (BM25) | 0.720 | 0.874 | 0.902 | 0.796 |
| **AI Search, hybrid (BM25 + vector, RRF)** | **0.776** | **0.918** | **0.960** | **0.852** |

- Vector mode reproduces Chroma exactly: same vectors, and at 3,014 documents HNSW finds the true nearest neighbours.
- **Keyword search alone almost matches the embeddings** (R@1 0.72 vs. 0.74) and beats the local SBERT model (0.56).
  GermanQuAD questions were written by annotators looking at the passage, so they reuse its words.
- **Hybrid is best on every metric:** +3.6 points Recall@1 and Recall@5. The two methods fail on different questions,
  and Reciprocal Rank Fusion combines their rankings.
- Hybrid scores are RRF scores (~0.03), not cosine similarities, so they can't be compared across modes.

Free tier, Sweden Central (Germany West Central had no capacity for new search services). Keyless: role
*Search Index Data Contributor* for building the index; reading needs only *Search Index Data Reader*.
Reproduce: `python scripts/build_search_index.py`, then
`python evaluate/retrieval_metrics.py --embedder azure --mode open --store azure_search --search-mode hybrid --save`
(modes `vector`, `text`, `hybrid`). Pipeline: `EMBEDDER=azure STORE=azure_search SEARCH_MODE=hybrid GENERATOR=azure`.

### Generation evaluation (Mistral-7B, n=500 GermanQuad test samples)

Three configurations compared: base model only, with QLoRA adapter, and with adapter + RAG.

| Configuration        | Exact Match | Token F1 | BERTScore F1 |
|----------------------|-------------|----------|--------------|
| Baseline (no FT, no RAG) | 0.000   | 0.116    | 0.651        |
| Fine-tuned (QLoRA)   | 0.000       | 0.109    | 0.649        |
| **Fine-tuned + RAG** | **0.006**   | **0.263** | **0.702**   |

RAG increases Token F1 by **+141%** (0.109 → 0.263) and BERTScore by +8% vs. fine-tuned alone.

Reproduce: `evaluate/evaluate.ipynb`

#### Mistral-7B vs. GPT-4.1-mini on Azure (same 500 questions, same metrics, top-3 passages)

| Configuration | Retrieval | Prompt | EM | Token F1 | BERTScore F1 | Avg. words |
|---|---|---|---|---|---|---|
| Mistral baseline (no FT, no RAG) | – | Mistral | 0.000 | 0.116 | 0.651 | – |
| Mistral fine-tuned (no RAG) | – | Mistral | 0.000 | 0.109 | 0.649 | – |
| Mistral fine-tuned + RAG | SBERT | Mistral | 0.006 | 0.263 | 0.702 | – |
| GPT-4.1-mini, no RAG | – | A | 0.000 | 0.106 | 0.638 | 24.8 |
| GPT-4.1-mini + RAG | SBERT | A | 0.002 | 0.248 | 0.687 | 34.8 |
| GPT-4.1-mini + RAG | te3-small | A | 0.002 | 0.292 | 0.708 | 32.7 |
| **GPT-4.1-mini + RAG** | **te3-small** | **B** | **0.396** | **0.697** | **0.872** | **5.0** |

Prompt A = the exact instruction Mistral was fine-tuned on, as a chat message. Prompt B = "answer only with the
shortest span from the text". Generator `gpt-4.1-mini` (DataZoneStandard, EU), temperature 0, max 256 tokens.

What the rows show:
- **With the same prompt and the same retrieval, GPT-4.1-mini does not beat the fine-tuned Mistral on these metrics**
  (F1 0.248 vs. 0.263). GPT answers correctly but in full sentences (~35 words), and EM / Token F1 penalise every extra
  word. The fine-tune taught Mistral a short answer format (likely explanation; Mistral's predictions weren't saved).
- **Retrieval matters:** SBERT → te3-small raises F1 from 0.248 to 0.292. When the gold passage is in the context, F1 is
  0.33; when it is missing, 0.05.
- **The instruction matters most:** prompt A → B, same model and passages: F1 0.292 → 0.697, EM 0.002 → 0.396. Much of
  what EM / Token F1 measure here is answer style, not knowledge. (Prompt B isn't comparable to the Mistral rows:
  Mistral was never run with it.)
- Azure's content filter blocked 4 of 2,000 requests, all false positives (questions about *To Kill a Mockingbird* and
  Gaddafi's death); they count as wrong answers.

#### LLM-as-judge: are the long answers actually wrong?

EM / Token F1 punish every extra word, so a correct full-sentence answer scores low. Second opinion: Azure AI Foundry's
built-in evaluators (`azure-ai-evaluation`), judge = gpt-4.1-mini, scores 1-5, pass = score ≥ 3 (SDK default).
*Similarity* compares the answer with the gold answer (correctness); *Groundedness* checks every claim against the
retrieved passages (hallucination; RAG configs only).

| Configuration | Token F1 | Token recall | Similarity mean | **Similarity pass (≥ 3)** | Fully correct (= 5) | Groundedness mean | Groundedness pass |
|---|---|---|---|---|---|---|---|
| GPT-4.1-mini, no RAG | 0.106 | 0.272 | 2.57 | 43.8 % | 23.8 % | – | – |
| GPT-4.1-mini + SBERT, prompt A | 0.248 | 0.703 | 4.08 | 81.0 % | 62.4 % | 4.89 | 97.4 % |
| GPT-4.1-mini + te3, prompt A | 0.292 | 0.830 | **4.59** | **94.2 %** | **75.4 %** | **4.97** | **99.2 %** |
| GPT-4.1-mini + te3, prompt B | **0.697** | 0.721 | 4.36 | 89.2 % | 69.8 % | 4.86 | 98.4 % |

- **Token F1 badly underrates the full-sentence answers:** prompt A with te3 has F1 0.29, but the judge calls 94 % of
  its answers correct. The judge and token recall (which ignores extra words) agree: by both, prompt A beats prompt B.
- The short extractive answers of prompt B lose a little: some spans are too short to carry the full answer.
- Retrieval quality shows up in every metric: no RAG → SBERT → te3 = 44 % → 81 % → 94 % correct.
- Hallucination is rare: groundedness ≥ 4.86 everywhere.
- "Correct" depends on the threshold: score 4 = core right but incomplete. Lenient (≥ 3) and strict (= 5) give the
  same ranking, at different levels.
- Caveat: the judge is the same model that wrote the answers and may favour its own style. Human spot-check
  (`evaluate/judge_check.md`, 25 answers, 12 of them judge/F1 disagreements): the judge's scores were right, with
  "incomplete" answers correctly scored 4 rather than 5. The sample had only one low score, so it shows the judge is
  not too strict; it says little about being too lenient. One answer said "not in the text" and then answered from
  world knowledge: correct content, but ignoring the instruction, which is what Groundedness is for.

Judge cost: ~6.1M input + 0.3M output tokens, ~$2.90 (the evaluators' own instruction prompts are long). The results
are also in the Foundry project (classic portal view → Evaluation; the *New Foundry* page lists only cloud
evaluations from the OpenAI-style evals API), uploaded with pass-through evaluators at no extra model cost.
Reproduce: `python evaluate/run_judge_eval.py judge --config all`, then `summary --save`, `upload`, `sample`
(judgments are cached in `evaluate/judgments/`).

Cost of all Azure runs: ~1.38M input + 51k output tokens, roughly $0.70.
Reproduce: `python evaluate/run_generation_eval.py --config gpt-rag-te3-B --save` (configs: `gpt-norag-A`,
`gpt-rag-sbert-A`, `gpt-rag-te3-A`, `gpt-rag-te3-B`; predictions are cached in `evaluate/predictions/`).

#### Simple RAG vs. agent (`/ask` vs. `/ask-agent`, Azure AI Search hybrid, same 500 questions)

The agent (`qa/agent.py`) lets the model decide what to search: tool `search_passages(query, top_k)`, at most 3
searches, then a forced answer. The answer is strict structured output (`quote`, `answer`, `source_ids`, `confidence`)
and the quote is checked: it must occur verbatim in a cited passage (`quote_verified`).
**v1:** the model asks for every search itself. **v2:** the first search runs with the question (as in `/ask`), the
model only searches again if needed; prompt asks for full-sentence answers and the shortest supporting quote.
v2 was tuned on 100 *train* questions and then run once on the test set.

| | Judge pass (≥ 3) | Fully correct (= 5) | Groundedness pass | Avg. s | p95 s | Model calls | Searches | Gold passage seen | "Not in sources" | Quote verified | ≈ $ / 1k questions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Simple RAG (`/ask`) | **95.4 %** | **79.4 %** | **99.2 %** | **0.95** | **2.3** | 1 | 1 | 92.8 % | – | – | **0.63** |
| Agent v1 | 92.6 % | 71.8 % | 96.8 % | 2.81 | 5.2 | 2.09 | 1.09 | 92.6 % | 18 | 77.8 % | 1.24 |
| Agent v2 (`/ask-agent`) | 93.6 % | 76.2 % | 97.6 % | 2.03 | 3.9 | 1.06 | 1.06 | **94.2 %** | 12 | 74.0 % | 0.98 |

(Token F1 0.298 / 0.311 / 0.304, BERTScore 0.709 for all three. Cost at gpt-4.1-mini list price, $0.40 / $1.60 per
1M input / output tokens.)

- **On GermanQuAD the agent doesn't pay off.** The questions were written against one paragraph and reuse its
  wording, so one search with the question already finds the gold passage 93 % of the time. Extra searches rarely
  happen (≈ 5 %) and rarely help: when the passage isn't found with the question, reformulating mostly doesn't find it
  either.
- **Part of the gap is honesty.** All 18 of v1's "not in the sources" answers had no gold passage retrieved — correct
  refusals. The simple pipeline answered 12 of those questions from world knowledge and the judge counted them as
  correct (it scores correctness, not sourcing). Without those 18, v1 and simple RAG pass equally (96.1 vs. 96.5 %).
- **v1 → v2 is a latency fix:** v1 spent a whole model round producing a query ≈ the question. Prefetching the first
  search takes it from 2 to ~1 model call per question: 2.8 → 2.0 s, −20 % cost, a bit better on every judge metric.
  The remaining gap to `/ask` is output length (JSON + quote: ~110 vs. ~55 tokens).
- **"Fully correct" differences are partly judge style:** in a case-by-case look the agent's 4s were correct and
  complete, but paraphrased ("Beziehungen" vs. "Kontakte") or listed *more* than the gold answer. The judge rewards
  wording close to the source.
- **Known limitation, not fixed: ~25 % of quotes fail the check, mostly not because they're invented.** When copying
  text with ä/ü/ß/„“ into the JSON string, the model garbles the escapes (`Gl\x00e4ubigen` for "Gläubigen", literal
  `ü`, `\x17…\x17` for „…“), while the free-text answer is almost never affected. Not caused by constrained
  decoding: re-running the failed questions with `strict: false` gave the same garbling (40 of 105 either way).
  Shorter quotes (v2) didn't help either. A few quotes break the "no ellipsis" rule. The check stays strict and
  reports the failure instead of hiding it.

When would the agent win? Vague or conversational questions, questions that need two facts from different places,
or a corpus where the question's wording doesn't match the text — none of which GermanQuAD tests. And whenever a
source is mandatory: the agent refuses instead of answering from world knowledge.

Reproduce: `python evaluate/run_generation_eval.py --config gpt-agent-v2 --rpm 45 --save` (configs
`gpt-rag-search-A`, `gpt-agent`, `gpt-agent-v2`; `<config>@dev` = 100 train questions), then
`python evaluate/run_judge_eval.py judge --config gpt-agent-v2`.

### Error analysis: what RAG fixes

RAG improved **119/500 samples by >0.3 Token F1**. The pattern is consistent: without retrieved context, the model either hallucinates or enters a repetition loop; with the correct passage, it grounds its answer precisely.

```
Q:      Wo wurde ein seilloser Aufzug entwickelt?
Gold:   An der RWTH Aachen im Institut für Elektrische Maschinen

FT only:   Ein seilloser Aufzug wurde in Deutschland entwickelt.
FT + RAG:  Ein seilloser Aufzug wurde an der RWTH Aachen im Institut für
           Elektrische Maschinen entwickelt.
```

The fine-tune alone adds no reliable factual benefit — the adapter learned answer *format* (concise German), not facts. RAG supplies the facts; the fine-tuned model formats them correctly. This is the intended division of labour.

---

## Architecture

```
User question (German)
  │
  ▼
[paraphrase-multilingual-mpnet-base-v2]   ← 768-dim SBERT embedding
  │
  ▼
[ChromaDB]  cosine similarity over 3,014 unique GermanQuad passages
  │
  top-3 passages
  │
  ▼
[Mistral-7B-Instruct-v0.3 + QLoRA adapter]
<s>[INST] Beantworte die Frage auf Deutsch:
Text: {retrieved passages}
Frage: {question} [/INST]
  │
  ▼
Generated answer in German
```

---

## Design decisions

### Why `paraphrase-multilingual-mpnet-base-v2`?

GermanQuad questions ask about facts in German Wikipedia passages. A multilingual SBERT model trained for semantic similarity handles paraphrastic matches (question phrasing vs. passage content) better than BM25. This model covers 50+ languages including German, produces 768-dim embeddings, and is small enough (420M params) to run on CPU for indexing and retrieval — no GPU needed for inference.

### Why cosine similarity in ChromaDB?

Semantic similarity across languages is better captured by angle than magnitude. After L2-normalising SBERT embeddings, cosine and dot-product are equivalent — ChromaDB's HNSW index with `hnsw:space=cosine` handles this correctly. The index is local and file-based: no server process, no network dependency, reproducible across machines.

### Why index passages, not questions?

GermanQuad's 13,722 training questions share ~3,014 unique Wikipedia contexts (many questions reference the same article section). Indexing deduplicated passages avoids redundant embeddings and prevents artificially inflated retrieval scores from near-duplicate documents. The deduplication uses MD5 on stripped context text; re-running `build_index.py` is idempotent.

### Why QLoRA over full fine-tuning?

Training a 7B model in full precision requires ~28 GB VRAM. QLoRA (4-bit NF4 + LoRA) reduces this to ~6 GB, fitting a free Colab T4. The adapter adds LoRA layers (rank 16, alpha 32) to all 7 projection matrices in each transformer block: q/k/v/o projections and the MLP gate/up/down projections. This covers all linear layers that carry meaningful gradient signal, at ~0.4% trainable parameters (~27M of 7B total).

Double quantization (`bnb_4bit_use_double_quant=True`) further compresses the quantization constants themselves, saving ~0.4 bits/param on top of the 4-bit weights.

### Why the fine-tuning didn't improve Token F1 without RAG

The base model already knows how to answer questions in German — it's an instruction-tuned model. Fine-tuning on 10k GermanQuad samples for 1 epoch teaches the model the answer format (short, direct) but does not inject encyclopedic facts. Without retrieved context, both the base and fine-tuned models guess. The fine-tuned model's Token F1 is marginally *lower* (0.109 vs 0.116) because it became more concise — less likely to accidentally include the right tokens in a verbose response.

This is expected behaviour, not a training failure. The system is designed for RAG inference.

---

## Fine-tuning

Training code and notebooks live in [`../qlora-finetune/`](../qlora-finetune/).

### QLoRA configuration

| Parameter             | Value                                                      |
|-----------------------|------------------------------------------------------------|
| Base model            | `mistralai/Mistral-7B-Instruct-v0.3`                      |
| Quantization          | 4-bit NF4, double quantization                            |
| Compute dtype         | float16                                                    |
| LoRA rank (r)         | 16                                                         |
| LoRA alpha            | 32 (2×r — standard scaling)                               |
| LoRA dropout          | 0.05                                                       |
| Target modules        | q\_proj, k\_proj, v\_proj, o\_proj, gate\_proj, up\_proj, down\_proj |
| Trainable parameters  | ~27M / 7B total (~0.4%)                                   |

### Training hyperparameters

| Parameter              | Value                       |
|------------------------|-----------------------------|
| Training samples       | 10,000 (GermanQuad train)   |
| Val / test split       | 80 / 10 / 10                |
| Epochs                 | 1                           |
| Batch size             | 2 per device                |
| Gradient accumulation  | 4 (effective batch size: 8) |
| Learning rate          | 2e-4                        |
| Warmup steps           | 10                          |
| Max sequence length    | 512 tokens                  |
| Hardware               | Google Colab T4 (16 GB)     |

### Learning rate sweep

Before the full run, a sweep over `[5e-5, 1e-4, 2e-4, 5e-4, 1e-3]` was run for 50 steps each (see `qlora-finetune/lr_sweep.ipynb`). **2e-4 produced the lowest training loss** — consistent with standard QLoRA recommendations for instruction fine-tuning. Higher rates (5e-4, 1e-3) diverged on this short context; lower rates (5e-5) converged too slowly to be useful at 1 epoch.

### Prompt format

```
<s>[INST] Beantworte die folgende Frage auf Deutsch:

{question} [/INST] {answer} </s>
```

At inference, the context is prepended before the question:
```
<s>[INST] Beantworte die folgende Frage auf Deutsch basierend auf dem gegebenen Text:

Text: {retrieved passages}

Frage: {question} [/INST]
```

The adapter is stored in `qlora-mistral-adapter/` (PEFT 0.18.1 format).

---

## Evaluation methodology

### Retrieval (Recall@k, MRR@k)

Standard IR metrics measuring whether the gold Wikipedia passage appears in the top-k retrieved results.

- **Recall@k**: fraction of questions where the gold passage is in the top-k results
- **MRR@k**: mean reciprocal rank — average of 1/rank for correctly retrieved passages (0 if not found in top-k)

*Closed eval* builds a temporary in-memory index from only the passages referenced by the evaluation questions. This is appropriate for measuring embedding model quality because it controls for whether the passage is indexed — a necessary condition for recall that depends on `build_index.py` coverage, not embedding quality. To measure full pipeline recall (including index coverage effects), use `--mode open`.

### Generation (EM, Token F1, BERTScore)

- **Exact Match**: fraction of predictions that exactly match the gold answer after normalisation (lowercase, strip punctuation). Low by design — GermanQuad answers are often long phrases.
- **Token F1**: token-level precision/recall harmonic mean. The primary generation metric; captures partial credit.
- **BERTScore F1**: contextual embedding similarity between prediction and reference using `bert-base-multilingual-cased`. Captures semantic equivalence beyond surface tokens.

Greedy decoding (`do_sample=False`) is used for all configurations to ensure reproducibility.

---

## Project structure

```
german-qa-rag/
├── data/
│   └── build_index.py          # embed GermanQuad passages → ChromaDB
│                               # deduplicates contexts, idempotent
├── model/
│   └── load_model.py           # load base model + optional LoRA adapter
│                               # 4-bit NF4 inference, prompt formatting
├── evaluate/
│   ├── evaluate.ipynb          # generation eval: EM / Token F1 / BERTScore
│   ├── retrieval_metrics.py    # retrieval eval: Recall@k, MRR@k
│   ├── results.json            # generation results (committed)
│   └── retrieval_results.json  # retrieval results (committed)
├── app/
│   ├── app.py                  # Gradio UI — retrieved sources shown alongside answer
│   └── requirements.txt
└── qlora-mistral-adapter/      # saved PEFT adapter (Mistral-7B + QLoRA, r=16)

../qlora-finetune/
├── qlora_finetune.ipynb        # full training run (Colab T4)
├── lr_sweep.ipynb              # LR sweep: 5 values × 50 steps
└── README.md
```

---

## Setup

```bash
git clone <repo>
cd german-qa-rag

python3 -m venv .venv
source .venv/bin/activate

# CPU-only (indexing + retrieval eval, no GPU needed):
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r app/requirements.txt

# Build the passage index (~20 min on CPU, ~2 min on GPU):
python data/build_index.py
# → writes to ./chroma_db (3,014 unique passages)

# Run retrieval evaluation:
python evaluate/retrieval_metrics.py --n-samples 500 --save

# Run the demo (requires GPU for Mistral-7B):
python app/app.py --adapter qlora-mistral-adapter --db-path ./chroma_db
```

Generation evaluation (`evaluate/evaluate.ipynb`) requires a GPU with ≥8 GB VRAM. Fine-tuning notebooks require a T4 or better (see `../qlora-finetune/`).

---

## Stack

| Component      | Choice                                    | Role                                    |
|----------------|-------------------------------------------|-----------------------------------------|
| Language model | `mistralai/Mistral-7B-Instruct-v0.3`     | Generation                              |
| Adapter        | QLoRA (PEFT), r=16, NF4 4-bit            | Parameter-efficient fine-tune           |
| Embeddings     | `paraphrase-multilingual-mpnet-base-v2`  | Multilingual semantic retrieval         |
| Vector store   | ChromaDB (local, cosine, HNSW)           | Fast approximate nearest neighbour      |
| Dataset        | `deepset/germanquad` (13,722 Q&A pairs)  | Training + evaluation corpus            |
| Eval           | Token F1, BERTScore, Recall@k, MRR       | Generation + retrieval quality          |
| UI             | Gradio                                   | Interactive demo with source display    |
| Training infra | HuggingFace `transformers`, `peft`, `trl`| Fine-tuning framework                   |
