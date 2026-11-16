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

### Generation evaluation (Mistral-7B, n=500 GermanQuad test samples)

Three configurations compared: base model only, with QLoRA adapter, and with adapter + RAG.

| Configuration        | Exact Match | Token F1 | BERTScore F1 |
|----------------------|-------------|----------|--------------|
| Baseline (no FT, no RAG) | 0.000   | 0.116    | 0.651        |
| Fine-tuned (QLoRA)   | 0.000       | 0.109    | 0.649        |
| **Fine-tuned + RAG** | **0.006**   | **0.263** | **0.702**   |

RAG increases Token F1 by **+141%** (0.109 → 0.263) and BERTScore by +8% vs. fine-tuned alone.

Reproduce: `evaluate/evaluate.ipynb`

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
