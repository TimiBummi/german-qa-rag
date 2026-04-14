# German QA System — Fine-tuned Mistral + RAG

A retrieval-augmented QA system for German, built on top of a QLoRA fine-tuned Mistral-7B.

**[Try the demo →](https://huggingface.co/spaces/TODO)**

## How it works

```
User question (German)
  → embed with paraphrase-multilingual-mpnet-base-v2
  → retrieve top-3 passages from ChromaDB (14k GermanQuad contexts)
  → inject into Mistral prompt
  → fine-tuned Mistral-7B answers in German
```

## Results on GermanQuad test split (n=500)

| Config | Exact Match | Token F1 | BERTScore F1 |
|---|---|---|---|
| Baseline (Mistral-7B, no fine-tune, no RAG) | — | — | — |
| Fine-tuned (QLoRA adapter) | — | — | — |
| **Fine-tuned + RAG** | — | — | — |

_Run `evaluate/evaluate.ipynb` to reproduce._

## Project structure

```
data/
  build_index.py       # embed GermanQuad passages → ChromaDB
model/
  load_model.py        # load base model + LoRA adapter
evaluate/
  evaluate.ipynb       # EM / Token F1 / BERTScore across 3 configs
app/
  app.py               # Gradio UI (local + HF Spaces)
  requirements.txt
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate

# CPU-only (indexing + eval without GPU):
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r app/requirements.txt

# Build the index (~20 min on CPU):
python data/build_index.py

# Run the demo:
python app/app.py --adapter path/to/adapter --db-path ./chroma_db
```

## Fine-tuning

The adapter was trained with QLoRA (4-bit NF4, r=16) on 10k GermanQuad samples for 1 epoch.
See [`qlora-finetune/`](../qlora-finetune/) for training notebooks and hyperparameter sweep.

## Stack

- **Model**: `mistralai/Mistral-7B-Instruct-v0.3` + QLoRA adapter
- **Embeddings**: `paraphrase-multilingual-mpnet-base-v2` (SBERT, multilingual)
- **Vector store**: ChromaDB (local, cosine similarity)
- **UI**: Gradio
- **Training**: HuggingFace `transformers`, `peft`, `bitsandbytes`
