---
base_model: mistralai/Mistral-7B-Instruct-v0.3
library_name: peft
pipeline_tag: text-generation
language:
- de
tags:
- base_model:adapter:mistralai/Mistral-7B-Instruct-v0.3
- lora
- qlora
- sft
- german
- qa
- transformers
- trl
---

# Mistral-7B-Instruct-v0.3 — QLoRA adapter for German QA

QLoRA adapter trained on the [GermanQuad](https://huggingface.co/datasets/deepset/germanquad) dataset.
Part of the [`german-qa-rag`](../README.md) portfolio project.

## What this adapter does

Fine-tunes Mistral-7B-Instruct-v0.3 to produce concise, direct answers to German questions in the GermanQuad extractive-QA format. The adapter is designed for use *with* retrieved context (RAG), not standalone: it teaches answer formatting, not factual recall.

## Training summary

| Parameter            | Value                                                                        |
|----------------------|------------------------------------------------------------------------------|
| Base model           | `mistralai/Mistral-7B-Instruct-v0.3`                                        |
| Dataset              | `deepset/germanquad` — 10,000 samples, 80/10/10 split                      |
| Task                 | Supervised fine-tuning (SFT) — extractive German QA                        |
| Quantization         | 4-bit NF4, double quantization (`bitsandbytes`)                             |
| LoRA rank (r)        | 16                                                                           |
| LoRA alpha           | 32                                                                           |
| Target modules       | q\_proj, k\_proj, v\_proj, o\_proj, gate\_proj, up\_proj, down\_proj        |
| Trainable parameters | ~27M / 7B total (~0.4%)                                                     |
| Epochs               | 1                                                                            |
| Learning rate        | 2e-4 (selected by sweep over [5e-5, 1e-4, 2e-4, 5e-4, 1e-3] × 50 steps)  |
| Effective batch size | 8 (2 per device × 4 gradient accumulation steps)                           |
| Hardware             | Google Colab T4 (16 GB VRAM)                                                |
| Framework            | HuggingFace `transformers` + `peft` + `trl`                                |

## Prompt format

```
<s>[INST] Beantworte die folgende Frage auf Deutsch basierend auf dem gegebenen Text:

Text: {retrieved passages}

Frage: {question} [/INST]
```

For training, context is omitted and the answer is appended:
```
<s>[INST] Beantworte die folgende Frage auf Deutsch:

{question} [/INST] {answer} </s>
```

## Usage

```python
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import torch

base = "mistralai/Mistral-7B-Instruct-v0.3"
adapter = "path/to/qlora-mistral-adapter"

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

tokenizer = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, quantization_config=bnb, device_map="auto")
model = PeftModel.from_pretrained(model, adapter)
model.eval()
```

Or use the helper in `model/load_model.py`:
```python
from model.load_model import load_model, generate
model, tokenizer = load_model(adapter_path="qlora-mistral-adapter")
answer = generate(model, tokenizer, question="Wer war Bismarck?", context="...")
```

## Evaluation results

Evaluated on 500 GermanQuad test samples. Without retrieved context, fine-tuning alone
does not reliably improve factual accuracy — the adapter improves answer *conciseness*,
not factual recall. With retrieved context (RAG), Token F1 increases by +141%.

| Configuration      | Token F1 | BERTScore F1 |
|--------------------|----------|--------------|
| Base (no adapter)  | 0.116    | 0.651        |
| + This adapter     | 0.109    | 0.649        |
| + Adapter + RAG    | 0.263    | 0.702        |

See the full evaluation in [`evaluate/evaluate.ipynb`](../evaluate/evaluate.ipynb).

## Framework versions

- PEFT 0.18.1
- transformers ≥ 4.40
- bitsandbytes ≥ 0.43
