"""
Load fine-tuned Mistral-7B + LoRA adapter for inference.

Supports two modes:
  - adapter: loads base model in 4-bit + LoRA adapter (your fine-tune)
  - base:    loads base model only (for eval comparison)

Usage as a module:
    from model.load_model import load_model, generate

    model, tokenizer = load_model(adapter_path="path/to/adapter")
    answer = generate(model, tokenizer, question="Wer war Bismarck?", context="...")

Usage as a script (smoke test):
    python model/load_model.py --adapter path/to/adapter
    python model/load_model.py --base-only
"""

import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel


BASE_MODEL  = "mistralai/Mistral-7B-Instruct-v0.3"
MAX_NEW_TOKENS = 256


def _bnb_config() -> BitsAndBytesConfig:
    """4-bit NF4 config — matches training setup exactly."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )


def load_model(adapter_path: str | None = None):
    """
    Load tokenizer and model.

    Args:
        adapter_path: Path to saved LoRA adapter directory.
                      If None, loads the base model only.

    Returns:
        (model, tokenizer)
    """
    print(f"Loading tokenizer: {BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading base model in 4-bit ...")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=_bnb_config(),
        device_map="auto",
    )

    if adapter_path:
        print(f"Attaching LoRA adapter: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)
        # merge_and_unload() is not supported on 4-bit quantized models — the BnB
        # 4-bit layers are not plain nn.Linear and cannot absorb LoRA deltas in-place.
        # The PeftModel wrapping the 4-bit base is fully functional for inference.

    model.eval()
    print("Model ready.")
    return model, tokenizer


def build_prompt(question: str, context: str) -> str:
    """
    Format a question + retrieved context into a Mistral [INST] prompt.
    Mirrors the training prompt format from qlora_finetune.ipynb.
    """
    return (
        f"<s>[INST] Beantworte die folgende Frage auf Deutsch basierend auf dem gegebenen Text:\n\n"
        f"Text: {context}\n\n"
        f"Frage: {question} [/INST]"
    )


def generate(model, tokenizer, question: str, context: str = "") -> str:
    """
    Generate an answer for a question, optionally with retrieved context.

    Args:
        model:      Loaded (and possibly merged) model
        tokenizer:  Corresponding tokenizer
        question:   The user's question in German
        context:    Retrieved passage(s) to ground the answer (empty = no RAG)

    Returns:
        Generated answer string (decoded, prompt stripped)
    """
    prompt = build_prompt(question, context)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,          # greedy — deterministic for eval
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode only the newly generated tokens (strip the prompt)
    new_tokens = output_ids[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description="Smoke-test model loading and generation")
    parser.add_argument("--adapter", default=None,
                        help="Path to LoRA adapter directory")
    parser.add_argument("--base-only", action="store_true",
                        help="Load base model without any adapter")
    args = parser.parse_args()

    adapter = None if args.base_only else args.adapter
    model, tokenizer = load_model(adapter_path=adapter)

    # Quick smoke test
    question = "Wann wurde die Berliner Mauer gebaut?"
    context  = (
        "Die Berliner Mauer wurde in der Nacht vom 12. auf den 13. August 1961 errichtet. "
        "Sie trennte West-Berlin vom Ostteil der Stadt und von der DDR."
    )
    print(f"\nQuestion: {question}")
    print(f"Context:  {context[:80]}...")
    print(f"\nAnswer:   {generate(model, tokenizer, question, context)}")


if __name__ == "__main__":
    main()
