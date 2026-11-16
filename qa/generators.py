"""Answer generators. Mistral (local GPU, unchanged logic from model/load_model.py); Azure follows on Day 3."""

from typing import Protocol


class Generator(Protocol):
    def generate(self, question: str, context: str = "") -> str: ...


class MistralGenerator:
    """Fine-tuned (or base) Mistral-7B in 4-bit. Needs a CUDA GPU."""

    def __init__(self, adapter_path: str | None = None):
        from model.load_model import load_model

        self.model, self.tokenizer = load_model(adapter_path=adapter_path)

    def generate(self, question: str, context: str = "") -> str:
        from model.load_model import generate

        return generate(self.model, self.tokenizer, question=question, context=context)
