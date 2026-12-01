"""Answer generators: Mistral (local GPU, unchanged logic from model/load_model.py) or Azure OpenAI."""

from dataclasses import dataclass
from typing import Protocol

from qa.prompts import PromptVariant, build_messages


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


@dataclass
class Completion:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = None  # "stop", "length", "content_filter", ...
    filtered: bool = False  # blocked by Azure's content filter (prompt or answer)


class AzureOpenAIGenerator:
    """Chat model deployment on Azure (keyless client from qa.azure_clients).

    temperature=0 for a reproducible eval; max_tokens caps cost per call
    (256 = Mistral's MAX_NEW_TOKENS, so neither model gets more room).
    """

    def __init__(self, client, deployment: str = "gpt-4.1-mini", prompt: PromptVariant = "A", max_tokens: int = 256):
        self.client = client
        self.deployment = deployment
        self.prompt = prompt
        self.max_tokens = max_tokens

    def complete(self, question: str, context: str = "") -> Completion:
        from openai import BadRequestError

        try:
            resp = self.client.chat.completions.create(
                model=self.deployment,
                messages=build_messages(question, context, self.prompt),
                temperature=0,
                max_tokens=self.max_tokens,
            )
        except BadRequestError as e:
            # The prompt itself was blocked: Azure returns 400 with code "content_filter".
            if getattr(e, "code", None) == "content_filter" or "content_filter" in str(e):
                return Completion(text="", finish_reason="content_filter", filtered=True)
            raise
        choice = resp.choices[0]
        return Completion(
            text=(choice.message.content or "").strip(),
            prompt_tokens=resp.usage.prompt_tokens,
            completion_tokens=resp.usage.completion_tokens,
            finish_reason=choice.finish_reason,
            filtered=choice.finish_reason == "content_filter",  # the answer was blocked
        )

    def generate(self, question: str, context: str = "") -> str:
        return self.complete(question, context).text
