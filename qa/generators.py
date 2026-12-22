"""Answer generators: Mistral (local GPU, unchanged logic from model/load_model.py) or Azure OpenAI."""

from dataclasses import dataclass
from typing import Literal, Protocol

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


ReasoningEffort = Literal["none", "low", "medium", "high"]


def sampling_params(max_tokens: int, reasoning_effort: ReasoningEffort | None) -> dict:
    """Request parameters that cap and fix the output, valid for reasoning and non-reasoning models.

    gpt-5.4-mini (probed 22.12.2026): rejects `max_tokens` (→ `max_completion_tokens`, which also counts the
    hidden reasoning tokens) and accepts temperature=0 only with reasoning_effort="none".
    None = don't send reasoning_effort at all (non-reasoning models such as gpt-4.1-mini reject it).
    """
    params: dict = {"max_completion_tokens": max_tokens}
    if reasoning_effort is not None:
        params["reasoning_effort"] = reasoning_effort
    if reasoning_effort in (None, "none"):
        params["temperature"] = 0  # reproducible eval
    return params


class AzureOpenAIGenerator:
    """Chat model deployment on Azure (keyless client from qa.azure_clients).

    temperature=0 for a reproducible eval; max_tokens caps cost per call
    (256 = Mistral's MAX_NEW_TOKENS, so neither model gets more room). See sampling_params.
    """

    def __init__(self, client, deployment: str = "gpt-5.4-mini", prompt: PromptVariant = "A", max_tokens: int = 256,
                 reasoning_effort: ReasoningEffort | None = "none"):
        self.client = client
        self.deployment = deployment
        self.prompt = prompt
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort

    def complete(self, question: str, context: str = "") -> Completion:
        from openai import BadRequestError

        try:
            resp = self.client.chat.completions.create(
                model=self.deployment,
                messages=build_messages(question, context, self.prompt),
                **sampling_params(self.max_tokens, self.reasoning_effort),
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
