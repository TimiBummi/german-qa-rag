"""Prompts + AzureOpenAIGenerator with a fake client (no network)."""

from types import SimpleNamespace

import httpx
import openai
import pytest

from qa.generators import AzureOpenAIGenerator, sampling_params
from qa.prompts import INSTRUCTION, build_messages


def _mistral_build_prompt():
    """build_prompt from model/load_model.py without importing it (the module needs torch + peft)."""
    import ast
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "model" / "load_model.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "build_prompt")
    ns: dict = {}
    exec(compile(ast.Module([fn], []), "load_model.py", "exec"), ns)
    return ns["build_prompt"]


def test_prompt_a_matches_mistral_wording():
    build_prompt = _mistral_build_prompt()
    [msg] = build_messages("Wann?", "Text X", "A")
    mistral = build_prompt("Wann?", "Text X")
    assert msg["role"] == "user"
    assert mistral == f"<s>[INST] {msg['content']} [/INST]"


def test_prompt_b_adds_extractive_system_message_and_keeps_user_message():
    a = build_messages("Wann?", "Text X", "A")
    b = build_messages("Wann?", "Text X", "B")
    assert b[0]["role"] == "system" and "kürzesten" in b[0]["content"]
    assert b[1:] == a


def test_no_rag_keeps_empty_text_slot_like_mistral():
    [msg] = build_messages("Wann?", "", "A")
    assert msg["content"] == f"{INSTRUCTION}\n\nText: \n\nFrage: Wann?"


class FakeClient:
    def __init__(self, content="  1961 ", finish_reason="stop", error=None):
        self.calls = []

        def create(**kwargs):
            self.calls.append(kwargs)
            if error:
                raise error
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)],
                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=3),
            )

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


def test_generator_sends_deterministic_capped_request_and_strips_answer():
    client = FakeClient()
    gen = AzureOpenAIGenerator(client, "gpt-5.4-mini", prompt="B", max_tokens=64)
    c = gen.complete("Wann?", "Text X")
    call = client.calls[0]
    assert call["temperature"] == 0 and call["max_completion_tokens"] == 64 and call["model"] == "gpt-5.4-mini"
    assert call["reasoning_effort"] == "none" and "max_tokens" not in call  # gpt-5.4-mini rejects max_tokens
    assert call["messages"][0]["role"] == "system"
    assert (c.text, c.prompt_tokens, c.completion_tokens, c.filtered) == ("1961", 100, 3, False)
    assert gen.generate("Wann?") == "1961"


def test_filtered_answer_is_flagged():
    c = AzureOpenAIGenerator(FakeClient(content=None, finish_reason="content_filter")).complete("Wann?")
    assert c.text == "" and c.filtered


def _bad_request(code):
    req = httpx.Request("POST", "https://example.invalid")
    body = {"error": {"code": code, "message": code}}
    return openai.BadRequestError(code, response=httpx.Response(400, request=req), body=body)


def test_blocked_prompt_returns_empty_filtered_answer():
    c = AzureOpenAIGenerator(FakeClient(error=_bad_request("content_filter"))).complete("Wann?")
    assert c.text == "" and c.filtered and c.finish_reason == "content_filter"


def test_other_bad_requests_still_raise():
    with pytest.raises(openai.BadRequestError):
        AzureOpenAIGenerator(FakeClient(error=_bad_request("invalid_request"))).complete("Wann?")


@pytest.mark.parametrize("effort, expected", [
    ("none", {"max_completion_tokens": 64, "reasoning_effort": "none", "temperature": 0}),
    # reasoning on: the API accepts only the default temperature (400 for temperature=0)
    ("low", {"max_completion_tokens": 64, "reasoning_effort": "low"}),
    # non-reasoning models (gpt-4.1-mini) reject reasoning_effort, so it isn't sent at all
    (None, {"max_completion_tokens": 64, "temperature": 0}),
])
def test_sampling_params_match_what_the_api_accepts(effort, expected):
    assert sampling_params(64, effort) == expected
