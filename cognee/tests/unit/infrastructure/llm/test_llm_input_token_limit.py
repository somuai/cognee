"""The input-token limit of the configured LLM."""

from types import SimpleNamespace

import pytest


@pytest.mark.parametrize(
    "provider,model,limit",
    [
        ("openai", "openai/gpt-4o-mini", 128_000),
        ("ollama", "llama3", 4_096),
        ("openai", "custom/unknown-model", None),
    ],
)
def test_input_limit_comes_from_litellm_or_ollama_context(monkeypatch, provider, model, limit):
    from cognee.infrastructure.llm import config
    from cognee.infrastructure.llm.utils import get_llm_input_token_limit

    configured = SimpleNamespace(llm_provider=provider, llm_model=model, ollama_num_ctx=4_096)
    monkeypatch.setattr(config, "get_llm_context_config", lambda: configured)
    assert get_llm_input_token_limit() == limit
