"""Backend selection: build the right ChatClient for cfg.backend.

The llama backend is a local llama.cpp server (default, fully local, with
KV-cache persistence). The openai backend is any OpenAI-compatible
/v1/chat/completions server (OpenAI, Ollama, vLLM, LM Studio, OpenRouter,
self-hosted). The anthropic backend is the native Claude Messages API.
"""

from __future__ import annotations

import os

from argus.client import ChatClient, LlamaClient

OPENAI_DEFAULT_BASE = "https://api.openai.com/v1"
ANTHROPIC_DEFAULT_BASE = "https://api.anthropic.com"


def estimate_tokens(text: str) -> int:
    """Rough token count for backends without a tokenize endpoint (~4 chars/token).

    Used only to decide when to truncate tool output, so an approximation is
    fine and keeps Argus dependency-free (no tokenizer to install)."""
    return max(1, len(text) // 4)


def _api_key(cfg, provider_var: str) -> str:
    """Resolve an API key: ARGUS_API_KEY, then the provider's own env var, then
    the config file. Env wins so keys can stay out of config.toml."""
    return (os.environ.get("ARGUS_API_KEY")
            or os.environ.get(provider_var)
            or cfg.api_key)


def make_client(cfg) -> ChatClient:
    if cfg.backend == "llama":
        return LlamaClient(cfg.server_url, template_kwargs=cfg.chat_template_kwargs)

    if cfg.backend == "openai":
        from argus.client_openai import OpenAIClient
        if not cfg.model:
            raise ValueError("openai backend needs a model (set ARGUS_MODEL or model in config)")
        base = cfg.api_base or OPENAI_DEFAULT_BASE
        return OpenAIClient(base, _api_key(cfg, "OPENAI_API_KEY"), cfg.model,
                            context_window=cfg.context_window)

    if cfg.backend == "anthropic":
        from argus.client_anthropic import AnthropicClient
        if not cfg.model:
            raise ValueError("anthropic backend needs a model (set ARGUS_MODEL or model in config)")
        key = _api_key(cfg, "ANTHROPIC_API_KEY")
        if not key:
            raise ValueError("anthropic backend needs an API key (set ARGUS_API_KEY)")
        base = cfg.api_base or ANTHROPIC_DEFAULT_BASE
        return AnthropicClient(base, key, cfg.model, context_window=cfg.context_window)

    raise ValueError(f"unknown backend {cfg.backend!r}")
