"""OpenAI-compatible backend: any server exposing /v1/chat/completions.

Covers OpenAI, Ollama, vLLM, LM Studio, OpenRouter and self-hosted servers.
Unlike the llama backend it sends a `model`, authenticates with a bearer token,
and omits every llama.cpp-specific field (cache_prompt, id_slot, slot save/
restore, DRY samplers, chat_template_kwargs). Prompt caching, when available,
is handled server-side by the provider. No KV persistence (no slot_* methods),
so the agent runs it with the KV cache off.
"""

from __future__ import annotations

import httpx

from argus.client import (BackendInfo, ChatResult, ServerError, StreamHandlers,
                          _sse_events, accumulate)

# Keys that are meaningful only to llama's chat template; OpenAI-compatible
# servers reject unknown message fields, so strip them before sending.
_LLAMA_MSG_KEYS = ("reasoning_content",)


def _clean_messages(messages: list[dict]) -> list[dict]:
    return [{k: v for k, v in m.items() if k not in _LLAMA_MSG_KEYS} for m in messages]


class OpenAIClient:
    def __init__(self, base_url: str, api_key: str, model: str,
                 *, context_window: int = 0, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.context_window = context_window
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.http = httpx.Client(timeout=httpx.Timeout(timeout, connect=10.0), headers=headers)

    def count_tokens(self, text: str) -> int:
        from argus.backends import estimate_tokens
        return estimate_tokens(text)

    def health(self) -> bool:
        try:
            return self.http.get(f"{self.base_url}/models").status_code == 200
        except httpx.HTTPError:
            return False

    def describe(self) -> BackendInfo:
        return BackendInfo(model=self.model, context_window=self.context_window or None)

    def chat(self, messages, tools, *, max_tokens, reasoning_effort, temperature,
             sampling=None, handlers=None, should_stop=None) -> ChatResult:
        handlers = handlers or StreamHandlers()
        body = {
            "model": self.model,
            "messages": _clean_messages(messages),
            "stream": True,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        # Omit tools entirely when empty — some servers reject a null value.
        if tools:
            body["tools"] = tools
        with self.http.stream("POST", f"{self.base_url}/chat/completions", json=body) as r:
            if r.status_code != 200:
                r.read()
                raise ServerError(f"HTTP {r.status_code}: {r.text[:500]}")
            return accumulate(_sse_events(r.iter_lines()), handlers, should_stop)
