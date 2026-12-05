"""LlamaClient: auto-fallback when a model's template rejects a reasoning effort."""

from __future__ import annotations

import json

import httpx
import pytest

from argus.client import (LlamaClient, ServerError, _closest_effort,
                          _parse_supported_efforts)

SSE_OK = ('data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
          'data: {"choices":[{"finish_reason":"stop"}]}\n\n'
          'data: [DONE]\n\n')


def _qwen_like_server(supported, calls):
    """A MockTransport handler that 500s like Qwen's template on an unsupported
    effort, and records every request body in `calls`."""
    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        eff = body["chat_template_kwargs"]["reasoning_effort"]
        if eff not in supported:
            msg = (f"Unexpected reasoning effort {eff}. "
                   f"Supported efforts are {', '.join(supported[:-1])} and {supported[-1]}.")
            return httpx.Response(500, json={"error": {"code": 500, "message": msg}})
        return httpx.Response(200, text=SSE_OK)
    return handler


def _client(handler) -> LlamaClient:
    c = LlamaClient("http://x")
    c.http = httpx.Client(transport=httpx.MockTransport(handler))
    return c


# -- helpers ------------------------------------------------------------------

def test_parse_supported_efforts():
    msg = ("HTTP 500: Unexpected reasoning effort medium. "
           "Supported efforts are xhigh, high, low and off.")
    assert _parse_supported_efforts(msg) == ["xhigh", "high", "low", "off"]


def test_parse_ignores_unrelated_errors():
    assert _parse_supported_efforts("HTTP 500: out of memory") == []


def test_closest_effort():
    s = ["xhigh", "high", "low", "off"]
    assert _closest_effort("medium", s) == "low"   # tie with high -> favor less
    assert _closest_effort("none", s) == "off"
    assert _closest_effort("minimal", s) == "off"   # equidistant off/low -> favor less
    assert _closest_effort("max", s) == "xhigh"
    assert _closest_effort("high", s) == "high"     # already supported


# -- retry behavior -----------------------------------------------------------

def test_chat_retries_with_supported_effort():
    calls = []
    c = _client(_qwen_like_server(["xhigh", "high", "low", "off"], calls))
    res = c.chat([{"role": "user", "content": "hi"}], [],
                 max_tokens=10, reasoning_effort="medium", temperature=0.0)
    assert res.content == "hi"
    assert len(calls) == 2
    assert calls[0]["chat_template_kwargs"]["reasoning_effort"] == "medium"  # first try
    assert calls[1]["chat_template_kwargs"]["reasoning_effort"] == "low"     # clamped retry
    assert c._supported_efforts == ["xhigh", "high", "low", "off"]


def test_chat_clamps_preemptively_after_learning():
    calls = []
    c = _client(_qwen_like_server(["xhigh", "high", "low", "off"], calls))
    c.chat([{"role": "user", "content": "a"}], [], max_tokens=10,
           reasoning_effort="medium", temperature=0.0)
    calls.clear()
    # Now it already knows the supported set: medium is clamped before sending,
    # so there's exactly one request and no 500.
    c.chat([{"role": "user", "content": "b"}], [], max_tokens=10,
           reasoning_effort="medium", temperature=0.0)
    assert len(calls) == 1
    assert calls[0]["chat_template_kwargs"]["reasoning_effort"] == "low"


def test_supported_effort_sent_unchanged():
    calls = []
    c = _client(_qwen_like_server(["xhigh", "high", "low", "off"], calls))
    c.chat([{"role": "user", "content": "a"}], [], max_tokens=10,
           reasoning_effort="high", temperature=0.0)
    assert len(calls) == 1  # 'high' is supported, no retry
    assert calls[0]["chat_template_kwargs"]["reasoning_effort"] == "high"


def test_pinned_unsupported_effort_also_falls_back():
    # A config pin (template_kwargs) that sets an unsupported effort is clamped too.
    calls = []
    c = LlamaClient("http://x", template_kwargs={"reasoning_effort": "medium"})
    c.http = httpx.Client(transport=httpx.MockTransport(
        _qwen_like_server(["xhigh", "high", "low", "off"], calls)))
    c.chat([{"role": "user", "content": "a"}], [], max_tokens=10,
           reasoning_effort="low", temperature=0.0)
    assert calls[-1]["chat_template_kwargs"]["reasoning_effort"] == "low"


def test_unrelated_500_is_reraised():
    def handler(request):
        return httpx.Response(500, json={"error": {"message": "context overflow"}})
    c = _client(handler)
    with pytest.raises(ServerError, match="context overflow"):
        c.chat([{"role": "user", "content": "a"}], [], max_tokens=10,
               reasoning_effort="medium", temperature=0.0)
