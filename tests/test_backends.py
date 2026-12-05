"""Backend factory, OpenAI-compatible client, and native Anthropic client."""

from __future__ import annotations

import json

import httpx
import pytest

from argus.backends import _api_key, estimate_tokens, make_client
from argus.client import LlamaClient
from argus.client_anthropic import (AnthropicClient, _thinking_budget,
                                    accumulate_anthropic, to_anthropic_messages,
                                    to_anthropic_tools)
from argus.client_openai import OpenAIClient, _clean_messages
from argus.config import Config


# -- factory ------------------------------------------------------------------

def test_make_client_llama_has_kv():
    c = make_client(Config(backend="llama"))
    assert isinstance(c, LlamaClient)
    assert hasattr(c, "slot_save")  # KV persistence available


def test_make_client_openai():
    c = make_client(Config(backend="openai", model="gpt-4o"))
    assert isinstance(c, OpenAIClient)
    assert c.model == "gpt-4o"
    assert c.base_url == "https://api.openai.com/v1"
    assert not hasattr(c, "slot_save")  # no KV off-llama


def test_make_client_openai_requires_model():
    with pytest.raises(ValueError, match="model"):
        make_client(Config(backend="openai"))


def test_make_client_anthropic_requires_key(monkeypatch):
    monkeypatch.delenv("ARGUS_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key"):
        make_client(Config(backend="anthropic", model="claude-x"))


def test_make_client_anthropic_ok(monkeypatch):
    monkeypatch.setenv("ARGUS_API_KEY", "sk-ant-test")
    c = make_client(Config(backend="anthropic", model="claude-x"))
    assert isinstance(c, AnthropicClient)
    assert c.base_url == "https://api.anthropic.com"
    assert not hasattr(c, "slot_save")


def test_api_base_override():
    c = make_client(Config(backend="openai", model="m", api_base="http://localhost:11434/v1"))
    assert c.base_url == "http://localhost:11434/v1"


def test_api_key_env_beats_config(monkeypatch):
    monkeypatch.setenv("ARGUS_API_KEY", "from-env")
    assert _api_key(Config(api_key="from-config"), "OPENAI_API_KEY") == "from-env"


def test_api_key_provider_var_beats_config(monkeypatch):
    monkeypatch.delenv("ARGUS_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "from-provider")
    assert _api_key(Config(api_key="from-config"), "OPENAI_API_KEY") == "from-provider"


def test_api_key_config_fallback(monkeypatch):
    monkeypatch.delenv("ARGUS_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert _api_key(Config(api_key="from-config"), "OPENAI_API_KEY") == "from-config"


def test_estimate_tokens():
    assert estimate_tokens("") == 1
    assert estimate_tokens("a" * 400) == 100


# -- OpenAI-compatible client -------------------------------------------------

def _mock_http(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_clean_messages_strips_llama_only_keys():
    msgs = [{"role": "assistant", "content": "hi", "reasoning_content": "secret thoughts"}]
    assert _clean_messages(msgs) == [{"role": "assistant", "content": "hi"}]


def test_openai_chat_body_is_portable():
    captured = {}

    def handler(request):
        captured.update(json.loads(request.content))
        sse = ('data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
               'data: {"choices":[{"finish_reason":"stop"}]}\n\n'
               'data: [DONE]\n\n')
        return httpx.Response(200, text=sse)

    c = OpenAIClient("https://api.example/v1", "key", "gpt-4o")
    c.http = _mock_http(handler)
    msgs = [{"role": "assistant", "content": "x", "reasoning_content": "drop me"}]
    res = c.chat(msgs, [], max_tokens=100, reasoning_effort="high", temperature=0.2)

    assert res.content == "ok" and res.finish_reason == "stop"
    assert captured["model"] == "gpt-4o"
    # No llama.cpp-specific fields leak to a portable endpoint:
    for k in ("cache_prompt", "id_slot", "return_progress", "chat_template_kwargs",
              "repeat_penalty", "dry_multiplier"):
        assert k not in captured
    assert "reasoning_content" not in captured["messages"][0]  # stripped
    assert "tools" not in captured  # omitted when empty


def test_openai_chat_includes_tools_when_present():
    captured = {}

    def handler(request):
        captured.update(json.loads(request.content))
        return httpx.Response(200, text='data: [DONE]\n\n')

    c = OpenAIClient("https://api.example/v1", "", "m")  # keyless (e.g. Ollama)
    c.http = _mock_http(handler)
    tools = [{"type": "function", "function": {"name": "bash", "parameters": {}}}]
    c.chat([{"role": "user", "content": "hi"}], tools,
           max_tokens=10, reasoning_effort="low", temperature=0.1)
    assert captured["tools"] == tools


def test_openai_streams_tool_calls():
    def handler(request):
        sse = ('data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1",'
               '"function":{"name":"bash","arguments":"{\\"cmd\\":\\"ls\\"}"}}]}}]}\n\n'
               'data: {"choices":[{"finish_reason":"tool_calls"}]}\n\n'
               'data: [DONE]\n\n')
        return httpx.Response(200, text=sse)

    c = OpenAIClient("https://api.example/v1", "k", "m")
    c.http = _mock_http(handler)
    res = c.chat([{"role": "user", "content": "go"}], [],
                 max_tokens=10, reasoning_effort="low", temperature=0.1)
    assert res.finish_reason == "tool_calls"
    assert res.tool_calls[0]["function"]["name"] == "bash"
    assert json.loads(res.tool_calls[0]["function"]["arguments"]) == {"cmd": "ls"}


def test_openai_describe_and_health():
    c = OpenAIClient("https://api.example/v1", "k", "gpt-4o", context_window=128000)
    c.http = _mock_http(lambda r: httpx.Response(200, json={"data": []}))
    assert c.health() is True
    info = c.describe()
    assert info.model == "gpt-4o" and info.context_window == 128000


# -- native Anthropic client --------------------------------------------------

def test_to_anthropic_messages_translation():
    msgs = [
        {"role": "system", "content": "You are Argus."},
        {"role": "user", "content": "scan it"},
        {"role": "assistant", "content": "ok", "reasoning_content": "drop me",
         "tool_calls": [{"id": "t1", "type": "function",
                         "function": {"name": "bash", "arguments": '{"cmd":"ls"}'}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "file1\nfile2"},
    ]
    system, out = to_anthropic_messages(msgs)
    assert system == "You are Argus."
    assert out[0] == {"role": "user", "content": [{"type": "text", "text": "scan it"}]}
    assistant = out[1]
    assert assistant["role"] == "assistant"
    assert {"type": "text", "text": "ok"} in assistant["content"]
    tool_use = [b for b in assistant["content"] if b["type"] == "tool_use"][0]
    assert tool_use == {"type": "tool_use", "id": "t1", "name": "bash", "input": {"cmd": "ls"}}
    assert out[2] == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": "file1\nfile2"}]}


def test_to_anthropic_messages_groups_tool_results():
    msgs = [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
            {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "r1"},
        {"role": "tool", "tool_call_id": "b", "content": "r2"},
    ]
    _, out = to_anthropic_messages(msgs)
    # Both tool results collapse into one user turn.
    assert out[-1]["role"] == "user" and len(out[-1]["content"]) == 2


def test_to_anthropic_tools():
    tools = [{"type": "function", "function": {
        "name": "bash", "description": "run", "parameters": {"type": "object"}}}]
    assert to_anthropic_tools(tools) == [
        {"name": "bash", "description": "run", "input_schema": {"type": "object"}}]


def test_thinking_budget_clamps_and_disables():
    assert _thinking_budget("none", 4096) == 0
    assert _thinking_budget("low", 4096) == 2048
    assert _thinking_budget("medium", 4096) == 3072   # clamped to max_tokens - 1024
    assert _thinking_budget("high", 2048) == 1024     # clamped to the 1024 minimum
    assert _thinking_budget("high", 1500) == 0        # no room (< 1024) -> disabled


def test_anthropic_chat_body():
    captured = {}

    def handler(request):
        captured.update(json.loads(request.content))
        sse = ('data: {"type":"message_start","message":{"usage":{"input_tokens":3}}}\n\n'
               'data: {"type":"content_block_delta","index":0,'
               '"delta":{"type":"text_delta","text":"hi"}}\n\n'
               'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
               '"usage":{"output_tokens":2}}\n\n')
        return httpx.Response(200, text=sse)

    c = AnthropicClient("https://api.anthropic.com", "k", "claude-x")
    c.http = _mock_http(handler)
    tools = [{"type": "function", "function": {"name": "bash", "parameters": {}}}]
    res = c.chat([{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
                 tools, max_tokens=8000, reasoning_effort="high", temperature=0.2)

    assert res.content == "hi" and res.finish_reason == "stop"
    assert captured["model"] == "claude-x"
    assert captured["system"] == "sys"
    assert captured["tools"][0]["name"] == "bash"
    assert captured["thinking"] == {"type": "enabled", "budget_tokens": 6976}  # 8000-1024
    assert captured["temperature"] == 1.0  # forced on when thinking is enabled


def test_accumulate_anthropic_tool_call():
    events = [
        {"type": "message_start", "message": {"usage": {"input_tokens": 10}}},
        {"type": "content_block_start", "index": 0,
         "content_block": {"type": "tool_use", "id": "tu1", "name": "bash"}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "input_json_delta", "partial_json": '{"cmd":'}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "input_json_delta", "partial_json": '"ls"}'}},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"},
         "usage": {"output_tokens": 7}},
    ]
    from argus.client import StreamHandlers
    res = accumulate_anthropic(iter(events), StreamHandlers())
    assert res.finish_reason == "tool_calls"
    assert res.tool_calls[0]["id"] == "tu1"
    assert json.loads(res.tool_calls[0]["function"]["arguments"]) == {"cmd": "ls"}
    assert res.timings.prompt_n == 10 and res.timings.predicted_n == 7


def test_accumulate_anthropic_thinking_and_text():
    from argus.client import StreamHandlers
    events = [
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "thinking_delta", "thinking": "hmm "}},
        {"type": "content_block_delta", "index": 1,
         "delta": {"type": "text_delta", "text": "answer"}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}},
    ]
    res = accumulate_anthropic(iter(events), StreamHandlers())
    assert res.reasoning == "hmm " and res.content == "answer"
    assert res.finish_reason == "stop"
