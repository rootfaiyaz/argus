"""Native Anthropic (Claude) backend: the Messages API.

Anthropic's wire format differs from OpenAI's: the system prompt is a top-level
field, messages carry content blocks, tool calls are `tool_use` blocks and tool
results are `tool_result` blocks inside a user turn, and extended thinking is a
`thinking` request param with its own stream events. This client translates
Argus's OpenAI-shaped, append-only history into that format on each request and
folds Anthropic's SSE back into the shared ChatResult. No KV persistence (no
slot_* methods); Anthropic caches prompts server-side.
"""

from __future__ import annotations

import json
from typing import Iterator

import httpx

from argus.client import (BackendInfo, ChatResult, ServerError, StreamHandlers,
                          Timings)

ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_CONTEXT_WINDOW = 200_000

# reasoning_effort -> extended-thinking budget (tokens). Clamped to fit max_tokens
# at request time; "none"/"minimal" (and anything unlisted) disable thinking.
_THINKING_BUDGETS = {"low": 2048, "medium": 4096, "high": 8192, "xhigh": 16384, "max": 24576}
_MIN_THINKING_BUDGET = 1024

_STOP_REASON = {"tool_use": "tool_calls", "end_turn": "stop", "max_tokens": "length",
                "stop_sequence": "stop"}


def _thinking_budget(reasoning_effort: str, max_tokens: int) -> int:
    """Budget that fits within max_tokens, or 0 to disable thinking."""
    budget = _THINKING_BUDGETS.get(reasoning_effort, 0)
    if not budget:
        return 0
    budget = min(budget, max_tokens - _MIN_THINKING_BUDGET)
    return budget if budget >= _MIN_THINKING_BUDGET else 0


def to_anthropic_messages(messages: list[dict]) -> tuple[str, list[dict]]:
    """Translate OpenAI-shaped history into (system, anthropic_messages).

    System messages are concatenated into the top-level system string. Assistant
    tool_calls become tool_use blocks; OpenAI `tool` messages become tool_result
    blocks grouped into a single user turn. reasoning_content is dropped.
    """
    system_parts: list[str] = []
    out: list[dict] = []
    # Whether the last appended message is a user turn we're filling with
    # tool_result blocks (so adjacent tool results share one user message).
    tool_batch_open = False

    for m in messages:
        role = m.get("role")
        content = m.get("content") or ""
        if role == "system":
            if content:
                system_parts.append(content)
            tool_batch_open = False
        elif role == "user":
            out.append({"role": "user", "content": [{"type": "text", "text": content}]})
            tool_batch_open = False
        elif role == "assistant":
            blocks: list[dict] = []
            if content:
                blocks.append({"type": "text", "text": content})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                blocks.append({"type": "tool_use", "id": tc.get("id", ""),
                               "name": fn.get("name", ""), "input": args})
            if blocks:
                out.append({"role": "assistant", "content": blocks})
            tool_batch_open = False
        elif role == "tool":
            block = {"type": "tool_result", "tool_use_id": m.get("tool_call_id", ""),
                     "content": str(content)}
            if tool_batch_open and out and out[-1]["role"] == "user":
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
                tool_batch_open = True

    return "\n\n".join(system_parts), out


def to_anthropic_tools(tools: list[dict]) -> list[dict]:
    """OpenAI function schemas -> Anthropic tool schemas."""
    result = []
    for t in tools or []:
        fn = t.get("function") or t
        result.append({"name": fn.get("name", ""), "description": fn.get("description", ""),
                       "input_schema": fn.get("parameters") or {"type": "object", "properties": {}}})
    return result


class AnthropicClient:
    def __init__(self, base_url: str, api_key: str, model: str,
                 *, context_window: int = 0, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.context_window = context_window
        self.http = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=10.0),
            headers={"x-api-key": api_key, "anthropic-version": ANTHROPIC_VERSION,
                     "content-type": "application/json"})

    def count_tokens(self, text: str) -> int:
        from argus.backends import estimate_tokens
        return estimate_tokens(text)

    def health(self) -> bool:
        try:
            return self.http.get(f"{self.base_url}/v1/models").status_code == 200
        except httpx.HTTPError:
            return False

    def describe(self) -> BackendInfo:
        return BackendInfo(model=self.model,
                           context_window=self.context_window or DEFAULT_CONTEXT_WINDOW)

    def chat(self, messages, tools, *, max_tokens, reasoning_effort, temperature,
             sampling=None, handlers=None, should_stop=None) -> ChatResult:
        handlers = handlers or StreamHandlers()
        system, anthro_messages = to_anthropic_messages(messages)
        body: dict = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": anthro_messages,
            "stream": True,
            "temperature": temperature,
        }
        if system:
            body["system"] = system
        if tools:
            body["tools"] = to_anthropic_tools(tools)
        budget = _thinking_budget(reasoning_effort, max_tokens)
        if budget:
            # With thinking on, Anthropic requires temperature == 1 and
            # max_tokens > budget (guaranteed by _thinking_budget's clamp).
            body["thinking"] = {"type": "enabled", "budget_tokens": budget}
            body["temperature"] = 1.0

        with self.http.stream("POST", f"{self.base_url}/v1/messages", json=body) as r:
            if r.status_code != 200:
                r.read()
                raise ServerError(f"HTTP {r.status_code}: {r.text[:500]}")
            return accumulate_anthropic(_anthropic_events(r.iter_lines()), handlers, should_stop)


def _anthropic_events(lines: Iterator[str]) -> Iterator[dict]:
    for line in lines:
        if not line.startswith("data: "):
            continue  # skip "event:" lines and blanks; the JSON carries "type"
        event = json.loads(line[6:])
        if event.get("type") == "error":
            raise ServerError(str(event.get("error")))
        yield event


def accumulate_anthropic(events: Iterator[dict], handlers: StreamHandlers,
                         should_stop: Callable[[], bool] | None = None) -> ChatResult:
    """Fold Anthropic's SSE into a ChatResult, firing handlers as data arrives."""
    res = ChatResult()
    content, reasoning = [], []
    # content-block index -> accumulating tool call
    calls: dict[int, dict] = {}
    prompt_n = 0
    predicted_n = 0

    for ev in events:
        if should_stop is not None and should_stop():
            res.finish_reason = "interrupted"
            break
        etype = ev.get("type")
        if etype == "message_start":
            usage = (ev.get("message") or {}).get("usage") or {}
            prompt_n = usage.get("input_tokens", 0) or 0
        elif etype == "content_block_start":
            block = ev.get("content_block") or {}
            if block.get("type") == "tool_use":
                calls[ev.get("index", 0)] = {
                    "id": block.get("id", ""), "type": "function",
                    "function": {"name": block.get("name", ""), "arguments": ""}}
                handlers.on_tool_call_start(block.get("name", ""))
        elif etype == "content_block_delta":
            delta = ev.get("delta") or {}
            dtype = delta.get("type")
            if dtype == "text_delta":
                content.append(delta["text"])
                handlers.on_content(delta["text"])
            elif dtype == "thinking_delta":
                reasoning.append(delta["thinking"])
                handlers.on_reasoning(delta["thinking"])
            elif dtype == "input_json_delta":
                slot = calls.get(ev.get("index", 0))
                if slot is not None:
                    slot["function"]["arguments"] += delta.get("partial_json", "")
        elif etype == "message_delta":
            stop = (ev.get("delta") or {}).get("stop_reason")
            if stop:
                res.finish_reason = _STOP_REASON.get(stop, stop)
            usage = ev.get("usage") or {}
            predicted_n = usage.get("output_tokens", predicted_n) or predicted_n

    res.content = "".join(content)
    res.reasoning = "".join(reasoning)
    res.tool_calls = [calls[i] for i in sorted(calls)]
    for i, tc in enumerate(res.tool_calls):
        tc["id"] = tc["id"] or f"call_{i}"
        if not tc["function"]["arguments"]:
            tc["function"]["arguments"] = "{}"
    res.timings = Timings(prompt_n=prompt_n, predicted_n=predicted_n)
    return res
