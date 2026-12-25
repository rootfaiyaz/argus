"""Thin client for llama-server's OpenAI-compatible API."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Protocol

import httpx

from argus.config import EFFORT_LEVELS

# Rank each effort so we can pick the closest one a model's template accepts.
# "off" is a common template spelling for "no reasoning" (== our "none").
_EFFORT_RANK = {level: i for i, level in enumerate(EFFORT_LEVELS)}
_EFFORT_RANK["off"] = _EFFORT_RANK["none"]


def _parse_supported_efforts(error_text: str) -> list[str]:
    """Pull the allowed efforts out of a chat-template error like
    'Unexpected reasoning effort medium. Supported efforts are xhigh, high, low and off.'
    Returns [] if the message isn't that kind of error."""
    if "reasoning effort" not in error_text.lower():
        return []
    m = re.search(r"[Ss]upported efforts? (?:are|is)\s+([^.\"\\]+)", error_text)
    if not m:
        return []
    parts = re.split(r",|\band\b|\bor\b", m.group(1))
    return [p.strip().strip("'\"") for p in parts if p.strip()]


def _closest_effort(requested: str, supported: list[str]) -> str:
    """Nearest supported effort to the requested one, by rank; ties favor less effort."""
    ranked = [(s, _EFFORT_RANK[s]) for s in supported if s in _EFFORT_RANK]
    if not ranked:
        return supported[0] if supported else requested
    target = _EFFORT_RANK.get(requested, _EFFORT_RANK["low"])
    ranked.sort(key=lambda sr: (abs(sr[1] - target), sr[1]))
    return ranked[0][0]


@dataclass
class Progress:
    total: int
    cached: int
    processed: int
    time_ms: float


@dataclass
class Timings:
    cache_n: int = 0
    prompt_n: int = 0
    prompt_ms: float = 0.0
    prompt_per_second: float = 0.0
    predicted_n: int = 0
    predicted_ms: float = 0.0
    predicted_per_second: float = 0.0

    @classmethod
    def from_dict(cls, d: dict | None) -> "Timings":
        d = d or {}
        return cls(**{k: d.get(k, 0) or 0 for k in cls.__dataclass_fields__})

    @property
    def context_tokens(self) -> int:
        """Tokens in context after this response (prompt incl. cache + generated)."""
        return self.cache_n + self.prompt_n + self.predicted_n


@dataclass
class ChatResult:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    finish_reason: str | None = None
    timings: Timings = field(default_factory=Timings)

    def to_message(self) -> dict:
        """Assistant message to append to history, byte-identical across turns.

        reasoning_content is kept because the chat template re-renders it;
        dropping it would change the prompt prefix and break the KV cache.
        """
        msg: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.reasoning:
            msg["reasoning_content"] = self.reasoning
        if self.tool_calls:
            msg["tool_calls"] = self.tool_calls
        return msg


@dataclass
class StreamHandlers:
    on_progress: Callable[[Progress], None] = lambda p: None
    on_reasoning: Callable[[str], None] = lambda s: None
    on_content: Callable[[str], None] = lambda s: None
    on_tool_call_start: Callable[[str], None] = lambda name: None


@dataclass
class BackendInfo:
    """What startup needs from a backend, regardless of which one it is."""
    model: str
    context_window: int | None = None  # None = unknown; skip the hard-limit shrink


class ChatClient(Protocol):
    def chat(self, messages: list[dict], tools: list[dict], *, max_tokens: int,
             reasoning_effort: str, temperature: float, sampling: dict | None = None,
             handlers: StreamHandlers | None = None,
             should_stop: Callable[[], bool] | None = None) -> ChatResult: ...

    def count_tokens(self, text: str) -> int: ...

    def health(self) -> bool: ...

    def describe(self) -> BackendInfo: ...


class ServerError(RuntimeError):
    pass


class LlamaClient:
    def __init__(self, base_url: str, timeout: float = 3600.0,
                 template_kwargs: dict | None = None, id_slot: int = 0):
        self.base_url = base_url.rstrip("/")
        # Which llama-server slot this client targets. The orchestrator uses 0;
        # background workers use 1 (needs the server started with --parallel 2),
        # so both keep a warm KV prefix instead of fighting over one slot.
        self.id_slot = id_slot
        # Extra chat-template kwargs (e.g. {"enable_thinking": true} for Qwen),
        # merged alongside reasoning_effort on every request.
        self.template_kwargs = template_kwargs or {}
        # Learned once from a template error: the efforts this model accepts. We
        # then clamp to the closest supported value instead of crashing again.
        self._supported_efforts: list[str] | None = None
        # Long read timeout: a cold 64k prompt took ~20 min on the M4.
        self.http = httpx.Client(timeout=httpx.Timeout(timeout, connect=10.0))

    def health(self) -> bool:
        try:
            return self.http.get(f"{self.base_url}/health").json().get("status") == "ok"
        except (httpx.HTTPError, ValueError):
            return False

    def props(self) -> dict:
        return self.http.get(f"{self.base_url}/props").json()

    def describe(self) -> BackendInfo:
        """Model name and context window, read from the server's /props."""
        props = self.props()
        model = props.get("model_path", "").rsplit("/", 1)[-1].removesuffix(".gguf")
        n_ctx = props.get("default_generation_settings", {}).get("n_ctx", 0)
        return BackendInfo(model=model, context_window=n_ctx or None)

    def count_tokens(self, text: str) -> int:
        r = self.http.post(f"{self.base_url}/tokenize", json={"content": text})
        r.raise_for_status()
        return len(r.json()["tokens"])

    # -- KV cache persistence (needs llama-server --slot-save-path) ----------

    # Note: never probe support with a dummy restore. A failed restore clears
    # the slot, wiping the in-memory prompt cache.

    def slot_save(self, filename: str) -> int:
        """Save slot 0's KV cache. Returns tokens saved, 0 on failure, -1 if the
        server has no --slot-save-path."""
        try:
            r = self.http.post(f"{self.base_url}/slots/0?action=save", json={"filename": filename})
            if r.status_code == 501:
                return -1
            return r.json().get("n_saved", 0) if r.status_code == 200 else 0
        except (httpx.HTTPError, ValueError):
            return 0

    def slot_restore(self, filename: str) -> int:
        """Load a saved KV cache into slot 0; returns tokens restored (0 on failure)."""
        try:
            r = self.http.post(f"{self.base_url}/slots/0?action=restore", json={"filename": filename})
            return r.json().get("n_restored", 0) if r.status_code == 200 else 0
        except (httpx.HTTPError, ValueError):
            return 0

    def chat(self, messages, tools, *, max_tokens, reasoning_effort, temperature,
             sampling=None, handlers=None, should_stop=None) -> ChatResult:
        handlers = handlers or StreamHandlers()
        ctk = {"reasoning_effort": reasoning_effort, **self.template_kwargs}
        # If we've already learned what this model's template accepts, clamp up
        # front so we never re-trigger the error.
        if self._supported_efforts and ctk.get("reasoning_effort") not in self._supported_efforts:
            ctk["reasoning_effort"] = _closest_effort(ctk["reasoning_effort"], self._supported_efforts)
        try:
            return self._send(messages, tools, max_tokens, temperature, ctk, sampling, handlers, should_stop)
        except ServerError as e:
            # Some templates (e.g. Qwen) accept only a subset of effort levels and
            # raise a 500 otherwise. Learn the supported set and retry once with
            # the closest value, before any output has streamed.
            supported = _parse_supported_efforts(str(e))
            if not supported or ctk.get("reasoning_effort") in supported:
                raise
            self._supported_efforts = supported
            ctk = {**ctk, "reasoning_effort": _closest_effort(ctk["reasoning_effort"], supported)}
            return self._send(messages, tools, max_tokens, temperature, ctk, sampling, handlers, should_stop)

    def _send(self, messages, tools, max_tokens, temperature, ctk, sampling, handlers,
              should_stop=None) -> ChatResult:
        body = {
            "messages": messages,
            "tools": tools or None,
            "stream": True,
            "return_progress": True,
            "cache_prompt": True,
            "id_slot": self.id_slot,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": ctk,
            # Sampler params don't affect the cached prompt prefix.
            **(sampling or {}),
        }
        with self.http.stream("POST", f"{self.base_url}/v1/chat/completions", json=body) as r:
            if r.status_code != 200:
                r.read()
                raise ServerError(f"HTTP {r.status_code}: {r.text[:500]}")
            return accumulate(_sse_events(r.iter_lines()), handlers, should_stop)


def _sse_events(lines: Iterator[str]) -> Iterator[dict]:
    for line in lines:
        if not line.startswith("data: "):
            continue
        data = line[6:].strip()
        if data == "[DONE]":
            return
        event = json.loads(data)
        if "error" in event:
            raise ServerError(str(event["error"]))
        yield event


def accumulate(events: Iterator[dict], handlers: StreamHandlers,
               should_stop: Callable[[], bool] | None = None) -> ChatResult:
    """Fold streamed chunks into a ChatResult, firing handlers as data arrives.

    If should_stop() goes true mid-stream, stop reading and return what we have so
    far with finish_reason='interrupted' — closing the stream aborts generation
    server-side. This is how a background turn gets interrupted without an exception.
    """
    res = ChatResult()
    calls: dict[int, dict] = {}
    content, reasoning = [], []
    for ev in events:
        if should_stop is not None and should_stop():
            res.finish_reason = "interrupted"
            break
        if "prompt_progress" in ev:
            p = ev["prompt_progress"]
            handlers.on_progress(Progress(p.get("total", 0), p.get("cache", 0),
                                          p.get("processed", 0), p.get("time_ms", 0)))
        if "timings" in ev:
            res.timings = Timings.from_dict(ev["timings"])
        for choice in ev.get("choices", []):
            delta = choice.get("delta") or {}
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
                handlers.on_reasoning(delta["reasoning_content"])
            if delta.get("content"):
                content.append(delta["content"])
                handlers.on_content(delta["content"])
            for tc in delta.get("tool_calls") or []:
                slot = calls.setdefault(tc.get("index", 0), {
                    "id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                    handlers.on_tool_call_start(slot["function"]["name"])
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
            if choice.get("finish_reason"):
                res.finish_reason = choice["finish_reason"]
    res.content = "".join(content)
    res.reasoning = "".join(reasoning)
    res.tool_calls = [calls[i] for i in sorted(calls)]
    for i, tc in enumerate(res.tool_calls):
        tc["id"] = tc["id"] or f"call_{i}"
    return res
