"""Append-only conversation, token budget, tool-output truncation, compaction.

Rule: never modify a message once it has been sent. llama-server reuses the
cached KV prefix, so each turn only pays for new tokens. Rewriting history
(or the system prompt) forces a full re-read, which costs minutes at 30k+.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Callable

COMPACT_PROMPT = """\
The conversation is getting long and will be compacted. Write a summary that lets you \
continue the work without the earlier messages. Do NOT call any tools; reply with text only.

Include:
1. The user's goal and any explicit instructions or preferences.
2. What has been done so far (files read/changed, commands run, results).
3. Key facts discovered: file paths, function names, errors, decisions.
4. What remains to be done, and the immediate next step.

Be specific and concise. Use bullet points."""


class OutputStore:
    """Full tool outputs kept on disk so truncated results can be paged."""

    def __init__(self, root: Path):
        self.root = root

    def put(self, text: str) -> str:
        self.root.mkdir(parents=True, exist_ok=True)
        oid = uuid.uuid4().hex[:8]
        (self.root / f"{oid}.txt").write_text(text)
        return oid

    def get(self, oid: str) -> str | None:
        p = self.root / f"{oid}.txt"
        return p.read_text() if p.exists() and p.parent == self.root else None


def truncate_output(text: str, max_tokens: int, count: Callable[[str], int],
                    store: OutputStore) -> str:
    """Keep head (70%) and tail (30%) of an over-budget output; store the full text."""
    # A token is at least one character, so short text can't exceed the budget.
    if len(text) <= max_tokens:
        return text
    n = count(text)
    if n <= max_tokens:
        return text
    budget_chars = int(len(text) * (max_tokens - 200) / n)
    head, tail = text[: int(budget_chars * 0.7)], text[len(text) - int(budget_chars * 0.3):]
    # Cut on line boundaries so the model doesn't see half lines.
    head = head[: head.rfind("\n")] if "\n" in head else head
    tail = tail[tail.find("\n") + 1:] if "\n" in tail else tail
    oid = store.put(text)
    total_lines = text.count("\n") + 1
    return (f"{head}\n\n[... output truncated: {n} tokens / {total_lines} lines total. "
            f"Full output stored as id '{oid}'; use read_output(id='{oid}', offset, limit) "
            f"to see the middle ...]\n\n{tail}")


class Conversation:
    def __init__(self, system_prompt: str):
        self.system_prompt = system_prompt
        self.messages: list[dict] = [{"role": "system", "content": system_prompt}]
        # Tokens the server reported for the context after the last response.
        self.server_tokens = 0
        # Estimated tokens added since (user msgs, tool results).
        self.pending_tokens = 0
        self.compactions = 0
        # Context size right after the last compaction (0 before any).
        self.base_tokens = 0
        self._just_reset = False

    def add(self, msg: dict, tokens: int = 0) -> None:
        self.messages.append(msg)
        self.pending_tokens += tokens

    def on_response(self, context_tokens: int) -> None:
        self.server_tokens = context_tokens
        self.pending_tokens = 0
        if self._just_reset:
            self.base_tokens = context_tokens
            self._just_reset = False

    @property
    def tokens(self) -> int:
        return self.server_tokens + self.pending_tokens

    def repair_after_interrupt(self) -> None:
        """Answer any tool calls left without results so the history stays valid."""
        for i in range(len(self.messages) - 1, -1, -1):
            m = self.messages[i]
            if m["role"] == "assistant":
                answered = {x.get("tool_call_id") for x in self.messages[i + 1:]}
                for call in m.get("tool_calls") or []:
                    if call["id"] not in answered:
                        self.add({"role": "tool", "tool_call_id": call["id"],
                                  "content": "Interrupted by the user before this ran."}, 12)
                return
            if m["role"] == "user":
                return

    def last_user_text(self) -> str:
        for m in reversed(self.messages):
            if m["role"] == "user" and not m.get("_internal"):
                return m["content"]
        return ""

    def last_assistant_text(self) -> str:
        for m in reversed(self.messages):
            if m["role"] == "assistant" and m.get("content"):
                return m["content"]
        return ""

    def reset_with_summary(self, summary: str, task: str, est_tokens: int, extra: str = "") -> None:
        """Replace history with system prompt + summary. est_tokens covers both.

        `extra` (e.g. the engagement coverage/findings tracker) is kept verbatim so
        it isn't lost to the lossy summary.
        """
        block = f"\n\n{extra.strip()}" if extra.strip() else ""
        self.messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "_internal": True, "content": (
                "[Context was compacted. Summary of the session so far:]\n\n"
                f"{summary.strip()}{block}\n\n"
                f"[The user's most recent request was:]\n{task}\n\n"
                "Continue from where you left off. Re-read files if you need exact contents.")},
        ]
        self.server_tokens = 0
        self.pending_tokens = est_tokens
        self.compactions += 1
        self.base_tokens = est_tokens
        self._just_reset = True

    def wire_messages(self) -> list[dict]:
        """Messages as sent to the server (strip harness-only keys)."""
        return [{k: v for k, v in m.items() if not k.startswith("_")} for m in self.messages]
