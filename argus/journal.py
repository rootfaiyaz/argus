"""Per-session action journal: an exact, append-only record of what the agent did.

The chat history is summarized lossily at compaction, which can silently drop the
host that was half-rooted, the payload that worked, or the creds that were dumped.
The journal is the durable counterweight: one compact entry per tool call, written
as the work happens. It is re-injected verbatim after compaction and distilled into
persistent memory, so the agent recalls the facts of the operation, not a paraphrase.

Like Engagement, it lives in its own JSON file (one per session) so it survives
context compaction.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

_MAX_ARG = 200      # per-entry arg summary cap (full output lives in OutputStore)
_MAX_RESULT = 240   # per-entry result head cap


def _clip(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


class Journal:
    def __init__(self, path: Path):
        self.path = path
        self.entries: list[dict] = []  # {ts, tool, args, ok, result}
        if path.exists():
            try:
                self.entries = json.loads(path.read_text()).get("entries", [])
            except (json.JSONDecodeError, OSError):
                pass

    # -- persistence ---------------------------------------------------------

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"entries": self.entries, "updated": time.time()},
                                  ensure_ascii=False))
        os.replace(tmp, self.path)

    def record(self, tool: str, args: str, ok: bool, result: str) -> dict:
        """Append one tool call + outcome. args/result are clipped (OutputStore
        keeps the full text); the journal is a scannable log, not a transcript."""
        e = {"ts": time.time(), "tool": tool, "args": _clip(args, _MAX_ARG),
             "ok": bool(ok), "result": _clip(result, _MAX_RESULT)}
        self.entries.append(e)
        self._save()
        return e

    # -- queries -------------------------------------------------------------

    @property
    def is_empty(self) -> bool:
        return not self.entries

    def recent(self, n: int = 20) -> list[dict]:
        return self.entries[-n:]

    # -- rendering -----------------------------------------------------------

    def render_digest(self, limit: int = 40) -> str:
        """Compact action log, re-injected verbatim after compaction (and read by
        worker_status). Shows the most recent `limit` entries."""
        if not self.entries:
            return ""
        shown = self.entries[-limit:]
        omitted = len(self.entries) - len(shown)
        lines = ["[Action journal — exact record of what was done; survives compaction]"]
        if omitted > 0:
            lines.append(f"  (… {omitted} earlier action(s) omitted)")
        for e in shown:
            mark = "✓" if e["ok"] else "✗"
            args = f" {e['args']}" if e["args"] and e["args"] != "{}" else ""
            res = f" → {e['result']}" if e["result"] else ""
            lines.append(f"  {mark} {e['tool']}{args}{res}")
        return "\n".join(lines)
