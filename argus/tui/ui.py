"""TextualUI — the Agent's UI, as an ordered event stream the app drains.

The Agent runs a turn on a background thread and calls these UI methods
synchronously while it streams. Instead of touching widgets from that thread
(which would need a marshal per token), every call just pushes a lightweight
event onto a queue; the app drains the queue on a fast timer and renders. The
only call that must block the agent thread is ask_permission — it hands a modal
to the app and waits for the operator's answer.
"""

from __future__ import annotations

import queue
import threading
from contextlib import nullcontext


class TextualUI:
    """Implements the agent's UI protocol by enqueuing events for the app."""

    def __init__(self) -> None:
        self.q: queue.Queue = queue.Queue()
        self.app = None            # set by the app at mount
        self.show_reasoning = False

    # -- streaming model calls (hot path: just enqueue) ----------------------

    def model_start(self, context_tokens: int) -> None:
        self.q.put(("model_start", context_tokens))

    def progress(self, p) -> None:
        self.q.put(("progress", p))

    def reasoning(self, text: str) -> None:
        self.q.put(("reasoning", text))

    def content(self, text: str) -> None:
        self.q.put(("content", text))

    def tool_call_start(self, name: str) -> None:
        self.q.put(("tool_call_start", name))

    def model_done(self, result, context_tokens: int, limit: int) -> None:
        self.q.put(("model_done", (result, context_tokens, limit)))

    # -- tools ---------------------------------------------------------------

    def tool_running(self, name: str):
        # The live phase is driven by tool_call_start/tool_start events, so the
        # agent's `with ui.tool_running(...)` block needs nothing extra here.
        return nullcontext()

    def tool_start(self, name: str, args: dict) -> None:
        self.q.put(("tool_start", (name, args)))

    def tool_done(self, name: str, result) -> None:
        self.q.put(("tool_done", (name, result)))

    def notice(self, text: str) -> None:
        self.q.put(("notice", text))

    # Called by the rich path; harmless no-op here.
    def clear_status(self) -> None:
        pass

    # -- permissions (must block the agent thread for an answer) -------------

    def ask_permission(self, name: str, args: dict) -> str:
        """Block the calling (agent) thread until the operator answers the modal."""
        if self.app is None:
            return "n"
        box: dict[str, str] = {}
        done = threading.Event()

        def answered(ans: str) -> None:
            box["ans"] = ans or "n"
            done.set()

        def show() -> None:
            from argus.tui.app import PermissionModal
            self.app.push_screen(PermissionModal(name, args), answered)

        self.app.call_from_thread(show)
        done.wait()
        return box.get("ans", "n")
