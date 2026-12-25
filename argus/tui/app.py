"""The Argus Textual app: conversation pane, live activity region, worker sidebar.

The agent turn runs on a Textual thread-worker; its streaming UI callbacks push
events onto a queue (see tui/ui.py) that a fast timer drains and renders here.
Workers run in their own threads as always — the sidebar just polls them, so the
live worker view needs none of the terminal-sharing tricks the rich REPL did.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from rich.console import Group
from rich.markdown import Markdown
from rich.padding import Padding
from rich.table import Table
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import RichLog, Static, TextArea

from argus.ui import TOOL_LABELS, edit_diff, fmt_k, fmt_secs, tool_label

# Concrete colours (RichLog's console doesn't carry our rich THEME, so we can't
# use theme names like "muted" in renderables written to it).
VIOLET = "#c084fc"
VIOLET_DIM = "#7c5aa6"
TEAL = "#5eead4"
MUTED = "grey50"
MUTED2 = "grey62"
OK = "#86efac"
ERR = "#fca5a5"
WARN = "#fcd34d"
THINK = "italic grey58"
TOOL = "bold #67e8f9"

PREVIEW_LINES = 5


def _fmt_msg(m: dict):
    """One worker-conversation message as a coloured line, or None to skip."""
    role = m.get("role")
    if role == "system" or m.get("_internal"):
        return None
    if role == "assistant":
        txt = (m.get("content") or "").strip()
        tcs = m.get("tool_calls") or []
        if tcs:
            txt = (txt + "  ⟶ " + ", ".join(t["function"]["name"] for t in tcs)).strip()
        return Text.assemble(("‹worker› ", VIOLET), (txt[:600] or "(thinking…)", MUTED2))
    if role == "tool":
        return Text.assemble(("  ⎿ ", MUTED), ((m.get("content") or "")[:300], MUTED))
    return Text.assemble(("‹you› ", TEAL), ((m.get("content") or "")[:600], "white"))


def _render_diff(lines: list[str], limit: int = 40) -> Text:
    t = Text()
    for line in lines[:limit]:
        style = ("#86efac" if line.startswith("+") else "#fca5a5" if line.startswith("-")
                 else "#67e8f9" if line.startswith("@@") else MUTED)
        t.append(line + "\n", style=style)
    if len(lines) > limit:
        t.append(f"… {len(lines) - limit} more diff lines\n", style=MUTED)
    return t


# -- multiline input ----------------------------------------------------------

class ChatInput(TextArea):
    """A multiline prompt: Enter sends, Ctrl-J inserts a newline (as the classic
    REPL did with Esc+Enter). Esc is left alone so the app can use it to interrupt."""

    class Submitted(Message):
        def __init__(self, text: str) -> None:
            self.text = text
            super().__init__()

    async def _on_key(self, event) -> None:
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            text = self.text
            self.text = ""
            if text.strip():
                self.post_message(self.Submitted(text))
            return
        if event.key == "ctrl+j":
            event.stop()
            event.prevent_default()
            self.insert("\n")
            return
        await super()._on_key(event)


# -- permission modal ---------------------------------------------------------

class PermissionModal(ModalScreen[str]):
    """Blocks the turn while the operator allows/denies a tool call. Returns
    'y' (once), 'a' (always), or 'n'."""

    DEFAULT_CSS = """
    PermissionModal { align: center middle; }
    #perm {
        width: 70; max-width: 90%; height: auto; padding: 1 2;
        background: #1e1b2e; border: round #c084fc;
    }
    #perm .q { text-style: bold; color: #fcd34d; }
    #perm .cmd { color: #e4e4e7; margin: 1 0; }
    #perm .keys { color: #9a9a9a; margin-top: 1; }
    """

    def __init__(self, name: str, args: dict) -> None:
        super().__init__()
        self.tool = name
        self.args = args

    def compose(self) -> ComposeResult:
        label = TOOL_LABELS.get(self.tool, (self.tool,))[0]
        with Vertical(id="perm"):
            yield Static(f"Allow {label}?", classes="q")
            if self.tool == "bash":
                yield Static("$ " + str(self.args.get("command", ""))[:600], classes="cmd")
            elif self.args:
                arg = next(iter(self.args.values()))
                yield Static(str(arg)[:300], classes="cmd")
            yield Static("[y] yes    [a] always    [n] no / Esc", classes="keys")

    def on_key(self, event) -> None:
        k = event.key
        if k == "y":
            self.dismiss("y")
        elif k == "a":
            self.dismiss("a")
        elif k in ("n", "escape"):
            self.dismiss("n")


# -- expanded worker view -----------------------------------------------------

class WorkerScreen(ModalScreen):
    """Full-screen take on one worker: its whole transcript live, a box to steer it,
    stop it, Esc to collapse back to the orchestrator."""

    DEFAULT_CSS = """
    WorkerScreen { align: center middle; }
    #wbox {
        width: 90%; height: 88%; background: #1b1626; border: round #c084fc; padding: 0 1;
    }
    #whead { height: auto; padding: 0 0 1 0; }
    #wlog { height: 1fr; }
    #wsteer {
        height: auto; min-height: 2; max-height: 6; border: tall #7c5aa6; background: #141019;
    }
    #wsteer:focus { border: tall #c084fc; }
    """

    BINDINGS = [
        Binding("escape", "close", "back", priority=True),
        Binding("ctrl+s", "stop", "stop worker"),
    ]

    def __init__(self, agent, worker) -> None:
        super().__init__()
        self.agent = agent
        self.worker = worker
        self._shown = 0
        self._head_sig = None

    def compose(self) -> ComposeResult:
        with Vertical(id="wbox"):
            yield Static("", id="whead")
            yield RichLog(id="wlog", wrap=True, markup=False, highlight=False, auto_scroll=True)
            yield ChatInput(id="wsteer", show_line_numbers=False, soft_wrap=True)

    def on_mount(self) -> None:
        self._wlog = self.query_one("#wlog", RichLog)
        self._tick()
        self.set_interval(0.4, self._tick)
        self.query_one("#wsteer", ChatInput).focus()

    def _tick(self) -> None:
        w = self.worker
        dur = int((w.ended or time.time()) - w.started)
        state = "running" if w.state == "running" else (w.outcome or w.state)
        sig = (state, dur, len(w.journal.entries))
        if sig != self._head_sig:            # gate: only repaint the header on change
            self._head_sig = sig
            self.query_one("#whead", Static).update(Text.assemble(
                (w.id, f"bold {TEAL}"),
                (f"  {state}", WARN if w.state == "running" else OK),
                (f"  ·  {dur}s  ·  {len(w.journal.entries)} actions", MUTED),
                (f"\n{w.task[:160]}", MUTED2),
                ("\n(type to steer · ctrl+s stop · esc back)", MUTED)))
        msgs = list(w.conv.messages)
        if len(msgs) > self._shown:
            for m in msgs[self._shown:]:
                line = _fmt_msg(m)
                if line is not None:
                    self._wlog.write(line)
            self._shown = len(msgs)

    def on_chat_input_submitted(self, event) -> None:
        event.stop()
        text = event.text.strip()
        if not text:
            return
        if self.worker.state != "running":
            self._wlog.write(Text(f"{self.worker.id} isn't running — can't steer.", style=WARN))
            return
        self.worker.tell(text)
        self._wlog.write(Text(f"‹you› {text}  (folds in next step)", style=TEAL))

    def action_close(self) -> None:
        self.dismiss()

    def action_stop(self) -> None:
        self._wlog.write(Text(self.agent.stop_worker(self.worker.id), style=MUTED))


# -- the app ------------------------------------------------------------------

class ArgusApp(App):
    CSS = """
    Screen { background: #0b0a0f; }
    #banner { height: 1; padding: 0 1; color: #8a8597; background: #130f1c; }
    #body { height: 1fr; }
    #log { width: 1fr; padding: 0 1; }
    #sidebar {
        width: 34; padding: 0 1; border-left: solid #241f33; color: #8a8597;
    }
    #activity { height: auto; max-height: 10; padding: 0 1; color: #8a8597; }
    #status {
        height: 1; background: #0b0a0f; color: #8a8597; padding: 0 1;
        border-top: solid #241f33;
    }
    #input {
        dock: bottom; height: auto; min-height: 3; max-height: 12;
        border: tall #241f33; background: #0b0a0f;
    }
    #input:focus { border: tall #c084fc; }
    """

    BINDINGS = [
        Binding("ctrl+q", "quit", "quit", priority=True),
        # Not priority: the active screen's own Esc (e.g. WorkerScreen "collapse") must
        # win. On the main screen the focused TextArea ignores Esc, so it still reaches here.
        Binding("escape", "interrupt", "interrupt"),
        Binding("ctrl+o", "toggle_reasoning", "thinking"),
        Binding("ctrl+s", "stop_worker", "stop worker"),
        Binding("ctrl+w", "expand_worker", "open worker"),
    ]

    def __init__(self, agent, ui, info) -> None:
        super().__init__()
        self.agent = agent
        self.aui = ui
        self.info = info
        self._turn_running = False
        # Repaint-gating signatures: only update a widget when its content actually
        # changed, so the timers don't flicker the screen several times a second.
        self._activity_sig = None
        self._sidebar_sig = None
        self._reset_live()

    def _reset_live(self) -> None:
        self._phase = "idle"          # idle|waiting|reading|thinking|writing|tool
        self._call_t0 = 0.0
        self._content: list[str] = []
        self._reasoning: list[str] = []
        self._ctx = 0
        self._progress = None
        self._tool_name = ""
        self._think_t0 = 0.0

    # -- layout --------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Static(self._banner(), id="banner")
        with Horizontal(id="body"):
            yield RichLog(id="log", wrap=True, markup=False, highlight=False, auto_scroll=True)
            yield Static("", id="sidebar")
        yield Static("", id="activity")
        yield Static(self._statusline(), id="status")
        yield ChatInput(id="input", show_line_numbers=False, soft_wrap=True)

    def on_mount(self) -> None:
        self.aui.app = self
        self._log = self.query_one("#log", RichLog)
        for line in self._splash():
            self._log.write(line)
        self.query_one("#input", ChatInput).focus()
        self._refresh_sidebar()
        # Drain the event queue fast (keeps streaming responsive) but repaint the
        # activity line and sidebar at a few fps, and only when content changed.
        self.set_interval(0.05, self._drain)
        self.set_interval(0.25, self._update_activity)
        self.set_interval(0.8, self._poll_workers)

    # -- banner / status -----------------------------------------------------

    def _splash(self) -> list:
        """The ARGUS mark + credits, shown once at the top of the conversation."""
        return [
            Text(""),
            Text.assemble(("  ▟█▙ ", VIOLET), ("◉", TEAL), (" ▟█▙", VIOLET),
                          ("   A R G U S", f"bold {VIOLET}"),
                          ("  · the hundred-eyed watchman", f"italic {MUTED}")),
            Text.assemble(("  ◉", TEAL), (" █████ ", VIOLET), ("◉", TEAL),
                          ("   designed by ", MUTED), ("Faiyaz Ahmad", "white")),
            Text.assemble(("  ▜█▛ ", VIOLET), ("◉", TEAL), (" ▜█▛", VIOLET),
                          ("   youtube.com/c/BePracticalTech", f"underline {TEAL}")),
            Text(""),
            Text("  enter sends · ctrl+j newline · esc interrupt · ctrl+w worker · /help",
                 style=MUTED),
            Text(""),
        ]

    def _banner(self) -> Text:
        model = (self.info or {}).get("model", "?")
        prof = self.agent.profile.name
        t = Text()
        t.append("◉ argus", style=f"bold {VIOLET}")
        t.append("   ", style=MUTED)
        t.append(model, style=MUTED2)
        t.append("  ·  ", style="#3a3450")
        t.append(prof, style=(WARN if prof == "pentest" else MUTED2))
        t.append("  ·  ", style="#3a3450")
        t.append((self.info or {}).get("cwd", ""), style=MUTED)
        return t

    def _statusline(self) -> Text:
        c, cfg = self.agent.conv, self.agent.cfg
        pct = min(1.0, c.tokens / cfg.soft_limit) if cfg.soft_limit else 0
        filled = round(pct * 10)
        t = Text()
        t.append("ctx ", style=MUTED)
        t.append("█" * filled, style=VIOLET)
        t.append("█" * (10 - filled), style="#2a2440")
        t.append(f" {fmt_k(c.tokens)}/{fmt_k(cfg.soft_limit)}", style=MUTED2)
        t.append("   effort ", style=MUTED)
        t.append(self.agent.effort, style=VIOLET)
        if self._turn_running:
            t.append("   ● working", style=WARN)
        return t

    # -- input ---------------------------------------------------------------

    def on_chat_input_submitted(self, event: ChatInput.Submitted) -> None:
        text = event.text.strip()
        if not text:
            return
        if text.startswith("/"):
            self._handle_command(text)
            return
        if self._turn_running:
            self._log.write(Text("busy — wait for the current turn to finish.", style=WARN))
            return
        self._start_turn(text)

    def _start_turn(self, text: str, echo: bool = True, announce: str | None = None) -> None:
        self._turn_running = True
        inp = self.query_one("#input", ChatInput)
        inp.disabled = True
        if announce:
            self._log.write(Text(announce, style=VIOLET_DIM))
        if echo:
            self._log.write(Text.assemble(("\n❯ ", VIOLET), (text, "bold white")))
        self.query_one("#status", Static).update(self._statusline())
        self.run_worker(lambda: self._turn_thread(text), thread=True, group="turn")

    def _turn_thread(self, text: str) -> None:
        try:
            if text == "__compact__":
                self.agent.compact()   # streams its own model call through the UI events
            else:
                self.agent.run_turn(text)
        except Exception as e:  # surfaced in the log, never kills the app
            self.aui.notice(f"{type(e).__name__}: {e}")
        finally:
            self.call_from_thread(self._turn_done)

    def _turn_done(self) -> None:
        self._turn_running = False
        self._reset_live()
        self.query_one("#activity", Static).update("")
        inp = self.query_one("#input", ChatInput)
        inp.disabled = False
        inp.focus()
        self.query_one("#status", Static).update(self._statusline())
        self.agent.save()
        self.agent.save_kv_async()
        self._refresh_sidebar()

    # -- event drain + live activity -----------------------------------------

    def _drain(self) -> None:
        import queue as _q
        while True:
            try:
                kind, payload = self.aui.q.get_nowait()
            except _q.Empty:
                return
            self._handle(kind, payload)

    def _handle(self, kind: str, payload) -> None:
        if kind == "model_start":
            self._content = []
            self._reasoning = []
            self._progress = None
            self._tool_name = ""
            self._phase = "waiting"
            self._call_t0 = time.monotonic()
            self._ctx = payload
        elif kind == "progress":
            p = payload
            if p.total - p.cached > 0 and p.processed < p.total:
                self._progress = p
                self._phase = "reading"
        elif kind == "reasoning":
            if self._phase != "thinking":
                self._phase = "thinking"
                self._think_t0 = time.monotonic()
            self._reasoning.append(payload)
        elif kind == "content":
            self._phase = "writing"
            self._content.append(payload)
        elif kind == "tool_call_start":
            self._phase = "tool"
            self._tool_name = TOOL_LABELS.get(payload, (payload,))[0]
        elif kind == "model_done":
            self._on_model_done(*payload)
        elif kind == "tool_start":
            self._write_tool_start(*payload)
        elif kind == "tool_done":
            self._write_tool_done(*payload)
        elif kind == "notice":
            self._log.write(Text.assemble(("● ", WARN), (str(payload), WARN)))

    def _elapsed(self) -> float:
        return time.monotonic() - self._call_t0 if self._call_t0 else 0.0

    def _flush_reasoning(self) -> None:
        if not self._reasoning:
            return
        secs = time.monotonic() - self._think_t0 if self._think_t0 else 0.0
        body = "".join(self._reasoning).strip()
        if self.aui.show_reasoning and body:
            self._log.write(Text(f"✻ thought for {fmt_secs(secs)}", style=THINK))
            self._log.write(Padding(Text(body, style=THINK), (0, 0, 0, 4)))
        else:
            self._log.write(Text(f"✻ thought for {fmt_secs(secs)}  · ctrl+o to expand", style=THINK))
        self._reasoning = []

    def _on_model_done(self, result, ctx: int, limit: int) -> None:
        self._flush_reasoning()
        text = (result.content or "").strip()
        if text:
            if result.tool_calls:
                self._log.write(Padding(Text(text, style=MUTED2), (0, 0, 0, 2)))
            else:
                self._log.write(Padding(Markdown(text), (0, 0, 0, 2)))
        t = result.timings
        self._log.write(Text(
            f"  {fmt_secs(self._elapsed())} · read {t.prompt_n:,} new / {fmt_k(t.cache_n)} cached · "
            f"wrote {t.predicted_n:,} @ {t.predicted_per_second:.0f} tok/s", style=MUTED))
        self._ctx = ctx
        self._phase = "idle"
        self._content = []
        self.query_one("#status", Static).update(self._statusline())

    def _write_tool_start(self, name: str, args: dict) -> None:
        label, arg, note = tool_label(name, args)
        header = Text.assemble(("⏺ ", VIOLET), (label + " ", TOOL), (arg, MUTED2))
        if note:
            header.append(f"  {note}", style=MUTED)
        self._log.write(header)
        if name == "edit_file":
            lines = edit_diff(args)
            if lines:
                self._log.write(Padding(_render_diff(lines), (0, 0, 0, 4)))
        elif name == "write_file":
            content = str(args.get("content", ""))
            n = len(content.splitlines())
            preview = "\n".join(content.splitlines()[:8])
            self._log.write(Padding(Text(preview + (f"\n… {n - 8} more lines" if n > 8 else ""),
                                         style=OK), (0, 0, 0, 4)))

    def _write_tool_done(self, name: str, result) -> None:
        lines = result.text.rstrip().splitlines() or ["(no output)"]
        style = MUTED2 if result.ok else ERR
        if name in ("edit_file", "write_file") and result.ok:
            self._log.write(Text(f"    ⎿ {lines[0]}", style=OK))
            return
        for i, line in enumerate(lines[:PREVIEW_LINES]):
            prefix = "⎿ " if i == 0 else "  "
            self._log.write(Text(f"    {prefix}{line[:160]}", style=style))
        if len(lines) > PREVIEW_LINES:
            self._log.write(Text(f"      … +{len(lines) - PREVIEW_LINES} lines", style=MUTED))

    def _update_activity(self) -> None:
        act = self.query_one("#activity", Static)
        if not self._turn_running or self._phase == "idle":
            if self._activity_sig is not None:   # clear exactly once, not every tick
                act.update("")
                self._activity_sig = None
            return
        el_s = int(self._elapsed())              # whole seconds: ~1 repaint/sec, not 20
        renderable, key = None, None
        if self._phase == "waiting":
            key = ("waiting", el_s)
            renderable = Text(f"◐ sending ~{fmt_k(self._ctx)} tokens · {el_s}s", style=VIOLET)
        elif self._phase == "reading":
            p = self._progress
            if p:
                done = max(0, p.processed - p.cached)
                todo = max(1, p.total - p.cached)
                key = ("reading", done, el_s)
                renderable = Text(f"◐ reading prompt · {done:,}/{todo:,} new · "
                                  f"{fmt_k(p.cached)} cached · {el_s}s", style=VIOLET)
        elif self._phase == "thinking":
            tail = "\n".join("".join(self._reasoning).splitlines()[-6:])
            key = ("thinking", el_s, tail[-80:])
            head = Text(f"✻ thinking · {el_s}s", style=VIOLET)
            renderable = Group(head, Text(tail, style=THINK)) if tail.strip() else head
        elif self._phase == "writing":
            tail = "\n".join("".join(self._content).splitlines()[-8:])
            key = ("writing", tail[-80:])
            renderable = Group(Text(tail, style=MUTED2), Text(f"◐ writing · {el_s}s", style=VIOLET))
        elif self._phase == "tool":
            key = ("tool", self._tool_name, el_s)
            renderable = Text(f"◐ {self._tool_name} · {el_s}s", style=TOOL)
        if renderable is not None and key != self._activity_sig:
            act.update(renderable)
            self._activity_sig = key

    # -- worker sidebar ------------------------------------------------------

    def _poll_workers(self) -> None:
        self._refresh_sidebar()
        if self._turn_running:
            return
        if not getattr(self.agent.cfg, "worker_autohandback", True):
            return
        finished = self.agent.take_finished_workers()
        if not finished:
            return
        if len(finished) > 1:
            self.agent.requeue_finished(finished[1:])
        wid = finished[0]
        w = self.agent.workers.get(wid)
        if w is None:
            return
        from argus.__main__ import WORKER_HANDBACK
        self._start_turn(WORKER_HANDBACK.format(id=wid, report=w.status_report()),
                         echo=False,
                         announce=f"⟶ worker {wid} finished — handing back to the orchestrator…")

    def _refresh_sidebar(self) -> None:
        # Only repaint when something actually changed (state, action counts, or the
        # active worker's transcript length) — rebuilding the table every tick flickers.
        ws = list(self.agent.workers.values())
        sig = tuple((w.id, w.state, w.outcome, len(w.journal.entries),
                     len(w.conv.messages) if w.state == "running" else 0) for w in ws)
        if sig == self._sidebar_sig:
            return
        self._sidebar_sig = sig
        self.query_one("#sidebar", Static).update(self._render_workers())

    def _refresh_chrome(self) -> None:
        """Repaint banner + status after anything that changes session/profile/title."""
        self.query_one("#banner", Static).update(self._banner())
        self.query_one("#status", Static).update(self._statusline())

    def _recap(self) -> None:
        """Print the last exchange so a resumed session has visible context."""
        msgs = [m for m in self.agent.conv.messages if not m.get("_internal")]
        last_user = next((m for m in reversed(msgs) if m["role"] == "user"), None)
        last_reply = next((m for m in reversed(msgs)
                           if m["role"] == "assistant" and m.get("content")), None)
        if last_user:
            self._log.write(Text.assemble(("❯ ", VIOLET), (last_user["content"][:300], "bold white")))
        if last_reply:
            self._log.write(Padding(Markdown(last_reply["content"].strip()[:1500]), (0, 0, 0, 2)))

    def _render_workers(self) -> Group:
        workers = list(self.agent.workers.values())
        head = Text("WORKERS", style=f"bold {VIOLET}")
        if not workers:
            return Group(head, Text("\nnone yet.\nthe orchestrator spawns\nthem with delegate().",
                                    style=MUTED))
        t = Table.grid(padding=(0, 1))
        t.add_column(justify="right", style=MUTED)
        t.add_column()
        t.add_column(justify="right", style=MUTED)
        active = None
        for i, w in enumerate(workers, 1):
            if w.state == "running":
                st, stc = "run", WARN
                active = w
            elif w.state == "failed":
                st, stc = "fail", ERR
            else:
                st = (w.outcome or "done")[:4]
                stc = OK if w.outcome == "completed" else VIOLET
            t.add_row(str(i), Text(w.id, style=TEAL if w is active else MUTED2),
                      Text(st, style=stc))
        parts = [head, Text(""), t]
        if active is not None:
            parts += [Text(f"\n‹{active.id}› live", style=f"bold {TEAL}"),
                      Text(active.transcript(limit=10), style=MUTED)]
        parts.append(Text("\nctrl+w / /worker <#> to open", style=MUTED))
        return Group(*parts)

    # -- actions -------------------------------------------------------------

    def action_toggle_reasoning(self) -> None:
        self.aui.show_reasoning = not self.aui.show_reasoning
        self._log.write(Text(f"thinking {'expanded' if self.aui.show_reasoning else 'collapsed'}.",
                             style=MUTED))

    def action_stop_worker(self) -> None:
        self._log.write(Text(self.agent.stop_worker(), style=MUTED))

    def action_interrupt(self) -> None:
        if isinstance(self.screen, WorkerScreen):  # Esc there means "collapse", not interrupt
            return
        if self._turn_running:
            self.agent.request_interrupt()
            self._log.write(Text("◼ interrupting…", style=WARN))

    def action_expand_worker(self) -> None:
        if isinstance(self.screen, WorkerScreen):
            return
        self._open_worker("")

    def _open_worker(self, sel: str = "") -> None:
        workers = list(self.agent.workers.values())
        if not workers:
            self._log.write(Text("no workers yet — the orchestrator spawns them with delegate().",
                                 style=MUTED))
            return
        if sel:
            w = self.agent.workers.get(sel)
            if w is None and sel.isdigit() and 1 <= int(sel) <= len(workers):
                w = workers[int(sel) - 1]
        else:  # the running one, else the most recent
            w = next((x for x in workers if x.state == "running"), workers[-1])
        if w is None:
            self._log.write(Text(f"no worker '{sel}' — try /workers.", style=ERR))
            return
        self.push_screen(WorkerScreen(self.agent, w))

    # -- slash commands ------------------------------------------------------

    def _handle_command(self, line: str) -> None:
        cmd, _, arg = line[1:].partition(" ")
        arg = arg.strip()
        if cmd in ("quit", "exit", "q"):
            self.exit()
        elif cmd == "help":
            self._log.write(Text(
                "workers: /worker [id|#]  /stop [id]  /tell <id> <msg>\n"
                "session: /new  /rename <t>  /sessions  /resume <#|id>  /profile [name]  "
                "/report [path]  /findings  /context  /compact\n"
                "view:    /effort <lvl>  /reasoning  /quit\n"
                "keys: esc interrupt · ctrl+w open worker · ctrl+o thinking · ctrl+s stop worker · "
                "ctrl+q quit", style=MUTED2))
        elif cmd in ("worker", "workers"):
            self._open_worker(arg)
        elif cmd == "stop":
            self._log.write(Text(self.agent.stop_worker(arg), style=MUTED))
        elif cmd == "tell":
            wid, _, msg = arg.partition(" ")
            w = self.agent.workers.get(wid.strip())
            if not wid or w is None:
                self._log.write(Text("usage: /tell <id> <message>", style=ERR))
            elif w.state != "running":
                self._log.write(Text(f"{wid} isn't running.", style=ERR))
            elif not msg.strip():
                self._log.write(Text("usage: /tell <id> <message>", style=ERR))
            else:
                w.tell(msg.strip())
                self._log.write(Text(f"→ sent to {wid}", style=OK))
        elif cmd == "compact":
            if self._turn_running:
                self._log.write(Text("busy — try after the turn.", style=WARN))
            else:
                self._start_turn("__compact__", echo=False, announce="compacting context…")
        elif cmd in ("new", "clear"):
            self.agent.save()
            self.agent.new_session()
            self._log.clear()
            self._log.write(Text("new session.", style=OK))
            self._refresh_chrome()
        elif cmd == "rename":
            if not arg:
                self._log.write(Text("usage: /rename <title>", style=ERR))
            else:
                self.agent.title = arg
                self.agent.save()
                self._log.write(Text(f"renamed to {arg}", style=OK))
                self._refresh_chrome()
        elif cmd == "sessions":
            sessions = self.agent.store.list(os.getcwd())
            if not sessions:
                self._log.write(Text("no saved sessions in this folder.", style=MUTED))
            else:
                rows = []
                for i, s in enumerate(sessions[:15], 1):
                    mark = " ●" if s.id == self.agent.session_id else ""
                    rows.append(f"{i:>2}  {s.title[:52]}{mark}  ({s.messages} msgs)")
                self._log.write(Text("sessions:\n" + "\n".join(rows) + "\n/resume <#|id>", style=MUTED2))
        elif cmd == "resume":
            if not arg:
                self._log.write(Text("usage: /resume <#|id>  (see /sessions)", style=ERR))
            else:
                sid = (self.agent.store.resolve(arg, os.getcwd()) or self.agent.store.resolve(arg))
                if not sid:
                    self._log.write(Text("no matching session.", style=ERR))
                else:
                    self.agent.save()
                    self.agent.resume(sid)
                    self._log.clear()
                    self._log.write(Text(f"resumed {self.agent.title or sid}", style=OK))
                    self._recap()
                    self._refresh_chrome()
        elif cmd == "profile":
            from argus.profiles import PROFILES, get_profile
            if not arg:
                self._log.write(Text(f"profile: {self.agent.profile.name}  ({', '.join(PROFILES)})",
                                     style=MUTED2))
            elif arg not in PROFILES:
                self._log.write(Text(f"choose: {', '.join(PROFILES)}", style=ERR))
            else:
                self.agent.save()
                self.agent.cfg.profile = arg
                self.agent.profile = get_profile(arg)
                self.agent.new_session()
                self._log.clear()
                self._log.write(Text(f"switched to {arg} profile — new session.", style=OK))
                self._refresh_chrome()
        elif cmd == "report":
            eng = self.agent.engagement
            if eng.is_empty:
                self._log.write(Text("nothing to report — no coverage or findings yet.", style=MUTED))
            else:
                path = Path(arg).expanduser() if arg else Path(f"argus-report-{self.agent.session_id}.md")
                try:
                    path.write_text(eng.render_report(
                        f"Argus report — {self.agent.title or self.agent.session_id}"))
                    self._log.write(Text(f"report written to {path}  "
                                         f"({len(eng.findings)} findings, {len(eng.coverage)} coverage)",
                                         style=OK))
                except OSError as e:
                    self._log.write(Text(f"could not write {path}: {e}", style=ERR))
        elif cmd == "context":
            c = self.agent.conv
            self._log.write(Text(
                f"~{c.tokens:,} tokens · soft {self.agent.cfg.soft_limit:,} · hard "
                f"{self.agent.cfg.hard_limit:,} · {len(c.messages)} msgs · {c.compactions} compaction(s)",
                style=MUTED2))
        elif cmd == "findings":
            eng = self.agent.engagement
            self._log.write(Text(eng.render_brief() if not eng.is_empty else "nothing tracked yet.",
                                 style=MUTED2))
        elif cmd == "effort":
            from argus.config import EFFORT_LEVELS
            if arg and arg not in EFFORT_LEVELS:
                self._log.write(Text(f"choose: {', '.join(EFFORT_LEVELS)}", style=ERR))
            else:
                self.agent.effort = arg or self.agent.effort
                self._log.write(Text(f"effort: {self.agent.effort}", style=MUTED))
                self.query_one("#status", Static).update(self._statusline())
        elif cmd == "reasoning":
            self.action_toggle_reasoning()
        else:
            self._log.write(Text(f"unknown command /{cmd} — try /help", style=ERR))


def run_tui(agent, ui, info: dict | None = None) -> None:
    """Run the Argus TUI against a constructed agent (ui must be its TextualUI)."""
    app = ArgusApp(agent, ui, info or {})
    app.run()
    try:
        agent.save()
        agent.flush_kv()
    except Exception:
        pass
