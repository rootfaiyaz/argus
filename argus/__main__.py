"""REPL entry point: `argus` or `python -m argus`."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.application import run_in_terminal
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.markdown import Markdown
from rich.padding import Padding
from rich.table import Table
from rich.text import Text

from argus import __version__
from argus.agent import Agent
from argus.backends import make_client
from argus.client import ServerError
from argus.config import BACKENDS, EFFORT_LEVELS, load_config
from argus.permissions import Permissions
from argus.profiles import PROFILES, get_profile
from argus.ui import THEME, TerminalUI, fmt_k, fmt_secs, prefill_rate

COMMANDS = {
    "help": "show this help",
    "new": "start a new session (the current one stays saved)",
    "sessions": "list saved sessions for this folder (/sessions all for every folder)",
    "resume": "resume a session: /resume <number|id>",
    "rename": "rename the current session: /rename <title>",
    "delete": "delete a saved session: /delete <number|id>",
    "profile": f"show or switch role preset, starts a new session ({', '.join(PROFILES)})",
    "backend": f"show or switch LLM backend, starts a new session ({', '.join(BACKENDS)})",
    "model": "show or set the model id (openai/anthropic), starts a new session",
    "effort": f"show or set reasoning effort ({', '.join(EFFORT_LEVELS)})",
    "context": "show context usage",
    "workers": "list background workers; /workers <id|#> for a snapshot",
    "attach": "go inside a worker and watch/steer it live: /attach <id|#> (Esc to leave)",
    "tell": "steer a running worker: /tell <id> <message>",
    "stop": "stop a running worker (it hands back a report): /stop [id]",
    "compact": "summarize and restart the context now",
    "skills": "list skills",
    "memory": "list saved memories",
    "findings": "show the engagement's coverage checklist and findings",
    "report": "write a findings report: /report [path] (default ./argus-report-<id>.md)",
    "reasoning": "expand/collapse the model's thinking (same as Ctrl+O)",
    "quit": "exit (the session is saved)",
}

PROMPT_STYLE = Style.from_dict({
    "prompt": "#c084fc bold",
    "bottom-toolbar": "noreverse bg:#1e1b2e #a1a1aa",
    "bottom-toolbar.key": "#c084fc bold",
    "bottom-toolbar.bar": "#c084fc",
    "bottom-toolbar.dim": "#52525b",
})


class SlashCompleter(Completer):
    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if text.startswith("/") and " " not in text:
            for cmd, desc in COMMANDS.items():
                if cmd.startswith(text[1:]):
                    yield Completion("/" + cmd, start_position=-len(text), display_meta=desc)


def key_bindings(ui: TerminalUI) -> KeyBindings:
    kb = KeyBindings()

    @kb.add("enter")
    def _(event):
        event.current_buffer.validate_and_handle()

    @kb.add("escape", "enter")
    @kb.add("c-j")
    def _(event):
        event.current_buffer.insert_text("\n")

    @kb.add("c-o")  # expand/collapse the model's thinking (reveals the last one)
    def _(event):
        run_in_terminal(ui.toggle_reasoning)

    return kb


def toolbar(agent: Agent):
    def render():
        c, cfg = agent.conv, agent.cfg
        pct = min(1.0, c.tokens / cfg.soft_limit) if cfg.soft_limit else 0
        filled = round(pct * 10)
        bar = "█" * filled + "░" * (10 - filled)
        title = agent.title or "new session"
        if len(title) > 40:
            title = title[:39] + "…"
        kv = " · <dim>kv saved</dim>" if agent.kv_enabled else ""
        return HTML(
            f" <key>argus</key> · {_esc(title)} · ctx <bar>{bar}</bar> "
            f"{fmt_k(c.tokens)}/{fmt_k(cfg.soft_limit)} · effort <key>{agent.effort}</key>{kv} ")
    return render


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# -- sessions -----------------------------------------------------------------

def ago(ts: float) -> str:
    s = time.time() - ts
    for unit, n in (("d", 86400), ("h", 3600), ("m", 60)):
        if s >= n:
            return f"{int(s // n)}{unit} ago"
    return "just now"


def print_sessions(agent: Agent, console: Console, all_dirs: bool = False) -> list:
    sessions = agent.store.list(None if all_dirs else os.getcwd())
    if not sessions:
        console.print("  [muted]No saved sessions" + ("" if all_dirs else " in this folder") + ".[/]")
        return []
    t = Table(box=None, padding=(0, 2), header_style="muted")
    t.add_column("#", justify="right", style="accent")
    t.add_column("title")
    t.add_column("updated", style="muted")
    t.add_column("msgs", justify="right", style="muted")
    t.add_column("ctx", justify="right", style="muted")
    if all_dirs:
        t.add_column("folder", style="muted")
    for i, s in enumerate(sessions[:20], 1):
        current = " [accent]●[/]" if s.id == agent.session_id else ""
        row = [str(i), Text.from_markup(f"{s.title[:60]}{current}"), ago(s.updated),
               str(s.messages), fmt_k(s.tokens)]
        if all_dirs:
            row.append(s.cwd.replace(str(Path.home()), "~"))
        t.add_row(*row)
    console.print(Padding(t, (0, 0, 0, 2)))
    return sessions


def show_recap(agent: Agent, console: Console) -> None:
    """Print the last exchange so a resumed session has visible context."""
    msgs = [m for m in agent.conv.messages if not m.get("_internal")]
    last_user = next((m for m in reversed(msgs) if m["role"] == "user"), None)
    last_reply = next((m for m in reversed(msgs) if m["role"] == "assistant" and m.get("content")), None)
    if last_user:
        console.print(f"  [accent]❯[/] {last_user['content'][:300]}")
    if last_reply:
        text = last_reply["content"].strip()
        lines = text.splitlines()
        short = "\n".join(lines[:12]) + ("\n\n…" if len(lines) > 12 else "")
        console.print(Padding(Markdown(short), (0, 0, 0, 2)))


def resume_session(agent: Agent, sid: str, console: Console) -> None:
    restored = agent.resume(sid)
    c = agent.conv
    console.print(f"  [ok]Resumed[/] [bold]{agent.title or sid}[/] [muted]· {len(c.messages)} messages · "
                  f"~{fmt_k(c.tokens)} tokens[/]")
    if restored:
        console.print(f"  [muted]KV cache restored ({restored:,} tokens): the next reply starts right away.[/]")
    elif c.tokens > 4000:
        eta = c.tokens / prefill_rate(c.tokens)
        console.print(f"  [warn]The server has to re-read this session's history on the next reply "
                      f"(~{fmt_secs(eta)}).[/] [muted]Start llama-server with --slot-save-path "
                      f"{agent.cfg.kv_dir} to make resume instant.[/]")
    show_recap(agent, console)


def pick_session(agent: Agent, console: Console) -> str | None:
    sessions = print_sessions(agent, console) or print_sessions(agent, console, all_dirs=True)
    if not sessions:
        return None
    try:
        ans = console.input("  [accent]Resume which #?[/] [muted](Enter to cancel)[/] › ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    return agent.store.resolve(ans, os.getcwd()) or agent.store.resolve(ans) if ans else None


# -- commands -----------------------------------------------------------------

def print_workers(agent: Agent, console: Console, sel: str = "") -> None:
    from time import time as _now
    workers = list(agent.workers.values())
    if not workers:
        console.print("  [muted]No workers yet. The orchestrator spawns them with delegate().[/]")
        return
    if sel:  # one worker's full report, by id or list number
        w = agent.workers.get(sel)
        if w is None and sel.isdigit() and 1 <= int(sel) <= len(workers):
            w = workers[int(sel) - 1]
        if w is None:
            console.print(f"  [err]No worker '{sel}'.[/] [muted]Try /workers[/]")
            return
        console.print(Padding(Text(w.status_report(), style="muted"), (0, 0, 0, 2)))
        console.print(Padding(Text("— inside the worker —", style="muted"), (1, 0, 0, 2)))
        console.print(Padding(Text(w.transcript(), style="muted"), (0, 0, 0, 2)))
        console.print(f"  [muted]Go inside it (watch live + steer) with[/] [accent]/attach {w.id}[/]")
        if w.state == "running":
            console.print(f"  [muted]or steer without attaching:[/] [accent]/tell {w.id} <message>[/]")
        return
    t = Table(box=None, padding=(0, 2), header_style="muted")
    t.add_column("#", justify="right", style="accent")
    t.add_column("id")
    t.add_column("status")
    t.add_column("task")
    t.add_column("time", justify="right", style="muted")
    t.add_column("acts", justify="right", style="muted")
    for i, w in enumerate(workers, 1):
        if w.state == "running":
            status, style = "running", "accent"
        elif w.state == "failed":
            status, style = "failed", "err"
        else:
            status = w.outcome or "done"
            style = "ok" if w.outcome == "completed" else "key"  # budget/context stand out
        dur = (w.ended or _now()) - w.started
        when = f"{dur:.0f}s" if dur < 90 else f"{dur / 60:.0f}m"
        t.add_row(str(i), w.id, Text(status, style=style),
                  Text(w.task[:48]), when, str(len(w.journal.entries)))
    console.print(Padding(t, (0, 0, 0, 2)))
    console.print("  [muted]/workers <id|#> for the full handoff report.[/]")


# -- attach: go inside a worker (watch live + steer), Esc/‌/back to return --------

# Sentinel the attach prompt returns when Esc is pressed (vs. a typed message).
_DETACH = object()


def _resolve_worker(agent: Agent, sel: str):
    w = agent.workers.get(sel)
    if w is None and sel.isdigit():
        workers = list(agent.workers.values())
        if 1 <= int(sel) <= len(workers):
            w = workers[int(sel) - 1]
    return w


def _fmt_worker_msg(m: dict):
    """Format one worker conversation message the way the live view shows it, or
    None to skip (system prompt, internal wrap-up/digest prompts)."""
    role = m.get("role")
    if role == "system" or m.get("_internal"):
        return None
    if role == "assistant":
        txt = (m.get("content") or "").strip()
        tcs = m.get("tool_calls") or []
        if tcs:
            names = ", ".join(t["function"]["name"] for t in tcs)
            txt = (txt + f"  ⟶ {names}").strip()
        return Text.assemble(("  ‹worker› ", "accent"), (txt[:400] or "(thinking…)", "muted"))
    if role == "tool":
        return Text.assemble(("    ⎿ ", "muted"), ((m.get("content") or "")[:200], "muted"))
    return Text.assemble(("  ‹you› ", "eye"), ((m.get("content") or "")[:400], ""))


def attach_worker(agent: Agent, sel: str, console: Console) -> None:
    """Step into a worker: print its history, then follow its live activity while you
    sit at a prompt. Typed lines are sent to the worker as steering; Esc or /back pops
    you back to the orchestrator. The worker keeps running autonomously the whole time —
    you're watching and nudging it, not driving it turn-by-turn."""
    w = _resolve_worker(agent, sel)
    if w is None:
        console.print(f"  [err]No worker '{sel}'.[/] [muted]Try /workers[/]")
        return
    steer = " · type to steer it · Esc or /back to return" if w.state == "running" \
        else " · (finished — Esc or /back to return)"
    console.print(Padding(Text(f"— inside {w.id}{steer} —", style="accent"), (1, 0, 0, 2)))
    console.print(Padding(Text(w.transcript(limit=30), style="muted"), (0, 0, 0, 2)))

    stop = threading.Event()
    shown = len(w.conv.messages)

    def follow() -> None:
        nonlocal shown
        announced = False
        while not stop.is_set():
            msgs = list(w.conv.messages)
            if len(msgs) > shown:
                for m in msgs[shown:]:
                    t = _fmt_worker_msg(m)
                    if t is not None:
                        console.print(t)
                shown = len(msgs)
            if w.state != "running" and not announced:
                announced = True
                tag = w.outcome or w.state
                style = "ok" if w.outcome == "completed" else "key"
                console.print(Text.assemble(("\n  ‹worker finished› ", "accent"), (tag, style)))
                if w.result:
                    console.print(Padding(Text(w.result, style="muted"), (0, 0, 0, 2)))
                console.print("  [muted]Esc or /back to return — the orchestrator will pick this up.[/]")
            stop.wait(0.4)

    kb = KeyBindings()

    @kb.add("enter")
    def _(event):
        event.current_buffer.validate_and_handle()

    @kb.add("escape")
    def _(event):
        event.app.exit(result=_DETACH)

    asess = PromptSession(key_bindings=kb)
    follower = threading.Thread(target=follow, daemon=True)
    try:
        # raw=True so rich's ANSI colour codes pass through the proxy untouched;
        # the default escapes them and you see literal "?[38;5;244m" garbage.
        with patch_stdout(raw=True):
            follower.start()
            while True:
                try:
                    line = asess.prompt([("class:prompt", f"\n{w.id} ❯ ")], style=PROMPT_STYLE)
                except (KeyboardInterrupt, EOFError):
                    break
                if line is _DETACH:
                    break
                line = line.strip()
                if line in ("/back", "/detach", "/exit", "/quit", "/q"):
                    break
                if not line:
                    continue
                if line in ("/stop", "/kill"):
                    console.print(f"  [muted]{agent.stop_worker(w.id)}[/]")
                    continue
                if w.state != "running":
                    console.print(f"  [muted]{w.id} isn't running (state: {w.state}) — nothing to steer.[/]")
                    continue
                w.tell(line)
                console.print(f"  [ok]→ sent to {w.id}[/] [muted](it folds that in on its next step)[/]")
    finally:
        stop.set()
        follower.join(0.6)
    console.print(Padding(Text("— back at the orchestrator —", style="accent.dim"), (0, 0, 0, 2)))


def handle_command(line: str, agent: Agent, ui: TerminalUI, console: Console) -> bool:
    """Returns False to exit."""
    cmd, _, arg = line[1:].partition(" ")
    arg = arg.strip()
    if cmd in ("quit", "exit", "q"):
        return False
    if cmd == "help":
        t = Table(box=None, padding=(0, 2))
        t.add_column(style="accent")
        t.add_column(style="muted")
        for name, desc in COMMANDS.items():
            t.add_row("/" + name, desc)
        console.print(Padding(t, (0, 0, 0, 2)))
    elif cmd in ("new", "clear"):
        agent.save()
        agent.new_session()
        console.print("  [ok]New session.[/]")
    elif cmd == "sessions":
        print_sessions(agent, console, all_dirs=(arg == "all"))
    elif cmd == "resume":
        sid = (agent.store.resolve(arg, os.getcwd()) if arg else None) or \
            (agent.store.resolve(arg) if arg else pick_session(agent, console))
        if sid:
            agent.save()
            resume_session(agent, sid, console)
        else:
            console.print("  [err]No matching session.[/] [muted]Try /sessions[/]")
    elif cmd == "rename":
        if not arg:
            console.print("  [err]Usage: /rename <title>[/]")
        else:
            agent.title = arg
            agent.save()
            console.print(f"  [ok]Renamed to[/] {arg}")
    elif cmd == "delete":
        sid = agent.store.resolve(arg, os.getcwd()) if arg else None
        if not sid:
            console.print("  [err]No matching session.[/] [muted]Usage: /delete <number|id>[/]")
        elif sid == agent.session_id:
            console.print("  [err]That's the current session. Use /new first.[/]")
        else:
            agent.store.delete(sid)
            console.print(f"  [ok]Deleted[/] {sid}")
    elif cmd == "effort":
        if arg and arg not in EFFORT_LEVELS:
            console.print(f"  [err]Unknown level. Choose: {', '.join(EFFORT_LEVELS)}[/]")
        else:
            agent.effort = arg or agent.effort
            console.print(f"  Reasoning effort: [accent]{agent.effort}[/]")
    elif cmd == "profile":
        if not arg:
            console.print(f"  Profile: [accent]{agent.profile.name}[/]  "
                          f"[muted]({', '.join(PROFILES)})[/]")
        elif arg not in PROFILES:
            console.print(f"  [err]Unknown profile. Choose: {', '.join(PROFILES)}[/]")
        else:
            agent.save()
            agent.cfg.profile = arg
            agent.profile = get_profile(arg)
            agent.new_session()  # the system prompt is frozen per session
            console.print(f"  [ok]Switched to[/] [accent]{arg}[/] [muted]profile — new session started.[/]")
    elif cmd == "backend":
        if not arg:
            model = agent.cfg.model or "(from server)"
            console.print(f"  Backend: [accent]{agent.cfg.backend}[/] "
                          f"[muted]model {model} ({', '.join(BACKENDS)})[/]")
        elif arg not in BACKENDS:
            console.print(f"  [err]Unknown backend. Choose: {', '.join(BACKENDS)}[/]")
        else:
            prev = agent.cfg.backend
            agent.save()
            agent.cfg.backend = arg
            try:
                agent.rebuild_client()
                if not agent.client.health():
                    raise ServerError("backend not reachable")
            except (ValueError, ServerError) as e:
                agent.cfg.backend = prev
                agent.rebuild_client()
                console.print(f"  [err]Could not switch to {arg}: {e}[/] [muted]staying on {prev}.[/]")
            else:
                agent.new_session()  # prefix + cache are backend-specific
                console.print(f"  [ok]Switched to[/] [accent]{arg}[/] [muted]backend — new session started.[/]")
    elif cmd == "model":
        if not arg:
            console.print(f"  Model: [accent]{agent.cfg.model or '(from server)'}[/]")
        elif agent.cfg.backend == "llama":
            console.print("  [muted]The llama backend uses whatever model the server loaded; "
                          "point argus-serve at a different GGUF to change it.[/]")
        else:
            agent.save()
            agent.cfg.model = arg
            agent.rebuild_client()
            agent.new_session()
            console.print(f"  [ok]Model set to[/] [accent]{arg}[/] [muted]— new session started.[/]")
    elif cmd == "context":
        c = agent.conv
        console.print(f"  Context ~{c.tokens:,} tokens · soft limit {agent.cfg.soft_limit:,} · "
                      f"hard limit {agent.cfg.hard_limit:,} · {len(c.messages)} messages · "
                      f"{c.compactions} compaction(s) · session {agent.session_id}")
    elif cmd == "workers":
        print_workers(agent, console, arg)
    elif cmd == "attach":
        if not arg:
            console.print("  [err]Usage: /attach <id|#>[/] [muted](see /workers)[/]")
        else:
            attach_worker(agent, arg, console)
    elif cmd == "stop":
        console.print(f"  [muted]{agent.stop_worker(arg)}[/]")
    elif cmd == "tell":
        wid, _, msg = arg.partition(" ")
        w = agent.workers.get(wid.strip())
        if not wid or w is None:
            console.print("  [err]Usage: /tell <id> <message>[/] [muted](see /workers)[/]")
        elif w.state != "running":
            console.print(f"  [err]{wid} isn't running[/] [muted](state: {w.state}) — can't steer it.[/]")
        elif not msg.strip():
            console.print("  [err]Usage: /tell <id> <message>[/]")
        else:
            w.tell(msg.strip())
            console.print(f"  [ok]Sent to[/] [accent]{wid}[/] [muted]— it'll fold that in on its next step.[/]")
    elif cmd == "compact":
        if len(agent.conv.messages) <= 2:
            console.print("  [muted]Nothing to compact.[/]")
        else:
            agent.compact()
            agent.save()
    elif cmd == "skills":
        skills = agent.skills.all()
        for s in skills:
            desc = s.description if len(s.description) < 100 else s.description[:99] + "…"
            console.print(f"  [accent]{s.name}[/] [muted]— {desc}[/]")
        if not skills:
            console.print("  [muted]No skills. Add skills/<name>/SKILL.md or ~/.argus/skills/<name>/SKILL.md[/]")
    elif cmd == "memory":
        entries = agent.memory.entries()
        for name, desc in entries:
            console.print(f"  [accent]{name}[/] [muted]— {desc}[/]")
        if not entries:
            console.print(f"  [muted]No memories yet ({agent.memory.root})[/]")
    elif cmd == "findings":
        eng = agent.engagement
        if eng.is_empty:
            console.print("  [muted]Nothing tracked yet this session.[/]")
        else:
            console.print(Padding(Text(eng.render_brief(), style="muted"), (0, 0, 0, 2)))
    elif cmd == "report":
        eng = agent.engagement
        if eng.is_empty:
            console.print("  [muted]Nothing to report — no coverage or findings recorded.[/]")
        else:
            path = Path(arg).expanduser() if arg else Path(f"argus-report-{agent.session_id}.md")
            report = eng.render_report(f"Argus report — {agent.title or agent.session_id}")
            try:
                path.write_text(report)
                console.print(f"  [ok]Report written to[/] {path} "
                              f"[muted]({len(eng.findings)} findings, {len(eng.coverage)} coverage items)[/]")
            except OSError as e:
                console.print(f"  [err]Could not write {path}: {e}[/]")
    elif cmd == "reasoning":
        ui.toggle_reasoning()
    else:
        console.print(f"  [err]Unknown command /{cmd}.[/] [muted]Try /help[/]")
    return True


# Sentinel the prompt returns when a background worker wakes it (vs. operator input).
_WORKER_WOKE = object()

WORKER_HANDBACK = (
    "[Automatic hand-back — a worker you delegated just finished. The operator did NOT "
    "type this. Read its report below, fold the useful results into the engagement "
    "(record findings/coverage), and continue the pentest: keep going yourself, resume it "
    "with delegate(..., continue_from='{id}') if it stopped early and that's worth doing, "
    "or stop and give the operator a short status if you genuinely need a decision.]\n\n{report}"
)


def wake_prompt(session: PromptSession) -> None:
    """Wake the blocking prompt from a worker thread so the main loop can hand a
    finished worker back without the operator typing anything. Spins briefly to close
    the race where the worker finishes just before the prompt starts running; gives up
    if the orchestrator is mid-turn (the loop re-checks when that turn ends)."""
    app = session.app
    for _ in range(30):
        loop = getattr(app, "loop", None)
        if app.is_running and loop is not None:
            try:
                loop.call_soon_threadsafe(
                    lambda: app.is_running and app.exit(result=_WORKER_WOKE))
            except RuntimeError:
                pass
            return
        time.sleep(0.05)


def auto_continue(agent: Agent, worker_ids: list, ui: TerminalUI, console: Console) -> None:
    """Hand each finished worker's report back to the orchestrator and let it continue
    the engagement on its own — no operator prompt required."""
    for wid in worker_ids:
        w = agent.workers.get(wid)
        if w is None:
            continue
        tag = "finished" if getattr(w, "outcome", "") == "completed" else \
            (w.outcome or w.state)
        console.print(f"\n  [accent]⟶[/] worker [bold]{wid}[/] {tag} — "
                      f"[muted]handing it back to the orchestrator…[/]")
        run_turn(agent, WORKER_HANDBACK.format(id=wid, report=w.status_report()), ui, console)


def run_turn(agent: Agent, text: str, ui: TerminalUI, console: Console) -> None:
    ui.turn_begin()
    interrupted = False
    try:
        agent.run_turn(text)
    except KeyboardInterrupt:
        ui.clear_status()
        agent.conv.repair_after_interrupt()
        console.print("  [warn]Interrupted — go ahead, type your next message.[/]")
        interrupted = True
    except ServerError as e:
        ui.clear_status()
        agent.conv.repair_after_interrupt()
        console.print(f"  [err]Server error: {e}[/]")
    except RuntimeError as e:
        ui.clear_status()
        console.print(f"  [err]{e}[/]")
    agent.save()  # cheap JSON write; always do it
    # KV save is multi-GB and slow, so never block the prompt on it. Skip it
    # entirely after an interrupt (the turn is incomplete anyway).
    saving = agent.save_kv_async() if not interrupted else False
    ui.turn_end(agent.conv.tokens, agent.cfg.soft_limit, saving)


def main() -> None:
    ap = argparse.ArgumentParser(prog="argus", description="Local coding & pentest agent for llama.cpp")
    ap.add_argument("--version", action="version", version=f"argus {__version__}")
    ap.add_argument("-p", "--prompt", help="run one prompt non-interactively, then exit")
    ap.add_argument("-c", "--continue", dest="cont", action="store_true",
                    help="continue the most recent session in this folder")
    ap.add_argument("-r", "--resume", nargs="?", const="", metavar="ID",
                    help="resume a session by id/number, or pick from a list")
    ap.add_argument("--url", help="llama-server URL (default from config)")
    ap.add_argument("--backend", choices=list(BACKENDS), help="LLM backend (default from config)")
    ap.add_argument("--model", help="model id for the openai/anthropic backend")
    ap.add_argument("--api-base", dest="api_base", help="base URL for the openai/anthropic backend")
    ap.add_argument("--effort", choices=EFFORT_LEVELS, help="reasoning effort")
    ap.add_argument("--profile", choices=list(PROFILES), help="role preset (default from config)")
    ap.add_argument("--config", type=Path, help="config file (default ~/.argus/config.toml)")
    ap.add_argument("--yolo", action="store_true", help="skip all permission prompts")
    ap.add_argument("--tui", action="store_true",
                    help="use the experimental full-screen TUI instead of the default REPL")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.url:
        cfg.server_url = args.url
    if args.backend:
        cfg.backend = args.backend
    if args.model:
        cfg.model = args.model
    if args.api_base:
        cfg.api_base = args.api_base
    if args.effort:
        cfg.reasoning_effort = args.effort
    if args.profile:
        cfg.profile = args.profile

    console = Console(highlight=False, theme=THEME)
    try:
        client = make_client(cfg)
    except ValueError as e:
        console.print(f"[err]{e}[/]")
        sys.exit(1)
    if not client.health():
        where = cfg.server_url if cfg.backend == "llama" else (cfg.api_base or f"the {cfg.backend} API")
        console.print(f"[err]{cfg.backend} backend is not reachable at {where}[/]")
        sys.exit(1)
    info = client.describe()
    n_ctx = info.context_window or 0
    if n_ctx and cfg.hard_limit > n_ctx:
        cfg.hard_limit = n_ctx - cfg.max_output_tokens
        cfg.soft_limit = min(cfg.soft_limit, cfg.hard_limit)

    tui_mode = args.tui and not args.prompt
    if tui_mode:
        from argus.tui.ui import TextualUI
        ui = TextualUI()
    else:
        ui = TerminalUI(console)
    perms = Permissions(cfg.auto_allow, ui.ask_permission, yolo=args.yolo)
    agent = Agent(cfg, client, perms, ui)
    # An explicit effort (CLI flag or ARGUS_EFFORT env) overrides the profile's
    # baseline; a config-file default does not (the profile baseline wins there).
    explicit_effort = args.effort or os.environ.get("ARGUS_EFFORT")
    if explicit_effort:
        agent.effort = explicit_effort

    sid = None
    if args.cont:
        recent = agent.store.list(os.getcwd())
        sid = recent[0].id if recent else None
        if not sid:
            console.print("  [muted]No previous session in this folder; starting a new one.[/]")
    elif args.resume is not None and args.resume != "":
        sid = agent.store.resolve(args.resume, os.getcwd()) or agent.store.resolve(args.resume)
        if not sid:
            console.print(f"[err]No session matching '{args.resume}'.[/]")
            sys.exit(1)

    if args.prompt:
        if sid:
            agent.resume(sid)
        run_turn(agent, args.prompt, ui, console)
        agent.flush_kv()  # finish the background save before the process exits
        console.print(f"  [muted]session {agent.session_id} · continue with: argus -r {agent.session_id}[/]")
        return

    if tui_mode:
        if sid:
            agent.resume(sid)
        from argus.tui import run_tui
        run_tui(agent, ui, {"model": info.model or "?", "n_ctx": n_ctx,
                            "cwd": os.getcwd().replace(str(Path.home()), "~")})
        return

    model = info.model or "(unknown)"
    prof = agent.profile.name
    extra = [f"profile: {'[warn]' + prof + ' — authorized engagement[/]' if prof == 'pentest' else prof}",
             f"kv cache: {'[muted]off[/]' if agent.kv_enabled is False else '[ok]auto[/] [muted](needs --slot-save-path)[/]'}"]
    if args.yolo:
        extra.append("mode: [err]yolo — no permission prompts[/]")
    label = sid if sid else ("pick below" if args.resume == "" else f"new ({agent.session_id})")
    ui.banner(model, n_ctx, os.getcwd().replace(str(Path.home()), "~"), label, extra)

    if args.resume == "":
        sid = pick_session(agent, console)
    if sid:
        resume_session(agent, sid, console)

    cfg.home_dir.mkdir(parents=True, exist_ok=True)
    session = PromptSession(history=FileHistory(str(cfg.home_dir / "history")),
                            completer=SlashCompleter(), complete_while_typing=True,
                            key_bindings=key_bindings(ui), multiline=True,
                            bottom_toolbar=toolbar(agent), style=PROMPT_STYLE)
    if cfg.worker_autohandback:
        agent.on_worker_done = lambda wid: wake_prompt(session)
    while True:
        finished = agent.take_finished_workers() if cfg.worker_autohandback else []
        if finished:
            auto_continue(agent, finished, ui, console)
            continue
        try:
            line = session.prompt([("class:prompt", "\n❯ ")],
                                  prompt_continuation=lambda w, n, s: "  ")
        except KeyboardInterrupt:
            continue
        except EOFError:
            break
        if line is _WORKER_WOKE:
            continue  # a worker finished; the loop top hands it back
        line = line.strip()
        if not line:
            continue
        if line.startswith("/"):
            try:
                if not handle_command(line, agent, ui, console):
                    break
            except (KeyboardInterrupt, ServerError, RuntimeError) as e:
                ui.clear_status()
                console.print(f"  [err]{type(e).__name__}: {e}[/]")
            continue
        run_turn(agent, line, ui, console)
    agent.save()
    # Finish writing the KV cache before we exit (a daemon thread would be killed
    # mid-write, leaving a corrupt file), but show that we're waiting.
    if agent.save_kv_async() or (agent._kv_thread and agent._kv_thread.is_alive()):
        try:
            with console.status("  [muted]saving session cache…[/]", spinner="dots"):
                agent.flush_kv()
        except KeyboardInterrupt:
            pass
    if len(agent.conv.messages) > 1:
        console.print(f"  [muted]Saved. Resume with[/] [accent]argus -c[/] [muted]or[/] "
                      f"[accent]argus -r {agent.session_id}[/]")


if __name__ == "__main__":
    main()
