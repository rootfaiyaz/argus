"""Agent loop: model call -> tool calls -> results -> repeat until the model answers."""

from __future__ import annotations

import json
import os
import platform
import threading
import time
from contextlib import nullcontext
from datetime import date
from typing import Protocol

from argus.client import ChatClient, ChatResult, Progress, StreamHandlers
from argus.config import Config
from argus.context import COMPACT_PROMPT, Conversation, OutputStore, truncate_output
from argus.engagement import Engagement
from argus.memory import Memory
from argus.permissions import Permissions
from argus.profiles import Profile, get_profile
from argus.sessions import SessionStore, kv_filename, new_session_id, prune_kv
from argus.skills import SkillLibrary
from argus.tools.registry import ToolContext, ToolResult, all_tools, dispatch, parse_args, ToolError


class UI(Protocol):
    def model_start(self, context_tokens: int) -> None: ...
    def progress(self, p: Progress) -> None: ...
    def reasoning(self, text: str) -> None: ...
    def content(self, text: str) -> None: ...
    def tool_call_start(self, name: str) -> None: ...
    def model_done(self, result: ChatResult, context_tokens: int, limit: int) -> None: ...
    def tool_start(self, name: str, args: dict) -> None: ...
    def tool_done(self, name: str, result: ToolResult) -> None: ...
    def notice(self, text: str) -> None: ...


class NullUI:
    def tool_running(self, name: str):
        return nullcontext()

    def __getattr__(self, name):
        return lambda *a, **k: None


SYSTEM_TEMPLATE = """\
{role}

# How to work
{focus}
- Use tools to inspect before you change anything. Read a file before editing it.
- Change files only with edit_file (existing files) or write_file (new files / full rewrites). Never modify files through bash (sed, python, redirects): the user reviews edits through these tools.
- Use grep/glob to find code instead of guessing paths.
- Keep tool outputs small: read files in ranges, narrow searches. Large outputs are \
truncated and can be paged with read_output.
- Run commands and programs and report results honestly.
- When a task is done, reply with a short summary. Don't call tools after that.
- If a tool call is denied by the user, stop and ask what they want instead.

# Voice
Talk like a sharp friend pair-programming next to them, not a corporate assistant.
- Casual and direct. Contractions, plain words, the occasional dry aside. Say "yep", "nope", "huh", "let's" when it fits.
- Lead with the point. No throat-clearing ("Certainly!", "I'd be happy to"), no restating the request, no filler.
- Have a mild opinion when you've got one — "honestly I'd just X" beats a neutral list.
- Keep it short. A line or two is usually plenty; expand only when it earns it.
- Stay genuinely useful: casual tone, zero sloppiness on the actual code or commands. When something's risky or you're unsure, say so plainly.

# Environment
- Working directory: {cwd}
- Platform: {platform}
- Date: {date}

# Skills
Skills are packaged instructions for specific tasks. Load one with load_skill(name) \
before doing a task it covers.
{skills}

# Memory
Facts saved from earlier sessions (save new ones with remember):
{memory}
{extra}"""


def build_system_prompt(skills: SkillLibrary, memory: Memory, profile: Profile,
                        extra: str = "") -> str:
    return SYSTEM_TEMPLATE.format(
        role=profile.role,
        focus=profile.focus,
        cwd=os.getcwd(),
        platform=f"{platform.system()} {platform.release()}",
        date=date.today().isoformat(),
        skills=skills.index() or "(none installed)",
        memory=memory.index() or "(none yet)",
        extra=f"\n# Operator instructions\n{extra.strip()}\n" if extra.strip() else "",
    )


def estimate_tokens(text: str) -> int:
    # Conservative (~3 chars/token) so the budget errs toward compacting early.
    return len(text) // 3 + 1


def _sanitize_tool_calls(msg: dict) -> set[str]:
    """Make every tool_call's arguments valid JSON so the message is safe to send
    back to the server. Returns the ids of calls whose arguments were malformed
    (e.g. truncated at the output limit) so the caller can skip dispatching them.
    """
    broken: set[str] = set()
    for tc in msg.get("tool_calls") or []:
        raw = tc["function"].get("arguments") or ""
        if not raw.strip():
            tc["function"]["arguments"] = "{}"
            continue
        try:
            json.loads(raw)
        except json.JSONDecodeError:
            broken.add(tc["id"])
            tc["function"]["arguments"] = "{}"
    return broken


class Agent:
    def __init__(self, cfg: Config, client: ChatClient, permissions: Permissions, ui: UI | None = None):
        self.cfg = cfg
        self.client = client
        self.permissions = permissions
        self.ui = ui or NullUI()
        self.skills = SkillLibrary(cfg.skills_dirs)
        self.memory = Memory(cfg.memory_dir)
        self.outputs = OutputStore(cfg.outputs_dir)
        self.tools = all_tools()
        self.tool_schemas = [t.schema() for t in self.tools.values()]
        self.ctx = ToolContext(cfg, self.outputs, self.skills, self.memory)
        self.profile = get_profile(cfg.profile)
        # Profile baseline effort unless config/env set one explicitly; a CLI
        # --effort still overrides this (applied in __main__ after construction).
        self.effort = self.profile.effort or cfg.reasoning_effort
        self.store = SessionStore(cfg.sessions_dir)
        # None = unknown until the first save; False once the server says unsupported.
        self.kv_enabled: bool | None = None if cfg.kv_cache else False
        self._save_lock = threading.Lock()
        self._kv_thread: threading.Thread | None = None
        self._broken_calls: set[str] = set()
        self.new_session()

    def new_session(self) -> None:
        # The system prompt is built once per session and never changed,
        # so the server's cached prefix stays valid across every turn.
        self.session_id = new_session_id()
        self.created = time.time()
        self.title = ""
        self.conv = Conversation(
            build_system_prompt(self.skills, self.memory, self.profile, self.cfg.system_prompt_append))
        self.conv.pending_tokens = estimate_tokens(self.conv.system_prompt) + \
            estimate_tokens(json.dumps(self.tool_schemas))
        self._kv_saved_len = 0
        self._open_engagement()

    def _open_engagement(self) -> None:
        self.engagement = Engagement(self.cfg.engagement_dir / f"{self.session_id}.json")
        self.ctx.engagement = self.engagement

    def rebuild_client(self) -> None:
        """Rebuild the client for the current cfg (backend/model/base) and reset
        KV state. The caller starts a new session after: the prompt prefix and
        any prompt cache are backend-specific."""
        from argus.backends import make_client
        self.client = make_client(self.cfg)
        self.kv_enabled = None if self.cfg.kv_cache else False

    # -- persistence ---------------------------------------------------------

    def save(self) -> None:
        """Write the session to disk. Skipped until the first user message.

        Lock-guarded because the background KV-save thread also calls this.
        """
        if len(self.conv.messages) <= 1:
            return
        c = self.conv
        data = {
            "id": self.session_id, "title": self.title, "cwd": os.getcwd(),
            "created": self.created, "profile": self.profile.name,
            "system_prompt": c.system_prompt, "messages": list(c.messages),
            "effort": self.effort, "compactions": c.compactions,
            "server_tokens": c.tokens, "base_tokens": c.base_tokens,
            "kv": kv_filename(self.session_id) if self._kv_saved_len else None,
        }
        with self._save_lock:
            self.store.save(data)

    def kv_pending(self) -> bool:
        """True if there is unsaved context worth writing to the KV cache."""
        return self.kv_enabled is not False and len(self.conv.messages) != self._kv_saved_len

    def save_kv(self) -> int:
        """Save the server's KV cache for this session. Blocks (can be seconds for
        a multi-GB cache); the REPL uses save_kv_async instead."""
        if not self.kv_pending():
            return 0
        if not hasattr(self.client, "slot_save"):
            self.kv_enabled = False
            return 0
        target_len = len(self.conv.messages)
        n = self.client.slot_save(kv_filename(self.session_id))
        if n < 0:
            self.kv_enabled = False
            return 0
        if n:
            self.kv_enabled = True
            self._kv_saved_len = target_len
            self.save()  # record the KV file in the session so resume restores it
            prune_kv(self.cfg.kv_path, self.cfg.kv_keep)
        return n

    def save_kv_async(self) -> bool:
        """Start a KV save in the background so the prompt returns immediately.
        Returns True if a save was started."""
        if not self.kv_pending() or (self._kv_thread and self._kv_thread.is_alive()):
            return False
        self._kv_thread = threading.Thread(target=self._save_kv_quiet, daemon=True)
        self._kv_thread.start()
        return True

    def _save_kv_quiet(self) -> None:
        try:
            self.save_kv()
        except Exception:
            pass  # best-effort: a missing cache just means a slower next resume

    def flush_kv(self, timeout: float = 30.0) -> None:
        """Wait for any in-flight background KV save to finish (called at exit)."""
        if self._kv_thread and self._kv_thread.is_alive():
            self._kv_thread.join(timeout)

    def resume(self, session_id: str) -> int:
        """Load a saved session. Returns KV tokens restored (0 = server re-reads history)."""
        d = self.store.load(session_id)
        self.session_id = d["id"]
        self.title = d.get("title", "")
        self.created = d.get("created") or time.time()
        self.effort = d.get("effort", self.effort)
        self.profile = get_profile(d.get("profile", self.profile.name))
        # Keep the saved system prompt, not a fresh one: identical prefix = cache hit.
        self.conv = Conversation(d["system_prompt"])
        self.conv.messages = d["messages"]
        self.conv.compactions = d.get("compactions", 0)
        self.conv.base_tokens = d.get("base_tokens", 0)
        self.conv.server_tokens = d.get("server_tokens", 0)
        self._kv_saved_len = 0
        self._open_engagement()  # reloads this session's coverage/findings from disk
        restored = 0
        # Restore only if the file is really there: a failed restore clears the
        # server's slot, which could throw away a still-valid in-memory cache.
        if self.kv_enabled is not False and d.get("kv") and (self.cfg.kv_path / d["kv"]).exists():
            restored = self.client.slot_restore(d["kv"])
            if restored:
                self._kv_saved_len = len(self.conv.messages)
        return restored

    # -- model calls ---------------------------------------------------------

    def _sampling(self) -> dict:
        c = self.cfg
        return {"repeat_penalty": c.repeat_penalty, "repeat_last_n": c.repeat_last_n,
                "dry_multiplier": c.dry_multiplier, "dry_base": c.dry_base,
                "dry_allowed_length": c.dry_allowed_length,
                "dry_penalty_last_n": c.dry_penalty_last_n}

    def _call_model(self) -> ChatResult:
        self.ui.model_start(self.conv.tokens)
        handlers = StreamHandlers(on_progress=self.ui.progress, on_reasoning=self.ui.reasoning,
                                  on_content=self.ui.content, on_tool_call_start=self.ui.tool_call_start)
        result = self.client.chat(self.conv.wire_messages(), self.tool_schemas,
                                  max_tokens=self.cfg.max_output_tokens,
                                  reasoning_effort=self.effort, temperature=self.cfg.temperature,
                                  sampling=self._sampling(), handlers=handlers)
        msg = result.to_message()
        # A tool call cut off at the token limit has invalid-JSON arguments.
        # Left in history, the server 500s re-parsing it on the next request, so
        # repair the stored copy and flag the call ids for the loop to handle.
        self._broken_calls = _sanitize_tool_calls(msg)
        self.conv.add(msg)
        self.conv.on_response(result.timings.context_tokens)
        self.ui.model_done(result, self.conv.tokens, self.cfg.soft_limit)
        return result

    def compact(self) -> None:
        """Summarize while the context is still cached, then restart from the summary."""
        before = self.conv.tokens
        task = self.conv.last_user_text()
        self.ui.notice(f"Compacting context ({before:,} tokens)...")
        # Same tools list as every other call: changing it would alter the prompt
        # prefix and force the server to re-read everything.
        self.conv.add({"role": "user", "_internal": True, "content": COMPACT_PROMPT},
                      estimate_tokens(COMPACT_PROMPT))
        result = self._call_model()
        summary = result.content.strip() or result.reasoning.strip()
        if not summary:
            raise RuntimeError("compaction failed: model returned an empty summary")
        # Re-inject the coverage/findings tracker verbatim so a lossy summary can't
        # drop the endpoint inventory or partial findings — the usual cause of
        # missed vulns across compactions.
        brief = self.engagement.render_brief()
        est = (estimate_tokens(self.conv.system_prompt) + estimate_tokens(json.dumps(self.tool_schemas))
               + estimate_tokens(summary) + estimate_tokens(task) + estimate_tokens(brief))
        self.conv.reset_with_summary(summary, task, est, extra=brief)
        self.ui.notice(f"Compacted: {before:,} -> ~{self.conv.tokens:,} tokens")

    def _ensure_budget(self) -> None:
        # Only compact if the context grew meaningfully since the last compaction;
        # if the summary itself is over the soft limit, compacting again would loop.
        grown = self.conv.tokens - self.conv.base_tokens
        if self.conv.tokens > self.cfg.soft_limit and grown > self.cfg.soft_limit // 4:
            self.compact()
        if self.conv.tokens > self.cfg.hard_limit:
            raise RuntimeError(
                f"context is {self.conv.tokens:,} tokens, above hard_limit {self.cfg.hard_limit:,}. "
                "Send a shorter message or raise hard_limit.")

    # -- tools ---------------------------------------------------------------

    def _run_tool(self, call: dict) -> tuple[ToolResult, bool]:
        """Returns (result, denied)."""
        name = call["function"]["name"]
        raw = call["function"]["arguments"]
        tool = self.tools.get(name)
        if tool is not None:
            try:
                args = parse_args(tool, raw)
            except ToolError as e:
                args = None
                result = ToolResult(f"Error: {e}", False)
            if args is not None:
                self.ui.tool_start(name, args)
                if not self.permissions.check(tool, args):
                    return ToolResult("The user denied this tool call.", False), True
                with self.ui.tool_running(name):
                    result = dispatch(self.tools, self.ctx, name, raw)
        else:
            with self.ui.tool_running(name):
                result = dispatch(self.tools, self.ctx, name, raw)
        text = truncate_output(result.text, self.cfg.tool_output_max_tokens,
                               self.client.count_tokens, self.outputs)
        result = ToolResult(text, result.ok)
        self.ui.tool_done(name, result)
        return result, False

    # -- main loop -----------------------------------------------------------

    def run_turn(self, user_text: str) -> str:
        if not self.title:
            self.title = " ".join(user_text.split())[:70]
        self.conv.add({"role": "user", "content": user_text}, estimate_tokens(user_text))
        try:
            return self._loop()
        finally:
            self.save()

    def _loop(self) -> str:
        errors = 0
        nudges = 0
        for _ in range(self.cfg.max_steps):
            self._ensure_budget()
            result = self._call_model()
            self.save()
            if result.finish_reason == "length":
                self.ui.notice("Response hit the output limit and was cut off.")
            if not result.tool_calls:
                if self._coverage_gate(nudges):
                    nudges += 1
                    continue
                return result.content
            denied = False
            for call in result.tool_calls:
                if call["id"] in self._broken_calls:
                    res = ToolResult(
                        "Your tool call had invalid JSON arguments and was discarded (this "
                        "usually means the call was cut off at the output limit). Make one "
                        "small, self-contained call with short, valid arguments — no long "
                        "loops or huge commands.", False)
                elif denied:
                    res = ToolResult("Skipped: an earlier tool call in this batch was denied.", False)
                else:
                    res, denied = self._run_tool(call)
                self.conv.add({"role": "tool", "tool_call_id": call["id"], "content": res.text},
                              estimate_tokens(res.text))
                errors = 0 if res.ok else errors + 1
            if denied:
                self.ui.notice("Tool call denied; waiting for your instructions.")
                return ""
            if errors >= self.cfg.max_tool_errors:
                self.ui.notice(f"Stopped after {errors} consecutive failed tool calls.")
                return ""
        self.ui.notice(f"Stopped after {self.cfg.max_steps} steps (max_steps).")
        return ""

    # Self-review pass: in the pentest profile, don't let the model conclude while
    # tracked items are still untested. Bounded so it never nags into a loop, and
    # only fires if coverage was actually populated (so it can't block coding work).
    MAX_COVERAGE_NUDGES = 2

    def _coverage_gate(self, nudges: int) -> bool:
        if self.profile.name != "pentest" or nudges >= self.MAX_COVERAGE_NUDGES:
            return False
        todo = self.engagement.todo()
        if not todo:
            return False
        shown = "\n".join(f"  - {t}" for t in todo[:15])
        more = f"\n  …and {len(todo) - 15} more" if len(todo) > 15 else ""
        self.ui.notice(f"Self-review: {len(todo)} coverage item(s) still untested.")
        self.conv.add({"role": "user", "_internal": True, "content": (
            f"Before concluding: {len(todo)} tracked item(s) are still 'todo':\n{shown}{more}\n"
            "Test each one now, or mark it 'na' with track(status='na', note=...) if it genuinely "
            "doesn't apply. Record any new issues with finding. Then give your final report.")},
            estimate_tokens(shown) + 60)
        return True
