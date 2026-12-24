"""Background workers: scoped sub-tasks the orchestrator delegates.

A Worker runs one bounded task (a recon sweep, a per-service probe, a payload
search) in its own thread with its own conversation, so the noisy raw tool output
lives and dies in the worker and never clutters the orchestrator's context. It
returns only a tight digest. The worker's own journal is the status channel: the
orchestrator reads its tail via worker_status while the worker is still running.

Crucially, a worker that runs out of budget does NOT die silently. It writes a
structured HANDOFF report — what it was aiming for, what it tried, what worked,
what didn't, and the best next move — so the orchestrator can read it (plus the
journal, the ground truth of every attempt) and decide whether to resume it. A
resume (delegate(..., continue_from=<id>)) seeds a fresh worker with that report
so it continues the hunt instead of repeating it.

Constraints that shape this design:
- One worker at a time. On llama-server --parallel 2 the orchestrator holds slot 0
  and the worker runs on slot 1, so both keep a warm KV prefix.
- Workers run autonomously and never prompt. They run in a background thread, so an
  interactive y/n would fight the REPL for stdin — and the operator already consented
  by approving the delegate() call. So a worker runs with full tool access (yolo) for
  its scoped task; the one-time delegate approval is the gate, not per-tool prompts.
- Workers can't delegate (no nested workers): the delegate/worker_status tools are
  withheld from the worker's schema.
"""

from __future__ import annotations

import random
import re
import threading
import time

from argus.agent import _sanitize_tool_calls, estimate_tokens
from argus.client import LlamaClient, StreamHandlers
from argus.context import Conversation, truncate_output
from argus.journal import Journal
from argus.permissions import Permissions
from argus.tools.registry import ToolResult, dispatch

# Tools a worker must not see — it can't spawn, inspect or stop workers.
WORKER_EXCLUDED = {"delegate", "worker_status", "stop_worker"}

# Workers get a readable callsign instead of a random hex id — easier to talk about
# ("how's shadow-viper doing?") and nicer in /workers.
_ADJECTIVES = ("shadow", "silent", "ghost", "crimson", "iron", "rogue", "phantom", "onyx",
               "midnight", "savage", "obsidian", "static", "hollow", "covert", "razor",
               "feral", "void", "blackout", "rapid", "grim", "amber", "cobalt")
_NOUNS = ("falcon", "viper", "wolf", "raven", "cobra", "hydra", "specter", "jackal", "mantis",
          "reaper", "cipher", "hornet", "lynx", "basilisk", "wraith", "kraken", "talon",
          "scorpion", "panther", "adder", "osprey", "mamba")


def _codename(taken: set) -> str:
    for _ in range(40):
        name = f"{random.choice(_ADJECTIVES)}-{random.choice(_NOUNS)}"
        if name not in taken:
            return name
    return f"{random.choice(_ADJECTIVES)}-{random.choice(_NOUNS)}-{random.randint(10, 99)}"


def _slug(name: str) -> str:
    """A filesystem/url-safe kebab-case id from a model-chosen worker name."""
    s = re.sub(r"[^a-z0-9]+", "-", (name or "").lower()).strip("-")
    return s[:32].strip("-")


def _worker_id(name: str, taken: set) -> str:
    """Prefer the model's chosen name (it reflects the task), sanitized and made
    unique; fall back to a random callsign when it's missing or unusable."""
    base = _slug(name)
    if not base:
        return _codename(taken)
    if base not in taken:
        return base
    for n in range(2, 100):
        cand = f"{base}-{n}"
        if cand not in taken:
            return cand
    return _codename(taken)

WORKER_SYSTEM = """\
You are a worker: a focused sub-agent running ONE scoped task for the orchestrator \
of a penetration test. Do exactly the task below — no more, no less.

# How to work
- Use tools to do the work. Keep tool outputs small (read in ranges, narrow scans); \
large outputs are truncated and paged with read_output.
- When you search a space (payloads, endpoints, params), batch it into a script in \
one tool call — don't fire one call per candidate.
- Record coverage with track(...) and confirmed issues with finding(...) as you go — \
these go to the shared engagement tracker the orchestrator can see.
- You cannot delegate or ask the user anything. If a tool you need is blocked, note it \
and work around it.
- When the task is done, reply with a TIGHT digest and nothing else: what you did, \
hosts/endpoints/services touched, what worked, what's blocked, and any loot or findings. \
This digest is all the orchestrator gets back, so make it complete but compact.

# Task
{task}
{scope}"""

WORKER_DIGEST = """\
Stop now and do NOT call any tools. Reply with the TIGHT digest described in your \
instructions: what you did, the hosts/endpoints/services you touched, what worked, \
what's blocked, and any loot or findings. This digest is the ONLY thing the \
orchestrator gets back, so it must stand on its own — never reply empty."""

WORKER_WRAPUP = """\
You have reached your {reason} and must stop now. Do NOT call any tools. Reply with a \
tight handoff report, using these exact section headers:

AIMING FOR: the goal of this task, in one line.
TRIED: the approaches/payloads/steps you tried — families, not every single attempt.
WORKED: anything that succeeded or showed promise (name the exact payload/endpoint).
DIDN'T WORK: what you ruled out and why, so the next run doesn't repeat it.
NEXT: the single most promising thing to try next.

Be specific and compact — this is all the orchestrator gets, and it may hand it to \
another worker to continue from here."""

_REASON_LABEL = {"budget": "step budget", "context": "context window limit",
                 "stopped": "a stop signal from the orchestrator"}
_OUTCOME_TAG = {"completed": "COMPLETED",
                "budget": "STOPPED — step budget reached",
                "context": "STOPPED — context limit reached",
                "stopped": "STOPPED — by the orchestrator",
                "failed": "FAILED"}


def _worker_client(client, id_slot: int = 1):
    """A client for the worker. For llama, a sibling on slot 1 so it has its own warm
    KV slot; for remote backends (no slots) reuse the orchestrator's client."""
    if isinstance(client, LlamaClient):
        return LlamaClient(client.base_url, template_kwargs=dict(client.template_kwargs),
                           id_slot=id_slot)
    return client


def _worker_permissions(parent: Permissions) -> Permissions:
    """A worker runs autonomously: it can't prompt (background thread), and the operator
    already consented by approving the delegate() call. So it gets full tool access
    (yolo) for its scoped task rather than being silently blocked on everything that
    isn't pre-allowed. yolo short-circuits check() to True, so ask is never reached."""
    return Permissions(sorted(parent.allowed), ask=lambda name, args: "n", yolo=True)


class Worker:
    def __init__(self, parent, task: str, scope: str = "", seed: str = "", name: str = ""):
        self.id = _worker_id(name, set(parent.workers))
        self.task = task.strip()
        self.state = "running"   # running | done | failed  (thread lifecycle)
        self.outcome = ""        # completed | budget | context | failed (why it ended)
        self.result = ""         # final digest / handoff report
        self.error = ""
        self.started = time.time()
        self.ended: float | None = None

        self.cfg = parent.cfg
        self.client = _worker_client(parent.client)
        self.tools = parent.tools                 # dispatch uses the full registry
        self.tool_schemas = [s for s in parent.tool_schemas
                             if s["function"]["name"] not in WORKER_EXCLUDED]
        self.ctx = parent.ctx                     # shared engagement / outputs / memory
        self.permissions = _worker_permissions(parent.permissions)
        self.effort = self.cfg.worker_effort
        self._max_steps = self.cfg.worker_max_steps or self.cfg.max_steps
        self.journal = Journal(self.cfg.journal_dir / f"{self.id}.json")

        scope_block = f"\n# Scope / constraints\n{scope.strip()}" if scope.strip() else ""
        self.conv = Conversation(WORKER_SYSTEM.format(task=self.task, scope=scope_block))
        # Opening turn: a continuation seed (what a prior worker tried) + the task,
        # or just the task. The seed keeps a resumed worker from repeating work.
        self.opening = (f"{seed.strip()}\n\n# Your task (continue from the above — do not repeat it)\n{self.task}"
                        if seed.strip() else self.task)
        self._thread: threading.Thread | None = None
        self._broken: set[str] = set()
        # Called (with self.id) the instant the run ends, from the worker thread, so
        # the REPL can hand the result back to the orchestrator without the operator
        # having to ask. Set by spawn_worker.
        self.on_done = None
        # Operator steering: messages queued via tell() are drained into the worker's
        # own conversation (by the worker thread, so only it mutates conv) each step.
        self._inbox: list[str] = []
        self._inbox_lock = threading.Lock()
        # Cooperative stop: the orchestrator (or operator) can signal the worker to
        # wind down; it checks this at each loop step and wraps up with a handoff.
        self._stop = threading.Event()

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            self.conv.add({"role": "user", "content": self.opening}, estimate_tokens(self.opening))
            self.result, self.outcome = self._loop()
            self.state = "done"
        except Exception as e:  # keep the orchestrator alive no matter what
            self.error = f"{type(e).__name__}: {e}"
            self.state, self.outcome = "failed", "failed"
        finally:
            self.ended = time.time()
            if self.on_done:
                try:
                    self.on_done(self.id)   # wake the REPL to hand the report back
                except Exception:
                    pass

    # -- model + tools (independent of the orchestrator's state) -------------

    def _call(self, tools):
        result = self.client.chat(
            self.conv.wire_messages(), tools,
            max_tokens=self.cfg.max_output_tokens, reasoning_effort=self.effort,
            temperature=self.cfg.temperature, handlers=StreamHandlers())
        msg = result.to_message()
        self._broken = _sanitize_tool_calls(msg)
        self.conv.add(msg)
        self.conv.on_response(result.timings.context_tokens)
        return result

    def _run_tool(self, call: dict) -> ToolResult:
        name = call["function"]["name"]
        raw = call["function"]["arguments"]
        tool = self.tools.get(name)
        if tool is not None and not tool.read_only and not self.permissions.check(tool, {}):
            return ToolResult(f"Blocked: '{name}' is not permitted for a worker in this "
                              "session. Note it and work around it.", False)
        res = dispatch(self.tools, self.ctx, name, raw)
        text = truncate_output(res.text, self.cfg.tool_output_max_tokens,
                               self.client.count_tokens, self.ctx.outputs)
        return ToolResult(text, res.ok)

    def _loop(self) -> tuple[str, str]:
        """Returns (report, outcome). A natural finish returns the model's own digest;
        running out of budget/context returns a forced handoff report instead."""
        for _ in range(self._max_steps):
            self._drain_inbox()
            if self._stop.is_set():
                return self._wrapup("stopped"), "stopped"
            if self.conv.tokens > self.cfg.hard_limit:
                return self._wrapup("context"), "context"
            result = self._call(self.tool_schemas)
            if not result.tool_calls:
                report = result.content.strip() or result.reasoning.strip()
                # The model stopped but produced no text — common on a small quantized
                # model that dumped everything to the reasoning channel or just went
                # quiet. Don't hand back an empty digest: ask once for the summary.
                if not report:
                    report = self._tool_less_call(WORKER_DIGEST)
                return report or "(worker finished but produced no digest)", "completed"
            for call in result.tool_calls:
                if call["id"] in self._broken:
                    res = ToolResult("Your tool call had invalid JSON arguments and was "
                                     "discarded. Make one small call with valid arguments.", False)
                else:
                    res = self._run_tool(call)
                self.conv.add({"role": "tool", "tool_call_id": call["id"], "content": res.text},
                              estimate_tokens(res.text))
                self.journal.record(call["function"]["name"],
                                    call["function"].get("arguments", ""), res.ok, res.text)
        return self._wrapup("budget"), "budget"

    def _tool_less_call(self, prompt: str) -> str:
        """One model call with the tools withheld, so the model must answer in text
        instead of reaching for another tool. Returns content (or reasoning) stripped."""
        self.conv.add({"role": "user", "_internal": True, "content": prompt}, estimate_tokens(prompt))
        result = self._call([])  # no tools -> forces a text reply
        return result.content.strip() or result.reasoning.strip()

    def _wrapup(self, reason: str) -> str:
        """One final tool-less model call: turn the run into a structured handoff the
        orchestrator (or a continuation worker) can act on."""
        report = self._tool_less_call(WORKER_WRAPUP.format(reason=_REASON_LABEL.get(reason, reason)))
        return report or "(worker stopped but produced no handoff report)"

    # -- operator steering ---------------------------------------------------

    def tell(self, message: str) -> None:
        """Queue an operator message; the worker folds it into its own context on its
        next step. Thread-safe — only the worker thread ever mutates conv."""
        with self._inbox_lock:
            self._inbox.append(message.strip())

    def stop(self) -> None:
        """Signal the worker to wind down. It finishes the current step (a model call
        or tool can't be interrupted mid-flight), then wraps up with a handoff report
        at the next loop boundary — so a stop is still resumable (continue_from)."""
        self._stop.set()

    @property
    def stopping(self) -> bool:
        return self._stop.is_set() and self.state == "running"

    def _drain_inbox(self) -> None:
        with self._inbox_lock:
            msgs, self._inbox = self._inbox, []
        for m in msgs:
            if m:
                self.conv.add({"role": "user", "content": f"[Operator steering — adjust course]\n{m}"},
                              estimate_tokens(m))

    def transcript(self, limit: int = 14) -> str:
        """A readable tail of the worker's actual conversation — for 'going inside' it."""
        msgs = [m for m in self.conv.messages
                if m.get("role") != "system" and not m.get("_internal")]
        if not msgs:
            return "(no messages yet)"
        lines = []
        for m in msgs[-limit:]:
            role = m.get("role")
            if role == "assistant":
                txt = (m.get("content") or "").strip()
                tcs = m.get("tool_calls") or []
                if tcs:
                    names = ", ".join(t["function"]["name"] for t in tcs)
                    txt = (txt + f"  ⟶ {names}").strip()
                lines.append(f"  model › {txt[:300] or '(thinking…)'}")
            elif role == "tool":
                lines.append(f"  tool  « {(m.get('content') or '')[:180]}")
            else:
                lines.append(f"  you   › {(m.get('content') or '')[:300]}")
        return "\n".join(lines)

    # -- handoff / status ----------------------------------------------------

    def handoff_seed(self) -> str:
        """What a continuation worker is seeded with: the last run's report plus the
        ground-truth list of what it actually tried (from its journal)."""
        return ("[Continuation handoff — a previous worker attempted this and stopped "
                "before finishing. Build on it; do NOT repeat what it already ruled out.]\n\n"
                f"Previous worker's report:\n{self.result}\n\n"
                f"What it actually tried (from its journal):\n{self.journal.render_digest(limit=40)}")

    def status_report(self) -> str:
        dur = (self.ended or time.time()) - self.started
        if self.state == "running":
            tail = self.journal.render_digest(limit=12)
            return (f"Worker {self.id} — RUNNING ({dur:.0f}s). Task: {self.task[:80]}\n"
                    f"{tail or '  (starting up…)'}")
        if self.state == "failed":
            return (f"Worker {self.id} — FAILED after {dur:.0f}s: {self.error}\n"
                    f"{self.journal.render_digest(limit=12)}")
        tag = _OUTCOME_TAG.get(self.outcome, "DONE")
        out = [f"Worker {self.id} — {tag} in {dur:.0f}s.", "", "Report:", self.result, "",
               "Actions taken:", self.journal.render_digest(limit=25)]
        if self.outcome in ("budget", "context"):
            out += ["", f"Incomplete. To resume where it left off (seeded with what it "
                        f"tried, so it won't repeat work): delegate(task, continue_from='{self.id}')."]
        return "\n".join(out)
