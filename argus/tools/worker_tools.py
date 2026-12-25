"""Orchestrator tools for delegating scoped work to a background worker.

The worker runs one bounded sub-task on its own llama slot and returns a tight
digest, keeping noisy raw output out of the orchestrator's context. Only one
worker runs at a time (see worker.py). These tools are withheld from workers
themselves, so there are no nested workers.
"""

from __future__ import annotations

from argus.tools.registry import ToolContext, ToolError, tool


def _agent(ctx: ToolContext):
    agent = getattr(ctx, "agent", None)
    if agent is None:
        raise ToolError("delegation is not available in this session")
    return agent


@tool("delegate",
      "Hand a scoped sub-task to a background worker (recon sweep, per-service probe, "
      "payload search, triage pass, etc.). The worker runs on its own slot and absorbs "
      "the noisy raw output, returning only a tight digest. Use it for chunky, multi-step "
      "work — not for a single command. Returns immediately with a worker id; check "
      "progress with worker_status. Only one worker runs at a time. If a worker stopped "
      "before finishing, pass continue_from=<its id> to resume it — the new worker is "
      "seeded with what the old one tried, so it won't repeat work.",
      {"task": {"type": "string",
                "description": "the sub-task, stated so the worker can run it end to end"},
       "name": {"type": "string",
                "description": "a short kebab-case codename for this worker that reflects the task "
                               "(e.g. 'login-sqli-probe', 'subdomain-enum', 'waf-bypass-hunt'). "
                               "2-3 words, lowercase, hyphen-separated."},
       "scope": {"type": "string",
                 "description": "optional constraints: targets, rules of engagement, what NOT to touch"},
       "continue_from": {"type": "string",
                         "description": "id of a stopped worker to resume (seeds the new worker with its handoff report + attempts)"}},
      ["task", "name"])
def delegate(ctx: ToolContext, task: str, name: str = "", scope: str = "",
             continue_from: str = "") -> str:
    return _agent(ctx).spawn_worker(task, scope, continue_from, name=name)


@tool("worker_status",
      "Check on a delegated worker. With no id, reports the most recent one. While it "
      "runs, shows its recent actions (live); when done, returns its full result digest. "
      "Call this to answer 'how's the worker doing?' and to collect the result.",
      {"id": {"type": "string", "description": "worker id from delegate; omit for the latest"}},
      read_only=True)
def worker_status(ctx: ToolContext, id: str = "") -> str:
    return _agent(ctx).worker_status(id)


@tool("stop_worker",
      "Stop a running worker when it's gone off track, is stuck, or has done enough. "
      "It's cooperative: the worker finishes its current step, then hands back a report, "
      "so you can still resume it later with delegate(continue_from=...). With no id, "
      "stops the one that's currently running.",
      {"id": {"type": "string", "description": "worker id to stop; omit for the one that's running"}})
def stop_worker(ctx: ToolContext, id: str = "") -> str:
    return _agent(ctx).stop_worker(id)
