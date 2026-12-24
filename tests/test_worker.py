import json
import re

import httpx
import pytest

from argus.client import LlamaClient
from argus.config import Config
from argus.tools import worker_tools as wt
from argus.tools.registry import ToolContext, ToolError
from argus.worker import WORKER_EXCLUDED, Worker

from conftest import call, reply


def _join(agent, timeout=5.0):
    w = list(agent.workers.values())[-1]
    w._thread.join(timeout)
    return w


def test_delegate_spawns_and_worker_runs_to_a_digest(make_agent, workdir):
    (workdir / "hosts.txt").write_text("10.0.0.5\n10.0.0.6\n")
    agent, _ = make_agent([
        reply(tool_calls=[call("read_file", {"path": "hosts.txt"})]),  # worker step 1
        reply("Digest: enumerated 2 hosts; 10.0.0.5 ssh+http open."),  # worker final
    ])
    msg = agent.spawn_worker("enumerate the hosts in hosts.txt", scope="read-only recon")
    assert "started" in msg
    w = _join(agent)
    assert w.state == "done" and w.outcome == "completed"
    assert "enumerated 2 hosts" in w.result
    # the worker's own journal captured the action (this is the status channel)
    assert any(e["tool"] == "read_file" for e in w.journal.entries)
    # status report surfaces the result with a COMPLETED tag (no resume hint)
    status = agent.worker_status(w.id)
    assert "COMPLETED" in status and "continue_from" not in status


def test_empty_natural_finish_forces_a_digest(make_agent, workdir):
    # Regression: a worker that stops with no content used to hand back an EMPTY report.
    # Now an empty finish triggers one tool-less digest call so the orchestrator gets text.
    (workdir / "t.txt").write_text("x\n")
    agent, _ = make_agent([
        reply(tool_calls=[call("read_file", {"path": "t.txt"})]),  # step 1: a tool call
        reply(""),                                                 # step 2: stops with NO text
        reply("Digest: read t.txt; nothing exploitable."),         # forced tool-less digest
    ])
    agent.spawn_worker("look at t.txt")
    w = _join(agent)
    assert w.outcome == "completed"
    assert w.result and "nothing exploitable" in w.result   # not empty


def test_finished_worker_is_queued_and_fires_callback(make_agent):
    # The orchestrator must continue on its own: a finished worker fires on_worker_done
    # (wakes the REPL) and is queued exactly once for hand-back.
    seen = []
    agent, _ = make_agent([reply("done: all clear")])
    agent.on_worker_done = lambda wid: seen.append(wid)
    agent.spawn_worker("quick check")
    w = _join(agent)
    assert seen == [w.id]                               # callback fired on finish
    assert agent.take_finished_workers() == [w.id]      # queued for the REPL
    assert agent.take_finished_workers() == []          # drained exactly once


def test_stop_worker_winds_down_with_a_handoff(make_agent):
    # A worker signalled to stop should wrap up (handoff report) at its next loop step,
    # with a 'stopped' outcome the orchestrator can resume from.
    agent, _ = make_agent([reply("AIMING FOR: map it\nNEXT: resume the sweep")])
    w = Worker(agent, "long recon sweep")   # reuses the agent's fake client
    w._stop.set()                           # pre-signal: first loop check stops it
    w.conv.add({"role": "user", "content": w.opening}, 1)
    report, outcome = w._loop()
    assert outcome == "stopped"
    assert "AIMING FOR" in report


def test_agent_stop_worker_signals_running_one(make_agent):
    agent, _ = make_agent([reply("x")])

    class _W:
        id, state = "iron-mamba", "running"
        stopped = False
        def stop(self):
            self.stopped = True
    agent.workers["iron-mamba"] = _W()
    msg = agent.stop_worker()                    # no id -> the running one
    assert "iron-mamba" in msg and agent.workers["iron-mamba"].stopped
    assert "stop_worker" in WORKER_EXCLUDED       # workers can't stop workers


def test_worker_budget_produces_handoff_report(make_agent, workdir):
    (workdir / "t.txt").write_text("x\n")
    # worker_max_steps=2 -> two tool-call steps, then a forced tool-less wrap-up call.
    agent, _ = make_agent([
        reply(tool_calls=[call("read_file", {"path": "t.txt"})]),
        reply(tool_calls=[call("read_file", {"path": "t.txt"})]),
        reply("AIMING FOR: bypass the WAF on /login\nTRIED: url-encoding, case mix\n"
              "WORKED: nothing yet\nDIDN'T WORK: both 403'd\nNEXT: try chunked encoding"),
    ], worker_max_steps=2)
    agent.spawn_worker("find a payload that bypasses the WAF on /login")
    w = _join(agent)
    assert w.state == "done" and w.outcome == "budget"
    assert "AIMING FOR" in w.result and "NEXT:" in w.result
    status = agent.worker_status(w.id)
    assert "step budget" in status            # outcome tag
    assert "continue_from" in status          # resume hint offered


def test_continue_from_seeds_next_worker(make_agent):
    agent, _ = make_agent([reply("x")])
    w = Worker(agent, "search payloads", seed="PRIOR-ATTEMPTS: tried A, B ruled out")
    assert "PRIOR-ATTEMPTS: tried A, B ruled out" in w.opening
    assert "continue" in w.opening.lower()


def test_continue_from_unknown_worker_errors(make_agent):
    agent, _ = make_agent([reply("x")])
    msg = agent.spawn_worker("resume it", continue_from="w-nope")
    assert "No worker 'w-nope'" in msg


def test_handoff_seed_carries_report_and_attempts(make_agent, workdir):
    (workdir / "t.txt").write_text("x\n")
    agent, _ = make_agent([
        reply(tool_calls=[call("read_file", {"path": "t.txt"})]),
        reply("done: mapped it"),
    ])
    agent.spawn_worker("map the thing")
    w = _join(agent)
    seed = w.handoff_seed()
    assert "mapped it" in seed                 # the report
    assert "read_file" in seed                 # the journal (ground truth of attempts)
    assert "do NOT repeat" in seed


def test_delegate_yields_turn_so_repl_stays_interactive(make_agent, workdir):
    # The orchestrator delegates, then the turn must END (yield to the prompt) even
    # though the model would otherwise keep going — that's what keeps the REPL live.
    agent, _ = make_agent([
        reply(tool_calls=[call("delegate", {"task": "recon the target", "name": "recon-sweep"})]),
        reply("worker digest"),  # the worker's own reply, in the background
    ], answers=["y"])            # delegate asks once (not auto-allowed)
    out = agent.run_turn("go find vulns")
    assert out == ""                       # turn yielded back to the prompt
    assert len(agent.workers) == 1         # a worker was launched
    _join(agent)                           # let the background worker finish cleanly


def test_only_one_worker_at_a_time(make_agent):
    agent, _ = make_agent([reply("x")])

    class _Running:
        id, state = "w-busy", "running"
    agent.workers["w-busy"] = _Running()
    msg = agent.spawn_worker("another task")
    assert "already running" in msg and "w-busy" in msg


def test_worker_status_without_and_with_unknown_id(make_agent):
    agent, _ = make_agent([reply("x")])
    assert "No workers" in agent.worker_status()
    agent.workers["w1"] = type("W", (), {"status_report": lambda self: "ok"})()
    assert "No worker 'zzz'" in agent.worker_status("zzz")


def test_worker_cannot_delegate_or_nest(make_agent):
    agent, _ = make_agent([reply("x")])
    w = Worker(agent, "scoped task")
    names = {s["function"]["name"] for s in w.tool_schemas}
    assert not (names & WORKER_EXCLUDED)          # delegate/worker_status withheld
    assert "read_file" in names                   # ordinary tools still present


def test_worker_runs_autonomously_without_prompting(make_agent):
    agent, _ = make_agent([reply("x")])
    w = Worker(agent, "scoped task")
    write_tool = agent.tools["write_file"]           # not auto-allowed, not read_only
    # A worker runs autonomously (operator consented via the delegate approval) and must
    # never prompt: yolo short-circuits check() to True *before* ask is ever reached.
    w.permissions.ask = lambda name, args: (_ for _ in ()).throw(AssertionError("prompted!"))
    assert w.permissions.check(write_tool, {}) is True            # can act — no prompt, not blocked
    assert w.permissions.check(agent.tools["read_file"], {}) is True


def test_worker_can_use_action_tools(make_agent, workdir):
    # Regression: workers used to be blocked on everything not in auto_allow, so a
    # worker could never run bash/http/write. It must be able to now.
    agent, _ = make_agent([
        reply(tool_calls=[call("write_file", {"path": "loot.txt", "content": "pwned"})]),
        reply("done — wrote loot"),
    ])
    agent.spawn_worker("drop a file")
    w = _join(agent)
    assert w.outcome == "completed"
    assert (workdir / "loot.txt").read_text() == "pwned"   # the action tool actually ran


def test_delegate_tool_errors_without_agent():
    ctx = ToolContext(Config(), None, None, None)     # no agent handle
    with pytest.raises(ToolError, match="not available"):
        wt.delegate(ctx, "do a thing")


def test_worker_has_a_codename(make_agent):
    agent, _ = make_agent([reply("x")])
    w = Worker(agent, "task")
    assert re.match(r"^[a-z]+-[a-z]+(-\d+)?$", w.id)   # e.g. shadow-viper, not w-ab12cd


def test_worker_uses_model_chosen_name(make_agent):
    # The orchestrator names the worker after the task; we sanitize + dedupe it,
    # and fall back to a random callsign only when the name is missing/unusable.
    agent, _ = make_agent([reply("x")])
    w = Worker(agent, "probe login", name="Login SQLi Probe!!")
    assert w.id == "login-sqli-probe"                 # kebab-cased
    agent.workers[w.id] = w
    w2 = Worker(agent, "again", name="login-sqli-probe")
    assert w2.id == "login-sqli-probe-2"              # deduped
    w3 = Worker(agent, "x", name="   !!!   ")
    assert re.match(r"^[a-z]+-[a-z]+(-\d+)?$", w3.id)  # garbage -> random callsign


def test_tell_steers_a_worker(make_agent):
    agent, _ = make_agent([reply("x")])
    w = Worker(agent, "search payloads")
    w.tell("focus on the /login form")
    w._drain_inbox()  # the worker thread does this each step
    assert any("focus on the /login form" in (m.get("content") or "")
               and "Operator steering" in (m.get("content") or "")
               for m in w.conv.messages)


def test_self_review_suppressed_while_a_worker_runs(make_agent):
    agent, _ = make_agent([reply("x")], profile="pentest")
    agent.engagement.track("GET /admin as low-priv", "todo")
    assert agent._coverage_gate(0) is True            # normally it would nudge
    agent.workers["ghost-wolf"] = type("W", (), {"state": "running"})()
    assert agent._coverage_gate(0) is False           # suppressed while a worker handles it


def test_attach_resolves_worker_by_id_and_number(make_agent):
    from argus.__main__ import _resolve_worker
    agent, _ = make_agent([reply("x")])
    w = Worker(agent, "task")
    agent.workers[w.id] = w
    assert _resolve_worker(agent, w.id) is w       # by codename
    assert _resolve_worker(agent, "1") is w        # by list number
    assert _resolve_worker(agent, "9") is None      # out of range
    assert _resolve_worker(agent, "nope") is None   # unknown id


def test_attach_formats_messages_and_skips_internal():
    from argus.__main__ import _fmt_worker_msg
    assert _fmt_worker_msg({"role": "system", "content": "x"}) is None
    assert _fmt_worker_msg({"role": "user", "_internal": True, "content": "wrapup"}) is None
    you = _fmt_worker_msg({"role": "user", "content": "focus on /login"})
    assert "you" in you.plain and "focus on /login" in you.plain
    tc = [{"function": {"name": "bash"}}]
    asst = _fmt_worker_msg({"role": "assistant", "content": "", "tool_calls": tc})
    assert "worker" in asst.plain and "bash" in asst.plain   # tool name shown even with no text


def test_llama_client_routes_to_its_slot():
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, text='data: {"choices":[{"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')

    c = LlamaClient("http://x", id_slot=1)
    c.http = httpx.Client(transport=httpx.MockTransport(handler))
    c.chat([{"role": "user", "content": "hi"}], [], max_tokens=5,
           reasoning_effort="low", temperature=0.0)
    assert seen["id_slot"] == 1
