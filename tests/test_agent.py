from argus.client import StreamHandlers, accumulate
from argus.context import OutputStore, truncate_output

from conftest import call, reply


def test_tool_round_trip(make_agent, workdir):
    (workdir / "a.txt").write_text("hello\n")
    agent, client = make_agent([
        reply(tool_calls=[call("read_file", {"path": "a.txt"})]),
        reply("It says hello."),
    ])
    assert agent.run_turn("what's in a.txt?") == "It says hello."
    tool_msg = client.sent[1][-1]
    assert tool_msg["role"] == "tool" and "hello" in tool_msg["content"]


def test_history_is_append_only(make_agent, workdir):
    """Each request must start with the exact previous request (KV-cache prefix)."""
    (workdir / "a.txt").write_text("x\n")
    agent, client = make_agent([
        reply(tool_calls=[call("read_file", {"path": "a.txt"})]),
        reply("done"),
        reply("second answer"),
    ])
    agent.run_turn("one")
    agent.run_turn("two")
    for prev, nxt in zip(client.sent, client.sent[1:]):
        assert nxt[: len(prev)] == prev
    assert all(t == client.tools_sent[0] for t in client.tools_sent)


def test_reasoning_is_kept_in_history(make_agent):
    r = reply("hi")
    r.reasoning = "thinking..."
    agent, client = make_agent([r, reply("again")])
    agent.run_turn("a")
    agent.run_turn("b")
    assert client.sent[1][2]["reasoning_content"] == "thinking..."


def test_truncated_tool_call_is_sanitized_and_stops(make_agent):
    """A tool call with invalid-JSON args (e.g. cut off at the token limit) must
    be discarded with guidance, and — critically — stored in history as valid
    JSON so the next request doesn't 500 the server re-parsing it."""
    bad = reply(tool_calls=[call("bash", '{"command":"for p in \\"a')])  # unterminated
    agent, client = make_agent([bad, bad, bad], max_tool_errors=3)
    agent.run_turn("go")
    assert len(client.sent) == 3
    assert "discarded" in agent.conv.messages[3]["content"]  # tool result after assistant
    # Every tool_call sent back to the server has parseable arguments.
    import json as _json
    for msgs in client.sent:
        for m in msgs:
            for tc in m.get("tool_calls") or []:
                _json.loads(tc["function"]["arguments"])  # must not raise


def test_unknown_tool_and_missing_args(make_agent):
    agent, _ = make_agent([
        reply(tool_calls=[call("nope", {}, "c1"), call("read_file", {}, "c2")]),
        reply("ok"),
    ])
    agent.run_turn("go")
    results = [m["content"] for m in agent.conv.messages if m["role"] == "tool"]
    assert "unknown tool" in results[0]
    assert "missing required argument(s): path" in results[1]


def test_denied_tool_stops_and_skips_rest(make_agent, workdir):
    agent, client = make_agent([
        reply(tool_calls=[call("write_file", {"path": "x", "content": "y"}, "c1"),
                          call("bash", {"command": "echo hi"}, "c2")]),
    ], answers=["n"])
    assert agent.run_turn("go") == ""
    results = [m["content"] for m in agent.conv.messages if m["role"] == "tool"]
    assert results[0] == "The user denied this tool call."
    assert results[1].startswith("Skipped")
    assert not (workdir / "x").exists()


def test_always_allow_persists(make_agent, workdir):
    agent, _ = make_agent([
        reply(tool_calls=[call("write_file", {"path": "x", "content": "1"})]),
        reply(tool_calls=[call("write_file", {"path": "x", "content": "2"})]),
        reply("done"),
    ], answers=["a"])
    agent.run_turn("go")
    assert (workdir / "x").read_text() == "2"


def test_edit_file(make_agent, workdir):
    (workdir / "f.py").write_text("a = 1\nb = 1\n")
    agent, _ = make_agent([
        reply(tool_calls=[call("edit_file", {"path": "f.py", "old_string": "= 1", "new_string": "= 2"}, "c1"),
                          call("edit_file", {"path": "f.py", "old_string": "a = 1", "new_string": "a = 2"}, "c2")]),
        reply("done"),
    ], answers=["y", "y"])
    agent.run_turn("go")
    results = [m["content"] for m in agent.conv.messages if m["role"] == "tool"]
    assert "appears 2 times" in results[0]
    assert (workdir / "f.py").read_text() == "a = 2\nb = 1\n"


def test_truncation_and_paging(make_agent, workdir):
    big = "\n".join(f"line {i} " + "x" * 50 for i in range(2000))
    store = OutputStore(workdir / "out")
    text = truncate_output(big, 1000, lambda s: len(s) // 4, store)
    assert "output truncated" in text and len(text) < len(big) / 5
    oid = text.split("id '")[1].split("'")[0]
    assert store.get(oid) == big
    assert truncate_output("short", 1000, lambda s: 1 / 0, store) == "short"


def test_compaction_resets_context(make_agent):
    agent, client = make_agent([
        reply("first", ctx=5000),
        reply("- summary of work", ctx=5200),
        reply("continued", ctx=800),
    ], soft_limit=4000, hard_limit=10000)
    agent.run_turn("task one")
    agent.run_turn("task two")
    compact_req, after = client.sent[1], client.sent[2]
    assert "compacted" in compact_req[-1]["content"]
    assert client.tools_sent[1] == client.tools_sent[0]  # same tools: prefix stays cached
    assert len(after) == 2 and "summary of work" in after[1]["content"]
    assert "task two" in after[1]["content"]
    assert agent.conv.compactions == 1


def test_interrupt_repair_answers_pending_calls(make_agent):
    agent, _ = make_agent([])
    agent.conv.add({"role": "assistant", "content": "", "tool_calls": [call("bash", {"command": "x"})]})
    agent.conv.repair_after_interrupt()
    assert agent.conv.messages[-1]["role"] == "tool"
    assert agent.conv.messages[-1]["tool_call_id"] == "c1"


def test_skills_and_memory(make_agent, workdir):
    skill = workdir / "skills" / "deploy" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: deploy\ndescription: Ship it\n---\nRun make deploy.\n")
    agent, _ = make_agent([
        reply(tool_calls=[call("load_skill", {"name": "deploy"}, "c1"),
                          call("remember", {"name": "Uses Make", "description": "project uses make",
                                            "content": "Build with make."}, "c2")]),
        reply("ok"),
    ], answers=["y"])
    assert "- deploy: Ship it" in agent.conv.system_prompt
    agent.run_turn("go")
    results = [m["content"] for m in agent.conv.messages if m["role"] == "tool"]
    assert "Run make deploy." in results[0]
    assert "uses-make" in agent.memory.index()
    assert "uses-make" not in agent.conv.system_prompt  # frozen until next session
    agent.new_session()
    assert "uses-make" in agent.conv.system_prompt


def test_bundled_bac_skill_loads(make_agent):
    agent, _ = make_agent([
        reply(tool_calls=[call("load_skill", {"name": "access-control-testing"})]),
        reply("loaded"),
    ])
    assert "access-control-testing" in agent.conv.system_prompt
    agent.run_turn("load the access control skill")
    results = [m["content"] for m in agent.conv.messages if m["role"] == "tool"]
    assert "Access control testing" in results[0]


def test_stream_accumulation():
    events = [
        {"prompt_progress": {"total": 10, "cache": 2, "processed": 10, "time_ms": 5}},
        {"choices": [{"delta": {"reasoning_content": "hm"}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "x", "function": {"name": "grep", "arguments": "{\"pat"}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "tern\":\"a\"}"}}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "timings": {"cache_n": 2, "prompt_n": 8, "predicted_n": 4}},
    ]
    seen = []
    res = accumulate(iter(events), StreamHandlers(on_progress=seen.append))
    assert res.reasoning == "hm" and res.finish_reason == "tool_calls"
    assert res.tool_calls[0]["function"] == {"name": "grep", "arguments": '{"pattern":"a"}'}
    assert res.timings.context_tokens == 14 and seen[0].cached == 2


def test_bash_file_edits_are_redirected(make_agent):
    agent, _ = make_agent([
        reply(tool_calls=[call("bash", {"command": "sed -i '' 's/a/b/' f.py"}, "c1"),
                          call("bash", {"command": "python3 - <<'EOF'\nopen('f','w').write('x')\nEOF"}, "c2"),
                          call("bash", {"command": "echo ok"}, "c3")]),
        reply("done"),
    ], answers=["y", "y", "y"])
    agent.run_turn("go")
    results = [m["content"] for m in agent.conv.messages if m["role"] == "tool"]
    assert "Use edit_file" in results[0] and "Use edit_file" in results[1]
    assert results[2].startswith("ok")


def test_no_compaction_loop_right_after_compacting(make_agent):
    agent, client = make_agent([
        reply("first", ctx=5000),
        reply("- summary", ctx=5200),
        reply("continued", ctx=4500),   # still over soft limit after compaction
        reply("next", ctx=4600),
    ], soft_limit=4000, hard_limit=10000)
    agent.run_turn("one")
    agent.run_turn("two")
    agent.run_turn("three")  # still over soft limit, but barely grew: no second compaction
    assert agent.conv.compactions == 1
    assert "compacted" not in client.sent[3][-1]["content"]
    assert client.sent[3][-1]["content"] == "three"


def test_bash_guard_allows_non_python_scripts():
    from argus.tools.shell import looks_like_file_edit
    node = "ego-browser nodejs <<'EOF'\nconst fs = await import('node:fs');\nstream.write('x')\nEOF"
    assert not looks_like_file_edit(node)
    assert looks_like_file_edit("python3 -c \"open('a','w').write('x')\"")
    assert looks_like_file_edit("sed -i '' s/a/b/ f")


def test_empty_tool_args_normalized_to_object(make_agent):
    from argus.agent import _sanitize_tool_calls
    msg = {"role": "assistant", "tool_calls": [
        call("list_dir", "", "a"), call("glob", "   ", "b"), call("grep", '{"pattern":"x"}', "c")]}
    broken = _sanitize_tool_calls(msg)
    assert broken == set()  # empty is normalized, not "broken"
    assert msg["tool_calls"][0]["function"]["arguments"] == "{}"
    assert msg["tool_calls"][2]["function"]["arguments"] == '{"pattern":"x"}'


def test_sampling_params_are_sent(make_agent):
    agent, client = make_agent([reply("hi")])
    captured = {}
    orig = client.chat
    def chat(messages, tools, **kw):
        captured.update(kw)
        return orig(messages, tools, **kw)
    client.chat = chat
    agent.run_turn("go")
    s = captured["sampling"]
    assert s["dry_multiplier"] == 0.8 and s["repeat_penalty"] == 1.1
    assert s["dry_penalty_last_n"] >= 0  # server rejects a negative value
