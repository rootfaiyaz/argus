from argus.journal import Journal

from conftest import call, reply


def _j(tmp_path):
    return Journal(tmp_path / "j.json")


def test_record_appends_and_persists(tmp_path):
    j = _j(tmp_path)
    j.record("bash", '{"command":"nmap -p- 10.0.0.5"}', True, "22/tcp open ssh\n80/tcp open http")
    j.record("http_request", '{"url":"/admin"}', False, "403 Forbidden")
    assert len(j.entries) == 2
    assert j.entries[0]["tool"] == "bash" and j.entries[0]["ok"] is True
    # reload from disk
    j2 = Journal(tmp_path / "j.json")
    assert j2.entries == j.entries


def test_clips_long_args_and_results(tmp_path):
    j = _j(tmp_path)
    e = j.record("bash", "x" * 999, True, "y" * 999)
    assert len(e["args"]) <= 200 and e["args"].endswith("…")
    assert len(e["result"]) <= 240 and e["result"].endswith("…")


def test_render_digest_format_and_omission(tmp_path):
    j = _j(tmp_path)
    for i in range(45):
        j.record("grep", f'{{"pattern":"p{i}"}}', i % 2 == 0, f"hit {i}")
    d = j.render_digest(limit=40)
    assert d.startswith("[Action journal")
    assert "… 5 earlier action(s) omitted" in d
    assert "✓ grep" in d and "✗ grep" in d
    assert d.count("\n") == 41  # header + omission line + 40 entries - 0... (header,omit,40 lines)


def test_empty_digest_is_blank(tmp_path):
    assert _j(tmp_path).render_digest() == ""
    assert _j(tmp_path).is_empty


# -- integration with the agent loop + compaction ----------------------------

def test_journal_captures_each_tool_call(make_agent, workdir):
    (workdir / "a.txt").write_text("hi\n")
    agent, _ = make_agent([
        reply(tool_calls=[call("read_file", {"path": "a.txt"})]),
        reply("done"),
    ])
    agent.run_turn("read it")
    assert len(agent.journal.entries) == 1
    assert agent.journal.entries[0]["tool"] == "read_file"
    assert agent.journal.entries[0]["ok"] is True


def test_journal_disabled_records_nothing(make_agent, workdir):
    (workdir / "a.txt").write_text("hi\n")
    agent, _ = make_agent([
        reply(tool_calls=[call("read_file", {"path": "a.txt"})]),
        reply("done"),
    ], journal=False)
    agent.run_turn("read it")
    assert agent.journal.is_empty


def test_compaction_reinjects_journal_and_flushes_memory(make_agent, workdir):
    (workdir / "a.txt").write_text("secret-loot\n")
    # r1 runs a tool (-> journal entry) and reports ctx over the soft limit, so the
    # same turn compacts: r2 is the summary, r3 the post-compaction answer.
    agent, client = make_agent([
        reply(tool_calls=[call("read_file", {"path": "a.txt"})], ctx=5000),
        reply("- summary of work", ctx=5200),
        reply("continued", ctx=800),
    ], soft_limit=4000, hard_limit=10000)
    agent.run_turn("task one")

    after = client.sent[2]  # the request after compaction
    # Rebuilt context is still just system + one summary message (prefix stays cached)...
    assert len(after) == 2
    # ...but that message now carries the journal digest verbatim, not only the summary.
    merged = after[1]["content"]
    assert "summary of work" in merged
    assert "Action journal" in merged and "read_file" in merged
    assert agent.conv.compactions == 1
    # journal was distilled into persistent memory for cross-session recall
    assert "operation log" in agent.memory.index().lower()
