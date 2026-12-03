"""Background task behavior of the bash tool: spawn, poll, kill, eviction."""

from __future__ import annotations

import json
import subprocess
import time

import pytest

from argus.config import Config
from argus.context import OutputStore
from argus.memory import Memory
from argus.skills import SkillLibrary
from argus.tools.registry import ToolContext, ToolError, dispatch, all_tools
from argus.tools import shell
from argus.tools.shell import bash, bash_output


@pytest.fixture
def ctx(tmp_path) -> ToolContext:
    cfg = Config(home_dir=tmp_path / "home", bash_timeout=10)
    return ToolContext(cfg, OutputStore(tmp_path / "out"), SkillLibrary([]),
                       Memory(tmp_path / "home" / "memory"))


@pytest.fixture(autouse=True)
def clean_tasks():
    shell._TASKS.clear()
    shell._TASK_SEQ = 0  # deterministic task ids regardless of test order
    yield
    for t in list(shell._TASKS.values()):
        if not (t.done or t.killed):
            t.killed = True
            shell._kill(t.proc)
    shell._TASKS.clear()


def wait_done(t: shell.BackgroundTask, timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline and not t.done:
        time.sleep(0.02)
    assert t.done, "task did not finish in time"


# -- blocking behavior (unchanged) -------------------------------------------

def test_blocking_still_reports_exit_code(ctx):
    out = bash(ctx, "echo hi")
    assert "hi" in out and "[exit code 0]" in out


# -- spawn + poll -------------------------------------------------------------

def test_background_returns_task_id_immediately(ctx):
    out = bash(ctx, "echo slow-start", background=True)
    assert "Background task bg-1 started" in out
    assert "bash_output" in out


def test_background_poll_reports_done_with_output(ctx):
    bash(ctx, "echo part-one; sleep 0.3; echo part-two", background=True)
    first = bash_output(ctx, "bg-1")
    assert "[running]" in first or "[done" in first
    wait_done(shell._TASKS["bg-1"])
    final = bash_output(ctx, "bg-1")
    assert "[done, exit code 0]" in final
    assert "part-one" in final and "part-two" in final


def test_background_poll_is_incremental(ctx):
    bash(ctx, "echo alpha; sleep 0.3; echo beta", background=True)
    time.sleep(0.4)
    wait_done(shell._TASKS["bg-1"])
    whole = bash_output(ctx, "bg-1")
    assert "alpha" in whole and "beta" in whole
    again = bash_output(ctx, "bg-1")
    assert "alpha" not in again and "beta" not in again  # already returned


def test_background_survives_while_repl_works(ctx):
    # The point of the feature: the poll returns immediately so the loop can
    # keep calling tools while the scan runs.
    bash(ctx, "sleep 1; echo finished", background=True)
    t0 = time.time()
    out = bash_output(ctx, "bg-1")
    assert time.time() - t0 < 0.5, "bash_output must not block on a running task"
    assert "[running]" in out
    wait_done(shell._TASKS["bg-1"])
    assert "finished" in bash_output(ctx, "bg-1")


# -- kill ---------------------------------------------------------------------

def test_background_kill_stops_task(ctx):
    bash(ctx, "sleep 30; echo never", background=True)
    out = bash_output(ctx, "bg-1", kill=True)
    assert "[killed]" in out
    wait_done(shell._TASKS["bg-1"])
    assert "never" not in bash_output(ctx, "bg-1")


# -- guardrails ----------------------------------------------------------------

def test_background_still_blocks_file_edits(ctx):
    with pytest.raises(ToolError, match="edit_file"):
        bash(ctx, "sed -i '' 's/a/b/' file.txt", background=True)


def test_unknown_task_id_is_a_tool_error(ctx):
    with pytest.raises(ToolError, match="no background task"):
        bash_output(ctx, "bg-404")


def test_output_buffer_is_bounded():
    proc = subprocess.Popen("python3 -c \"print('x' * 500)\"", shell=True,
                            stdout=subprocess.PIPE, text=True, start_new_session=True)
    t = shell.BackgroundTask("bg-cap", proc)
    wait_done(t)
    t.new_output()
    assert t.chars <= shell.OUTPUT_CAP_CHARS + 600  # one over-long line is kept whole
    assert proc.returncode == 0


# -- registry + schema -----------------------------------------------------------

def test_task_registry_evicts_finished_tasks(ctx):
    for _ in range(shell.MAX_TASKS + 3):
        bash(ctx, "true", background=True)
        wait_done(shell._TASKS[f"bg-{shell._TASK_SEQ}"])
        shell._prune_tasks()
    assert len(shell._TASKS) <= shell.MAX_TASKS


def test_background_tools_are_registered():
    tools = all_tools()
    names = {tc["function"]["name"] for tc in [t.schema() for t in tools.values()]}
    assert {"bash", "bash_output"} <= names


def test_bash_output_is_read_only_no_permission_prompt():
    tools = all_tools()
    assert tools["bash_output"].read_only is True
    assert tools["bash"].read_only is False


def test_dispatch_parses_kill_flag(ctx):
    bash(ctx, "sleep 30", background=True)
    raw = json.dumps({"id": "bg-1", "kill": True})
    out = dispatch(all_tools(), ctx, "bash_output", raw)
    assert out.ok and "[killed]" in out.text
