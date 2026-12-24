import asyncio
import threading

from argus.client import ChatResult, StreamHandlers, Timings, accumulate
from conftest import call, reply


def _run(coro):
    return asyncio.run(coro)


def test_accumulate_stops_mid_stream_on_should_stop():
    def events():
        yield {"choices": [{"delta": {"content": "hel"}}]}
        yield {"choices": [{"delta": {"content": "lo"}}]}
        yield {"choices": [{"delta": {"content": " world"}}]}

    n = {"i": 0}

    def stop():
        n["i"] += 1
        return n["i"] > 1          # allow the first event, stop before the second

    res = accumulate(events(), StreamHandlers(), stop)
    assert res.finish_reason == "interrupted"
    assert res.content == "hel"    # only what streamed before the stop


def test_interrupted_result_repairs_history(make_agent):
    # A turn whose model call comes back finish_reason='interrupted' with a dangling
    # tool call must end the turn and leave valid history (the call gets answered).
    agent, _ = make_agent([
        ChatResult(content="partial…", tool_calls=[call("bash", {"command": "sleep 99"})],
                   finish_reason="interrupted",
                   timings=Timings(cache_n=90, prompt_n=5, predicted_n=5)),
    ])
    out = agent.run_turn("do a thing")
    assert out == ""
    last = agent.conv.messages[-1]
    assert last["role"] == "tool" and "Interrupted" in last["content"]


def test_tui_multiline_input_enter_sends_ctrl_j_newlines(make_agent):
    # Ctrl-J inserts a newline; Enter submits the whole (multiline) buffer.
    from argus.tui.app import ArgusApp, ChatInput
    from argus.tui.ui import TextualUI

    agent, _ = make_agent([reply("got it")])
    ui = TextualUI()
    agent.ui = ui

    async def scenario():
        app = ArgusApp(agent, ui, {})
        async with app.run_test() as pilot:
            inp = app.query_one("#input", ChatInput)
            inp.focus()
            inp.insert("line one")
            await pilot.press("ctrl+j")          # newline, NOT submit
            inp.insert("line two")
            assert "\n" in inp.text and app._turn_running is False
            await pilot.press("enter")           # submit the whole buffer
            for _ in range(80):
                if not app._turn_running and agent.conv.messages[-1]["role"] == "assistant":
                    break
                await pilot.pause(0.05)
            assert inp.text == ""                # cleared on submit

    _run(scenario())
    user_msgs = [m for m in agent.conv.messages if m["role"] == "user"]
    assert user_msgs and user_msgs[-1]["content"] == "line one\nline two"


def test_worker_screen_opens_shows_transcript_and_steers(make_agent):
    # Expand a worker: the screen shows its transcript and typed lines steer it (tell).
    from argus.tui.app import ArgusApp, ChatInput, WorkerScreen
    from argus.tui.ui import TextualUI
    from argus.worker import Worker

    agent, _ = make_agent([reply("x")])
    w = Worker(agent, "scan the box")
    w.conv.add({"role": "user", "content": "scan the box"}, 1)
    w.conv.add({"role": "assistant", "content": "starting the scan"}, 1)
    w.state = "running"
    agent.workers[w.id] = w
    ui = TextualUI()
    agent.ui = ui

    async def scenario():
        app = ArgusApp(agent, ui, {})
        async with app.run_test() as pilot:
            app._open_worker(w.id)
            await pilot.pause(0.1)
            assert isinstance(app.screen, WorkerScreen)
            steer = app.screen.query_one("#wsteer", ChatInput)
            steer.focus()
            steer.insert("focus on port 445")
            await pilot.press("enter")
            await pilot.pause(0.1)
            # the steering message reached the worker's inbox
            w._drain_inbox()
            assert any("focus on port 445" in (m.get("content") or "")
                       for m in w.conv.messages)
            await pilot.press("escape")          # collapse back
            await pilot.pause(0.1)
            assert not isinstance(app.screen, WorkerScreen)

    _run(scenario())


def test_tui_report_command_writes_file(make_agent, workdir):
    from argus.tui.app import ArgusApp
    from argus.tui.ui import TextualUI

    agent, _ = make_agent([reply("x")])
    agent.engagement.track("GET /admin as low-priv", "todo")
    ui = TextualUI()
    agent.ui = ui

    async def scenario():
        app = ArgusApp(agent, ui, {})
        async with app.run_test() as pilot:
            app._handle_command("/report rep.md")
            await pilot.pause(0.05)

    _run(scenario())
    out = workdir / "rep.md"
    assert out.exists() and "GET /admin" in out.read_text()


def test_tui_esc_interrupts_a_running_turn(make_agent):
    # Esc sets the interrupt flag; the in-flight (blocked) model call sees it via
    # should_stop and returns, the loop repairs + ends, and the turn finishes.
    from argus.tui.app import ArgusApp
    from argus.tui.ui import TextualUI

    class SlowClient:
        def chat(self, messages, tools, *, should_stop=None, **kw):
            while not (should_stop and should_stop()):
                threading.Event().wait(0.02)
            return ChatResult(content="partial", finish_reason="interrupted",
                              timings=Timings(cache_n=90, prompt_n=5, predicted_n=5))

        def count_tokens(self, t):
            return len(t) // 4 + 1

    agent, _ = make_agent([reply("x")])
    agent.client = SlowClient()
    ui = TextualUI()
    agent.ui = ui

    async def scenario():
        app = ArgusApp(agent, ui, {})
        async with app.run_test() as pilot:
            app._start_turn("spin forever")
            await pilot.pause(0.2)
            assert app._turn_running          # genuinely blocked in the model call
            app.action_interrupt()            # <- esc
            for _ in range(100):
                if not app._turn_running:
                    break
                await pilot.pause(0.05)
            assert not app._turn_running       # interrupt unblocked the turn

    _run(scenario())
    assert agent.interrupt.is_set()


def test_tui_runs_a_turn_and_renders(make_agent):
    # A full turn through the TUI: input -> thread worker -> streamed UI events ->
    # drained + rendered into the RichLog (exercises Markdown-into-RichLog, the place
    # a theme mismatch would blow up).
    from argus.tui.app import ArgusApp
    from argus.tui.ui import TextualUI

    agent, _ = make_agent([reply("**hello** from argus")])
    ui = TextualUI()
    agent.ui = ui

    async def scenario():
        app = ArgusApp(agent, ui, {"model": "test", "cwd": "~/x"})
        async with app.run_test() as pilot:
            app._start_turn("hi there")
            for _ in range(80):
                if not app._turn_running:
                    break
                await pilot.pause(0.1)
            assert not app._turn_running
            assert ui.q.empty()               # every event was drained
            assert app.query_one("#log") is not None

    _run(scenario())
    last = agent.conv.messages[-1]
    assert last["role"] == "assistant" and "hello" in last["content"]


def test_tui_renders_tool_calls(make_agent, workdir):
    # A turn with a tool call must render tool_start/tool_done without crashing.
    from argus.tui.app import ArgusApp
    from argus.tui.ui import TextualUI

    (workdir / "n.txt").write_text("ok\n")
    agent, _ = make_agent([
        reply(tool_calls=[call("read_file", {"path": "n.txt"})]),
        reply("done reading"),
    ])
    ui = TextualUI()
    agent.ui = ui

    async def scenario():
        app = ArgusApp(agent, ui, {})
        async with app.run_test() as pilot:
            app._start_turn("read n.txt")
            for _ in range(80):
                if not app._turn_running:
                    break
                await pilot.pause(0.1)
            assert not app._turn_running

    _run(scenario())
    # the tool actually ran and the final answer landed
    assert any(m["role"] == "tool" for m in agent.conv.messages)
    assert "done reading" in agent.conv.messages[-1]["content"]
