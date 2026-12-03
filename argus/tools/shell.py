"""Shell tool: blocking commands plus background tasks for long-running scans."""

from __future__ import annotations

import atexit
import os
import re
import signal
import subprocess
import threading

from argus.tools.registry import ToolContext, ToolError, tool

# Edits done through the shell bypass the edit_file/write_file review, and this
# model reaches for python/sed heredocs by habit, so steer it back.
FILE_EDIT_PATTERNS = re.compile(
    r"\bsed\s+(-[a-zA-Z]*\s+)*-i|\bperl\s+-[a-zA-Z]*i|\bcat\s*>|\btee\b")
# Python write calls only count when the command runs Python; other scripts
# (e.g. browser automation in Node) legitimately write output files.
PYTHON_WRITE_PATTERNS = re.compile(
    r"\.write_text\(|\.write\(|open\([^)]*['\"][wa]\+?['\"]")

# Scans like nmap/ffuf/nuclei run minutes, far past a blocking call. A reader
# thread drains the pipe so the child can never block on a full buffer, and
# each task keeps a bounded tail of output so a chatty scan can't grow memory.
OUTPUT_CAP_CHARS = 200_000
MAX_TASKS = 25


class BackgroundTask:
    """A detached shell command with a thread draining its output."""

    def __init__(self, task_id: str, proc: subprocess.Popen):
        self.id = task_id
        self.proc = proc
        self.lock = threading.Lock()
        self.lines: list[str] = []
        self.chars = 0
        self.total_lines = 0     # lines ever appended
        self.dropped = 0         # lines evicted from the front of the buffer
        self.read = 0            # lines already returned to the model
        self.done = False
        self.killed = False
        threading.Thread(target=self._drain, daemon=True).start()

    def _drain(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            with self.lock:
                self.lines.append(line)
                self.chars += len(line)
                self.total_lines += 1
                while self.chars > OUTPUT_CAP_CHARS and len(self.lines) > 1:
                    self.chars -= len(self.lines[0])
                    self.dropped += 1
                    self.lines.pop(0)
        self.proc.wait()
        with self.lock:
            self.done = True

    def new_output(self) -> list[str]:
        """Lines appended since the last call (the model polls sequentially)."""
        with self.lock:
            self.read = max(self.read, self.dropped)
            new = self.lines[self.read - self.dropped:]
            self.read = self.total_lines
            return new

    def status(self) -> str:
        if self.killed:
            return "[killed]"
        if self.done:
            return f"[done, exit code {self.proc.returncode}]"
        return "[running]"


_TASKS: dict[str, BackgroundTask] = {}
_TASK_SEQ = 0


def _new_task_id() -> str:
    global _TASK_SEQ
    _TASK_SEQ += 1
    return f"bg-{_TASK_SEQ}"


def _prune_tasks() -> None:
    """Bound the registry: evict the oldest finished tasks."""
    finished = [t for t in _TASKS.values() if t.done or t.killed]
    while len(_TASKS) > MAX_TASKS and finished:
        _TASKS.pop(finished.pop(0).id, None)


def _kill_all_tasks() -> None:
    """Best-effort cleanup at exit: nothing the model started outlives the REPL."""
    for t in list(_TASKS.values()):
        if not (t.done or t.killed):
            _kill(t.proc)


atexit.register(_kill_all_tasks)


def _spawn_background(ctx: ToolContext, command: str) -> str:
    proc = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace",
                            stdin=subprocess.DEVNULL, start_new_session=True,
                            env={**os.environ, "PAGER": "cat", "GIT_PAGER": "cat"})
    tid = _new_task_id()
    _TASKS[tid] = BackgroundTask(tid, proc)
    _prune_tasks()
    return (f"Background task {tid} started (pid {proc.pid}). Keep working; poll its "
            f"output with bash_output(id=\"{tid}\"). Stop it with "
            f"bash_output(id=\"{tid}\", kill=true).")


def looks_like_file_edit(command: str) -> bool:
    if FILE_EDIT_PATTERNS.search(command):
        return True
    return bool(re.search(r"\bpython[0-9.]*\b", command)) and bool(PYTHON_WRITE_PATTERNS.search(command))


def _kill(proc: subprocess.Popen) -> None:
    """Terminate the command's whole process group (own session), then force-kill."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def _format(stdout: str, stderr: str, returncode: int) -> str:
    parts = []
    if stdout.strip():
        parts.append(stdout.rstrip())
    if stderr.strip():
        parts.append("[stderr]\n" + stderr.rstrip())
    parts.append(f"[exit code {returncode}]")
    return "\n".join(parts)


@tool("bash",
      "Run a shell command in the working directory (zsh/bash, non-interactive). "
      "Returns stdout, stderr and exit code. Avoid commands that wait for input. "
      "For a long-running command (nmap, ffuf, nuclei, hashcat) set background=true: "
      "it returns a task id immediately and you poll results with bash_output.",
      {"command": {"type": "string"},
       "timeout": {"type": "integer", "description": "seconds, default from config"},
       "background": {"type": "boolean",
                      "description": "run detached (no timeout) and return a task id "
                                     "to poll with bash_output; stop it with kill=true"}},
      ["command"])
def bash(ctx: ToolContext, command: str, timeout: int | None = None,
         background: bool = False) -> str:
    if looks_like_file_edit(command):
        raise ToolError("this command looks like it edits files. Use edit_file for existing files "
                        "or write_file for new ones, then use bash only to run/test.")
    if background:
        return _spawn_background(ctx, command)
    timeout = timeout or ctx.cfg.bash_timeout
    # start_new_session so the child is a group leader we can kill as a unit, and
    # so a Ctrl-C in the REPL interrupts Python here rather than the child — we
    # then kill the child explicitly, which is clean and predictable.
    proc = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, stdin=subprocess.DEVNULL, start_new_session=True,
                            env={**os.environ, "PAGER": "cat", "GIT_PAGER": "cat"})
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill(proc)
        stdout, stderr = proc.communicate()
        return _format(stdout, f"{stderr}\n[killed: exceeded {timeout}s timeout]", -1)
    except KeyboardInterrupt:
        _kill(proc)
        raise
    return _format(stdout, stderr, proc.returncode)


@tool("bash_output",
      "Read the new output of a background task started with bash(background=true). Returns the "
      "task status and everything it printed since your last call. While the status is "
      "[running] you can do other work and call again later; pass kill=true to stop the task.",
      {"id": {"type": "string", "description": "task id, e.g. bg-1"},
       "kill": {"type": "boolean", "description": "stop the task"}},
      ["id"], read_only=True)
def bash_output(ctx: ToolContext, id: str, kill: bool = False) -> str:
    t = _TASKS.get(id.strip())
    if t is None:
        raise ToolError(f"no background task '{id.strip()}'. Known: {', '.join(_TASKS) or 'none'}")
    if kill and not (t.done or t.killed):
        t.killed = True
        _kill(t.proc)
    new = t.new_output()
    out = "".join(new).rstrip()
    parts = [t.status()]
    if t.dropped and not out:
        parts.append(f"(buffer holds the last {len(t.lines)} of {t.total_lines} lines)")
    if out:
        parts.append(out)
    elif not (t.done or t.killed):
        parts.append("(no new output yet — keep working and call again later)")
    return "\n".join(parts)
