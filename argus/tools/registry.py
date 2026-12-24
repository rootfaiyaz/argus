"""Tool registry: schemas for the model, dispatch for the agent loop."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from argus.config import Config
    from argus.context import OutputStore
    from argus.memory import Memory
    from argus.skills import SkillLibrary


class ToolError(Exception):
    """Raised by a tool for an expected failure; the message goes to the model."""


@dataclass
class ToolContext:
    cfg: "Config"
    outputs: "OutputStore"
    skills: "SkillLibrary"
    memory: "Memory"
    engagement: "object | None" = None  # set per-session by the Agent
    journal: "object | None" = None     # set per-session by the Agent
    agent: "object | None" = None       # set by the Agent; lets delegate() spawn workers


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., str]
    read_only: bool = False

    def schema(self) -> dict:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.parameters}}


@dataclass
class ToolResult:
    text: str
    ok: bool


_REGISTRY: dict[str, Tool] = {}


def tool(name: str, description: str, properties: dict, required: list[str] | None = None,
         read_only: bool = False):
    """Register fn(ctx, **args) -> str as a tool."""
    def deco(fn):
        _REGISTRY[name] = Tool(name, description, {
            "type": "object", "properties": properties, "required": required or []}, fn, read_only)
        return fn
    return deco


def all_tools() -> dict[str, Tool]:
    # Import modules for their registration side effects.
    from argus.tools import (engagement_tools, fs, meta, search,  # noqa: F401
                             shell, worker_tools)
    return dict(_REGISTRY)


def parse_args(tool_: Tool, raw: str) -> dict[str, Any]:
    try:
        args = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as e:
        raise ToolError(f"arguments are not valid JSON ({e.msg} at pos {e.pos}). Raw: {raw[:200]}")
    if not isinstance(args, dict):
        raise ToolError("arguments must be a JSON object")
    props = tool_.parameters["properties"]
    missing = [k for k in tool_.parameters["required"] if k not in args]
    if missing:
        raise ToolError(f"missing required argument(s): {', '.join(missing)}")
    unknown = [k for k in args if k not in props]
    if unknown:
        raise ToolError(f"unknown argument(s): {', '.join(unknown)}. Allowed: {', '.join(props)}")
    return args


def dispatch(tools: dict[str, Tool], ctx: ToolContext, name: str, raw_args: str) -> ToolResult:
    t = tools.get(name)
    if t is None:
        return ToolResult(f"Error: unknown tool '{name}'. Available: {', '.join(tools)}", False)
    try:
        args = parse_args(t, raw_args)
        return ToolResult(t.fn(ctx, **args), True)
    except ToolError as e:
        return ToolResult(f"Error: {e}", False)
    except Exception as e:  # tool bug or OS error: report, don't crash the session
        return ToolResult(f"Error: {type(e).__name__}: {e}", False)
