"""Configuration, loaded from ~/.argus/config.toml with defaults below."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

HOME_DIR = Path.home() / ".argus"

EFFORT_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

# LLM backends Argus can talk to. "llama" is a local llama.cpp server (the
# default, fully local, with KV-cache persistence); "openai" is any
# OpenAI-compatible /v1/chat/completions server (OpenAI, Ollama, vLLM, LM Studio,
# OpenRouter, self-hosted); "anthropic" is the native Claude Messages API.
BACKENDS = ("llama", "openai", "anthropic")

# Environment variable -> Config field. Env overrides the config file; CLI flags
# (applied in __main__) override env. Values are coerced to the field's type.
ENV_PREFIX = "ARGUS_"
ENV_MAP = {
    "ARGUS_URL": "server_url",
    "ARGUS_PROFILE": "profile",
    "ARGUS_EFFORT": "reasoning_effort",
    "ARGUS_HOME": "home_dir",
    "ARGUS_KV_DIR": "kv_dir",
    "ARGUS_SOFT_LIMIT": "soft_limit",
    "ARGUS_HARD_LIMIT": "hard_limit",
    "ARGUS_BASH_TIMEOUT": "bash_timeout",
    "ARGUS_BACKEND": "backend",
    "ARGUS_MODEL": "model",
    "ARGUS_API_BASE": "api_base",
    "ARGUS_API_KEY": "api_key",
    "ARGUS_CONTEXT_WINDOW": "context_window",
}


@dataclass
class Config:
    # Which LLM backend to use (see BACKENDS). Default is a local llama-server,
    # so an existing install is unchanged and stays 100% local; the others are
    # opt-in and reach a remote/self-hosted API.
    backend: str = "llama"
    server_url: str = "http://localhost:8010"
    # Remote-backend settings (ignored by the llama backend, which reads its model
    # from the server and needs no key). api_base defaults per-backend when empty.
    # Prefer the ARGUS_API_KEY env var over putting a key in this file.
    api_base: str = ""
    api_key: str = ""
    model: str = ""
    # Remote context window (tokens) for the hard-limit auto-shrink; 0 = leave the
    # configured limits as-is. The llama backend reads this from the server.
    context_window: int = 0
    # Context budget (tokens). Past the soft limit the session is compacted
    # before the next turn; the hard limit is never sent to the server.
    soft_limit: int = 32_000
    hard_limit: int = 48_000
    tool_output_max_tokens: int = 8_000
    # Backstop for runaway generation. At ~17 tok/s this is still a couple of
    # minutes, so anti-repetition sampling below is the real defense.
    max_output_tokens: int = 4_096
    reasoning_effort: str = "low"
    temperature: float = 0.2
    # Anti-repetition sampling. Small models can fall into verbatim loops
    # (repeating a payload until the token limit); DRY breaks those hard.
    repeat_penalty: float = 1.1
    repeat_last_n: int = 320
    dry_multiplier: float = 0.8
    dry_base: float = 1.75
    dry_allowed_length: int = 2
    dry_penalty_last_n: int = 0  # 0 = scan the whole context
    # Role preset for the system prompt: "coding" or "pentest" (see profiles.py).
    profile: str = "coding"
    # Extra operator instructions appended to the system prompt (engagement scope,
    # target list, rules of engagement, preferred tooling, etc.).
    system_prompt_append: str = ""
    # Max consecutive model calls in one user turn before we stop the loop.
    max_steps: int = 40
    # Consecutive failed tool calls (bad args / unknown tool) before giving up.
    max_tool_errors: int = 3
    bash_timeout: int = 120
    # Tools that never prompt. Others ask y/n/always.
    auto_allow: list[str] = field(default_factory=lambda: [
        "read_file", "list_dir", "glob", "grep", "read_output", "load_skill",
        "track", "finding", "coverage",  # the agent's own bookkeeping
    ])
    home_dir: Path = HOME_DIR
    # Skill folders shared with other agents (e.g. installed by ego-browser).
    shared_skill_dirs: list[str] = field(default_factory=lambda: [
        "~/.agents/skills", "~/.claude/skills",
    ])
    # KV cache persistence: start llama-server with --slot-save-path pointing here.
    kv_cache: bool = True
    kv_dir: str = "~/.argus/kv"
    # Saved KV caches to keep on disk. Each is ~350 MB of model checkpoints
    # plus ~60 KB per token (a 30k-token session is ~2 GB).
    kv_keep: int = 3
    # Extra kwargs merged into the llama chat template (e.g. {"enable_thinking":
    # true} for Qwen). Ignored by the openai/anthropic backends.
    chat_template_kwargs: dict = field(default_factory=dict)
    # Action journal: a durable, structured log of every tool call, re-injected
    # verbatim at compaction so the lossy summary can't drop what was actually
    # done. Harness-side bookkeeping — costs no model tokens during a turn.
    journal: bool = True
    # Also distill the journal into persistent memory at each compaction, so the
    # operation record survives into later sessions.
    journal_memory_flush: bool = True
    # Reasoning effort for background workers (mechanical execution, so kept low by
    # default while the orchestrator can run higher). Needs llama-server --parallel 2
    # for workers to get their own warm slot.
    worker_effort: str = "low"
    # Step budget for one worker (0 = fall back to max_steps). A worker that hits it
    # doesn't die — it writes a structured handoff report so the orchestrator can
    # resume it (delegate continue_from=...). Keep it modest; resume is cheap.
    worker_max_steps: int = 0
    # When a worker finishes, hand its report back to the orchestrator automatically
    # (no operator prompt needed) so the engagement continues on its own. The REPL
    # wakes, injects the report, and runs a turn. Off = you ask /workers yourself.
    worker_autohandback: bool = True

    @property
    def skills_dirs(self) -> list[Path]:
        # Earlier dirs win (SkillLibrary processes them reversed), so project and
        # user skills override the ones bundled with the package (last).
        return [Path.cwd() / "skills", Path.cwd() / ".argus" / "skills", self.home_dir / "skills",
                *(Path(d).expanduser() for d in self.shared_skill_dirs),
                Path(__file__).resolve().parent / "skills"]

    @property
    def sessions_dir(self) -> Path:
        return self.home_dir / "sessions"

    @property
    def engagement_dir(self) -> Path:
        return self.home_dir / "engagement"

    @property
    def kv_path(self) -> Path:
        return Path(self.kv_dir).expanduser()

    @property
    def memory_dir(self) -> Path:
        return self.home_dir / "memory"

    @property
    def outputs_dir(self) -> Path:
        return Path.cwd() / ".argus" / "outputs"

    @property
    def journal_dir(self) -> Path:
        return self.home_dir / "journal"


def apply_env(cfg: Config, environ: dict) -> None:
    """Override config fields from ARGUS_* environment variables, coercing to the
    field's declared type."""
    types = {f.name: f.type for f in fields(Config)}
    for env_name, field_name in ENV_MAP.items():
        raw = environ.get(env_name)
        if raw is None or raw == "":
            continue
        if field_name == "home_dir":
            cfg.home_dir = Path(raw).expanduser()
        elif types.get(field_name) == "int":
            cfg_set_int(cfg, field_name, env_name, raw)
        else:
            setattr(cfg, field_name, raw)


def cfg_set_int(cfg: Config, field_name: str, env_name: str, raw: str) -> None:
    try:
        setattr(cfg, field_name, int(raw))
    except ValueError:
        raise ValueError(f"{env_name} must be an integer, got {raw!r}")


def load_config(path: Path | None = None) -> Config:
    path = path or HOME_DIR / "config.toml"
    cfg = Config()
    if path.exists():
        data = tomllib.loads(path.read_text())
        known = {f.name for f in fields(Config)}
        for key, value in data.items():
            if key in known:
                setattr(cfg, key, Path(value).expanduser() if key == "home_dir" else value)
    apply_env(cfg, os.environ)
    if cfg.reasoning_effort not in EFFORT_LEVELS:
        raise ValueError(f"reasoning_effort must be one of {EFFORT_LEVELS}")
    if cfg.backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    from argus.profiles import PROFILES
    if cfg.profile not in PROFILES:
        raise ValueError(f"profile must be one of {tuple(PROFILES)}")
    return cfg
