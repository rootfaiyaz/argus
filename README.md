```
  ▟█▙ ◉ ▟█▙   A R G U S  · the hundred-eyed watchman
  ◉ █████ ◉   designed by Faiyaz Ahmad
  ▜█▛ ◉ ▜█▛   youtube.com/c/BePracticalTech
```

# Argus 👁

**A fully local, private coding & pentest agent, built on llama.cpp.**

> ⚡ **Argus now supports Qwen4 and other LLM providers** — run any local model via llama.cpp, or
> connect OpenAI, Claude, Ollama, vLLM, LM Studio, OpenRouter or any self-hosted server. See
> [Backends](#backends).

![Argus terminal UI — banner, colorized recon output, findings, and the context/effort status bar](docs/screenshot.png)

Designed by **Faiyaz Ahmad** — [youtube.com/c/BePracticalTech](https://youtube.com/c/BePracticalTech)

> 🧩 **Open source & early.** Argus is open for anyone to use, fork, and contribute to — issues
> and pull requests are welcome. It's actively evolving, so expect rough edges and frequent
> improvements. See [Contributing](#contributing).

---

Argus — the hundred-eyed watchman — is a terminal agent that runs **entirely on your
machine** by default. No API keys, no cloud, no telemetry: your code, your targets, and every
token of every conversation stay on the box. It's **designed to run on smaller machines with a
small context window**, yet tuned to work with **high precision** — the whole harness exists to
get a genuinely capable coding and security-testing agent out of a compact local model and a
context budget most harnesses would consider too small.

Argus works with **any model** — run **local models** through llama.cpp (**Qwen4** or any other
GGUF), or, when you want to, connect **other LLM providers** such as **OpenAI**, **Anthropic
(Claude)**, **Ollama**, **vLLM**, **LM Studio**, **OpenRouter**, or any OpenAI-compatible /
self-hosted server. Running fully local stays the default, so remote providers are strictly
opt-in. See **[Backends](#backends)** for how to integrate each one.

## Why Argus

- **100% local, 100% private by default.** Out of the box everything runs against a local
  `llama-server`. Nothing leaves your machine — ideal for proprietary code and for authorized
  pentest engagements where sending target data to a third-party API is a non-starter. Remote
  backends (OpenAI-compatible APIs, native Claude) are available but strictly opt-in — see
  [Backends](#backends).
- **Runs on smaller machines.** Argus targets a compact, quantized model and a modest context
  window, so it's meant to run on everyday hardware rather than requiring a big GPU rig. Use a
  smaller or larger quant to fit whatever memory you have.
- **Small context, high precision.** Because the context budget is deliberately small, Argus
  spends it carefully — frozen prompt prefix, early compaction while the cache is warm, capped and
  pageable tool output, and a durable out-of-context tracker — so answers stay accurate and
  focused instead of drifting as context fills.
- **Designed around small local models, not bolted on.** Most agents assume a frontier model
  behind a cloud API. Argus is built for the *opposite* case: a small quantized model where
  prompt processing is the bottleneck. Every design choice — append-only history, a frozen
  system prompt, KV-cache save/restore — exists to keep the prompt cache warm so the model
  responds in seconds instead of minutes. (Larger local models and remote providers work too —
  see [Backends](#backends).)
- **One model, two jobs.** A **coding** profile for everyday software work and a **pentest**
  profile for authorized security engagements, both from the same local model.

## What we built

- **A custom harness** around Inkling-2-Mini tuned to its measured timing: a cold ~32k-token
  prompt takes minutes to read, but a turn that only appends new tokens takes seconds. Argus is
  engineered so you almost always hit the fast path.
- **Prompt-cache-first design.** History is append-only and the system prompt is frozen for a
  session, so the cached prefix stays byte-identical. `reasoning_content` is replayed verbatim.
- **Persistent sessions + KV cache.** Sessions survive restarts; the server's KV cache is saved
  and restored so resuming is instant instead of re-reading history. Support is auto-detected
  from the first save (a bad restore would wipe the cache, so Argus never probes).
- **Tool calling, skills, and memory.** File read/edit/search, shell, a progressive-disclosure
  skill system (only names + descriptions sit in the prompt; `load_skill` loads the body), and
  cross-session memory.
- **Web/browser access via skills — not hardcoded.** Argus reaches the web through installed
  skills such as **ego-browser**: it loads the skill and writes its own browser-automation
  scripts, so it behaves like a real agent driving a browser rather than a fixed scraper.
- **Robustness for small models.** Anti-repetition sampling (DRY + repeat penalty) stops the
  model looping on a payload, and truncated tool-calls are repaired so a cut-off call can't
  wedge the session.
- **A real TUI.** Casual voice, colorized output (URLs, IPs/ports, paths, result codes),
  collapsible line-by-line thinking (Ctrl-O to expand), a live context gauge and prompt-read
  progress bar.
- **Pentest coverage tracking.** A per-session engagement store (`track` / `finding` /
  `coverage`) that **survives context compaction**, a self-review gate that won't let the agent
  quit after the first finding, and `/findings` / `/report` to export a severity-sorted report.
- **Packaging.** `install.sh`, an `argus-serve` helper that launches the model with tuned
  flags, and a proper Python package.

## Architecture

Everything in the diagram runs **on your machine** — the only process Argus talks to is a local
`llama-server`. The agent loop drives the model through `LlamaClient` (streaming, prompt-cache
aware), dispatches tool calls through a permission gate, reaches the web only through skills like
ego-browser, and keeps its durable state (sessions, KV cache, engagement tracker, memory) under
`~/.argus` so work survives restarts and context compaction.

```mermaid
flowchart TB
    subgraph machine["🖥️  Your machine — 100% local · nothing leaves the box"]
        direction TB

        subgraph ui["Terminal UI · rich + prompt_toolkit"]
            IN["⌨️ You<br/>prompts · /commands · Ctrl-O"]
            OUT["🪶 Rendered output<br/>banner · colorized tools · collapsible thinking · findings · status bar"]
        end

        subgraph core["Argus agent core"]
            LOOP["Agent loop<br/>(agent.py)"]
            PROF["Profile<br/>coding · pentest"]
            CONV["Conversation<br/>append-only history + compaction"]
            PERM["Permissions<br/>y · a · n"]
        end

        subgraph tools["Tools"]
            FS["fs<br/>read · edit · write · list · glob · grep"]
            SH["bash"]
            SK["load_skill"]
            ENG["engagement<br/>track · finding · coverage"]
            MEM["remember"]
        end

        subgraph skills["Skills · progressive disclosure"]
            BUND["bundled<br/>commit · web-recon · access-control"]
            EXT["external<br/>ego-browser"]
        end

        BROWSER["ego-browser<br/>browser automation"]
        TARGET[("local files ·<br/>target web apps")]

        subgraph model["Model backend"]
            CLIENT["LlamaClient<br/>httpx SSE · cache_prompt · slot save/restore"]
            SERVER["llama-server (llama.cpp)"]
            GGUF{{"Inkling-2-Mini<br/>GGUF"}}
        end

        subgraph store["Persistent state · ~/.argus"]
            SESS[("sessions")]
            KV[("kv cache")]
            ENGST[("engagement")]
            MEMST[("memory")]
        end
    end

    IN --> LOOP
    LOOP --> OUT
    LOOP --> PROF
    LOOP --> CONV
    LOOP -->|tool calls| PERM
    PERM --> tools
    LOOP <-->|streamed reply| CLIENT
    CLIENT <--> SERVER
    SERVER <--> GGUF

    SK --> skills
    SH -->|runs| BROWSER
    EXT -.drives.-> BROWSER
    BROWSER --> TARGET
    FS --> TARGET

    CONV -.save/restore.-> SESS
    CLIENT -.save/restore.-> KV
    ENG --> ENGST
    MEM --> MEMST
    ENGST -.re-injected on compaction.-> CONV

    classDef core fill:#ede9fe,stroke:#c084fc,color:#1e1b2e;
    classDef tool fill:#cffafe,stroke:#22d3ee,color:#06323a;
    classDef data fill:#ccfbf1,stroke:#5eead4,color:#10322e;
    classDef ext fill:#fef3c7,stroke:#fcd34d,color:#3a2e05;
    classDef mdl fill:#c084fc,stroke:#7c5aa6,color:#1b1030;

    class LOOP,PROF,CONV,PERM core;
    class FS,SH,SK,ENG,MEM tool;
    class SESS,KV,ENGST,MEMST,TARGET data;
    class BUND,EXT,BROWSER ext;
    class CLIENT,SERVER,GGUF mdl;
```

## The model

| | |
|---|---|
| **Model** | `Inkling-2-Mini` (GGUF, e.g. `Inkling-2-Mini-UD-IQ3_XXS.gguf`) by default |
| **Runtime** | [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` (OpenAI-compatible API) |
| **Context** | served at 100k; Argus compacts at 32k and hard-stops at 48k |
| **Quantization** | `IQ3_XXS` weights + `q8_0` KV cache (flash-attention enabled); pick a smaller or larger quant to match your memory |
| **Other models** | any GGUF via llama.cpp (e.g. **Qwen4**), or remote providers — OpenAI, Claude, Ollama, vLLM, LM Studio, OpenRouter, self-hosted — see [Backends](#backends) |

## Requirements

**To run Argus itself:**

- **Python ≥ 3.11** (the installer prefers 3.11–3.13; it'll use `uv`, else `pipx`, else a venv)
- Python dependencies (installed automatically):
  - `httpx` ≥ 0.27 — HTTP/SSE client for the model server
  - `rich` ≥ 13.7 — the terminal UI
  - `prompt_toolkit` ≥ 3.0 — input, key bindings, completion
- Recommended installer tool: **[`uv`](https://docs.astral.sh/uv/)** (or `pipx`) — optional but
  the smoothest path

**To run the model (separate from Argus):**

- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** with `llama-server` on your `PATH`
  (any platform it builds on; e.g. via your package manager)
- The **`Inkling-2-Mini` GGUF model file** — not bundled; download it yourself from
  **[`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)** on
  Hugging Face (see [Download the model](#download-the-model) below)
- Enough memory to hold the model + KV cache. The default `IQ3_XXS` quant is sized for smaller
  machines; if memory is tight, lower the context (`ARGUS_CTX`) and/or pick a smaller quant —
  bigger quants are there too if you have room.
- A GPU is recommended for speed (`-ngl 99` offloads the layers), but CPU-only also works
  (slower).

**For web/browser testing (pentest & web recon):**

- **[ego-browser](https://lite.ego.app/)** (the *ego lite* browser) installed on the machine, so
  the `ego-browser` command is on your `PATH`. Argus discovers the bundled **ego-browser skill**
  and drives the browser for SPA/JS recon, auth flows, and browser-driven web testing. Without it,
  web work falls back to `curl` and misses browser-only surface. See
  [Install ego-browser](#install-ego-browser) below.

**Platform:** cross-platform — it should run anywhere llama.cpp and Python ≥ 3.11 do.

## Install

From a checkout of this repo:

```sh
./install.sh
```

This installs the `argus` command (via `uv tool`, else `pipx`, else a venv), links an
`argus-serve` helper, and creates `~/.argus` with a default `config.toml`. Re-run it to upgrade.
It does **not** install llama.cpp. By default it doesn't download the model either, but you can
opt in:

```sh
./install.sh --with-model      # also download the model GGUF (several GB)
```

This fetches the default quant to `~/models` (via `hf`/`huggingface-cli` if present, else `curl`,
and skips it if already there). Pick another quant with `--with-model=Inkling-2-Mini-UD-IQ4_XS`,
or set `ARGUS_MODEL_DIR` / `ARGUS_MODEL_REPO` / `ARGUS_MODEL_QUANT`. See
[Download the model](#download-the-model) for the manual route.

Other ways:

```sh
uv tool install .                                            # from a checkout
uv build && pipx install dist/argus-0.1.0-py3-none-any.whl   # from a built wheel
```

To move Argus to another machine, copy the repo (or the built `dist/*.whl`) and run
`./install.sh` there. The bundled skills (`commit`, `web-recon`, `access-control-testing`) ship inside the package, so they
work from any directory.

### Download the model

The installer can fetch it for you with `./install.sh --with-model` (above). To do it manually,
grab the GGUF from Unsloth's
[`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) repo on
Hugging Face. The default quant is **`Inkling-2-Mini-UD-IQ3_XXS.gguf`** (compact — sized for
smaller machines, at 100k context) —
[**file page**](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/main/Inkling-2-Mini-UD-IQ3_XXS.gguf);
the repo also has smaller (`UD-IQ2_XXS`, `UD-IQ1_*`) and larger (`UD-Q4_K_M`, …) quants if you
have less or more memory.

With the Hugging Face CLI (`pip install -U huggingface_hub`):

```sh
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-IQ3_XXS.gguf --local-dir ~/models
# older huggingface_hub: huggingface-cli download unsloth/Inkling-2-Mini-GGUF \
#   Inkling-2-Mini-UD-IQ3_XXS.gguf --local-dir ~/models
```

Or with plain `curl` (no extra tools):

```sh
mkdir -p ~/models && curl -L \
  https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-IQ3_XXS.gguf \
  -o ~/models/Inkling-2-Mini-UD-IQ3_XXS.gguf
```

### Install ego-browser

Web/browser testing goes through **ego-browser** (the *ego lite* browser). Install it so the
`ego-browser` command is available on your `PATH`:

1. Download and install **ego lite** from **<https://lite.ego.app/>**.
2. Open the app and complete first-run onboarding (this registers the `ego-browser` command,
   usually under `~/.local/bin`).
3. Confirm it's ready:

   ```sh
   command -v ego-browser        # should print a path
   ego-browser skill             # prints the browser usage guide
   ```

Argus ships the **ego-browser skill** inside the package, so once the `ego-browser` command
exists, Argus loads the skill and writes its own browser-automation scripts on demand — nothing is
hardcoded. If `ego-browser` isn't installed, Argus still runs; it just can't do browser-driven web
testing and falls back to `curl`.

### Start the model server

```sh
argus-serve ~/models/Inkling-2-Mini-UD-IQ3_XXS.gguf
```

Equivalent to:

```sh
llama-server -m <model.gguf> -c 100000 -np 1 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
  -b 2048 -ub 256 -n 8192 --jinja --port 8010 \
  --slot-save-path ~/.argus/kv --ctx-checkpoints 4
```

`--slot-save-path` makes resuming instant; `--ctx-checkpoints 4` keeps each saved cache small.
The helper honors `ARGUS_PORT`, `ARGUS_CTX`, `ARGUS_KV_DIR` and passes extra args through. Point
Argus at a non-default host with `ARGUS_URL`.

#### A different local model (e.g. Qwen4)

Argus reads the model name and context size from the server, so running a different GGUF needs
**no change to Argus** — just point `argus-serve` at it:

```sh
argus-serve ~/models/Qwen4-35B-Q4_K_M.gguf
```

Keep `--jinja` on (it's in the helper). If the model's chat template has its own thinking toggle
(Qwen uses `enable_thinking`), pass it through with `chat_template_kwargs` in your config:

```toml
chat_template_kwargs = { enable_thinking = true }
```

**Reasoning effort across templates.** Argus's effort scale is `none/minimal/low/medium/high/
xhigh/max`, but some templates accept only a subset (Qwen4, for example, allows `off/low/high/
xhigh`). If the model rejects the effort Argus sends, Argus reads the supported set from the
error, retries with the closest allowed value, and remembers it for the session — so `/effort`
still works where the model supports the full range, and never crashes where it doesn't. You can
also pin a fixed value with `chat_template_kwargs = { reasoning_effort = "low" }`.

## Backends

Argus talks to one of three backends, chosen with `backend` in config, the `ARGUS_BACKEND` env
var, or `--backend`. **`llama` is the default and keeps Argus 100% local;** the others are opt-in
and send your prompts to a remote or self-hosted API.

| Backend | What it is | Model | KV persistence |
|---|---|---|---|
| `llama` | Local llama.cpp `llama-server` | read from the server | ✅ save/restore on disk |
| `openai` | Any OpenAI-compatible `/v1/chat/completions` server | `model` required | server-side only |
| `anthropic` | Native Claude Messages API (thinking, tools) | `model` required | server-side only |

**OpenAI-compatible** (`backend = "openai"`) covers OpenAI, Ollama, vLLM, LM Studio, OpenRouter
and self-hosted servers. Set `api_base` to the server and `ARGUS_API_KEY` to the key (local
servers like Ollama/LM Studio need no key):

```sh
# OpenAI
ARGUS_BACKEND=openai ARGUS_MODEL=gpt-4o ARGUS_API_KEY=sk-... argus
# Ollama (local, keyless)
ARGUS_BACKEND=openai ARGUS_API_BASE=http://localhost:11434/v1 ARGUS_MODEL=qwen2.5 argus
# OpenRouter
ARGUS_BACKEND=openai ARGUS_API_BASE=https://openrouter.ai/api/v1 ARGUS_MODEL=... ARGUS_API_KEY=sk-or-... argus
```

**Native Claude** (`backend = "anthropic"`) uses the Messages API directly, with extended
thinking mapped from `--effort` and tool-calling:

```sh
ARGUS_BACKEND=anthropic ARGUS_MODEL=claude-3-7-sonnet-latest ARGUS_API_KEY=sk-ant-... argus
```

API keys resolve **env-first**: `ARGUS_API_KEY`, then the provider's own var (`OPENAI_API_KEY` /
`ANTHROPIC_API_KEY`), then `api_key` in config — so you can keep keys out of files. Set
`context_window` so Argus sizes its context budget to the remote model. Switch at runtime with
`/backend` and `/model` (each starts a fresh session, since the prompt prefix and cache are
backend-specific).

> **llama-only features.** KV-cache save/restore to disk, the DRY/repeat anti-loop samplers, and
> `reasoning_effort` via the chat template are specific to llama.cpp. On remote backends Argus
> relies on the provider's own server-side prompt caching, and the KV indicator shows `off`.

## Use

```sh
cd ~/some-project
argus                 # new session
argus -c              # continue the latest session in this folder
argus -r              # pick a session to resume
argus -r 20261127-1   # resume by id (prefix is fine)
argus -p "fix the failing test"   # one-shot; prints the session id to continue
argus --yolo          # no permission prompts
argus --effort high   # more thinking: smarter but slower
argus --profile pentest   # security-testing role (see Profiles)
```

Keys: Enter sends, Esc+Enter or Ctrl-J adds a newline, Tab completes `/commands`, Ctrl-C
interrupts a reply, Ctrl-O expands thinking, and Ctrl-D exits (the session is saved).

| Command | |
|---|---|
| `/sessions [all]` | saved sessions for this folder (or all folders) |
| `/resume <n\|id>` | switch to a saved session |
| `/new` | start a fresh session (the current one stays saved) |
| `/rename <title>` · `/delete <n\|id>` | manage sessions |
| `/profile [name]` | show or switch role preset (starts a new session) |
| `/backend [name]` · `/model [id]` | show or switch backend / model (starts a new session) |
| `/effort <level>` | reasoning effort: none … max |
| `/context` · `/compact` | context usage · summarize now |
| `/skills` · `/memory` | list skills and memories |
| `/findings` · `/report [path]` | pentest: show the live checklist / write a report |
| `/reasoning` | show the model's full thinking instead of "✻ thought for 3s" |

The bottom bar shows the session, a context gauge and the effort level. While the server reads a
long prompt you get a progress bar with speed and time left.

## Tech stack

- **Model runtime:** llama.cpp `llama-server`, OpenAI-compatible API, streaming SSE, prompt
  caching + KV-cache slot save/restore.
- **Language:** Python ≥ 3.11.
- **Libraries:** `httpx` (HTTP/SSE), `rich` (TUI, markdown, syntax, live), `prompt_toolkit`
  (input, key bindings, completion).
- **Packaging:** `hatchling` + `uv`; installable via `uv tool` / `pipx` / venv.
- **Tests:** `pytest`.

## How it works

- **Append-only history.** System prompt and tool list are fixed for a session; messages are
  never rewritten; `reasoning_content` is sent back exactly as received.
- **Sessions** are saved to `~/.argus/sessions/<id>.json` after every step; a resumed session
  keeps its original system prompt so the prefix stays byte-identical.
- **KV cache:** the server slot is saved to `~/.argus/kv/argus-<id>.bin` and restored on resume.
  Support is detected from the first save, never by probing. Keeps the 3 newest caches.
- **Budget:** compacts at 32k tokens (summarizing while still cached), stops at 48k; tool output
  is capped at 8k tokens and paged via `read_output`.
- **Loop & truncation safety.** Anti-repetition sampling breaks verbatim loops; a tool call cut
  off at the token limit is rewritten to valid JSON (so the server can't 500 re-parsing it) and
  the model is told to retry smaller. Three failures in a row end the turn.
- **Background tasks.** `bash(background=true)` starts a long command (nmap, ffuf, nuclei,
  hashcat) detached and returns a task id immediately; `bash_output(id)` polls the new output
  in bounded pages (~200 lines per call, with an `offset=N` hint when more is buffered) and
  `kill=true` stops the task. Tasks are killed when Argus exits.
- **Skills:** `skills/<name>/SKILL.md`, `.argus/skills/`, `~/.argus/skills/`, plus shared
  `~/.agents/skills` and `~/.claude/skills`. Only names/descriptions go in the prompt;
  `load_skill` loads the full body.
- **Web/browser:** through installed skills such as ego-browser — the model loads the skill and
  writes its own browser scripts; nothing is hardcoded.
- **Memory:** `remember` writes to `~/.argus/memory/`, picked up from the next session.
- **Permissions:** read-only tools run freely; write/edit/bash/remember ask y / a / n with a real
  diff. Bash commands that edit files are routed back through `edit_file`.

## Profiles

A profile sets the agent's role in the frozen system prompt (`argus/profiles.py`). Pick one with
`--profile`, `/profile <name>`, or `profile` in config.

- **coding** (default) — software engineering: read, edit, debug, run.
- **pentest** — a penetration-testing assistant for an **authorized** engagement. It assumes the
  operator holds signed authorization and a defined scope and is responsible for staying in it, so
  it carries out in-scope work (recon, enumeration, web testing, exploitation, PoCs) directly
  instead of over-refusing. It still avoids destructive actions (data loss, DoS) unless you
  explicitly ask, and flags steps that would reach outside scope. Defaults to **medium** reasoning
  effort and works as a loop — map the surface, track every item, test each, record findings —
  rather than one shot. *You are responsible for having authorization for anything you point it at.*

### Pentest coverage tracking & findings

The main reason detection used to be inconsistent — losing the endpoint inventory when context
compacts — is fixed with a durable per-session tracker the model drives through tools:

- `track(item, status, note)` — build/update the coverage checklist (`todo` / `tested` / `gated`
  / `vuln` / `na`).
- `finding(title, severity, evidence, repro, recommendation)` — record a confirmed vuln.
- `coverage()` — review what's left before concluding.

These persist to `~/.argus/engagement/<session>.json`, so they **survive compaction** and
accumulate across resumes. A **self-review gate** won't let the model conclude while tracked items
are still `todo`, which stops it quitting after the first finding. Export anytime with `/report`.

Put the engagement's specifics (targets, scope/CIDR, rules of engagement) in `system_prompt_append`
in your config — they're added under an **Operator instructions** heading.

### Security skills — what exists today (and what's next)

This is **early**. Right now the security focus is **broken access control (BAC)**, and
specifically **admin vs low-privilege** testing — the highest-impact, easiest-to-get-wrong class:

- The bundled **`access-control-testing`** skill that logs in per role, diffs the nav and
  reachable routes between an **admin** and a **low-priv** user, force-browses admin-only endpoints
  with a low-priv token, probes reads and writes against an expected-status matrix, checks
  client-supplied privileged fields (`role`, `isAdmin`, …), and tries **token/session swapping**.
- The bundled **`web-recon`** skill (browser-first recon with ego-browser) that feeds it the
  endpoint inventory.

This is deliberately narrow for now — it does BAC admin-vs-user well rather than everything
shallowly. **We'll absolutely keep improving it**: more vuln classes (IDOR beyond admin/user,
privilege escalation, auth flows, injection), deeper browser-driven flows, and more automated
checks. Contributions here are especially welcome — see [Contributing](#contributing).

## What we've tested so far

- **Long-context handling:** validated the local server against 32k / 64k / 95k-token prompts to
  measure cold-read vs. warm-cache timing, which the whole harness is designed around.
- **Prompt-cache fast path:** confirmed resumes restore the KV cache and that append-only turns
  hit the warm path (seconds, not minutes).
- **Robustness:** reproduced and fixed the small-model repetition loop and the truncated-tool-call
  500, and the "can't chat after interrupt" hang (KV writes moved off the interrupt path).
- **Pentest coverage consistency:** verified live against a known-vulnerable lab app — Argus
  populated the coverage checklist, found multiple issues (an IDOR and an unauthenticated admin
  endpoint), the self-review gate pushed it past the first finding, and `/report` emitted a
  severity-sorted report. Coverage is now stable run-to-run where it used to be hit-or-miss.
- **Browser-driven recon:** confirmed it drives ego-browser (not just curl) for JS/SPA and
  auth-flow targets via the bundled web-recon skill.
- **Automated tests:** `uv run pytest` (agent, sessions, engagement, config, skills).

> Note: Argus is a personal/research tool built around one specific model on one class of
> hardware. Treat the pentest profile as a power tool — only point it at systems you're
> authorized to test.

## Config — `~/.argus/config.toml`

```toml
backend = "llama"           # "llama" (local) | "openai" | "anthropic"
server_url = "http://localhost:8010"
soft_limit = 32000
hard_limit = 48000
tool_output_max_tokens = 8000
max_output_tokens = 4096    # backstop for runaway generation
reasoning_effort = "low"
profile = "coding"          # or "pentest"
# Anti-repetition sampling (llama backend):
repeat_penalty = 1.1
dry_multiplier = 0.8        # DRY sampler; 0 disables it
kv_cache = true
kv_dir = "~/.argus/kv"     # must match llama-server --slot-save-path
kv_keep = 3
# Extra chat-template kwargs for the llama backend (e.g. Qwen thinking):
# chat_template_kwargs = { enable_thinking = true }

# Remote backends (opt-in; the llama backend ignores these — see Backends):
# backend = "openai"
# model = "gpt-4o"           # required for openai/anthropic
# api_base = "https://api.openai.com/v1"   # or http://localhost:11434/v1 (Ollama), etc.
# api_key = ""               # better: export ARGUS_API_KEY=...
# context_window = 128000    # size Argus's context budget to the remote model
```

Every key can be set with an `ARGUS_*` env var (`ARGUS_BACKEND`, `ARGUS_MODEL`, `ARGUS_API_BASE`,
`ARGUS_API_KEY`, `ARGUS_CONTEXT_WINDOW`, …), which overrides the file; CLI flags override env.

## Contributing

Argus is **open source** and built in the open — anyone is welcome to use it, fork it, and
contribute. It's an early, personal-turned-shared project, so there's plenty to improve.

- **Issues & ideas:** open a GitHub issue — bug reports, feature requests, and "this doc is wrong"
  are all useful.
- **Pull requests:** fork, branch, and open a PR. Keep changes focused and run the tests
  (`uv run pytest`) before submitting.
- **Where help is most wanted right now:**
  - **Security skills** — expand beyond admin-vs-low-priv BAC: IDOR, privilege escalation, auth
    flows, injection classes, deeper ego-browser flows (see
    [Security skills](#security-skills--what-exists-today-and-whats-next)).
  - More model/quant and hardware profiles across a range of machines.
  - Docs, examples, and additional skills.

Found a security issue in Argus itself? Please open an issue (or reach out) rather than filing a
public exploit.

## Tests

```sh
uv run pytest
```
