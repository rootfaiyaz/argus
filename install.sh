#!/usr/bin/env bash
# Argus installer — installs the `argus` CLI from this source tree and sets up
# its data dir and a default config. Re-runnable (upgrades in place).
#
#   ./install.sh                 # install/upgrade argus
#   ./install.sh --with-model    # also download the model GGUF (several GB)
#   ./install.sh --help          # usage
#
# Requires Python >=3.11. Uses uv if present (recommended), else pipx, else a
# plain venv. Does NOT install llama-server. The model is only downloaded with
# --with-model (or ARGUS_PULL_MODEL=1); see the README.
set -euo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARGUS_HOME="${ARGUS_HOME:-$HOME/.argus}"
BIN_DIR="${ARGUS_BIN_DIR:-$HOME/.local/bin}"
PY_MIN="3.11"

# Model download (opt-in). Overridable via env.
MODEL_DIR="${ARGUS_MODEL_DIR:-$HOME/models}"
MODEL_REPO="${ARGUS_MODEL_REPO:-unsloth/Inkling-2-Mini-GGUF}"
MODEL_QUANT="${ARGUS_MODEL_QUANT:-Inkling-2-Mini-UD-IQ3_XXS}"   # the .gguf basename
WITH_MODEL=0
MODEL_PATH=""

say()  { printf '\033[38;5;141m▟█▙\033[0m %s\n' "$*"; }
ok()   { printf '  \033[38;5;121m✓\033[0m %s\n' "$*"; }
warn() { printf '  \033[38;5;221m!\033[0m %s\n' "$*"; }
die()  { printf '  \033[38;5;217m✗ %s\033[0m\n' "$*" >&2; exit 1; }

show_help() {
  cat <<'USAGE'
Argus installer — installs the `argus` CLI from this source tree and sets up
its data dir and a default config. Re-runnable (upgrades in place).

  ./install.sh                 install or upgrade argus
  ./install.sh --with-model    also download the model GGUF (several GB)
  ./install.sh --with-model=Inkling-2-Mini-UD-IQ4_XS   pick a specific quant
  ./install.sh --help          this message

Requires Python >=3.11. Prefers uv, then pipx, then a plain venv. Does NOT
install llama-server — use `argus-serve` and see the README.

The model is downloaded only with --with-model (or ARGUS_PULL_MODEL=1), via
`hf` / `huggingface-cli` if available, else `curl` (resumable). It is skipped
if the file already exists.

Env overrides:
  ARGUS_HOME        data dir                (default ~/.argus)
  ARGUS_BIN_DIR     symlink location        (default ~/.local/bin)
  ARGUS_MODEL_DIR   where to put the model  (default ~/models)
  ARGUS_MODEL_REPO  Hugging Face repo       (default unsloth/Inkling-2-Mini-GGUF)
  ARGUS_MODEL_QUANT GGUF basename           (default Inkling-2-Mini-UD-IQ3_XXS)
  ARGUS_PULL_MODEL  set to 1 to force the model download
USAGE
}

for arg in "$@"; do
  case "$arg" in
    -h|--help)        show_help; exit 0 ;;
    --with-model)     WITH_MODEL=1 ;;
    --with-model=*)   WITH_MODEL=1; MODEL_QUANT="${arg#*=}" ;;
    *)                warn "ignoring unknown argument: $arg" ;;
  esac
done
[[ "${ARGUS_PULL_MODEL:-0}" == "1" ]] && WITH_MODEL=1

say "Installing Argus from $SRC"

install_with_uv() {
  uv tool install --force --python ">=$PY_MIN" "$SRC"
  UV_BIN="$(uv tool dir 2>/dev/null)/../bin" || true
  ok "installed via uv tool"
}

install_with_pipx() {
  pipx install --force "$SRC"
  ok "installed via pipx"
}

install_with_venv() {
  local venv="$ARGUS_HOME/venv"
  local py
  py="$(command -v python3.13 || command -v python3.12 || command -v python3.11 || command -v python3)" \
    || die "need Python >= $PY_MIN"
  "$py" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] >= (3,11) else 1)' \
    || die "Python >= $PY_MIN required (found $("$py" -V))"
  "$py" -m venv "$venv"
  "$venv/bin/pip" install --quiet --upgrade pip
  "$venv/bin/pip" install --quiet "$SRC"
  mkdir -p "$BIN_DIR"
  ln -sf "$venv/bin/argus" "$BIN_DIR/argus"
  ok "installed into $venv and linked $BIN_DIR/argus"
}

# Download the model GGUF (only when --with-model / ARGUS_PULL_MODEL=1).
pull_model() {
  local file="${MODEL_QUANT}.gguf"
  local dest="$MODEL_DIR/$file"
  if [[ -f "$dest" && -s "$dest" ]]; then
    MODEL_PATH="$dest"
    ok "model already present — skipping download ($dest)"
    return 0
  fi
  mkdir -p "$MODEL_DIR"
  say "Downloading model $file from $MODEL_REPO — this is several GB, grab a coffee…"
  if command -v hf >/dev/null 2>&1; then
    hf download "$MODEL_REPO" "$file" --local-dir "$MODEL_DIR" || die "model download failed (hf)"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$MODEL_REPO" "$file" --local-dir "$MODEL_DIR" \
      || die "model download failed (huggingface-cli)"
  elif command -v curl >/dev/null 2>&1; then
    # --continue-at - resumes a partial file; --fail errors on 404 instead of saving HTML.
    curl -L --fail --retry 3 --continue-at - \
      "https://huggingface.co/${MODEL_REPO}/resolve/main/${file}" -o "$dest" \
      || die "model download failed (curl) — check the quant name: $MODEL_QUANT"
  else
    die "need 'hf', 'huggingface-cli', or 'curl' to download the model"
  fi
  [[ -f "$dest" && -s "$dest" ]] || die "download produced no file at $dest"
  MODEL_PATH="$dest"
  ok "model ready: $dest"
}

if command -v uv >/dev/null 2>&1;   then install_with_uv
elif command -v pipx >/dev/null 2>&1; then install_with_pipx
else warn "uv/pipx not found — using a plain venv"; install_with_venv
fi

# Resolve the installed command.
ARGUS_CMD="$(command -v argus || echo "$BIN_DIR/argus")"
[[ -x "$ARGUS_CMD" ]] || warn "could not find 'argus' on PATH yet (see below)"

# Data dir + default config (never clobber an existing config).
mkdir -p "$ARGUS_HOME/kv" "$ARGUS_HOME/sessions" "$ARGUS_HOME/engagement" "$ARGUS_HOME/memory"
CONFIG="$ARGUS_HOME/config.toml"
if [[ ! -f "$CONFIG" ]]; then
  cat > "$CONFIG" <<'TOML'
# Argus config — see README for all keys. Env vars (ARGUS_URL, ARGUS_PROFILE, …)
# and CLI flags override these.
backend = "llama"           # "llama" (local, default) | "openai" | "anthropic"
server_url = "http://localhost:8010"
profile = "coding"          # or "pentest"
# reasoning_effort = "low"
kv_cache = true
kv_dir = "~/.argus/kv"      # must match llama-server --slot-save-path

# Remote backends (opt-in). The llama backend ignores these.
# Prefer the ARGUS_API_KEY env var over writing a key here.
# backend = "openai"
# model = "gpt-4o"          # required for openai/anthropic
# api_base = "https://api.openai.com/v1"   # or http://localhost:11434/v1 (Ollama), etc.
# api_key = ""              # better: export ARGUS_API_KEY=...
# context_window = 128000   # lets Argus size its context budget to the remote model
TOML
  ok "wrote default config $CONFIG"
else
  ok "kept existing config $CONFIG"
fi

# Link the server helper next to argus for convenience.
if [[ -f "$SRC/scripts/argus-serve" ]]; then
  mkdir -p "$BIN_DIR"
  ln -sf "$SRC/scripts/argus-serve" "$BIN_DIR/argus-serve"
  ok "linked argus-serve (starts llama-server with the tuned flags)"
fi

# Optionally download the model.
if [[ "$WITH_MODEL" == "1" ]]; then
  pull_model
else
  warn "model not downloaded (run with --with-model to fetch it; see the README)"
fi

echo
"$ARGUS_CMD" --version 2>/dev/null && ok "argus is callable" || true
case ":$PATH:" in
  *":$BIN_DIR:"*) : ;;
  *) warn "add $BIN_DIR to your PATH:  echo 'export PATH=\"$BIN_DIR:\$PATH\"' >> ~/.zshrc" ;;
esac

echo
say "Next:"
echo "  1. Install llama.cpp (e.g. via your package manager)."
if [[ -n "$MODEL_PATH" ]]; then
  echo "  2. Start the server:   argus-serve $MODEL_PATH"
else
  echo "  2. Get the model, then:  argus-serve /path/to/model.gguf"
  echo "     (or re-run:  ./install.sh --with-model)"
fi
echo "  3. Run:                argus            (or: argus --profile pentest)"
