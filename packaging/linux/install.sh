#!/usr/bin/env bash
# Vet AI Tutor installer for Linux. Run once, with an internet connection:
#   bash install.sh
# It installs uv (Python manager), the app's Python packages, Ollama and the
# AI models listed in models.txt. After that the tutor runs offline: bash run.sh
set -euo pipefail
cd "$(dirname "$0")"

say()  { printf '\n==> %s\n' "$*"; }
fail() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

command -v curl >/dev/null 2>&1 || fail "curl is required. Install it (e.g. sudo apt install curl) and run this again."

say "Step 1/4: uv (installs Python for this app only)"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 || fail "uv did not install. See https://docs.astral.sh/uv/ and run this again."

say "Step 2/4: Python packages (exact versions from uv.lock)"
uv sync --locked --no-dev

say "Step 3/4: Ollama (runs the AI models)"
if ! command -v ollama >/dev/null 2>&1; then
    echo "Ollama is not installed; its official installer needs your password (sudo)."
    curl -fsSL https://ollama.com/install.sh | sh
fi
command -v ollama >/dev/null 2>&1 || fail "Ollama did not install. Get it from https://ollama.com/download and run this again."
if ! ollama list >/dev/null 2>&1; then
    ollama serve >/dev/null 2>&1 &
    for _ in $(seq 1 30); do ollama list >/dev/null 2>&1 && break; sleep 1; done
fi
ollama list >/dev/null 2>&1 || fail "Ollama is installed but not running. Start it with: ollama serve"

say "Step 4/4: AI models (about 1.7 GB, downloaded once)"
while IFS= read -r model || [ -n "$model" ]; do
    model="${model%%#*}"; model="$(echo "$model" | tr -d '[:space:]')"
    [ -z "$model" ] && continue
    echo "Downloading $model ..."
    ollama pull "$model"
done < models.txt

chmod +x run.sh 2>/dev/null || true
say "Installed. Start the tutor any time (no internet needed) with:  bash run.sh"
