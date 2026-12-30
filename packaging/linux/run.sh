#!/usr/bin/env bash
# Start Vet AI Tutor (works offline once install.sh has run):
#   bash run.sh
# Opens http://localhost:8000 in your browser. Press Ctrl+C here to stop.
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    echo "The tutor is not installed yet. Run: bash install.sh" >&2
    exit 1
fi
exec bash scripts/start.sh
