#!/usr/bin/env bash
# Start the PyTorch sampler and the studio. Ctrl-C stops both.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="$ROOT/backend/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="$(command -v python3)"
  echo "No backend/.venv yet. Using ${PY}. Install deps with: python -m pip install -e \"./backend\"" >&2
fi

export PYTHONPATH="$ROOT/backend${PYTHONPATH:+:$PYTHONPATH}"
"$PY" -m proxyfirefly serve --host 127.0.0.1 --port 47422 &
API_PID=$!
cleanup() {
  kill "$API_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

npm run dev:web
