#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null; then
  python3 -m venv .devcontainer/.venv
  .devcontainer/.venv/bin/python -m pip install uv==0.13.9
  export PATH="$PWD/.devcontainer/.venv/bin:$PATH"
fi
uv sync --locked
exec .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8010
