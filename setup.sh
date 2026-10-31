#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  echo "== installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "== syncing environment (.venv)"
uv sync --extra dev

echo "== torch / CUDA"
uv run python -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())'