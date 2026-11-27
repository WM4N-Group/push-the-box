#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "$(uname -s)" == "Darwin" ]]; then
  exec "$ROOT/.venv/bin/python" "$ROOT/.venv/bin/mjpython" "$ROOT/tools/vision_push.py" --viewer "$@"
fi
exec "$ROOT/.venv/bin/python" "$ROOT/tools/vision_push.py" --viewer "$@"
