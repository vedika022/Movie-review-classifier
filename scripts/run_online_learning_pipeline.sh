
#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"


echo "==> Downloading/assembling the raw dataset"
python3 src/sentiment/data/download.py

echo "==> Training the sentiment model"
py -3.14 - <<'PY' 

PY