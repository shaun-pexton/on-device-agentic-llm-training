#!/usr/bin/env bash
# GPU environment (Linux, NVIDIA): Python 3.11 and vLLM 0.11.0, the versions Xu et al. tested with their QES implementation.
set -euo pipefail
cd "$(dirname "$0")/.."
# uv's own Python includes the headers (Python.h) that Triton compiles against; some system Pythons lack them.
export UV_PYTHON_PREFERENCE=${UV_PYTHON_PREFERENCE:-only-managed}
PY=.venv/bin/python
[ -x "$PY" ] || uv venv --python 3.11 .venv
uv pip install --python "$PY" -e ".[gpu,agent,quant,plot,dev]"
scripts/fetch_upstream.sh
echo "done. activate with: source .venv/bin/activate"
