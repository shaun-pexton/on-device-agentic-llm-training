#!/usr/bin/env bash
set -euo pipefail
usage() { echo "Usage: scripts/reproduce.sh {quick|paper} [work-directory]"; }
case ${1:-} in
  -h|--help) usage; exit 0 ;;
  quick) deps=(--with-editable ".[plot]" --with "matplotlib==3.8.0" --with "numpy<2") ;;  # release figure renderer
  paper) deps=(--with-editable ".[gpu,quant,plot]")
    if [[ $(uname -s) != Linux ]]; then
      echo "paper requires Linux and an NVIDIA GPU. Use quick for the CPU example." >&2
      exit 1
    fi
    for tool in git curl "${AGENTZO_CLAUDE_BIN:-claude}"; do
      command -v "$tool" >/dev/null || { echo "paper requires $tool on PATH." >&2; exit 1; }
    done
    # uv's own Python includes the headers (Python.h) that Triton compiles against; some system Pythons lack them.
    export UV_PYTHON_PREFERENCE=${UV_PYTHON_PREFERENCE:-only-managed}
    # The experiment uses one GPU. Respect the scheduler's first visible device.
    devices=${CUDA_VISIBLE_DEVICES-0}
    export CUDA_VISIBLE_DEVICES="${devices%%,*}" ;;
  *) usage >&2; exit 2 ;;
esac
if (( $# > 2 )); then usage >&2; exit 2; fi
command -v uv >/dev/null || { echo "Install uv to set up the Python 3.11 environment." >&2; exit 1; }

root=$(cd "$(dirname "$0")/.." && pwd)
work=${2:-${WORK:-"$root/runs/reproduce"}}
[[ $work = /* ]] || work="$PWD/$work"
if [[ -n ${C4:-} && $C4 != /* ]]; then export C4="$PWD/$C4"; fi
if [[ -n ${LAMP_DIR:-} && $LAMP_DIR != /* ]]; then export LAMP_DIR="$PWD/$LAMP_DIR"; fi
cd "$root"
exec uv run --no-project --python 3.11 "${deps[@]}" python scripts/reproduce.py "$1" "$work"
