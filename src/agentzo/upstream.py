"""Locate Xu et al.'s QES implementation (third_party/qes).

The authors publish their code without a license. agentzo uses a separate checkout pinned to the
commit below.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

QES_COMMIT = "fefc7358decb7f9a958b255a34da64c89c6b75cb"


def qes_dir() -> Path:
    path = Path(os.environ.get("AGENTZO_QES_DIR") or Path(__file__).resolve().parents[2] / "third_party" / "qes")
    if not (path / "utils_int4").is_dir():
        raise RuntimeError(f"QES checkout not found at {path}. Run scripts/fetch_upstream.sh, "
                           "or point AGENTZO_QES_DIR at a checkout.")
    return path


def add_qes_to_path() -> Path:
    path = qes_dir()
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path
