#!/usr/bin/env bash
# Check out Xu et al.'s QES implementation at the commit this project is tested against.
# The authors publish their code without a license, so this script fetches it into the git-ignored third_party/ directory.
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=$(sed -n 's/^QES_COMMIT = "\(.*\)"$/\1/p' src/agentzo/upstream.py)
DEST=${DEST:-third_party/qes}
if [ ! -d "$DEST/.git" ]; then
  git clone --quiet https://github.com/dibbla/Quantized-Evolution-Strategies.git "$DEST"
fi
git -C "$DEST" fetch --quiet origin
git -C "$DEST" checkout --quiet "$COMMIT"
echo "Original QES implementation at $(git -C "$DEST" rev-parse --short HEAD) in $DEST"
