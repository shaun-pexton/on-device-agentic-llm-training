#!/usr/bin/env bash
# Download the questions and answers for one LaMP time-based split. Each entry is one query.
# Several queries can share a user's history.
#   scripts/fetch_lamp.sh                 LaMP-2 movie tagging, dev split (43 MB)
#   TASK=LaMP_4 scripts/fetch_lamp.sh     news headlines, dev split (83 MB)
# The dev split includes the user histories used for training.
set -euo pipefail
cd "$(dirname "$0")/.."
TASK=${TASK:-LaMP_2}
SPLIT=${SPLIT:-dev}
case "$TASK" in
  LaMP_2) HOST_PATH="LaMP_2/new" ;;   # the current movie-tagging LaMP-2; without /new it is the retired news version
  *)      HOST_PATH="$TASK" ;;
esac
DEST=${DEST:-data/lamp_time/$TASK}
mkdir -p "$DEST"
for kind in questions outputs; do
  file="${SPLIT}_${kind}.json"
  if [ ! -s "$DEST/$file" ]; then   # download to a temporary name so an interrupted transfer is not mistaken for the file
    curl -fL --retry 3 -o "$DEST/$file.part" "https://ciir.cs.umass.edu/downloads/LaMP/time/$HOST_PATH/$SPLIT/$file"
    mv "$DEST/$file.part" "$DEST/$file"
  fi
done
ls -l "$DEST"
echo "use with: python -m agentzo lamp --lamp-task $TASK --lamp-questions $DEST/${SPLIT}_questions.json --lamp-outputs $DEST/${SPLIT}_outputs.json"
