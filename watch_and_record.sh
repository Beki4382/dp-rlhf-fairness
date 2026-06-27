#!/bin/bash
# Zero-risk autonomous recorder for the full DP-RLHF run.
# Continuously mirrors the live run stream to durable files. Runs NO colab commands
# (so it can never spawn a second VM or burn CU). File download is handled separately.
# Run under caffeinate so the Mac never idle-sleeps and the stream keeps flowing.
set -u
PROJ="/Users/mintesnotebanksirabiza/Desktop/Bereket's assignment/dp"
TERM_FILE="/Users/mintesnotebanksirabiza/.cursor/projects/Users-mintesnotebanksirabiza-Desktop-Bereket-s-assignment-dp/terminals/824625.txt"
DEST="$PROJ/full_run_log.txt"
FINAL="$PROJ/full_run_FINAL.txt"
STAT="$PROJ/watcher_status.txt"
cd "$PROJ" || exit 1
echo "watcher(v2 mirror-only) started $(date)" > "$STAT"

while true; do
  [ -f "$TERM_FILE" ] && cp "$TERM_FILE" "$DEST" 2>/dev/null
  if grep -q "FULL RUN COMPLETE" "$DEST" 2>/dev/null; then
    cp "$DEST" "$FINAL"; echo "COMPLETE detected $(date)" >> "$STAT"; break
  fi
  if grep -q "GIVING UP" "$DEST" 2>/dev/null; then
    cp "$DEST" "$FINAL"; echo "FAILURE detected $(date)" >> "$STAT"; break
  fi
  echo "mirror $(date) lines=$(wc -l < "$DEST" 2>/dev/null)" >> "$STAT"
  sleep 20
done
# keep mirroring a little longer to capture any trailing output, then stop
for i in 1 2 3 4 5 6; do [ -f "$TERM_FILE" ] && cp "$TERM_FILE" "$FINAL" 2>/dev/null; sleep 10; done
echo "watcher exiting $(date)" >> "$STAT"
