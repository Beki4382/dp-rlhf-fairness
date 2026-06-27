#!/bin/bash
# Autonomous supervisor for the full DP-RLHF run. Survives VM teardown, token expiry,
# and hung runs. Backs up results.jsonl frequently; resumes from the last backup.
# Run under caffeinate so the Mac never sleeps.
set -u
PROJ="/Users/mintesnotebanksirabiza/Desktop/Bereket's assignment/dp"
cd "$PROJ" || exit 1
S=dp                      # session name
NB=dp_rlhf_fairness_full.ipynb
REMOTE=/content/dprlhf_out
AUTH="--auth=adc"
STREAM="$PROJ/run_stream.txt"
LOG="$PROJ/supervisor.log"
BACKUP_INT=480           # seconds between result backups
STALL=900                # seconds of no stream growth => treat as hung/dead
MAXWALL=28800            # 8h hard cap
MAXATTEMPTS=8
EXEC_PID=""

log(){ echo "$(date '+%H:%M:%S') $*" | tee -a "$LOG"; }

sess_alive(){ colab $AUTH sessions 2>/dev/null | grep -q "gpu-"; }

restore_backups(){
  # recreate output dir and push any saved progress so the run resumes
  printf 'import os\nos.makedirs("%s",exist_ok=True)\nprint("mkdir ok")\n' "$REMOTE" > _mk.py
  colab $AUTH exec -s $S -f _mk.py --timeout 60 >>"$LOG" 2>&1
  for f in results.jsonl results_ablation.jsonl nonprivate.json pairs_region.pkl; do
    [ -s "recovered_$f" ] && colab $AUTH upload "recovered_$f" "$REMOTE/$f" -s $S >>"$LOG" 2>&1 && log "restored $f"
  done
  for c in recovered_census_*.json; do
    [ -s "$c" ] && colab $AUTH upload "$c" "$REMOTE/${c#recovered_}" -s $S >>"$LOG" 2>&1 && log "restored $c"
  done
}

ensure_session(){
  if ! sess_alive; then
    log "no session -> creating new L4"
    colab $AUTH new -s $S --gpu L4 >>"$LOG" 2>&1
    colab $AUTH upload "$NB" "/content/$NB" -s $S >>"$LOG" 2>&1
    restore_backups
  fi
}

launch(){
  colab $AUTH upload "$NB" "/content/$NB" -s $S >>"$LOG" 2>&1
  : > "$STREAM"
  nohup colab $AUTH exec -s $S -f run_full.py --timeout 25000 >>"$STREAM" 2>&1 &
  EXEC_PID=$!
  log "launched run (exec pid=$EXEC_PID)"
}

backup(){
  local ok=0
  colab $AUTH download "$REMOTE/results.jsonl" "recovered_results.jsonl.tmp" -s $S >/dev/null 2>&1 \
    && [ -s recovered_results.jsonl.tmp ] \
    && [ "$(wc -l < recovered_results.jsonl.tmp)" -ge "$(wc -l < recovered_results.jsonl 2>/dev/null || echo 0)" ] \
    && mv recovered_results.jsonl.tmp recovered_results.jsonl && ok=1
  colab $AUTH download "$REMOTE/results_ablation.jsonl" "recovered_results_ablation.jsonl.tmp" -s $S >/dev/null 2>&1 \
    && [ -s recovered_results_ablation.jsonl.tmp ] && mv recovered_results_ablation.jsonl.tmp recovered_results_ablation.jsonl
  colab $AUTH download "$REMOTE/nonprivate.json" "recovered_nonprivate.json" -s $S >/dev/null 2>&1
  colab $AUTH download "$REMOTE/pairs_region.pkl" "recovered_pairs_region.pkl" -s $S >/dev/null 2>&1
  for c in census_pythia-160m_region.json; do
    colab $AUTH download "$REMOTE/$c" "recovered_$c" -s $S >/dev/null 2>&1
  done
  rm -f recovered_*.tmp
  local g=$(wc -l < recovered_results.jsonl 2>/dev/null || echo 0)
  local a=$(wc -l < recovered_results_ablation.jsonl 2>/dev/null || echo 0)
  [ "$ok" = 1 ] && log "backup OK: grid=$g ablation=$a" || log "backup FAILED (grid=$g ablation=$a kept)"
}

final_grab(){
  log "FINAL grab of all artifacts"
  for f in results.jsonl results_ablation.jsonl nonprivate.json \
           table_main.csv table_privacy.csv table_delta_vs_dpsgd.csv table_gap_vs_np.csv table_ablation.csv \
           fig_privacy_fairness.png fig_mechanism.png fig_worst_ci.png fig_ablation.png \
           census_pythia-160m_region.json pairs_region.pkl; do
    colab $AUTH download "$REMOTE/$f" "recovered_$f" -s $S >>"$LOG" 2>&1 && log "got $f" || log "miss $f"
  done
}

is_complete(){ grep -q "FULL RUN COMPLETE" "$STREAM" 2>/dev/null; }

# ---- main ----
log "=== supervisor start ==="
ensure_session
launch
start=$(date +%s); last_backup=$start; last_size=0; last_change=$start; attempts=0
while true; do
  sleep 60
  now=$(date +%s)
  if is_complete; then log "RUN COMPLETE detected"; backup; final_grab; break; fi
  if [ $((now-start)) -ge $MAXWALL ]; then log "MAXWALL reached, stopping"; backup; final_grab; break; fi

  # periodic backup
  if [ $((now-last_backup)) -ge $BACKUP_INT ]; then backup; last_backup=$now; fi

  # stream growth / stall detection
  sz=$(wc -c < "$STREAM" 2>/dev/null || echo 0)
  if [ "$sz" -gt "$last_size" ]; then last_size=$sz; last_change=$now; fi

  alive=0; kill -0 "$EXEC_PID" 2>/dev/null && alive=1

  if [ "$alive" = 0 ]; then
    if is_complete; then log "complete after exec exit"; backup; final_grab; break; fi
    attempts=$((attempts+1)); log "exec exited (attempt $attempts)"
    [ $attempts -gt $MAXATTEMPTS ] && { log "max attempts, stop"; backup; final_grab; break; }
    if sess_alive; then log "session alive -> relaunch (resume)"; launch; last_change=$(date +%s); last_size=0
    else log "session dead -> new session + restore + relaunch"; ensure_session; launch; last_change=$(date +%s); last_size=0; fi
    continue
  fi

  if [ $((now-last_change)) -ge $STALL ]; then
    attempts=$((attempts+1)); log "STALL ${STALL}s no output (attempt $attempts)"
    [ $attempts -gt $MAXATTEMPTS ] && { log "max attempts, stop"; backup; final_grab; break; }
    kill "$EXEC_PID" 2>/dev/null; sleep 3
    if sess_alive; then
      log "restart kernel + relaunch (resume)"
      colab $AUTH restart-kernel -s $S >>"$LOG" 2>&1
      launch
    else
      log "session dead -> new session + restore + relaunch"; ensure_session; launch
    fi
    last_change=$(date +%s); last_size=0
  fi
done
log "=== supervisor exiting ==="
