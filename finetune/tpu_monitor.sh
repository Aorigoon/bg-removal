#!/bin/bash
# TPU smoke-test driver: wait for the single batch-TPU session slot (held by
# the QUEUED TS1 kernel), push the BiRefNet TPU smoke kernel, monitor it.
# Logs to tpu-monitor.log in the finetune dir.
KAGGLE=~/workspace/stt-project/.venv/bin/kaggle
PUSHDIR=~/workspace/bg-removal-agentic/finetune-tpu
MINE=zainislamicstudio/birefnet-smoke-finetune-tpu
TS1=zainislamicstudio/ts1-run6-tpu-smoke-grounding-dino-on-xla
LOG=~/workspace/bg-removal-agentic/finetune/tpu-monitor.log

stamp() { date -u +"%Y-%m-%d %H:%M:%S UTC"; }
say() { echo "[$(stamp)] $*" | tee -a "$LOG"; }

say "=== TPU smoke driver started (slot held by QUEUED $TS1) ==="

# ---- Phase 1: retry the push every 10 min, up to 2h ----
PUSHED=0
for i in $(seq 1 12); do
  say "push attempt $i/12 ..."
  OUT=$(cd "$PUSHDIR" && "$KAGGLE" kernels push -p . 2>&1)
  echo "$OUT" | tee -a "$LOG"
  if echo "$OUT" | grep -qi "successfully\|Kernel pushed\|pushed"; then
    PUSHED=1
    say "PUSH SUCCEEDED on attempt $i"
    break
  fi
  if echo "$OUT" | grep -qi "Maximum batch TPU session"; then
    TS1S=$("$KAGGLE" kernels status "$TS1" 2>&1)
    say "slot still busy (TS1: $TS1S) — waiting 10 min"
  else
    say "push failed with a DIFFERENT error — stopping (see log)"
    say "RESULT: PUSH_FAILED_OTHER_ERROR"
    exit 1
  fi
  sleep 600
done

if [ "$PUSHED" -eq 0 ]; then
  say "RESULT: SLOT_NEVER_FREED — TS1 kernel held the single TPU session for the full 2h wait"
  exit 2
fi

# ---- Phase 2: monitor my kernel every 5 min ----
say "=== monitoring $MINE ==="
QUEUED_SINCE=0
START=$(date +%s)
while true; do
  STATUS=$("$KAGGLE" kernels status "$MINE" 2>&1)
  say "status: $STATUS"
  NOW=$(date +%s)
  if echo "$STATUS" | grep -qi "COMPLETE"; then
    say "RESULT: KERNEL_COMPLETE"
    break
  fi
  if echo "$STATUS" | grep -qi "ERROR\|FAILED\|CANCELLED"; then
    say "RESULT: KERNEL_FAILED"
    break
  fi
  if echo "$STATUS" | grep -qi "QUEUED"; then
    if [ "$QUEUED_SINCE" -eq 0 ]; then QUEUED_SINCE=$NOW; fi
    QMIN=$(( (NOW - QUEUED_SINCE) / 60 ))
    if [ "$QMIN" -ge 120 ]; then
      say "RESULT: QUEUED_OVER_2H — my kernel sat QUEUED for >2h, stopping"
      exit 3
    fi
  else
    QUEUED_SINCE=0  # RUNNING (or other) resets the queue clock
  fi
  ELAPSED_MIN=$(( (NOW - START) / 60 ))
  if [ "$ELAPSED_MIN" -ge 240 ]; then
    say "RESULT: MONITOR_TIMEOUT_4H — kernel still not finished after 4h"
    exit 4
  fi
  sleep 300
done

# ---- Phase 3: fetch the output log ----
say "=== fetching kernel output ==="
OUTDIR=~/workspace/bg-removal-agentic/finetune/output-smoke-tpu
mkdir -p "$OUTDIR"
"$KAGGLE" kernels output "$MINE" -p "$OUTDIR" 2>&1 | tee -a "$LOG"
say "output downloaded to $OUTDIR"
ls -la "$OUTDIR" | tee -a "$LOG"
say "=== driver finished ==="
