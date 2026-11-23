#!/bin/bash
# Watchdog: keep the diffusion data-prep jobs alive overnight.
# The VM restarted twice on 22 Nov night (22:38, ~00:01), killing both jobs.
# Both scripts are resume-safe: they skip work already done.
# Remove this cron once the 1,000 triples are verified complete (morning 23 Nov).
cd ~/workspace/bg-removal-agentic/finetune/diffusion-data || exit 1
VENV=/home/hatch/workspace/bg-removal-venv/bin/python
# SAM masks: 500 SAM jobs total; skip relaunch once all masks exist (500 SAM + 500 random = 1000).
MASK_COUNT=$(ls masks/ 2>/dev/null | wc -l)
if ! pgrep -f "scripts/03_sam_masks.py" > /dev/null; then
  if [ "$MASK_COUNT" -lt 1000 ]; then
    nohup $VENV scripts/03_sam_masks.py >> logs/03_sam_watchdog.log 2>&1 &
  fi
fi
# Captions: skip relaunch once captions.jsonl holds all 1000 (it lags the log count, so this only stops very late relaunches).
CAP_COUNT=$(grep -c . captions.jsonl 2>/dev/null || echo 0)
if ! pgrep -f "scripts/04_caption.py" > /dev/null; then
  if [ "$CAP_COUNT" -lt 1000 ]; then
    nohup $VENV scripts/04_caption.py >> logs/04_caption_watchdog.log 2>&1 &
  fi
fi
