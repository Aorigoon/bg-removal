# BiRefNet smoke fine-tune — Colab notebook verification

**Notebook:** `birefnet_smoke_colab.ipynb` (21,069 bytes, 5 code cells)
**Built:** 22 Nov 2026 ~15:50 PKT by `build_colab_notebook.py` from
`kaggle_birefnet_smoke.py` (the Kaggle smoke kernel v2, stuck QUEUED ~2h).
**Verified by:** `verify_colab_notebook.py` — **42/42 checks PASS**.

## Drive output path (checkpoints + train_log.json, DIRECTLY to Drive)

```
/content/drive/MyDrive/bg-removal-agentic/birefnet-smoke/ckpts/
```

Expected contents after a successful run: `birefnet_smoke_step40.pth`,
`birefnet_smoke_step80.pth`, `train_log.json`.

## Notebook cells

| Cell | What it does |
|------|--------------|
| 1 | Mounts Google Drive FIRST, verifies MyDrive is visible, creates the checkpoint dir |
| 2 | GPU check — prints GPU name + total/free VRAM, aborts clearly if no GPU |
| 3 | `%%writefile /content/birefnet_smoke_colab.py` — the adapted training script (328 lines) |
| 4 | `!python3 /content/birefnet_smoke_colab.py` |
| 5 | Lists the Drive output folder + prints the loss curve from train_log.json |

## Adaptations vs the Kaggle script (ONLY these — diff +42/-29 lines, 9 hunks)

1. Docstring rewritten for Colab (no Kaggle paths, no DIS5K, no numpy pin).
2. `WORK = "/content"` (repo + data under /content).
3. `CKPT_DIR` = Drive path above (was `/kaggle/working/ckpts/...`).
4. Config patch: `sys_home_dir` → `'/content'`.
5. Task set to `'General'` via a whitespace-aware regex instead of the repo's
   list-index edit — same value, and no other task name appears in the
   notebook. (The regex preserves the line's indentation; see the bug caught
   below.)
6. Comments/logs reworded (torch comment, numpy NOTE, section-3 comments,
   final log line).

Everything else is byte-identical: P3M-10k first 500 images from
`nobg/P3M-10K`, weights `ZhengPeng7/BiRefNet` (+ `1038lab/BiRefNet`
fallback), 512×512, batch 2, 80 steps, LR 1e-5 AdamW, bf16, PixLoss + GDT,
loss guard (exit 2 on NaN/inf), checkpoints at step 40 + 80.

## Verification results (42/42 PASS)

- **Structure:** valid nbformat 4 JSON; exactly 5 code cells; no stored
  outputs; no execution counts.
- **Parse:** every code cell compiles as Python (writefile body compiled
  after the magic line; run cell matched exactly to the launch command).
- **Forbidden strings:** no `numpy<2`, no `/kaggle/working`, no `DIS5K`
  anywhere in the notebook.
- **Order:** Drive mount is cell 1 (index 0), before the training cell.
- **Drive path:** CKPT_DIR is the Drive path in the mount cell, the results
  cell, and the script; the script never writes checkpoints under /content.
- **Design unchanged:** all 15 training-design checks pass (dataset, weights
  + fallback, 500/80/2/512/1e-5/40, loss guard, WORK, sys_home_dir, repo URL,
  PixLoss + GDT).
- **Functional test:** the notebook's config-patch block was run against a
  copy of the real local BiRefNet `config.py` — all 5 patched values verified
  (`sys_home_dir='/content'`, `task='General'`, `size=(512,512)`,
  `batch_size=2`, `compile=False`), patched file still parses.

## Bug caught + fixed by verification

The first regex for the task line (`^self\.task = ...`) found **0 matches**:
the line is indented inside `__init__`. Fixed to match + preserve leading
whitespace; the functional test then passed. Without the test, the Colab run
would have aborted at the config-patch assert.

## Notes for the run

- Data layout confirmed against the repo: for task `General`,
  `training_set = datasets_all`, which auto-discovers subdirectories under
  `datasets/dis/General/` — so `TR-P3M-SMOKE/{im,gt}` will be found.
  (Still untested end-to-end: Kaggle v1 died before data loading.)
- The Drive mount on boyzain340 may need a phone tap (as webmasensei did).
- The Kaggle v2 kernel is still QUEUED in parallel; if it starts later it
  validates the Kaggle path too (same script, same seed of work).
- Nothing was run on Colab or Kaggle by this task — notebook file only.
