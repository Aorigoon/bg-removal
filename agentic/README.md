# Agentic background-removal wrapper v1

Mini-agents around BiRefNet, in one small module (`agentic_bg.py`) + a thin
CLI (`run.py`). Masks are float32 numpy arrays in [0, 1]: 1 = foreground
(keep), 0 = background (remove). Written with the Ponytail skill (full level):
smallest complete change, no new dependencies beyond numpy / OpenCV / Pillow.

## The agents

| Agent | What it does |
|---|---|
| **Looker** (`look`) | Scene facts from image + mask: size, foreground coverage, number of connected foreground regions, bounding boxes. No model. |
| **Cutter** (`cut`) | Calls BiRefNet once and returns the foreground mask. Written against the repo API (`BiRefNet(bb_pretrained=False)`, `model(x)[-1].sigmoid()`, input resized to 1024×1024 with ImageNet normalisation, output bilinear-upsampled to the original size). Loads `.safetensors` weights (`.pth` also accepted). |
| **Hair specialist** (`refine_hair`) | Refines alpha only in a band around the mask boundary (where hair/fur lives) with a guided filter driven by the image's own edges. Mask interior untouched. |
| **Checker** (`check`) | Tile-by-tile verification. Reports `leftover` (small foreground blob = background wrongly kept) and `edge` (jagged boundary, measured as boundary length before vs after smoothing). Returns problem regions with scores, worst first. |
| **Fixer** (`fix`) | Drops leftover blobs and re-runs the hair refinement on the tiles the Checker flagged. |
| **Memory** (`TaskList`) | Persistent task list of objects to remove, stored in `task_list.json` (written via temp file + replace, so a crash can't lose it). An object becomes `done` only when verification confirms its region is removed (mean mask < 0.05, or `verify_fill` for the remove+fill flow). A final `verify_all()` re-checks EVERY listed object before finishing; anything unverified stays pending and is retried (up to 3 attempts). |
| **Click-to-remove** (`click_to_region`) | Click (x, y) → the connected foreground component at that point, or the nearest one if the click lands on background. The region becomes a task-list entry. Cannot separate touching objects — use SAM (`--object-remove`) for that. |
| **SAM click-to-detect** (`sam_detect.py`) | Click (x, y) → SAM vit-b segments ONLY the clicked object (instance-level: a bag click gives the bag, not the person holding it). Pick rule: the LARGEST of SAM's 3 masks when it is one clean piece (largest component ≥90%, fill ≥0.30), else the best-scored mask — neither fixed rule works for both (a torso click's best-scored mask is just the jacket; a bag click's largest mask leaks into the shopfront). `highlight()` renders the object with a translucent overlay + outline so the user sees exactly what will be removed. |
| **Detail agent** (`detect_with_details`) | After SAM's first mask, re-prompts SAM with an expanding box around the object and merges in thin, elongated, attached parts (straps, handles, strings) that the first mask missed. Guards: candidates must contain the click and stay under 2× the base area; an added pixel must survive the thinness filter in ≥2 votes (votes accumulate across rounds — the box changes each round, so cross-round agreement counts); the merged mask never exceeds 2× the base area. Returns the base mask unchanged when nothing is found, so it can never do worse than `predict_point`. Curved parts pass a relaxed elongation floor (2.5, not 3.5 — a U-shaped handle is nearly isotropic to PCA). On 05 the bag mask grows 12,200 → 15,912 px and now includes the strap up over the shoulder (bbox top y 424 → 299) AND the loop handles (85% of the handle reference, 64 px of hand nicked); the person click is unchanged. Skip with `--no-details`. |
| **Fill Checker** (`fill_hole_verified`) | Fills the hole, scores the result (ring damage / flatness / seam), and retries with the other method when the check fails, keeping the lower-penalty result. Catches mechanical damage (leaks, flat smears, seams) but NOT semantic wrongness — a convincing background texture where an arm belongs still passes. Default fill method; use `--fill-method plain` for the unchecked fill. |
| **Diffusion Fill agent** (`diffusion_fill`) | Inpaints with FLUX.2-klein-4B (Apache-2.0) on a CUDA GPU (~13 GB VRAM) — the only fill that reconstructs anatomy (arm, hand, posture) behind a removed object. Raises a clear error without a GPU and points at the Colab demo `finetune/flux_fill_bag_demo.ipynb`. Use `--fill-method diffusion` (optional `--diffusion-prompt`; default is a posture-aware prompt built from the object name). |
| **Remove + fill** (`remove_and_fill`) | The click-to-remove pipeline: embed once, then per click SAM-detect (+ Detail agent) → save highlight → fill the hole (verified / plain / diffusion) → verify the fill actually changed the region (`verify_fill`) → mark the TaskList entry done. Fills compose sequentially for multiple clicks. |

## How to run

Python: `~/workspace/bg-removal-venv/bin/python` (numpy + OpenCV + Pillow
installed; `opencv-python-headless` was added to this venv for this wrapper).

```bash
cd ~/workspace/bg-removal-agentic/agentic

# Full run with BiRefNet (NOT TESTED — needs approval to execute BiRefNet code)
~/workspace/bg-removal-venv/bin/python run.py --image photo.jpg --out out/

# Remove objects by clicks (names optional, matched in order)
~/workspace/bg-removal-venv/bin/python run.py --image photo.jpg --out out/ \
    --clicks 120,340;500,200 --names hat;sign

# Run everything except BiRefNet, using a ready-made mask (for testing)
~/workspace/bg-removal-venv/bin/python run.py --image photo.jpg \
    --mask mask.png --out out/

# Object remove + fill: SAM detects each click, highlight saved, hole filled
OMP_NUM_THREADS=4 ~/workspace/bg-removal-venv/bin/python run.py \
    --image photo.jpg --out out/ --object-remove \
    --clicks 300,530 --names handbag --device cpu

# Self-check (no BiRefNet needed)
~/workspace/bg-removal-venv/bin/python self_check.py
```

Outputs in `--out`: `cutout.png` (RGBA), `mask.png`, `report.json`,
`task_list.json`. With `--object-remove`: `removed_filled.png` (RGB),
`<name>_highlight.png` per click, `report.json`, `task_list.json`.
Exit code 1 if any listed object is still unverified.

Options: `--weights` (default `../weights/BiRefNet-general.safetensors`),
`--repo` (default `../birefnet`), `--device` (default `cuda`),
`--task-list` (default `<out>/task_list.json`; an existing file is resumed),
`--sam-weights` (default `../weights/sam_vit_b_01ec64.pth`),
`--fill-weights` (default `../weights/migan_pipeline_v2.onnx`),
`--no-details` (skip the Detail agent),
`--fill-method {verified,plain,diffusion}` (default `verified`),
`--diffusion-prompt` (prompt for diffusion fill).

## What is NOT yet tested

- **`cut()` — the BiRefNet integration — is UNTESTED.** The call is written
  from reading `birefnet/inference.py`, `config.py`, `models/birefnet.py` and
  `dataset.py`, but the repo failed an execution-risk check, so no BiRefNet
  code has been run, imported, or installed in this task. It must not be
  called until the user approves executing the repo. (Also: `torch` and
  `safetensors` are not installed in the venv yet — install them when
  execution is approved.)
- Real-photo behaviour of the Checker thresholds (`jagged_bar=0.15`,
  leftover = component < 0.05% of image area) — tuned only on synthetic masks.
- Name-only task entries (no click) are recorded but cannot be located or
  verified in v1 — they stay pending. Locating a named object needs a
  grounding model (v2).

## What the self-check proved

`self_check.py` (all passing): importing the module pulls in no torch and no
BiRefNet code; Memory adds 4 objects, verifies each, forgets none, keeps an
unremoved object pending, retries it, and the final gate passes only when all
are removed (list survives a reload from disk); click-to-region works for a
click inside a blob, on a stray blob, on background (nearest blob), and on an
empty mask (None); the Checker finds a planted leftover blob and a planted
jagged edge; hair refine + Fixer keep the mask valid and the Fixer drops the
stray blob. The CLI was also run end-to-end with a synthetic mask.
