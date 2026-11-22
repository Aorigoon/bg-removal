#!/usr/bin/env python3
"""Step 0 / stage 4: build manifest.json + README.md from the current
state of diffusion-data/. Idempotent — re-run any time to refresh.

manifest.json: one entry per triple (file, source, mask_type,
mask_frac, caption, region, complete flag) + a summary block.
README.md: layout, sources, licences, counts, resume instructions.

Usage: python3 05_manifest.py
"""
import json
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.dirname(HERE)
IMG_DIR = os.path.join(DATA, "images")
MASK_DIR = os.path.join(DATA, "masks")


def read_jsonl(path):
    out = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    d = json.loads(line)
                    out[d["file"]] = d
                except Exception:
                    pass
    return out


def main():
    with open(os.path.join(DATA, "jobs.json")) as f:
        jobs = json.load(f)
    stats = read_jsonl(os.path.join(DATA, "mask_stats.jsonl"))
    caps = read_jsonl(os.path.join(DATA, "captions.jsonl"))
    entries, n_complete = [], 0
    for j in jobs:
        base = os.path.splitext(j["file"])[0]
        has_img = os.path.exists(os.path.join(IMG_DIR, j["file"]))
        has_mask = os.path.exists(os.path.join(MASK_DIR, base + ".png"))
        cap = caps.get(j["file"])
        st = stats.get(j["file"], {})
        complete = bool(has_img and has_mask and cap)
        n_complete += int(complete)
        entries.append({
            "file": j["file"],
            "source": j["source"],
            "mask_type": st.get("mask_type", j["mask_type"]),
            "mask_frac": st.get("mask_frac"),
            "caption": cap["caption"] if cap else None,
            "region": cap["region"] if cap else None,
            "complete": complete,
        })
    by_source = Counter(e["source"] for e in entries if e["complete"])
    by_mask = Counter(e["mask_type"] for e in entries if e["complete"])
    summary = {
        "total_jobs": len(jobs),
        "complete_triples": n_complete,
        "complete_by_source": dict(by_source),
        "complete_by_mask_type": dict(by_mask),
        "images_present": sum(1 for j in jobs if os.path.exists(
            os.path.join(IMG_DIR, j["file"]))),
        "masks_present": sum(1 for j in jobs if os.path.exists(
            os.path.join(MASK_DIR,
                         os.path.splitext(j["file"])[0] + ".png"))),
        "captions_present": len(caps),
    }
    with open(os.path.join(DATA, "manifest.json"), "w") as f:
        json.dump({"summary": summary, "triples": entries}, f, indent=1)
    readme = f"""# Diffusion LoRA training data — image + mask + caption triples

Built 2026-11-22 (Step 0 of the full training plan,
`../FULL_TRAINING_PLAN.md` §2.4). Serves both designs: image+caption
pairs train the Design A domain LoRA; masks serve the Design B
mask-conditioned inpainting LoRA.

## Status

- **Complete triples: {summary["complete_triples"]} / {summary["total_jobs"]}**
- By source: {dict(by_source)}
- By mask type: {dict(by_mask)}
- Images present: {summary["images_present"]}, masks present: {summary["masks_present"]}, captions present: {summary["captions_present"]}

## Layout

- `images/` — original images, JPEG, max 512 px long side
  (`p3m_NNNN.jpg` = P3M-10k, `uns_NNNN.jpg` = Unsplash).
- `masks/` — one PNG per image (same basename, 0/255, same size).
- `captions.jsonl` — one JSON line per triple: file, source, caption
  (full image), region (mask-bbox crop caption for SAM masks; the full
  caption for random masks, whose crop is an arbitrary blob BLIP
  hallucinates on), mask_type, mask_frac.
- `mask_stats.jsonl` — mask type + area fraction per image.
- `jobs.json` — canonical interleaved order (p3m, uns, p3m, uns, ...)
  with the mask assignment. The assignment is balanced per source:
  250 SAM + 250 random for P3M and the same for Unsplash (see
  `scripts/06_rebalance.py`). The first 100 jobs are the smoke-test set:
  50 P3M + 50 Unsplash, 50 SAM + 50 random.
- `manifest.json` — all triples + summary counts (regenerate with
  `scripts/05_manifest.py`).
- `scripts/` — the prep pipeline (01 fetch, 02 random masks, 03 SAM
  masks, 04 BLIP captions, 05 this manifest builder, 06 one-off
  mask-assignment rebalance).
- `logs/` — run logs for each stage.

## Known issues

- **First-100 subset is mask-type-correlated by source:** the smoke set
  was built before the rebalance, so its 50 P3M jobs are all SAM and its
  50 Unsplash jobs are all random. The full 1,000 is balanced (250/250
  per source). Design A (image+caption only) is unaffected either way.
- **A few SAM masks cover a background region instead of the object:**
  e.g. `p3m_0020` masked the boat deck rather than the person (the
  largest-mask pick). These are still coherent, in-range inpainting
  regions with clean boundaries; spot-checks put the rate at ~1 in 5
  SAM masks at most.

## Sources and licences (all commercial, no user limit)

| Source | Licence | Role |
|---|---|---|
| P3M-10k train, HF `nobg/P3M-10K` (500) | MIT | Portraits |
| Unsplash, HF mirror `wtcherr/unsplash_10k` (500) | Unsplash Licence | Street + indoor scenes |
| SAM vit-b masks (our `agentic/sam_detect.py`) | Apache-2.0 (model) | Object masks |
| BLIP captions (`Salesforce/blip-image-captioning-base`) | BSD-3-Clause | Captions |

NOT used: DIS5K, SA-1B, LAION, COCO, DAVIS, klein-9B (per plan §2.4).

## Mask rules

- 50% SAM + Detail object masks (a real object: person, bag, chair...),
  50% random masks (brush strokes, rectangles, blobs).
- Every mask covers 5–40% of its image. SAM jobs where no candidate
  point yielded an in-range mask fell back to a random mask and are
  recorded as `random_fallback` in `mask_stats.jsonl`.

## Resume / extend

Every stage is resume-safe (skips finished work):

```
python3 scripts/01_fetch.py        # images (done)
python3 scripts/02_random_masks.py # random masks (done)
python3 scripts/03_sam_masks.py    # SAM masks (~40-50s/image, ~6h for 500)
python3 scripts/04_caption.py      # BLIP captions (watcher; exits when done)
python3 scripts/05_manifest.py     # rebuild this manifest + README
```
"""
    with open(os.path.join(DATA, "README.md"), "w") as f:
        f.write(readme)
    print(f"manifest.json + README.md written: "
          f"{n_complete}/{len(jobs)} complete triples")


if __name__ == "__main__":
    main()
