#!/usr/bin/env python3
"""One-off fix (2026-11-22): rebalance mask-type assignment.

BUG: 01_fetch.py assigned mask types by interleaved index, which made
mask type perfectly correlated with source — ALL 500 SAM jobs were P3M
portraits and ALL 500 random jobs were Unsplash scenes. For Design B
(mask-conditioned training) that is a spurious correlation: the model
could learn portrait<->object-mask, scene<->random-mask.

FIX: keep jobs[0:100] (the milestone-1 smoke set) as-is, and reassign
the remaining 900 so each source ends up 250 SAM + 250 random:
- P3M: SAM masks already done stay SAM; of the rest, the first
  (250 - done) stay SAM and the remainder flip to random.
- Unsplash: the first 250 jobs beyond the first 100 flip to SAM, the
  rest stay random.

For jobs flipped random -> SAM, the existing random mask, mask_stats
line and captions line are deleted so the job is redone cleanly as SAM
(including a crop-caption region). Jobs flipped sam -> random have no
mask or caption yet (SAM had not reached them), so only the assignment
changes; run 02_random_masks.py afterwards to generate them.

Idempotent: safe to re-run (a second run changes nothing).
Usage: python3 06_rebalance.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.dirname(HERE)
MASK_DIR = os.path.join(DATA, "masks")

TARGET_PER_SOURCE = 250
KEEP_FIRST = 100


def read_jsonl(path):
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def main():
    with open(os.path.join(DATA, "jobs.json")) as f:
        jobs = json.load(f)
    stats = {r["file"]: r for r in read_jsonl(
        os.path.join(DATA, "mask_stats.jsonl"))}
    caps = {r["file"]: r for r in read_jsonl(
        os.path.join(DATA, "captions.jsonl"))}

    done_sam = {j["file"] for j in jobs
                if stats.get(j["file"], {}).get("mask_type")
                in ("sam", "sam_detail")}
    print(f"SAM masks already done: {len(done_sam)}")

    # How many more SAM jobs each source needs.
    need = {}
    for src in ("p3m", "uns"):
        have = sum(1 for f in done_sam if f.startswith(src + "_"))
        need[src] = TARGET_PER_SOURCE - have
        print(f"{src}: {have} SAM done, need {need[src]} more")

    flipped_to_sam, flipped_to_random = [], []
    for i, j in enumerate(jobs):
        if i < KEEP_FIRST:
            continue  # milestone-1 set is frozen
        if j["file"] in done_sam:
            assert j["mask_type"] == "sam", j
            continue  # already done as SAM: keep
        src = j["source"]
        if need[src] > 0:
            new_type = "sam"
            need[src] -= 1
        else:
            new_type = "random"
        if new_type != j["mask_type"]:
            if new_type == "sam":
                flipped_to_sam.append(j["file"])
            else:
                flipped_to_random.append(j["file"])
            j["mask_type"] = new_type

    # Clean up jobs flipped random -> SAM (redo them cleanly as SAM).
    for fname in flipped_to_sam:
        base = os.path.splitext(fname)[0]
        mp = os.path.join(MASK_DIR, base + ".png")
        if os.path.exists(mp):
            os.remove(mp)
        stats.pop(fname, None)
        caps.pop(fname, None)

    with open(os.path.join(DATA, "jobs.json"), "w") as f:
        json.dump(jobs, f, indent=1)
    with open(os.path.join(DATA, "mask_stats.jsonl"), "w") as f:
        for r in stats.values():
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(DATA, "captions.jsonl"), "w") as f:
        for r in caps.values():
            f.write(json.dumps(r) + "\n")

    from collections import Counter
    c = Counter((j["source"], j["mask_type"]) for j in jobs)
    print(f"flipped to sam: {len(flipped_to_sam)} "
          f"(masks/stats/captions deleted for redo)")
    print(f"flipped to random: {len(flipped_to_random)} "
          f"(run 02_random_masks.py to generate)")
    print(f"final assignment: {dict(c)}")
    print("REBALANCE DONE")


if __name__ == "__main__":
    main()
