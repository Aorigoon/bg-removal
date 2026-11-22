"""Self-check for the agentic wrapper — tests ONLY the parts that do not
need BiRefNet. Uses numpy / PIL / OpenCV + agentic_bg only. Run:

  ~/workspace/bg-removal-venv/bin/python self_check.py

Checks:
  1. Importing agentic_bg does NOT pull in torch or any BiRefNet code.
  2. Memory: add 4 objects, verify each, none forgotten, retry on failure.
  3. Click-to-region on a synthetic mask (click in blob, click on background).
  4. Checker on a synthetic mask with planted leftover + jagged-edge defects.
  5. Hair refine + Fixer run and keep the mask valid.
  6. Highlight + verify_fill + remove_and_fill with a stub SAM predictor
     (no models; fill falls back to Telea when weights are missing).
     remove_and_fill now runs the Detail agent + verified fill by default,
     so check 6 exercises that wiring through the stub too.
  7. Detail agent (detect_with_details): synthetic disc + thin attached
     line + touching thick blob + separate disc — the line must be
     included, the blob and the separate disc excluded.
  8. Fill Checker + retry (fill_hole_verified) and diffusion_fill's
     clear error on a GPU-less machine.
"""

import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 1. Import must not touch torch / BiRefNet code.
import agentic_bg
assert "torch" not in sys.modules, "agentic_bg imported torch at module level!"
assert not any("birefnet" in m for m in sys.modules), "BiRefNet code got imported!"
print("1. OK — import is BiRefNet-free (no torch, no repo code)")

from agentic_bg import (TaskList, check, click_to_region, fix, look,
                        refine_hair, region_bbox, remove_and_fill,
                        remove_region, verify_fill)
from sam_detect import fill_mask_holes, highlight, predict_point

TMP = tempfile.mkdtemp(prefix="agentic_check_")
rng = np.random.default_rng(7)


def synthetic_mask():
    """400x400 mask: big subject blob + one small stray blob (leftover defect)
    + a jagged-edge strip on the subject's right side."""
    mask = np.zeros((400, 400), dtype=np.float32)
    cv2.ellipse(mask, (200, 200), (110, 140), 0, 0, 360, 1.0, -1)
    cv2.circle(mask, (330, 60), 4, 1.0, -1)  # stray blob: planted leftover
    # Jagged edge: flip random pixels in a band along the right edge.
    band = np.zeros((400, 400), bool)
    band[120:280, 300:312] = True
    noise = rng.random((400, 400)) < 0.5
    mask[band & noise] = 1.0 - mask[band & noise]
    return mask


def synthetic_image():
    img = np.full((400, 400, 3), 200, np.uint8)
    img[100:300, 100:300] = (40, 90, 160)  # rough subject area
    return img


# 2. Memory: 4 objects, verify each, none forgotten, retry on failure.
path = os.path.join(TMP, "task_list.json")
tasks = TaskList(path)
mask = synthetic_mask()
# Two extra separate blobs so all 4 test objects are distinct regions.
cv2.circle(mask, (80, 320), 20, 1.0, -1)
cv2.circle(mask, (320, 330), 18, 1.0, -1)
blobs = [(200, 200, "subject"), (330, 60, "stray"), (80, 320, "blob3"),
         (320, 330, "blob4")]
for x, y, name in blobs:
    region = click_to_region(mask, x, y)
    tasks.add(name, click=(x, y), bbox=region_bbox(region))
assert len(tasks.pending()) == 4, "all 4 objects must start pending"

# Remove 3, leave "blob4" in place -> it must stay pending (retry case).
for e in tasks.entries:
    if e["name"] != "blob4":
        x0, y0, x1, y1 = e["bbox"]
        mask[y0:y1, x0:x1] = 0.0
tasks.verify(mask)
done = {e["name"] for e in tasks.entries if e["status"] == "done"}
pending = {e["name"] for e in tasks.pending()}
assert done == {"subject", "stray", "blob3"}, done
assert pending == {"blob4"}, pending
assert not tasks.verify_all(mask), "final gate must fail while one is pending"

# Retry: now remove it too -> final gate passes, nothing forgotten.
x0, y0, x1, y1 = tasks.pending()[0]["bbox"]
mask[y0:y1, x0:x1] = 0.0
assert tasks.verify_all(mask), "final gate must pass once all are removed"
assert tasks.pending() == [], "no object may be left on the list"

# Persistence: reload from disk, all 4 still there and done.
reloaded = TaskList(path)
assert len(reloaded.entries) == 4 and all(
    e["status"] == "done" for e in reloaded.entries)
print("2. OK — memory: 4 objects, none forgotten, retry + final gate work")

# 3. Click-to-region on the synthetic mask.
mask = synthetic_mask()
region = click_to_region(mask, 200, 200)
assert region is not None and region[200, 200] and not region[60, 330], \
    "click inside subject must return the subject, not the stray blob"
assert region.sum() > 10000, "subject region unexpectedly small"
region = click_to_region(mask, 330, 60)
assert region[60, 330] and region.sum() < 500, "click on stray blob failed"
region = click_to_region(mask, 20, 20)  # background click -> nearest blob
assert region is not None and region[200, 200], \
    "background click must fall back to the nearest foreground region"
assert click_to_region(np.zeros((10, 10), np.float32), 5, 5) is None
print("3. OK — click-to-region: in-blob, stray blob, background fallback, empty")

# 4. Checker finds both planted defects.
image = synthetic_image()
mask = synthetic_mask()
problems = check(image, mask)
kinds = {p["kind"] for p in problems}
assert "leftover" in kinds, f"leftover blob not found: {problems}"
assert "edge" in kinds, f"jagged edge not found: {problems}"
leftover = [p for p in problems if p["kind"] == "leftover"]
assert any(abs(p["bbox"][0] - 326) < 10 for p in leftover), \
    f"planted stray blob not reported as leftover: {leftover}"
print(f"4. OK — checker found {len(problems)} problems: {sorted(kinds)}")

# 5. Looker + hair refine + fixer keep the mask valid.
facts = look(image, mask)
# The jagged-noise band shatters into many tiny specks, so count is > 2;
# the Looker must report them all and pick the ellipse as largest.
assert facts["n_regions"] >= 2, facts
assert facts["largest_bbox"] == [90, 60, 312, 341], facts["largest_bbox"]
refined = refine_hair(image, mask)
assert refined.shape == mask.shape and refined.dtype == np.float32
assert refined.min() >= 0.0 and refined.max() <= 1.0
interior = cv2.erode((mask > 0.5).astype(np.uint8),
                     np.ones((19, 19), np.uint8)).astype(bool)
assert np.allclose(refined[interior], mask[interior]), \
    "refine must not touch the mask interior, only the boundary band"
fixed = fix(image, mask, problems)
assert fixed.shape == mask.shape and fixed.min() >= 0.0 and fixed.max() <= 1.0
assert fixed[60, 330] == 0.0, "fixer must drop the stray leftover blob"
# Removing a region then verifying through the pipeline pieces:
region = click_to_region(mask, 200, 200)
removed = remove_region(mask, region)
assert removed[region].max() == 0.0
print("5. OK — looker / hair refine / fixer / remove_region all valid")

# 6. Highlight + verify_fill + remove_and_fill with a stub SAM predictor.
image = synthetic_image()
mask = synthetic_mask()
hl = highlight(image, mask > 0.5)
assert hl.shape == image.shape and hl.dtype == np.uint8
assert not np.array_equal(hl[mask > 0.5], image[mask > 0.5]), \
    "highlight must change the masked object"
# The 3px outline straddles the boundary, so only pixels well away
# from the mask must be untouched.
far_bg = cv2.erode((~(mask > 0.5)).astype(np.uint8),
                   np.ones((7, 7), np.uint8)).astype(bool)
assert np.array_equal(hl[far_bg], image[far_bg]), \
    "highlight must not touch the background away from the object"
assert verify_fill(image, np.zeros_like(image), mask > 0.5), \
    "a fully changed region must verify as filled"
assert not verify_fill(image, image.copy(), mask > 0.5), \
    "an unchanged region must NOT verify as filled"
# fill_mask_holes: enclosed gap filled, real background untouched.
holed = np.zeros((100, 100), bool)
holed[20:80, 20:80] = True
holed[40:60, 40:60] = False  # enclosed hole
solid = fill_mask_holes(holed)
assert solid[50, 50] and solid[30, 30], "enclosed hole must be filled"
assert not solid[5, 5] and not solid[95, 95], \
    "background outside the mask must stay background"


class _StubPredictor:
    """Fake SAM: 3 nested masks, largest last; scores prefer the smallest
    (mirrors the real jacket-vs-person trap: best-score != whole object)."""

    def set_image(self, image):
        self.shape = image.shape[:2]

    def predict(self, point_coords, point_labels, multimask_output=True,
                box=None):
        h, w = self.shape
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = point_coords[0]
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        masks = np.stack([d2 < 30 ** 2, d2 < 60 ** 2, d2 < 90 ** 2])
        return masks, np.array([0.99, 0.95, 0.90]), None


stub = _StubPredictor()
stub.set_image(image)
picked = predict_point(stub, 200, 200)
# Largest mask is r=90 (area ~25400); best-scored is r=30 (area ~2800).
assert picked.sum() > 20000, \
    "predict_point must pick the LARGEST mask, not the best-scored one"

# Dedicated test image: a red disc on grey, so a correct fill MUST
# change the region's pixels (the uniform synthetic image above would
# fill with the same colour and honestly fail verification).
disc_img = np.full((400, 400, 3), 200, np.uint8)
cv2.circle(disc_img, (200, 200), 90, (255, 0, 0), -1)
out_dir = os.path.join(TMP, "remove_fill")
os.makedirs(out_dir)
tasks2 = TaskList(os.path.join(out_dir, "task_list.json"))
filled, rep = remove_and_fill(
    disc_img, tasks2, stub, clicks=[(200, 200)], names=["disc"],
    fill_weights=os.path.join(TMP, "no-such-weights.onnx"),  # -> Telea
    out_dir=out_dir)
assert rep["fill"] == "verified", rep
assert rep["detail"] is True, rep
assert rep["removed"][0]["fill"] == "telea", rep
assert rep["removed"][0]["verified"], rep
assert rep["all_verified"], rep
assert os.path.exists(os.path.join(out_dir, "disc_highlight.png"))
assert filled.shape == image.shape and filled.dtype == np.uint8
assert tasks2.pending() == [], "filled object must be marked done in memory"
print("6. OK — highlight / verify_fill / remove_and_fill (stub SAM + Telea)")

# 7. Detail agent: strap line included, thick blob + separate disc excluded.
from test_detail import (_BoxStubPredictor, _image as _detail_image, BLOB,
                        DISC, LINE, OTHER)
from sam_detect import detect_with_details

box_stub = _BoxStubPredictor()
box_stub.set_image(_detail_image())
detailed = detect_with_details(box_stub, _detail_image(), 200, 250)
assert np.all(detailed[DISC]), "detail pass must keep the whole base disc"
line_cov = (detailed & LINE).sum() / LINE.sum()
assert line_cov >= 0.95, f"strap line coverage {line_cov:.2f} < 0.95"
assert (detailed & BLOB & ~DISC).sum() == 0, \
    "thick touching blob must NOT be merged in"
assert (detailed & OTHER).sum() == 0, "separate disc must NOT be merged in"
plain = detect_with_details(box_stub, _detail_image(), 330, 120)
assert np.array_equal(plain, predict_point(box_stub, 330, 120)), \
    "isolated object with no attachments must come back unchanged"
print(f"7. OK — Detail agent: strap {line_cov:.0%} included, blob + other "
      f"disc excluded, no-detail click unchanged")

# 8. Fill Checker + retry, and diffusion_fill's clear no-GPU error.
from test_diffusion_fill import (check_scores, diffusion_fill_no_gpu,
                                retry_on_bad_first)

check_scores()
retry_on_bad_first()
diffusion_fill_no_gpu()
print("8. OK — Fill Checker scores + retry, diffusion_fill fails clearly "
      "without a GPU")

print("\nALL SELF-CHECKS PASSED")
print("Not tested here (needs BiRefNet execution approval): cut()")
