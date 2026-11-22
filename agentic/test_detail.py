"""Tests for detect_with_details — no models, stub predictor only.

Synthetic scene (400x400): a disc ("bag") with a thin line attached
("strap"), a curved thin arc attached ("loop handle"), a thick blob
touching the disc ("jacket"), and a separate disc nearby ("other
object"). The stub mimics SAM's box prompt: one leaky mask (everything
in the box), one good mask (disc + line in the box), one conservative
mask (disc only). The detail pass must include the line but NOT the
blob or the other disc.

The arc is a long shallow "smile" (elong ~3.2): curved, so its PCA
elongation is far below the strap's straight line, but above the 2.5
floor — it models the 05 handbag's loop handles, whose fused SAM
components measure elong 2.98-3.27. A tight U-loop alone (elong ~1.3)
still fails the shape test; the 05 handles pass because their fused
components are long.

Run: ~/workspace/bg-removal-venv/bin/python test_detail.py
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sam_detect import _thin_attached_parts, detect_with_details, predict_point

H, W = 400, 400


def scene():
    """(disc, line, arc, blob, other) bool masks of the synthetic scene."""
    disc = np.zeros((H, W), bool)
    cv2.circle(disc, (200, 250), 60, True, -1)
    line = np.zeros((H, W), bool)
    cv2.line(line, (200, 190), (200, 60), True, 6)
    arc = np.zeros((H, W), bool)
    cv2.polylines(arc, [np.array([(255, 220), (285, 250), (315, 240)])],
                  False, True, 6)
    blob = np.zeros((H, W), bool)
    cv2.ellipse(blob, (125, 250), (40, 50), 0, 0, 360, True, -1)
    other = np.zeros((H, W), bool)
    cv2.circle(other, (330, 120), 30, True, -1)
    return disc, line, arc, blob, other


DISC, LINE, ARC, BLOB, OTHER = scene()


class _BoxStubPredictor:
    """Fake SAM: point-only prompts return the clicked object; box
    prompts return 3 masks (leaky / good / conservative) with the
    thin line clipped to the box, so expansion rounds reveal more
    of it. Modes: 'normal', 'leak_all' (whole-image candidates),
    'wrong_object' (candidates that miss the click), 'split_votes'
    (the arc is in exactly one mask per round — a different mask
    each round — so it only merges if votes accumulate across
    rounds, as the 05 loop handles do)."""

    def __init__(self, mode="normal"):
        self.mode = mode
        self.shape = (H, W)
        self.box_calls = 0

    def set_image(self, image):
        self.shape = image.shape[:2]

    def _clicked(self, x, y):
        if DISC[y, x]:
            return DISC
        if OTHER[y, x]:
            return OTHER
        if BLOB[y, x]:
            return BLOB
        return np.zeros((H, W), bool)

    def predict(self, point_coords, point_labels, multimask_output=True,
                box=None, **_kw):
        x, y = int(point_coords[0][0]), int(point_coords[0][1])
        obj = self._clicked(x, y)
        if box is None:
            masks = np.stack([obj, obj, obj])
            return masks, np.array([0.9, 0.8, 0.7]), None
        x0, y0, x1, y1 = (int(v) for v in box)
        in_box = np.zeros((H, W), bool)
        in_box[y0:y1, x0:x1] = True
        if self.mode == "leak_all":
            full = np.ones((H, W), bool)
            masks = np.stack([full, full, full])
        elif self.mode == "wrong_object":
            masks = np.stack([OTHER, OTHER, OTHER])
        elif self.mode == "split_votes":
            self.box_calls += 1
            if self.box_calls == 1:
                # Round 0: arc only in the leaky mask (1 vote); the
                # line is in leaky + good (2 votes) so round 0 merges
                # it and the loop continues to round 1.
                leaky = (DISC | LINE | ARC | BLOB | OTHER) & in_box
                good = obj | (LINE & in_box) if obj is DISC else obj
                masks = np.stack([leaky, good, obj])
            elif self.box_calls == 2:
                # Round 1: arc only in the second mask (1 vote) — a
                # different mask than round 0. Accumulated: 2 votes.
                arc_good = obj | (ARC & in_box) if obj is DISC else obj
                masks = np.stack([obj, arc_good, obj])
            else:
                masks = np.stack([obj, obj, obj])
        else:
            leaky = (DISC | LINE | ARC | BLOB | OTHER) & in_box
            good = obj | (LINE & in_box) if obj is DISC else obj
            masks = np.stack([leaky, good, obj])
        return masks, np.array([0.85, 0.95, 0.9]), None


def _image():
    img = np.full((H, W, 3), 200, np.uint8)
    img[DISC] = (30, 30, 30)
    img[LINE] = (30, 30, 30)
    img[ARC] = (30, 30, 30)
    img[BLOB] = (40, 50, 90)
    img[OTHER] = (30, 30, 30)
    return img


def test_strap_included_blob_excluded():
    stub = _BoxStubPredictor()
    stub.set_image(_image())
    base = predict_point(stub, 200, 250)
    assert np.array_equal(base, DISC), "base must be the disc alone"
    out = detect_with_details(stub, _image(), 200, 250)
    assert np.all(out[DISC]), "result must keep the whole base disc"
    line_cov = (out & LINE).sum() / LINE.sum()
    assert line_cov >= 0.95, f"strap line coverage {line_cov:.2f} < 0.95"
    assert (out & BLOB & ~DISC).sum() == 0, \
        "thick touching blob must NOT be merged in"
    assert (out & OTHER).sum() == 0, "separate disc must NOT be merged in"
    print(f"1. OK — strap included ({line_cov:.0%} of line), blob + "
          f"other disc excluded")


def test_no_detail_unchanged():
    stub = _BoxStubPredictor()
    stub.set_image(_image())
    base = predict_point(stub, 330, 120)
    out = detect_with_details(stub, _image(), 330, 120)
    assert np.array_equal(out, base), \
        "isolated object with no attachments must come back unchanged"
    print("2. OK — no-detail click returns the base mask unchanged")


def test_huge_candidate_rejected():
    stub = _BoxStubPredictor(mode="leak_all")
    stub.set_image(_image())
    base = predict_point(stub, 200, 250)
    out = detect_with_details(stub, _image(), 200, 250)
    assert np.array_equal(out, base), \
        "whole-image candidates (>2x base) must be rejected"
    print("3. OK — >2x candidates rejected (area guard)")


def test_click_guard():
    stub = _BoxStubPredictor(mode="wrong_object")
    stub.set_image(_image())
    base = predict_point(stub, 200, 250)
    out = detect_with_details(stub, _image(), 200, 250)
    assert np.array_equal(out, base), \
        "candidates not containing the click must be ignored"
    print("4. OK — candidates missing the click ignored")


def test_deterministic():
    stub = _BoxStubPredictor()
    stub.set_image(_image())
    a = detect_with_details(stub, _image(), 200, 250)
    b = detect_with_details(stub, _image(), 200, 250)
    assert np.array_equal(a, b), "two runs must give identical masks"
    print("5. OK — deterministic")


def test_thin_parts_unit():
    added = LINE | BLOB
    kept = _thin_attached_parts(added, DISC)
    assert (kept & LINE).sum() / LINE.sum() >= 0.95, \
        "thin attached line must be kept"
    assert (kept & BLOB).sum() == 0, "blobby neighbour must be dropped"
    detached = np.zeros((H, W), bool)
    cv2.line(detached, (330, 60), (330, 180), True, 6)
    kept2 = _thin_attached_parts(detached, DISC)
    assert kept2.sum() == 0, "detached thin line must be dropped"
    print("6. OK — _thin_attached_parts: line kept, blob + detached dropped")


def _arc_elong():
    ys, xs = np.where(ARC)
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    evals = np.linalg.eigvalsh(np.cov(pts.T))
    return float(np.sqrt(evals[1] / max(evals[0], 1e-9)))


def test_curved_handle_included():
    """Curved thin arc (elong ~3.2, like the 05 loop handles) must be
    included: it passes the 2.5 floor but would fail the old 3.5."""
    elong = _arc_elong()
    assert 2.5 <= elong < 3.5, \
        f"test arc must sit in [2.5, 3.5), got elong {elong:.2f}"
    stub = _BoxStubPredictor()
    stub.set_image(_image())
    out = detect_with_details(stub, _image(), 200, 250)
    arc_cov = (out & ARC).sum() / ARC.sum()
    assert arc_cov >= 0.95, f"curved handle coverage {arc_cov:.2f} < 0.95"
    assert (out & BLOB & ~DISC).sum() == 0, \
        "thick touching blob must NOT be merged in"
    assert (out & OTHER).sum() == 0, "separate disc must NOT be merged in"
    print(f"7. OK — curved handle included ({arc_cov:.0%}, elong "
          f"{elong:.2f}), blob + other disc excluded")


def test_votes_accumulate_across_rounds():
    """A detail in exactly one mask per round — a different mask each
    round — must still merge: votes accumulate across rounds. (This
    is the 05 upper-loop case: the fused mask holds it in every
    round, the other two never do.)"""
    stub = _BoxStubPredictor(mode="split_votes")
    stub.set_image(_image())
    out = detect_with_details(stub, _image(), 200, 250)
    arc_cov = (out & ARC).sum() / ARC.sum()
    assert arc_cov >= 0.95, \
        f"split-vote arc coverage {arc_cov:.2f} < 0.95 — votes did not " \
        "accumulate across rounds"
    assert (out & BLOB & ~DISC).sum() == 0, \
        "thick touching blob must NOT be merged in"
    assert (out & OTHER).sum() == 0, "separate disc must NOT be merged in"
    print(f"8. OK — split votes accumulate across rounds (arc "
          f"{arc_cov:.0%}), blob + other disc excluded")


if __name__ == "__main__":
    test_strap_included_blob_excluded()
    test_no_detail_unchanged()
    test_huge_candidate_rejected()
    test_click_guard()
    test_deterministic()
    test_thin_parts_unit()
    test_curved_handle_included()
    test_votes_accumulate_across_rounds()
    print("\nALL DETAIL TESTS PASSED")
