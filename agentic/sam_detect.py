"""SAM click-to-detect: instance-level segmentation for one clicked point.

A click returns ONLY the object under the point (unlike the wrapper's
click_to_region, which returns the whole connected component). Torch and
segment-anything are imported lazily inside load_sam, so importing this
module never loads the model — same convention as agentic_bg.cut.

detect_with_details adds a detail pass: the plain click misses thin
attached parts (a handbag's strap), so it re-prompts SAM with an
expanding box and merges in only thin, elongated, attached pieces.
"""

import cv2
import numpy as np


def load_sam(weights_path, device="cpu"):
    """Load SAM vit-b and return a SamPredictor."""
    import torch
    from segment_anything import SamPredictor, sam_model_registry

    sam = sam_model_registry["vit_b"](checkpoint=weights_path)
    sam.to(device=device)
    sam.eval()
    return SamPredictor(sam)


def _is_clean(mask):
    """True when the mask is one dominant piece, reasonably compact.

    A fragmented mask (bag click's largest: 46 components, fill 0.20)
    means SAM leaked into the surroundings; a clean one (whole person:
    largest piece 92%+, fill 0.44) is the object. Raw component count
    is NOT used — hair alone makes many tiny specks.
    """
    fg = mask.astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    if n <= 1:
        return False
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_frac = float(areas.max()) / max(float(fg.sum()), 1.0)
    ys, xs = np.where(mask)
    bw = int(xs.max()) - int(xs.min()) + 1
    bh = int(ys.max()) - int(ys.min()) + 1
    fill = float(fg.sum()) / max(bw * bh, 1)
    return largest_frac >= 0.90 and fill >= 0.30


def predict_point(predictor, x, y, pick="largest"):
    """Bool mask (H, W) of ONLY the object at the click point.

    Assumes predictor.set_image() was already called (embed once per
    image, predict per point — embedding costs ~40s on CPU, a predict
    ~0.3s). Single foreground point prompt; SAM returns 3 masks.
    pick="largest": the largest mask when it is one clean piece, else
    the best-scored mask (a torso click's best-scored mask is often
    just the jacket, but a bag click's largest mask leaks into the
    shopfront — neither fixed rule works for both). pick="best":
    always the top-scored mask.
    """
    masks, scores, _ = predictor.predict(
        point_coords=np.array([[x, y]]),
        point_labels=np.array([1]),
        multimask_output=True,
    )
    if pick == "best":
        return masks[int(np.argmax(scores))].astype(bool)
    areas = masks.reshape(len(masks), -1).sum(axis=1)
    largest = masks[int(np.argmax(areas))]
    if _is_clean(largest):
        return largest.astype(bool)
    return masks[int(np.argmax(scores))].astype(bool)


def segment_at_point(predictor, image, x, y, pick="largest"):
    """One-shot convenience: embed the image, then predict the point."""
    predictor.set_image(image)
    return predict_point(predictor, x, y, pick=pick)


# Detail pass thresholds (measured on 05_person_street.jpg probe masks):
# the strap scores elong 5.1-7.8, p90 thickness 6.4-7.8, mean 3.3-3.7;
# the jacket chunk fails thickness (p90 17.0, mean 8.9). The handbag's
# LOOP HANDLES are curved, so their PCA elongation is low even though
# they are thin: the fused handle components score elong 2.98-3.27
# (p90 5.0-5.8, mean 2.7-3.1) while the cleanly segmented handle loop
# scores 6.2-6.5. ELONG_MIN is therefore 2.5, not 3.5: a U-shaped
# handle is nearly isotropic to PCA (its mass curves back on itself).
# The known counter-case is a hand chunk at elong 2.6 that passes
# thickness — elongation alone cannot exclude it, so the 2-of-3 vote
# below is what keeps hand pixels out (SAM's 3 masks agree on the real
# handles but disagree on the hand: the fused handle components are
# 75-85% handle pixels and only 4-19% hand pixels, and the per-pixel
# vote keeps the consensus handles while the non-consensus hand pixels
# drop out). One trap the shape filter alone cannot catch: a blobby
# neighbour half-overlapping the base mask leaves a thin crescent in
# the added region, and the crescent itself looks thin + elongated
# (mask2's hand rim: elong 6.4) — that is what the 2-of-3 consensus
# below is for: SAM's 3 masks agree on real details but disagree on
# ambiguous neighbours.
_DETAIL_MIN_AREA = 30       # ignore specks
_DETAIL_ELONG_MIN = 2.5     # PCA elongation sqrt(largest/smallest eigval)
_DETAIL_P90_MAX = 9.0        # 90th percentile of distance transform (px)
_DETAIL_MEAN_DT_MAX = 5.0   # mean distance transform (px)
_DETAIL_MAX_GROWTH = 2.0    # merged mask may never exceed 2x the base area
_DETAIL_MAX_ROUNDS = 4      # box-expansion rounds
_DETAIL_TOUCH_PX = 3        # pixels on a box edge that count as "touching"
_DETAIL_MIN_VOTES = 2       # an added pixel must be kept by >=2 masks


def _thin_attached_parts(added, mask):
    """Bool mask of the components of `added` that are thin, elongated
    structures attached to `mask` (straps, handles, strings). Blobby
    neighbours (a hand, a jacket chunk) fail elongation or thickness
    and are dropped; specks and detached pieces are dropped too."""
    added_u8 = added.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(added_u8, 8)
    keep = np.zeros(mask.shape, bool)
    if n <= 1:
        return keep
    near = cv2.dilate(mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    dt = cv2.distanceTransform(added_u8, cv2.DIST_L2, 5)
    for i in range(1, n):
        if int(stats[i, cv2.CC_STAT_AREA]) < _DETAIL_MIN_AREA:
            continue
        comp = labels == i
        if not (comp & near).any():
            continue
        ys, xs = np.where(comp)
        pts = np.stack([xs, ys], axis=1).astype(np.float64)
        evals = np.linalg.eigvalsh(np.cov(pts.T))
        elong = float(np.sqrt(evals[1] / max(evals[0], 1e-9)))
        d = dt[comp]
        if (elong >= _DETAIL_ELONG_MIN
                and float(np.percentile(d, 90)) <= _DETAIL_P90_MAX
                and float(d.mean()) <= _DETAIL_MEAN_DT_MAX):
            keep |= comp
    return keep


def _touched_sides(mask, box):
    """Which sides of `box` the mask reaches (a 2px band straddling each
    edge; SAM masks are not clipped to the box, so a structure running
    out of the box still crosses its edge band)."""
    x0, y0, x1, y1 = box
    h, w = mask.shape
    sides = set()
    if mask[max(0, y0 - 1):y0 + 2, x0:x1].sum() >= _DETAIL_TOUCH_PX:
        sides.add("top")
    if mask[y1 - 2:min(h, y1 + 1), x0:x1].sum() >= _DETAIL_TOUCH_PX:
        sides.add("bottom")
    if mask[y0:y1, max(0, x0 - 1):x0 + 2].sum() >= _DETAIL_TOUCH_PX:
        sides.add("left")
    if mask[y0:y1, x1 - 2:min(w, x1 + 1)].sum() >= _DETAIL_TOUCH_PX:
        sides.add("right")
    return sides


def detect_with_details(predictor, image, x, y, pick="largest"):
    """Bool mask (H, W) of the clicked object INCLUDING thin attached
    parts (straps, handles, strings) that predict_point misses.

    Assumes predictor.set_image() was already called (same convention
    as predict_point). Starts from predict_point, then re-prompts SAM
    with a box around the object: the box prompt makes SAM group the
    object with its thin attachments, and each round only thin,
    elongated, attached pieces are merged in. The box expands in the
    directions the mask reaches the edge, so a long strap is followed
    however far it runs; expansion stops when nothing new is accepted
    or after 4 rounds. Guards: every candidate must contain the click
    and stay under 2x the base area; an added pixel must survive the
    thinness filter in at least 2 of SAM's 3 masks (they agree on real
    details but disagree on ambiguous neighbours); and the merged mask
    never exceeds 2x the base area. Votes ACCUMULATE across rounds: the
    box changes each round, so a pixel admitted by one mask in round 0
    and one mask in round 1 has two independent pieces of evidence —
    this is what catches curved handles, whose upper loop appears in
    only one mask per round (the fused one) but in that mask in every
    round. Returns the base mask unchanged when no detail is found, so
    it can never do worse than predict_point.
    """
    base = predict_point(predictor, x, y, pick=pick)
    if not base.any():
        return base
    h, w = base.shape
    base_area = int(base.sum())
    ys, xs = np.where(base)
    bx0, by0 = int(xs.min()), int(ys.min())
    bx1, by1 = int(xs.max()) + 1, int(ys.max()) + 1
    step = max(25, int(0.5 * max(bx1 - bx0, by1 - by0)))
    box = [max(0, bx0 - step), max(0, by0 - step),
           min(w, bx1 + step), min(h, by1 + step)]
    mask = base.copy()
    # Votes accumulate across rounds (see docstring): a pixel admitted
    # in round 0 and again in round 1 reaches the 2-vote bar even if
    # each round alone only gave it one vote.
    votes = np.zeros(mask.shape, np.uint8)
    for _ in range(_DETAIL_MAX_ROUNDS):
        masks, _, _ = predictor.predict(
            point_coords=np.array([[x, y]]),
            point_labels=np.array([1]),
            box=np.array(box),
            multimask_output=True,
        )
        for cand in masks:
            cand = cand.astype(bool)
            if not cand[y, x]:
                continue
            if int(cand.sum()) > _DETAIL_MAX_GROWTH * base_area:
                continue
            # Thinness is judged against the BASE mask, not the current
            # one: a strap's last 10px stub alone looks blobby, but as
            # part of the whole attached structure it is clearly thin.
            votes += _thin_attached_parts(cand & ~base, mask)
        new = (votes >= _DETAIL_MIN_VOTES) & ~mask
        if not new.any():
            break
        if int((mask | new).sum()) > _DETAIL_MAX_GROWTH * base_area:
            break
        mask |= new
        sides = _touched_sides(mask, box)
        if not sides:
            break
        old = box[:]
        if "top" in sides:
            box[1] = max(0, box[1] - step)
        if "bottom" in sides:
            box[3] = min(h, box[3] + step)
        if "left" in sides:
            box[0] = max(0, box[0] - step)
        if "right" in sides:
            box[2] = min(w, box[2] + step)
        if box == old:
            break
    return mask


def fill_mask_holes(mask):
    """Fill enclosed holes in a bool mask (non-mask regions not touching
    the image border). SAM leaves gaps where hair crosses the subject
    (01: a 6588px jacket island inside the person mask); without this,
    the fill treats the island as known background and smears its dark
    colours into the hole."""
    inv = (~mask.astype(bool)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inv, 8)
    h, w = mask.shape
    out = mask.astype(bool).copy()
    for i in range(1, n):
        x, y, rw, rh, _area = stats[i]
        touches_border = (x == 0 or y == 0 or x + rw == w or y + rh == h)
        if not touches_border:
            out[labels == i] = True
    return out


def highlight(image, mask, color=(255, 0, 0)):
    """RGB preview: translucent overlay over the whole object + bright outline."""
    mask = mask.astype(bool)
    out = image.astype(np.float32)
    out[mask] = 0.6 * out[mask] + 0.4 * np.array(color, dtype=np.float32)
    out = out.astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, tuple(int(c) for c in color), 3)
    return out
