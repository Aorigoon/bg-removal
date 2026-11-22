"""Agentic background-removal wrapper v1 around BiRefNet.

Mini-agents are plain functions in this one module. Conventions:

- Images are HxWx3 uint8 RGB numpy arrays.
- Masks are HxW float32 numpy arrays in [0, 1]: 1 = foreground (keep),
  0 = background (remove).
- Only `cut()` touches BiRefNet, and it imports torch + the repo lazily
  inside the function, so importing this module never runs BiRefNet code.
  The BiRefNet call is written against the repo's API as read from
  birefnet/inference.py, config.py and models/birefnet.py and is UNTESTED
  (execution of the repo is blocked pending user approval).
"""

import json
import os

import cv2
import numpy as np

# BiRefNet input size from config.py (wid, hei); ImageNet normalisation from dataset.py.
BIREFNET_SIZE = (1024, 1024)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

VERIFY_THRESHOLD = 0.05   # mean mask in an object's region below this = removed
MAX_ATTEMPTS = 3


# ---------------------------------------------------------------- Looker
def look(image, mask):
    """Report basic scene facts from the image + mask. No new model."""
    h, w = mask.shape
    fg = (mask > 0.5).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    regions = []
    for i in range(1, n_labels):
        x, y, rw, rh, area = stats[i]
        regions.append({"bbox": [int(x), int(y), int(x + rw), int(y + rh)],
                        "area": int(area)})
    regions.sort(key=lambda r: -r["area"])
    return {
        "width": int(w), "height": int(h),
        "fg_coverage": float(fg.mean()),
        "n_regions": len(regions),
        "largest_bbox": regions[0]["bbox"] if regions else None,
        "regions": regions,
    }


# ---------------------------------------------------------------- Cutter
def cut(image, weights_path, repo_dir, device="cuda"):
    """Run BiRefNet once and return the foreground mask, float32 [0, 1].

    Follows birefnet/inference.py: BiRefNet(bb_pretrained=False), final
    prediction model(x)[-1].sigmoid(), bilinear-upsampled to the input size.
    Weights are a .safetensors file (BiRefNet-general); .pth also accepted.
    UNTESTED — do not call until BiRefNet execution is approved.
    """
    import sys
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, os.path.abspath(repo_dir))
    from models.birefnet import BiRefNet  # noqa: E402  (repo code, lazy import)

    h, w = image.shape[:2]
    small = cv2.resize(image, BIREFNET_SIZE, interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(small.astype(np.float32) / 255.0)
    tensor = (tensor.permute(2, 0, 1) - torch.from_numpy(IMAGENET_MEAN)[:, None, None]
              ) / torch.from_numpy(IMAGENET_STD)[:, None, None]
    tensor = tensor.unsqueeze(0).to(device)

    model = BiRefNet(bb_pretrained=False)
    if weights_path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state_dict = load_file(weights_path)
    else:
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    # Same prefix strip as the repo's utils.check_state_dict.
    for prefix in ("module.", "_orig_mod."):
        state_dict = {k[len(prefix):] if k.startswith(prefix) else k: v
                      for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.to(device).eval()

    with torch.no_grad():
        pred = model(tensor)[-1].sigmoid().to(torch.float32)
        pred = F.interpolate(pred, size=(h, w), mode="bilinear", align_corners=True)
    return pred[0, 0].cpu().numpy().astype(np.float32)


# ------------------------------------------------------- Hair specialist
def _guided_filter(guide, src, radius, eps):
    """Edge-preserving smoothing of src using guide (numpy + cv2 box filters)."""
    k = (2 * radius + 1, 2 * radius + 1)
    mean_I = cv2.boxFilter(guide, -1, k)
    mean_p = cv2.boxFilter(src, -1, k)
    mean_Ip = cv2.boxFilter(guide * src, -1, k)
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = cv2.boxFilter(guide * guide, -1, k)
    var_I = mean_II - mean_I * mean_I
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    return cv2.boxFilter(a, -1, k) * guide + cv2.boxFilter(b, -1, k)


def refine_hair(image, mask, band=8, radius=8, eps=1e-3):
    """Refine alpha only in a band around the mask boundary.

    The boundary band is where hair/fur lives. A guided filter re-estimates
    alpha there from the image's own edges; the rest of the mask is untouched.
    """
    fg = (mask > 0.5).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    band_mask = (cv2.dilate(fg, kernel) - cv2.erode(fg, kernel)).astype(bool)
    if not band_mask.any():
        return mask.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    refined = _guided_filter(gray, mask.astype(np.float32), radius, eps)
    out = mask.copy()
    out[band_mask] = refined[band_mask]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------- Checker
def _components(mask, min_area):
    """Small foreground components (area < min_area), largest excluded."""
    fg = (mask > 0.5).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n <= 1:
        return []
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = int(np.argmax(areas)) + 1
    small = []
    for i in range(1, n):
        if i != largest and stats[i, cv2.CC_STAT_AREA] < min_area:
            x, y, w, h = stats[i, :4]
            small.append({"bbox": [int(x), int(y), int(x + w), int(y + h)],
                          "area": int(stats[i, cv2.CC_STAT_AREA])})
    return small


def _jaggedness(tile_mask):
    """Boundary length before vs after smoothing; >0 means jagged."""
    b = (tile_mask > 0.5).astype(np.uint8)
    if b.sum() == 0 or b.sum() == b.size:
        return 0.0
    kernel = np.ones((3, 3), np.uint8)
    rough = (cv2.dilate(b, kernel) - cv2.erode(b, kernel)).sum()
    smooth = (cv2.GaussianBlur(tile_mask, (0, 0), 1.5) > 0.5).astype(np.uint8)
    smooth_len = (cv2.dilate(smooth, kernel) - cv2.erode(smooth, kernel)).sum()
    return float(rough) / max(float(smooth_len), 1.0) - 1.0


def check(image, mask, tile=256, jagged_bar=0.15):
    """Tile-by-tile verification. Returns problem regions, worst first.

    - "leftover": small foreground blob far from the main subject, i.e.
      background the model wrongly kept.
    - "edge": jagged mask boundary inside the tile.
    """
    h, w = mask.shape
    min_area = max(25, int(0.0005 * h * w))
    problems = []
    for comp in _components(mask, min_area):
        x0, y0, x1, y1 = comp["bbox"]
        problems.append({"kind": "leftover",
                         "tile": [x0 // tile * tile, y0 // tile * tile,
                                  min(w, (x0 // tile + 1) * tile),
                                  min(h, (y0 // tile + 1) * tile)],
                         "bbox": comp["bbox"],
                         "score": round(float(comp["area"]) / min_area, 3)})
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            tile_mask = mask[y0:y0 + tile, x0:x0 + tile]
            score = _jaggedness(tile_mask)
            if score > jagged_bar:
                problems.append({"kind": "edge",
                                 "tile": [x0, y0, min(w, x0 + tile), min(h, y0 + tile)],
                                 "bbox": [x0, y0, min(w, x0 + tile), min(h, y0 + tile)],
                                 "score": round(score, 3)})
    problems.sort(key=lambda p: -p["score"])
    return problems


# ------------------------------------------------------------------ Fixer
def fix(image, mask, problems):
    """Fix the Checker's problems: drop leftover blobs, refine bad edges."""
    out = mask.copy()
    h, w = mask.shape
    min_area = max(25, int(0.0005 * h * w))
    if any(p["kind"] == "leftover" for p in problems):
        # Zero every small component (they are all leftovers by definition).
        fg = (out > 0.5).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else []
        largest = int(np.argmax(areas)) + 1 if len(areas) else 0
        for i in range(1, n):
            if i != largest and stats[i, cv2.CC_STAT_AREA] < min_area:
                out[labels == i] = 0.0
    for p in problems:
        if p["kind"] != "edge":
            continue
        x0, y0, x1, y1 = p["bbox"]
        pad = 16
        cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
        cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)
        out[cy0:cy1, cx0:cx1] = refine_hair(image[cy0:cy1, cx0:cx1],
                                            out[cy0:cy1, cx0:cx1])
    return out


# ------------------------------------------------------- Click-to-remove
def click_to_region(mask, x, y):
    """Region (bool array) of the foreground object at/nearest the click.

    Click on foreground -> that connected component. Click on background ->
    the nearest foreground component (by centroid distance).
    Returns None when the mask has no foreground at all.
    """
    h, w = mask.shape
    x = min(max(int(x), 0), w - 1)
    y = min(max(int(y), 0), h - 1)
    fg = (mask > 0.5).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n <= 1:
        return None
    label = labels[y, x]
    if label == 0:
        dists = [((cx - x) ** 2 + (cy - y) ** 2, i)
                 for i, (cx, cy) in enumerate(centroids[1:], start=1)]
        label = min(dists)[1]
    return labels == label


def region_bbox(region):
    ys, xs = np.where(region)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def remove_region(mask, region):
    """Zero the mask inside the region (the object is removed)."""
    out = mask.copy()
    out[region] = 0.0
    return out


# ------------------------------------------------------------------ Memory
class TaskList:
    """Persistent list of objects to remove. Nothing is forgotten.

    Each entry: id, name, click [x, y] or None, bbox or None,
    status "pending"/"done", attempts. An entry becomes "done" only when
    verify() confirms its region is actually removed (mean mask ~ 0);
    otherwise it stays pending and is retried. Saved as JSON after every
    change, via temp file + replace so a crash cannot lose the list.
    """

    def __init__(self, path):
        self.path = path
        self.entries = []
        if os.path.exists(path):
            with open(path) as f:
                self.entries = json.load(f).get("objects", [])

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"objects": self.entries}, f, indent=2)
        os.replace(tmp, self.path)

    def add(self, name, click=None, bbox=None):
        entry = {"id": len(self.entries) + 1, "name": name,
                 "click": list(click) if click else None,
                 "bbox": list(bbox) if bbox else None,
                 "status": "pending", "attempts": 0}
        self.entries.append(entry)
        self.save()
        return entry

    def pending(self):
        return [e for e in self.entries if e["status"] == "pending"]

    def mark_done(self, entry):
        entry["status"] = "done"
        self.save()

    def _region_mean(self, entry, mask):
        """Mean mask value inside the entry's region; None if unlocatable."""
        if entry["bbox"]:
            x0, y0, x1, y1 = entry["bbox"]
            return float(mask[y0:y1, x0:x1].mean())
        if entry["click"]:
            x, y = entry["click"]
            r = 10
            return float(mask[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].mean())
        return None  # name-only entry: no region to check in v1

    def verify(self, mask, threshold=VERIFY_THRESHOLD):
        """Re-check EVERY entry. Done only when its region is removed."""
        changed = False
        for e in self.entries:
            if e["status"] == "done":
                continue
            mean = self._region_mean(e, mask)
            if mean is not None and mean < threshold:
                e["status"] = "done"
                changed = True
        if changed:
            self.save()
        return changed

    def verify_all(self, mask, threshold=VERIFY_THRESHOLD):
        """Final gate: True only when every listed object is verified removed."""
        self.verify(mask, threshold)
        return all(e["status"] == "done" for e in self.entries)


def verify_fill(original, filled, region, min_change=5.0):
    """True when the filled region actually differs from the original.

    The object is verified removed only if its pixels were really
    replaced; a fill that changes nothing (object already looked like
    background) fails honestly. min_change is mean abs diff per channel.
    """
    if not region.any():
        return False
    diff = np.abs(original.astype(np.float32) - filled.astype(np.float32))
    return float(diff[region].mean()) > min_change


def remove_and_fill(image, task_list, predictor, clicks, names=(),
                    fill_weights=None, out_dir=None, use_details=True,
                    fill_method="verified", diffusion_prompt=None):
    """Click -> SAM detect (+ Detail agent) -> highlight -> remove -> fill.

    Returns (filled_image, report). The image is embedded once; each
    click is one SAM detect + one fill, composed sequentially on the
    filled image. Each clicked object becomes a TaskList entry, done
    only when its fill is verified. Highlights are saved to out_dir
    as <name>_highlight.png when out_dir is given.

    use_details: the Detail agent (detect_with_details) adds thin
    attached parts (straps, handles) to SAM's first mask; False uses
    predict_point alone. fill_method: "verified" (Fill Checker +
    retry, MI-GAN/Telea), "plain" (fill_hole, no checker), or
    "diffusion" (FLUX.2-klein-4B inpaint — needs a CUDA GPU, raises
    clearly without one; diffusion_prompt overrides the default
    posture-aware prompt).
    """
    from fill import diffusion_fill, fill_hole, fill_hole_verified
    from sam_detect import (detect_with_details, fill_mask_holes, highlight,
                            predict_point)

    if fill_weights is None:
        fill_weights = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "weights", "migan_pipeline_v2.onnx")

    predictor.set_image(image)
    filled = image.copy()
    report = {"removed": [], "detail": use_details, "fill": fill_method,
              "all_verified": False}
    for i, (x, y) in enumerate(clicks):
        name = names[i] if i < len(names) else f"object_{i + 1}"
        if use_details:
            region = fill_mask_holes(detect_with_details(predictor, image, x, y))
        else:
            region = fill_mask_holes(predict_point(predictor, x, y))
        entry = task_list.add(name, click=(x, y),
                              bbox=region_bbox(region) if region.any() else None)
        entry["attempts"] += 1
        task_list.save()
        info = {"name": name, "click": [int(x), int(y)],
                "bbox": region_bbox(region) if region.any() else None,
                "coverage": round(float(region.mean()), 4), "verified": False}
        if not region.any():
            report["removed"].append(info)
            continue
        if out_dir:
            from PIL import Image as _Image
            _Image.fromarray(highlight(image, region)).save(
                os.path.join(out_dir, f"{name}_highlight.png"))
        if fill_method == "diffusion":
            prompt = diffusion_prompt or (
                f"Photorealistic photo, the {name} has been removed; "
                "reconstruct what was naturally behind it, including any "
                "arm, hand, or body part in a natural posture, matching "
                "the original lighting and style.")
            filled = diffusion_fill(filled, region, prompt)
            info["fill"] = "diffusion"
        elif fill_method == "verified":
            filled, fill_rep = fill_hole_verified(
                filled, region, weights_path=fill_weights)
            info["fill"] = fill_rep["kept"]
            info["fill_report"] = fill_rep
        else:  # "plain": MI-GAN/Telea without the checker
            filled = fill_hole(filled, region, weights_path=fill_weights)
            info["fill"] = ("migan" if os.path.exists(fill_weights)
                            else "telea")
        if verify_fill(image, filled, region):
            task_list.mark_done(entry)
            info["verified"] = True
        report["removed"].append(info)
    report["all_verified"] = all(
        e["status"] == "done" for e in task_list.entries)
    return filled, report


# -------------------------------------------------------------- Pipeline
def process(image, mask, task_list, clicks=(), names=()):
    """Run the agents over a cut mask. Returns (final_mask, report).

    clicks: (x, y) points to remove. names: object names (recorded; a
    name-only entry has no region in v1 and stays pending).
    """
    report = {"look": look(image, mask), "removed": [], "problems": [],
              "all_verified": False}
    for i, (x, y) in enumerate(clicks):
        name = names[i] if i < len(names) else f"object_{i + 1}"
        region = click_to_region(mask, x, y)
        entry = task_list.add(name, click=(x, y),
                              bbox=region_bbox(region) if region is not None else None)
        if region is None:
            continue
        for _ in range(MAX_ATTEMPTS):
            entry["attempts"] += 1
            mask = remove_region(mask, region)
            task_list.save()
            if task_list.verify(mask):
                break
        report["removed"].append(name)
    for name in names[len(clicks):]:
        task_list.add(name)  # name-only: stays pending (no region in v1)
    mask = refine_hair(image, mask)
    problems = check(image, mask)
    report["problems"] = problems
    if problems:
        mask = fix(image, mask, problems)
    report["all_verified"] = task_list.verify_all(mask)
    return mask, report
