"""Fill the hole left after an object is removed, with plausible background.

Primary fill is MI-GAN (https://github.com/Picsart-AI-Research/MI-GAN),
5.95M params, run as the official ONNX pipeline (migan_pipeline_v2.onnx,
512 Places2) from the repo author's Hugging Face page. Licence, checked
2026-11-22 from upstream: code MIT (LICENSE) AND weights MIT
(LICENSE-WEIGHTS, same MIT text, Copyright (c) 2024 Picsart AI Research).
If the weights are missing or fail to load, falls back to classical
multi-scale OpenCV Telea inpainting (no model, no weights).

Licence note on LaMa (2026-11-22, checked from upstream): the LaMa repo
(https://github.com/advimman/lama) is Apache-2.0 for its CODE, but upstream
states NO licence for the released weights/checkpoints, so LaMa weights
are NOT used here.

fill_hole_verified() adds a Fill Checker: after a fill it scores the
result (damage to untouched pixels just outside the hole, flatness of
the hole interior, seam strength) and, when the first method fails the
check, retries with the other method and keeps the lower-penalty one.

diffusion_fill() inpaints with FLUX.2-klein-4B (Apache-2.0, NOT the
non-commercial klein-9B) via diffusers — the only fill here that can
reconstruct anatomy behind a removed object. It needs a CUDA GPU
(~13 GB VRAM) and raises a clear RuntimeError without one; on a
GPU-less machine run finetune/flux_fill_bag_demo.ipynb on Colab.
"""

import os

import cv2
import numpy as np

_COARSE_MAX = 256   # longest side of the coarsest Telea pyramid level
_DILATE_PX = 3      # eat the fringe the cut mask leaves around the object
_FEATHER_SIGMA = 5  # px over which the fill blends into the real image
# Fill Checker: the ring starts 15 px out (Telea's feather legitimately
# blends inside that) and runs to 25 px out; damage beyond it is real.
_RING_INNER = 15
_RING_OUTER = 25
_RING_BAR = 5.0     # mean abs diff in the ring above this = damaged pixels
_FLAT_BAR = 0.20    # hole interior gradient / ring gradient below this = flat smear
_FLUX_MODEL = "black-forest-labs/FLUX.2-klein-4B"  # Apache-2.0; NOT klein-9B
# Default weights: weights/ next to the agentic/ package.
_DEFAULT_WEIGHTS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "weights", "migan_pipeline_v2.onnx")

_SESSION = {"path": None, "session": None}  # cached ONNX session
_PIPE = {"pipe": None}  # cached FLUX inpaint pipeline (GPU machines only)


def _dilate_hole(hole):
    """Dilate 3 px: the cut mask's edge usually keeps a rim of the object."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (2 * _DILATE_PX + 1, 2 * _DILATE_PX + 1))
    return cv2.dilate(hole.astype(np.uint8), kernel).astype(bool)


def _fill_with(image, hole, method, weights_path=None):
    """One fill attempt with the named method. Returns HxWx3 uint8 RGB.

    hole is already dilated. Raises on failure (missing weights, bad
    session) so the caller can try the other method. "migan" hard-cuts
    at the hole edge (the pipeline blends its own seam internally);
    "telea" feathers the seam with a Gaussian alpha.
    """
    if method == "migan":
        weights = weights_path or _DEFAULT_WEIGHTS
        if not os.path.exists(weights):
            raise FileNotFoundError(weights)
        filled = _migan_fill(image, hole, weights)
        # Hard-cut, no extra feather: a wide feather would leak the
        # removed object back through narrow parts of the hole (legs,
        # hair strands), where the blurred alpha never reaches 1.
        out = image.copy()
        out[hole] = filled[hole]
        return out
    if method == "telea":
        filled = _telea_fill(image, hole)
        alpha = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), _FEATHER_SIGMA)
        alpha = alpha[..., None]
        out = (filled.astype(np.float32) * alpha
               + image.astype(np.float32) * (1.0 - alpha))
        return np.clip(out, 0, 255).astype(np.uint8)
    raise ValueError(f"unknown fill method: {method!r}")


def _get_session(weights_path):
    """Lazily import onnxruntime and load (once) the MI-GAN pipeline."""
    import onnxruntime as ort  # lazy: importing fill.py must stay light

    if _SESSION["session"] is not None and _SESSION["path"] == weights_path:
        return _SESSION["session"]
    session = ort.InferenceSession(weights_path,
                                   providers=["CPUExecutionProvider"])
    _SESSION["path"] = weights_path
    _SESSION["session"] = session
    return session


def _migan_fill(image, hole, weights_path):
    """MI-GAN ONNX pipeline fill. Returns HxWx3 uint8 RGB, same size.

    The pipeline takes uint8 image (NCHW) and uint8 mask (255 = known,
    0 = hole) and does its own crop/resize-to-512/blend internally.
    """
    session = _get_session(weights_path)
    # Pipeline mask convention: 255 known, 0 hole — inverse of hole_mask.
    mask = np.where(hole, 0, 255).astype(np.uint8)[None, None]
    img = np.transpose(image, (2, 0, 1))[None]  # HWC RGB -> NCHW
    result = session.run(None, {"image": img, "mask": mask})[0]
    filled = np.transpose(result[0], (1, 2, 0))  # NCHW -> HWC RGB
    if filled.shape[:2] != image.shape[:2]:
        filled = cv2.resize(filled, (image.shape[1], image.shape[0]),
                            interpolation=cv2.INTER_CUBIC)
    return filled.astype(np.uint8)


def _telea_fill(image, hole):
    """Classical fallback: multi-scale OpenCV Telea inpainting."""
    h, w = image.shape[:2]
    # Inpaint at low res, where Telea sees the whole scene, so the fill
    # carries the global colour gradients; then upsample. cv2.inpaint is
    # channel-order agnostic, so no RGB/BGR conversion is needed.
    scale = min(1.0, _COARSE_MAX / max(h, w))
    cw, ch = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    small_img = cv2.resize(image, (cw, ch), interpolation=cv2.INTER_AREA)
    small_hole = cv2.resize(hole.astype(np.uint8), (cw, ch),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
    filled_small = cv2.inpaint(small_img, small_hole.astype(np.uint8) * 255,
                               3, cv2.INPAINT_TELEA)
    return cv2.resize(filled_small, (w, h), interpolation=cv2.INTER_CUBIC)


def fill_hole(image, hole_mask, weights_path=None, device="cpu"):
    """Fill the hole with plausible background. Returns HxWx3 uint8 RGB.

    image: HxWx3 uint8 RGB numpy. hole_mask: bool (H, W), True = hole.
    weights_path: MI-GAN ONNX pipeline file; default weights/
    migan_pipeline_v2.onnx next to the package. Missing/unloadable
    weights fall back to Telea. device is accepted for API shape; the
    ONNX session is CPU-only.
    """
    h, w = image.shape[:2]
    hole = hole_mask.astype(bool)
    if not hole.any():
        return image.copy()
    hole = _dilate_hole(hole)
    try:
        return _fill_with(image, hole, "migan", weights_path)
    except Exception:
        return _fill_with(image, hole, "telea", weights_path)


def _grad_energy(gray):
    """Mean Sobel gradient magnitude of a float32 grey image."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def _check_fill(image, filled, hole):
    """Score a fill. Returns a JSON-serialisable dict of scores.

    - ring_damage: mean abs diff vs the original in a ring 15-25 px
      outside the hole. The fill must not touch these pixels at all.
    - flat_ratio: gradient energy inside the hole / in the ring. A
      flat smear has almost no texture where the surroundings do.
    - seam: extra edge strength straddling the hole boundary in the
      filled image vs the original (a hard visible seam scores high).
    - penalty: ring_damage + 50 * flat shortfall + 0.1 * seam. Lower
      is better; used only to pick between two fills.
    - ok: True when the fill passes both hard gates (ring_damage <=
      5.0 and flat_ratio >= 0.20).
    """
    hole = hole.astype(bool)
    diff = np.abs(image.astype(np.float32)
                  - filled.astype(np.float32)).mean(axis=2)
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (2 * _RING_OUTER + 1, 2 * _RING_OUTER + 1))
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                     (2 * _RING_INNER + 1, 2 * _RING_INNER + 1))
    ring = (cv2.dilate(hole.astype(np.uint8), k_out).astype(bool)
            & ~cv2.dilate(hole.astype(np.uint8), k_in).astype(bool))
    ring_damage = float(diff[ring].mean()) if ring.any() else 0.0

    grad = _grad_energy(cv2.cvtColor(filled, cv2.COLOR_RGB2GRAY).astype(np.float32))
    inner_grad = float(grad[hole].mean()) if hole.any() else 0.0
    ring_grad = float(grad[ring].mean()) if ring.any() else 0.0
    flat_ratio = inner_grad / ring_grad if ring_grad > 1e-6 else 1.0

    k_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    edge = (cv2.dilate(hole.astype(np.uint8), k_edge).astype(bool)
            & ~cv2.erode(hole.astype(np.uint8), k_edge).astype(bool))
    if edge.any():
        grad_orig = _grad_energy(
            cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32))
        seam = max(0.0, float(grad[edge].mean() - grad_orig[edge].mean()))
    else:
        seam = 0.0

    penalty = (ring_damage + 50.0 * max(0.0, _FLAT_BAR - flat_ratio)
               + 0.1 * seam)
    return {"ring_damage": round(ring_damage, 3),
            "flat_ratio": round(flat_ratio, 3),
            "seam": round(seam, 3),
            "penalty": round(penalty, 3),
            "ok": bool(ring_damage <= _RING_BAR and flat_ratio >= _FLAT_BAR)}


def fill_hole_verified(image, hole_mask, weights_path=None):
    """Fill the hole, check the result, retry with the other method if
    the check fails. Returns (filled HxWx3 uint8 RGB, report dict).

    Tries MI-GAN first (Telea first when the MI-GAN weights are
    missing). The first method that passes the check wins and the
    other is not run. When the first fails, the second runs too and
    the lower-penalty result is kept. report: {"tried": [...],
    "checks": {method: scores}, "kept": method, "reason": str}.
    Raises RuntimeError when every method fails.
    """
    hole = hole_mask.astype(bool)
    if not hole.any():
        return image.copy(), {"tried": [], "checks": {}, "kept": "none",
                              "reason": "empty hole"}
    hole = _dilate_hole(hole)
    weights = weights_path or _DEFAULT_WEIGHTS
    methods = ["migan", "telea"] if os.path.exists(weights) else ["telea"]
    tried, checks, errors = [], {}, {}
    best = None  # (penalty, method, filled)
    for method in methods:
        tried.append(method)
        try:
            filled = _fill_with(image, hole, method, weights_path)
        except Exception as exc:
            errors[method] = f"{type(exc).__name__}: {exc}"
            continue
        check = _check_fill(image, filled, hole)
        checks[method] = check
        if best is None or check["penalty"] < best[0]:
            best = (check["penalty"], method, filled)
        if check["ok"]:
            break
    if best is None:
        raise RuntimeError(f"all fill methods failed: {errors}")
    penalty, kept, filled = best
    if len(checks) == 1:
        reason = f"{kept} passed the check"
    else:
        reason = (f"{kept} kept (penalty {penalty}, lowest of "
                  f"{ {m: c['penalty'] for m, c in checks.items()} })")
    return filled, {"tried": tried, "checks": checks, "kept": kept,
                    "reason": reason}


def diffusion_fill(image, hole_mask, prompt, seed=0):
    """Diffusion inpaint with FLUX.2-klein-4B (Apache-2.0).

    The only fill here that can reconstruct anatomy (an arm, a hand)
    behind a removed object. Needs a CUDA GPU (~13 GB VRAM) and a
    recent diffusers; raises RuntimeError with a clear message when
    either is missing. Returns HxWx3 uint8 RGB, same size as image.
    """
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "diffusion_fill needs torch with CUDA; torch is not installed. "
            "Run finetune/flux_fill_bag_demo.ipynb on Colab instead.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError(
            "diffusion_fill needs a CUDA GPU (FLUX.2-klein-4B, ~13 GB VRAM); "
            "this machine has no GPU. Run finetune/flux_fill_bag_demo.ipynb "
            "on Colab instead.")
    try:
        from diffusers import Flux2KleinInpaintPipeline
    except ImportError as exc:
        raise RuntimeError(
            "diffusion_fill needs diffusers with Flux2KleinInpaintPipeline "
            "(pip install --upgrade diffusers).") from exc
    from PIL import Image, ImageFilter

    if _PIPE["pipe"] is None:
        pipe = Flux2KleinInpaintPipeline.from_pretrained(
            _FLUX_MODEL, torch_dtype=torch.bfloat16)
        pipe.enable_model_cpu_offload()
        _PIPE["pipe"] = pipe
    hole = _dilate_hole(hole_mask.astype(bool))
    # Soft mask edge (~8 px) so the seam blends; white = repaint.
    mask_soft = Image.fromarray((hole.astype(np.uint8) * 255), "L").filter(
        ImageFilter.GaussianBlur(8))
    kwargs = dict(prompt=prompt, image=Image.fromarray(image),
                  mask_image=mask_soft, num_inference_steps=4,
                  guidance_scale=1.0,
                  generator=torch.Generator("cuda").manual_seed(seed))
    try:
        result = _PIPE["pipe"](padding_mask_crop=32, **kwargs).images[0]
    except TypeError:  # old diffusers without padding_mask_crop
        result = _PIPE["pipe"](**kwargs).images[0]
    filled = np.array(result.convert("RGB"))
    if filled.shape[:2] != image.shape[:2]:
        filled = cv2.resize(filled, (image.shape[1], image.shape[0]),
                            interpolation=cv2.INTER_CUBIC)
    return filled.astype(np.uint8)
