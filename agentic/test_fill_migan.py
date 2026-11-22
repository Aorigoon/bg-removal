"""Test fill.fill_hole with MI-GAN vs the Telea fallback, side by side.

Same 3 cases as test_fill.py: 05 handbag rectangle hole, 05 full-person
hole (BiRefNet mask), 01 full-person hole (BiRefNet mask). Saves per case
a MI-GAN output, a Telea-fallback output (forced via a nonexistent
weights path), and a comparison strip. Prints CPU seconds per method;
the first MI-GAN call includes one-off session load, timed separately.

Run from the bg-removal-agentic dir:
    ~/workspace/bg-removal-venv/bin/python agentic/test_fill_migan.py
"""

import os
import time

import cv2
import numpy as np

import fill
from fill import fill_hole

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs-fill-test")
os.makedirs(OUT, exist_ok=True)
NO_WEIGHTS = os.path.join(ROOT, "weights", "does-not-exist.onnx")


def load_rgb(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def load_mask(path):
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE) > 127


def overlay_hole(image, hole):
    """Original with the hole tinted red, to show what was removed."""
    out = image.copy()
    out[hole] = (out[hole].astype(np.float32) * 0.5
                 + np.array([255, 0, 0], dtype=np.float32) * 0.5).astype(np.uint8)
    return out


def strip(panels, width=320):
    """Side-by-side strip, each panel resized to `width` (same height)."""
    h = int(round(panels[0].shape[0] * width / panels[0].shape[1]))
    small = [cv2.resize(p, (width, h), interpolation=cv2.INTER_AREA)
             for p in panels]
    return np.hstack(small)


def save(name, rgb):
    cv2.imwrite(os.path.join(OUT, name),
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def check_untouched(name, result, image, hole):
    """Outside the hole (+ dilate/feather margin) the image is untouched."""
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    margin = cv2.dilate(hole.astype(np.uint8),
                        np.ones((51, 51), np.uint8)).astype(bool)
    diff = np.abs(result[~margin].astype(int) - image[~margin].astype(int))
    assert diff.max() <= 1, f"{name}: outside-hole diff {diff.max()}"


def run_case(name, image, hole):
    t0 = time.perf_counter()
    telea = fill_hole(image, hole, weights_path=NO_WEIGHTS)
    t_telea = time.perf_counter() - t0

    t0 = time.perf_counter()
    migan = fill_hole(image, hole)
    t_migan = time.perf_counter() - t0

    check_untouched(name + " telea", telea, image, hole)
    check_untouched(name + " migan", migan, image, hole)
    # MI-GAN path hard-cuts at the dilated hole: outside it must be
    # exactly the input, not just within rounding.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    dilated = cv2.dilate(hole.astype(np.uint8), kernel).astype(bool)
    assert np.array_equal(migan[~dilated], image[~dilated]), \
        f"{name}: migan changed pixels outside the hole"

    save(f"{name}_migan.jpg", migan)
    save(f"{name}_telea_fb.jpg", telea)
    panels = [image, overlay_hole(image, hole), telea, migan]
    save(f"{name}_migan_strip.jpg", strip(panels))

    hole_pct = 100.0 * hole.mean()
    print(f"{name}: hole {hole_pct:.1f}% | telea {t_telea:.2f}s | "
          f"migan {t_migan:.2f}s")
    return t_telea, t_migan


def main():
    img05 = load_rgb(os.path.join(ROOT, "test-images/05_person_street.jpg"))
    mask05 = load_mask(os.path.join(ROOT, "outputs-baseline/05_person_street_mask.png"))
    img01 = load_rgb(os.path.join(ROOT, "test-images/01_hair_light_bg.jpg"))
    mask01 = load_mask(os.path.join(ROOT, "outputs-baseline/01_hair_light_bg_mask.png"))

    # Handbag rectangle, same as test_fill.py.
    bag = np.zeros(img05.shape[:2], dtype=bool)
    bag[415:655, 230:375] = True

    # One-off MI-GAN session load, timed apart from per-fill time.
    t0 = time.perf_counter()
    fill._get_session(fill._DEFAULT_WEIGHTS)
    print(f"migan session load: {time.perf_counter() - t0:.2f}s")

    run_case("05_handbag_rect", img05, bag)
    run_case("05_person", img05, mask05)
    run_case("01_person", img01, mask01)
    print("outputs in", OUT)


if __name__ == "__main__":
    main()
