"""Test fill.fill_hole against plain OpenCV Telea / NS baselines.

Cases: 05 handbag rectangle hole, 05 full-person hole (BiRefNet mask),
01 full-person hole (BiRefNet mask). Saves a comparison strip per case
plus the fill_hole output alone, and prints CPU seconds per method.

Run from the bg-removal-agentic dir:
    ~/workspace/bg-removal-venv/bin/python agentic/test_fill.py
"""

import os
import time

import cv2
import numpy as np

from fill import fill_hole

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs-fill-test")
os.makedirs(OUT, exist_ok=True)


def load_rgb(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def load_mask(path):
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE) > 127


def baseline(image, hole, method):
    """Plain single-scale OpenCV inpainting (Telea or NS), radius 3."""
    m = hole.astype(np.uint8) * 255
    return cv2.inpaint(image, m, 3, method)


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


def run_case(name, image, hole):
    timings = {}
    results = {}

    t0 = time.perf_counter()
    results["telea"] = baseline(image, hole, cv2.INPAINT_TELEA)
    timings["telea"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    results["ns"] = baseline(image, hole, cv2.INPAINT_NS)
    timings["ns"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    results["fill_hole"] = fill_hole(image, hole)
    timings["fill_hole"] = time.perf_counter() - t0

    assert results["fill_hole"].shape == image.shape
    assert results["fill_hole"].dtype == np.uint8
    # Outside the hole (plus the dilate+feather margin) the image is untouched
    # to within rounding: feather sigma 5 fades out by ~25 px.
    margin = cv2.dilate(hole.astype(np.uint8),
                        np.ones((51, 51), np.uint8)).astype(bool)
    diff = np.abs(results["fill_hole"][~margin].astype(int)
                  - image[~margin].astype(int))
    assert diff.max() <= 1

    cv2.imwrite(os.path.join(OUT, f"{name}_fill_hole.jpg"),
                cv2.cvtColor(results["fill_hole"], cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(OUT, f"{name}_telea.jpg"),
                cv2.cvtColor(results["telea"], cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(OUT, f"{name}_ns.jpg"),
                cv2.cvtColor(results["ns"], cv2.COLOR_RGB2BGR))
    panels = [image, overlay_hole(image, hole), results["telea"],
              results["ns"], results["fill_hole"]]
    cv2.imwrite(os.path.join(OUT, f"{name}_strip.jpg"),
                cv2.cvtColor(strip(panels), cv2.COLOR_RGB2BGR))

    hole_pct = 100.0 * hole.mean()
    print(f"{name}: hole {hole_pct:.1f}% of image | " +
          " | ".join(f"{k} {v:.2f}s" for k, v in timings.items()))
    return timings


def main():
    img05 = load_rgb(os.path.join(ROOT, "test-images/05_person_street.jpg"))
    mask05 = load_mask(os.path.join(ROOT, "outputs-baseline/05_person_street_mask.png"))
    img01 = load_rgb(os.path.join(ROOT, "test-images/01_hair_light_bg.jpg"))
    mask01 = load_mask(os.path.join(ROOT, "outputs-baseline/01_hair_light_bg_mask.png"))

    # Handbag rectangle, from the image: bag spans about x 230-370, y 415-655
    # (click point in outputs-agentic/05_click_handbag/task_list.json is 240, 500).
    bag = np.zeros(img05.shape[:2], dtype=bool)
    bag[415:655, 230:375] = True

    run_case("05_handbag_rect", img05, bag)
    run_case("05_person", img05, mask05)
    run_case("01_person", img01, mask01)
    print("outputs in", OUT)


if __name__ == "__main__":
    main()
