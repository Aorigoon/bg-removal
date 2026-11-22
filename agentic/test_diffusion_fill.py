"""Tests for fill.fill_hole_verified (Fill Checker + retry) and
fill.diffusion_fill (graceful failure without a GPU).

No models, no GPU, no weights: the retry logic is tested with stub
fills on synthetic images, and diffusion_fill is tested for the
clear error it must raise on a GPU-less machine.

Run from the bg-removal-agentic dir:
    ~/workspace/bg-removal-venv/bin/python agentic/test_diffusion_fill.py
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fill
from fill import _check_fill, diffusion_fill, fill_hole, fill_hole_verified

rng = np.random.default_rng(0)


def noisy_image(h=200, w=200):
    """Textured image: the ring has gradient energy, so flat_ratio is meaningful."""
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def rect_hole(h=200, w=200):
    hole = np.zeros((h, w), dtype=bool)
    hole[70:130, 70:130] = True
    return hole


def ring_of(hole, inner=15, outer=25):
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * outer + 1, 2 * outer + 1))
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * inner + 1, 2 * inner + 1))
    return (cv2.dilate(hole.astype(np.uint8), k_out).astype(bool)
            & ~cv2.dilate(hole.astype(np.uint8), k_in).astype(bool))


def good_fill(image, hole, method, weights_path=None):
    """Stub: textured interior, ring untouched -> passes the check."""
    out = image.copy()
    out[hole] = rng.integers(0, 256, size=(int(hole.sum()), 3), dtype=np.uint8)
    return out


def flat_fill(image, hole, method, weights_path=None):
    """Stub: flat grey interior -> fails the flat_ratio gate."""
    out = image.copy()
    out[hole] = 128
    return out


def ring_damage_fill(image, hole, method, weights_path=None):
    """Stub: textured interior but paints the untouched ring white."""
    out = good_fill(image, hole, method, weights_path)
    out[ring_of(hole)] = 255
    return out


def check_scores():
    """_check_fill scores what it claims on synthetic fills."""
    image, hole = noisy_image(), rect_hole()
    good = _check_fill(image, good_fill(image, hole, "migan"), hole)
    assert good["ok"], f"good fill should pass: {good}"
    assert good["ring_damage"] == 0.0
    flat = _check_fill(image, flat_fill(image, hole, "migan"), hole)
    assert not flat["ok"] and flat["flat_ratio"] < 0.20, f"flat fill: {flat}"
    dmg = _check_fill(image, ring_damage_fill(image, hole, "migan"), hole)
    assert not dmg["ok"] and dmg["ring_damage"] > 5.0, f"ring damage: {dmg}"
    print("check_scores OK:", good, flat, dmg)


def retry_on_bad_first():
    """First method fails the check -> retry with the other, keep the better."""
    image, hole = noisy_image(), rect_hole()
    calls = []

    def stub(img, h, method, weights_path=None):
        calls.append(method)
        return (flat_fill if method == "migan" else good_fill)(img, h, method)

    real = fill._fill_with
    fill._fill_with = stub
    try:
        # weights_path points at a real file so both methods are offered;
        # the stub never touches it.
        filled, report = fill_hole_verified(
            image, hole, weights_path=os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "fill.py"))
    finally:
        fill._fill_with = real
    assert calls == ["migan", "telea"], calls
    assert report["tried"] == ["migan", "telea"], report
    assert report["kept"] == "telea", report
    assert not report["checks"]["migan"]["ok"]
    assert report["checks"]["telea"]["ok"]
    assert filled.shape == image.shape and filled.dtype == np.uint8
    print("retry_on_bad_first OK:", report["reason"])


def no_retry_when_first_passes():
    """First method passes -> the other is never run."""
    image, hole = noisy_image(), rect_hole()
    calls = []

    def stub(img, h, method, weights_path=None):
        calls.append(method)
        return good_fill(img, h, method)

    real = fill._fill_with
    fill._fill_with = stub
    try:
        _, report = fill_hole_verified(image, hole, weights_path=__file__)
    finally:
        fill._fill_with = real
    assert calls == ["migan"], calls
    assert report["kept"] == "migan" and report["tried"] == ["migan"], report
    print("no_retry_when_first_passes OK")


def retry_on_first_raises():
    """First method raises -> fall through to the other, keep it."""
    image, hole = noisy_image(), rect_hole()

    def stub(img, h, method, weights_path=None):
        if method == "migan":
            raise RuntimeError("onnx session broken")
        return good_fill(img, h, method)

    real = fill._fill_with
    fill._fill_with = stub
    try:
        _, report = fill_hole_verified(image, hole, weights_path=__file__)
    finally:
        fill._fill_with = real
    assert report["kept"] == "telea" and report["tried"] == ["migan", "telea"], report
    print("retry_on_first_raises OK")


def all_fail_raises():
    """Both methods fail -> RuntimeError, not a silent bad image."""
    image, hole = noisy_image(), rect_hole()
    real = fill._fill_with
    fill._fill_with = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    try:
        try:
            fill_hole_verified(image, hole, weights_path=__file__)
        except RuntimeError as exc:
            assert "all fill methods failed" in str(exc), exc
        else:
            raise AssertionError("expected RuntimeError")
    finally:
        fill._fill_with = real
    print("all_fail_raises OK")


def missing_weights_only_telea():
    """No MI-GAN weights on disk -> only Telea is tried."""
    image, hole = noisy_image(), rect_hole()
    calls = []

    def stub(img, h, method, weights_path=None):
        calls.append(method)
        return good_fill(img, h, method)

    real = fill._fill_with
    fill._fill_with = stub
    try:
        _, report = fill_hole_verified(image, hole,
                                       weights_path="/nonexistent/migan.onnx")
    finally:
        fill._fill_with = real
    assert calls == ["telea"], calls
    assert report["kept"] == "telea", report
    print("missing_weights_only_telea OK")


def empty_hole():
    """Empty hole -> image copy, kept 'none', no fill attempted."""
    image = noisy_image()
    filled, report = fill_hole_verified(image, np.zeros((200, 200), dtype=bool))
    assert np.array_equal(filled, image) and report["kept"] == "none", report
    print("empty_hole OK")


def fill_hole_still_falls_back():
    """fill_hole() unchanged: missing weights -> real Telea, no model."""
    image, hole = noisy_image(), rect_hole()
    out = fill_hole(image, hole, weights_path="/nonexistent/migan.onnx")
    assert out.shape == image.shape and out.dtype == np.uint8
    assert not np.array_equal(out[hole], image[hole])  # the hole was filled
    print("fill_hole_still_falls_back OK")


def diffusion_fill_no_gpu():
    """diffusion_fill on this GPU-less VM: clear RuntimeError, no crash."""
    image, hole = noisy_image(), rect_hole()
    try:
        diffusion_fill(image, hole, "a test prompt")
    except RuntimeError as exc:
        msg = str(exc)
        assert "CUDA" in msg and "Colab" in msg, msg
        print("diffusion_fill_no_gpu OK:", msg)
    else:
        raise AssertionError("expected RuntimeError on a GPU-less machine")


def main():
    check_scores()
    retry_on_bad_first()
    no_retry_when_first_passes()
    retry_on_first_raises()
    all_fail_raises()
    missing_weights_only_telea()
    empty_hole()
    fill_hole_still_falls_back()
    diffusion_fill_no_gpu()
    print("ALL 9 TESTS PASSED")


if __name__ == "__main__":
    main()
