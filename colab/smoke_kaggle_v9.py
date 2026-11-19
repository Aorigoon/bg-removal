#!/usr/bin/env python3
"""CPU smoke test for kaggle_train_v9.py (the Kaggle CPU kernel).

Checks the Kaggle-specific logic WITHOUT training (no GPU, no real data):
  1. Module imports; DEVICE == "cpu"; paths resolve to /kaggle/...
  2. setup_data with fake inputs:
     a. DAVIS frames (extracted layout, as in lennelenne/davis2017)
     b. crops as LOOSE PNGs (the real logodet3k-crops layout)
     c. crops as a ZIP (fallback layout)
     d. no crops at all -> procedural fallback (crops_ok False)
  3. check_v7_checkpoint fail-fast: missing -> AssertionError, small
     file -> AssertionError, sparse 101 MB file -> passes.
  4. setup_logging tee: stdout + stderr both land in the log file.
  5. Source hygiene: no google.colab / drive.mount / /content /
     MyDrive / gdown / drive.google.com / CHECKPOINT_URL anywhere.
  6. v9_losses still finite on dummy input (loss survived the transform).
  7. kernel-metadata.json: id, code_file, 3 dataset sources.

Fixtures live under /kaggle (created by this test, removed at the end —
/kaggle does not exist on this VM otherwise). The 101 MB checkpoint
fixture is a SPARSE file (truncate, no disk usage).

Run: ~/workspace/bg-removal-venv/bin/python smoke_kaggle_v9.py
"""

import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

KAGGLE_ROOT = Path("/kaggle")
INPUT = KAGGLE_ROOT / "input"
DAVIS_IN = INPUT / "davis2017"
CROPS_IN = INPUT / "logodet3k-crops"
CKPT_IN = INPUT / "checkpoint-v7"

PASS = []


def check(name, cond, extra=""):
    assert cond, f"FAIL: {name} {extra}"
    PASS.append(name)
    print(f"  ok: {name} {extra}")


def make_jpg(path, color=(200, 100, 50)):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 24), color).save(path, "JPEG")


def make_png(path, color=(10, 200, 90, 255)):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (24, 16), color).save(path, "PNG")


def main():
    assert not KAGGLE_ROOT.exists(), "/kaggle already exists — refusing to touch it"
    try:
        # --- fixtures: DAVIS frames (extracted layout) ----------------
        for vid in ("bear", "bmx-trees"):
            for i in range(10):
                make_jpg(DAVIS_IN / "DAVIS" / "JPEGImages" / "480p" / vid / f"{i:05d}.jpg")
        # --- fixtures: crops as LOOSE PNGs (real dataset layout) -----
        for i in range(120):
            make_png(CROPS_IN / f"logodet_{i:05d}.png")

        import kaggle_train_v9 as k  # noqa: E402  (creates /kaggle/working/v9)

        print("== 1. import + config ==")
        check("DEVICE is cpu", k.DEVICE == "cpu", f"(got {k.DEVICE!r})")
        check("WORK", k.WORK == Path("/kaggle/working/v9"), str(k.WORK))
        check("OUT", k.OUT == Path("/kaggle/working/v9/output"), str(k.OUT))
        check("V7_CKPT is the dataset path",
              k.V7_CKPT == Path("/kaggle/input/checkpoint-v7/checkpoint_v7.pt"),
              str(k.V7_CKPT))
        check("V9_CKPT", k.V9_CKPT == Path("/kaggle/working/v9/checkpoint_v9.pt"))
        check("CROPS_ZIP", k.CROPS_ZIP == Path("/kaggle/input/logodet3k-crops/logodet3k_crops.zip"))
        check("CROPS_IN", k.CROPS_IN == CROPS_IN)

        print("== 2a. setup_data: DAVIS frames + loose PNG crops ==")
        crops_ok, crops_dir, davis_dir = k.setup_data()
        check("crops_ok True (loose PNGs)", crops_ok is True)
        check("crops_dir is the input dir (no extraction)", Path(crops_dir) == CROPS_IN,
              str(crops_dir))
        check("davis_dir is the input dir", Path(davis_dir) == DAVIS_IN, str(davis_dir))
        folders = k.find_frame_folders(davis_dir)
        check("find_frame_folders finds 2 videos", len(folders) == 2, str(folders))

        print("== 2b. setup_data: crops as a ZIP ==")
        shutil.rmtree(CROPS_IN)
        CROPS_IN.mkdir(parents=True)
        tmp_pngs = Path("/tmp/smoke_kaggle_pngs")
        if tmp_pngs.exists():
            shutil.rmtree(tmp_pngs)
        tmp_pngs.mkdir(parents=True)
        for i in range(120):
            make_png(tmp_pngs / f"logodet_{i:05d}.png")
        with zipfile.ZipFile(CROPS_IN / "logodet3k_crops.zip", "w") as zf:
            for p in sorted(tmp_pngs.glob("*.png")):
                zf.write(p, arcname=p.name)
        crops_ok, crops_dir, davis_dir = k.setup_data()
        check("crops_ok True (zip)", crops_ok is True)
        check("crops_dir is WORK/crops (extracted)", Path(crops_dir) == k.WORK / "crops",
              str(crops_dir))
        check("extracted PNGs >= 100",
              len(list(Path(crops_dir).rglob("*.png"))) >= 100)

        print("== 2c. setup_data: no crops -> procedural fallback ==")
        shutil.rmtree(CROPS_IN)
        shutil.rmtree(k.WORK / "crops")
        crops_ok, crops_dir, davis_dir = k.setup_data()
        check("crops_ok False (no crops)", crops_ok is False)

        print("== 3. check_v7_checkpoint fail-fast ==")
        try:
            k.check_v7_checkpoint()
            raise SystemExit("FAIL: missing checkpoint did not raise")
        except AssertionError as e:
            check("missing checkpoint raises", "FAIL FAST" in str(e))
        CKPT_IN.mkdir(parents=True, exist_ok=True)
        (CKPT_IN / "checkpoint_v7.pt").write_bytes(b"tiny")
        try:
            k.check_v7_checkpoint()
            raise SystemExit("FAIL: tiny checkpoint did not raise")
        except AssertionError as e:
            check("tiny checkpoint (<100MB) raises", "< 100 MB" in str(e))
        # Sparse 101 MB file: truncate takes no disk space.
        with open(CKPT_IN / "checkpoint_v7.pt", "wb") as f:
            f.truncate(101_000_000)
        assert (CKPT_IN / "checkpoint_v7.pt").stat().st_size == 101_000_000
        k.check_v7_checkpoint()  # must NOT raise
        check("101 MB checkpoint passes", True)
        (CKPT_IN / "checkpoint_v7.pt").unlink()

        print("== 4. setup_logging tee ==")
        log_path = Path("/tmp/smoke_kaggle_log.txt")
        old_out, old_err = sys.stdout, sys.stderr
        try:
            fh = k.setup_logging(log_path)
            print("TEE_STDOUT_MARKER")
            print("TEE_STDERR_MARKER", file=sys.stderr)
        finally:
            sys.stdout, sys.stderr = old_out, old_err
            fh.close()
        log_text = log_path.read_text()
        check("stdout tee'd to log", "TEE_STDOUT_MARKER" in log_text)
        check("stderr tee'd to log", "TEE_STDERR_MARKER" in log_text)
        check("main() installs the tee at WORK/training_log.txt",
              'setup_logging(WORK / "training_log.txt")' in (HERE / "kaggle_train_v9.py").read_text())

        print("== 5. source hygiene ==")
        src = (HERE / "kaggle_train_v9.py").read_text()
        for banned in ("google.colab", "drive.mount", "/content", "MyDrive",
                       "gdown", "drive.google.com", "CHECKPOINT_URL", "PLACEHOLDER"):
            check(f"no {banned!r} in script", banned not in src)
        check("no GPU assert", "cuda.is_available" not in src)

        print("== 6. v9_losses finite (loss survived the transform) ==")
        import torch  # noqa: E402
        clean_dummy = torch.rand(2, 3, 32, 32)
        pred = torch.rand(2, 1, 32, 32)
        mask_gt = (torch.rand(2, 1, 32, 32) > 0.5).float()
        total, parts = k.v9_losses((clean_dummy, pred, None), {"mask": mask_gt})
        check("loss finite", torch.isfinite(total).item(), f"total={total.item():.3f}")
        check("loss parts present",
              {"bce", "dice", "amp", "fp"} <= set(parts), str(sorted(parts)))

        print("== 7. kernel-metadata.json ==")
        meta = json.loads((HERE / "kernel-metadata.json").read_text())
        check("kernel id", meta["id"] == "zainislamicstudio/bg-removal-v9-cpu")
        check("code_file", meta["code_file"] == "kaggle_train_v9.py")
        check("CPU kernel (no GPU/TPU)",
              meta["enable_gpu"] is False and meta["enable_tpu"] is False)
        check("internet on", meta["enable_internet"] is True)
        check("3 dataset sources incl. checkpoint-v7",
              meta["dataset_sources"] == ["lennelenne/davis2017",
                                          "zainislamicstudio/logodet3k-crops",
                                          "zainislamicstudio/checkpoint-v7"],
              str(meta["dataset_sources"]))

        print(f"\nsmoke_kaggle_v9.py OK — {len(PASS)} checks passed")
    finally:
        shutil.rmtree(KAGGLE_ROOT, ignore_errors=True)
        shutil.rmtree("/tmp/smoke_kaggle_pngs", ignore_errors=True)
        for f in ("/tmp/smoke_kaggle_log.txt",):
            try:
                os.unlink(f)
            except FileNotFoundError:
                pass


if __name__ == "__main__":
    main()
