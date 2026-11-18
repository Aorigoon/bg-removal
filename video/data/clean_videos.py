"""Clean video sources for synthetic pair generation.

The generator needs CLEAN videos (no logos) to paste logos onto. Three
sources, in order of preference:

1. DAVIS 2017 frames (Kaggle mirror `lennelenne/davis2017`, 833 MB):
   60 train + 30 val videos at 480p, high quality, diverse scenes.
   Layout: <root>/JPEGImages/480p/<video>/<frame>.jpg
2. MP4 files (e.g. UCF101 videos, Kaggle `abdallahwagih/ucf101-videos`):
   read with cv2 (Kaggle kernels have it; the VM does not).
3. Still images + simulated camera motion (Ken Burns pan/zoom): any clean
   image becomes a video clip. Always available as a fallback.

All loaders return frames as uint8 numpy arrays (T, H, W, 3).
"""

import random
from pathlib import Path

import numpy as np
from PIL import Image


def list_davis_videos(root: str | Path) -> list[Path]:
    """List DAVIS video folders (JPEGImages/480p/<video>/).

    Handles the official layout (DAVIS/JPEGImages/480p/...) as found in
    the Kaggle mirror lennelenne/davis2017, plus flatter variants.
    """
    root = Path(root)
    for base in (
        root / "DAVIS" / "JPEGImages" / "480p",
        root / "JPEGImages" / "480p",
        root / "DAVIS" / "JPEGImages",
        root / "JPEGImages",
    ):
        if base.exists():
            videos = sorted(
                p for p in base.iterdir()
                if p.is_dir() and list(p.glob("*.jpg"))
            )
            if videos:
                return videos
    # Fallback: any folder in the tree holding >= 8 jpgs (Annotations are
    # .png, so they never match).
    folders = sorted({p.parent for p in root.rglob("*.jpg")})
    return [f for f in folders if len(list(f.glob("*.jpg"))) >= 8]


def load_frame_sequence(folder: str | Path, start: int, length: int,
                        size: tuple[int, int]) -> np.ndarray:
    """Load `length` consecutive frames from an image folder, resized."""
    files = sorted(Path(folder).glob("*.jpg")) or sorted(Path(folder).glob("*.png"))
    if not files:
        raise FileNotFoundError(f"no frames in {folder}")
    start = max(0, min(start, len(files) - 1))
    frames = []
    for i in range(length):
        idx = min(start + i, len(files) - 1)  # hold last frame if clip overruns
        with Image.open(files[idx]) as im:
            frames.append(np.array(im.convert("RGB").resize(size, Image.BILINEAR)))
    return np.stack(frames)


def load_mp4_frames(path: str | Path, start: int, length: int,
                    size: tuple[int, int]) -> np.ndarray:
    """Load frames from an mp4 file with cv2 (Kaggle kernels only)."""
    import cv2  # imported here: not installed on the VM

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    last = None
    for _ in range(length):
        ok, frame = cap.read()
        if not ok:
            if last is None:
                cap.release()
                raise OSError(f"no frames readable in {path}")
            frames.append(last)
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
        frames.append(frame)
        last = frame
    cap.release()
    return np.stack(frames)


def frames_from_image(img: Image.Image, length: int, size: tuple[int, int],
                      rng: random.Random, max_pan: float = 0.15) -> np.ndarray:
    """Turn a still image into a clip with a slow Ken Burns pan/zoom.

    Picks a random start crop and end crop (slightly shifted/scaled) and
    interpolates the crop window across frames. Gives the generator
    unlimited clean "videos" from any image collection.
    """
    w, h = img.size
    crop_w = int(w * rng.uniform(0.7, 0.95))
    crop_h = int(crop_w * size[1] / size[0])
    crop_h = min(crop_h, h)
    crop_w = int(crop_h * size[0] / size[1])
    x0 = rng.randint(0, max(0, w - crop_w))
    y0 = rng.randint(0, max(0, h - crop_h))
    dx = rng.uniform(-max_pan, max_pan) * w
    dy = rng.uniform(-max_pan, max_pan) * h
    zoom = rng.uniform(0.9, 1.1)
    frames = []
    for t in range(length):
        f = t / max(length - 1, 1)
        cw = int(crop_w * (1 + (zoom - 1) * f))
        ch = int(crop_h * (1 + (zoom - 1) * f))
        cx = int(x0 + dx * f)
        cy = int(y0 + dy * f)
        cx = max(0, min(cx, w - cw))
        cy = max(0, min(cy, h - ch))
        crop = img.crop((cx, cy, cx + cw, cy + ch)).resize(size, Image.BILINEAR)
        frames.append(np.array(crop.convert("RGB")))
    return np.stack(frames)
