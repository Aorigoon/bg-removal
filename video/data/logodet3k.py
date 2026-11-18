"""LogoDet-3K loader: real logo crops for the synthetic generator.

LogoDet-3K (Wang et al., 2020): 158,652 images, 3,000 logo categories,
194,261 annotated logo objects. Official repo:
https://github.com/Wangjing1551/LogoDet-3K-Dataset

Sources (in order of preference):
1. Kaggle mirror `lyly99/logodet3k` (3.08 GB, same size as the official
   zip) — attach as a Kaggle dataset, no download needed.
2. Official direct zip: http://123.57.42.89/Dataset_ict/LogoDet-3K.zip
   (3,079,016,292 bytes, verified alive 2026-11-18).
3. Baidu Drive (password 1234) — hard to use outside China, last resort.

IMPORTANT: LogoDet-3K crops are bounding boxes around logos in photos
(e.g. a Nike swoosh on a shoe). They are NOT transparent logos — a crop
contains the logo plus its background. When pasted onto a clean video
they act as opaque "sticker" logos. Semi-transparent watermarks come
from synth_logos.py instead. Both types train the same skill (find the
foreign overlay, remove it, fill the hole).

Annotations are VOC XML in the official layout; YOLO .txt files are also
supported (the julianskobic/logodet-3k-yolo Kaggle mirror).
"""

import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_dataset_root(path: str | Path) -> Path:
    """Find the actual dataset root (handles Kaggle mounts with a subfolder)."""
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"LogoDet-3K path not found: {root}")
    # Kaggle mounts a dataset at /kaggle/input/<slug>/, often with one
    # extra folder level inside.
    candidates = [root, *sorted(p for p in root.iterdir() if p.is_dir())]
    for cand in candidates:
        if any(cand.rglob("*.xml")) or any(cand.rglob("*.txt")):
            return cand
    return root


def _parse_voc_xml(xml_path: Path) -> list[dict]:
    """Parse one VOC annotation file -> list of {label, box}."""
    try:
        tree = ET.parse(xml_path)
    except ET.ParseError:
        return []
    boxes = []
    for obj in tree.getroot().iter("object"):
        name_el = obj.find("name")
        box_el = obj.find("bndbox")
        if name_el is None or box_el is None:
            continue
        try:
            box = tuple(int(float(box_el.find(tag).text)) for tag in
                        ("xmin", "ymin", "xmax", "ymax"))
        except (AttributeError, TypeError, ValueError):
            continue
        boxes.append({"label": name_el.text or "logo", "box": box})
    return boxes


def _parse_yolo_txt(txt_path: Path, img_w: int, img_h: int) -> list[dict]:
    """Parse one YOLO .txt file (class cx cy w h, normalised)."""
    boxes = []
    try:
        lines = txt_path.read_text().strip().splitlines()
    except OSError:
        return boxes
    for line in lines:
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            _, cx, cy, w, h = (float(p) for p in parts[:5])
        except ValueError:
            continue
        x0 = int((cx - w / 2) * img_w)
        y0 = int((cy - h / 2) * img_h)
        x1 = int((cx + w / 2) * img_w)
        y1 = int((cy + h / 2) * img_h)
        boxes.append({"label": parts[0], "box": (x0, y0, x1, y1)})
    return boxes


def iter_annotations(root: str | Path):
    """Yield (image_path, boxes) for every annotated image found."""
    root = find_dataset_root(root)
    for xml_path in sorted(root.rglob("*.xml")):
        img_path = None
        for ext in IMAGE_EXTS:
            cand = xml_path.with_suffix(ext)
            if cand.exists():
                img_path = cand
                break
        if img_path is None:
            continue
        boxes = _parse_voc_xml(xml_path)
        if boxes:
            yield img_path, boxes
    for txt_path in sorted(root.rglob("*.txt")):
        # YOLO annotations sit next to the image with the same stem.
        img_path = None
        for ext in IMAGE_EXTS:
            cand = txt_path.with_suffix(ext)
            if cand.exists():
                img_path = cand
                break
        if img_path is None:
            continue
        try:
            with Image.open(img_path) as im:
                w, h = im.size
        except OSError:
            continue
        boxes = _parse_yolo_txt(txt_path, w, h)
        if boxes:
            yield img_path, boxes


def build_logo_bank(
    root: str | Path,
    out_dir: str | Path,
    max_logos: int = 5000,
    min_size: int = 16,
    max_frac: float = 0.6,
    seed: int = 0,
) -> dict:
    """Crop logo boxes from LogoDet-3K into a bank of PNGs + manifest.

    Returns a stats dict: {images_seen, boxes_seen, logos_saved, ...}.
    Crops are saved opaque (RGB); the generator treats them as stickers.
    """
    rng = random.Random(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    stats = {"images_seen": 0, "boxes_seen": 0, "logos_saved": 0, "skipped": 0}

    items = list(iter_annotations(root))
    rng.shuffle(items)
    for img_path, boxes in items:
        if stats["logos_saved"] >= max_logos:
            break
        stats["images_seen"] += 1
        try:
            img = Image.open(img_path).convert("RGB")
        except OSError:
            continue
        w, h = img.size
        for box in boxes:
            stats["boxes_seen"] += 1
            if stats["logos_saved"] >= max_logos:
                break
            x0, y0, x1, y1 = box["box"]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w, x1), min(h, y1)
            bw, bh = x1 - x0, y1 - y0
            if bw < min_size or bh < min_size:
                stats["skipped"] += 1
                continue
            if bw > max_frac * w or bh > max_frac * h:
                stats["skipped"] += 1
                continue
            crop = img.crop((x0, y0, x1, y1))
            name = f"logodet_{stats['logos_saved']:05d}.png"
            crop.save(out / name)
            manifest.append({
                "file": name,
                "source": str(img_path),
                "label": box["label"],
                "box": [x0, y0, x1, y1],
                "size": [bw, bh],
            })
            stats["logos_saved"] += 1

    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    stats["manifest"] = str(out / "manifest.json")
    return stats


def load_logo_bank(bank_dir: str | Path) -> list[Image.Image]:
    """Load all PNG crops in a bank directory as RGBA images."""
    bank = Path(bank_dir)
    logos = []
    for png in sorted(bank.glob("*.png")):
        try:
            logos.append(Image.open(png).convert("RGBA"))
        except OSError:
            continue
    return logos
