"""Kaggle data kernel: LogoDet-3K logo bank + synthetic video clips.

Self-contained (Kaggle script kernels run a single file; this mirrors the
repo modules video/data/*.py — same logic, no imports from the repo).

Inputs (attached datasets):
  - lyly99/logodet3k   (LogoDet-3K, 158,652 images)
  - lennelenne/davis2017 (DAVIS 2017 trainval 480p, clean videos)

Outputs (in /kaggle/working, downloadable as kernel output):
  - logo_bank/            LogoDet-3K crops (PNG) + manifest.json
  - synth_logos/          procedural transparent logos (PNG)
  - clips/                30 sample clips (.npz: watermarked/clean/mask)
  - sheets/               contact-sheet PNGs for visual verification
  - DATA_REPORT.json      exact counts + layout notes
"""

import json
import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
N_LOGODET_CROPS = 3000
N_SYNTH_LOGOS = 300
N_CLIPS = 30

def find_input_dir(*names):
    """Find an attached dataset dir under /kaggle/input (any layout).

    Notebook kernels mount datasets at /kaggle/input/<slug>/, but script
    kernels pushed via the API mount them at
    /kaggle/input/datasets/<owner>/<slug>/. Check both (fast: only
    directory listings, no recursive walk of dataset contents).
    """
    for name in names:
        p = INPUT / name
        if p.is_dir():
            return p
    ds = INPUT / "datasets"
    if ds.is_dir():
        for owner in ds.iterdir():
            if not owner.is_dir():
                continue
            for name in names:
                p = owner / name
                if p.is_dir():
                    return p
    return INPUT / names[0]

CLIP_LEN = 16
SIZE = (256, 256)

# ---------------------------------------------------------------- logos

TEXTS = ["SAMPLE", "PREVIEW", "DEMO", "WATERMARK", "DRAFT", "TEST",
         "© 2026", "4K", "HD", "PROOF", "NOT FOR SALE",
         "NOVATEK", "LUMEN", "ORBIT", "PIXEL", "AURA", "VANTA",
         "STOCK", "LICENCED", "GETTY", "SHUTTER", "DREAMSTIME"]
BUG_TEXTS = ["TV", "HD", "4K", "24", "NEWS", "LIVE", "PRO", "MAX"]
_FONT_PATHS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


def _font(size):
    for p in _FONT_PATHS:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _rgba(c, a):
    return (c[0], c[1], c[2], a)


def make_text_logo(rng):
    text = rng.choice(TEXTS)
    font = _font(rng.randint(28, 72))
    tmp = Image.new("RGBA", (8, 8))
    d = ImageDraw.Draw(tmp)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = rng.randint(6, 18)
    img = Image.new("RGBA", (tw + 2 * pad, th + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if rng.random() < 0.45:
        bg = rng.choice([(0, 0, 0), (255, 255, 255), (20, 20, 120), (120, 0, 0)])
        d.rounded_rectangle([0, 0, img.width - 1, img.height - 1],
                            radius=rng.randint(4, 16), fill=_rgba(bg, rng.randint(60, 160)))
    color = rng.choice([(255, 255, 255), (0, 0, 0), (255, 220, 0), (0, 200, 255), (255, 80, 80)])
    if rng.random() < 0.5:
        d.text((pad - bbox[0] + 2, pad - bbox[1] + 2), text, font=font, fill=_rgba((0, 0, 0), 120))
    d.text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=_rgba(color, rng.randint(140, 255)))
    if rng.random() < 0.25:
        img = img.rotate(rng.uniform(-18, 18), expand=True, resample=Image.BICUBIC)
    return img


def make_shape_logo(rng):
    w, h = rng.randint(60, 200), rng.randint(40, 160)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    color = tuple(rng.randint(0, 255) for _ in range(3))
    alpha = rng.randint(120, 255)
    kind = rng.choice(["circle", "ring", "rect", "star", "bar", "triangle"])
    if kind == "circle":
        d.ellipse([4, 4, w - 4, h - 4], fill=_rgba(color, alpha))
    elif kind == "ring":
        d.ellipse([4, 4, w - 4, h - 4], outline=_rgba(color, alpha), width=rng.randint(6, 16))
        d.ellipse([w // 3, h // 3, 2 * w // 3, 2 * h // 3], fill=_rgba(color, alpha))
    elif kind == "rect":
        d.rounded_rectangle([4, 4, w - 4, h - 4], radius=rng.randint(6, 24), fill=_rgba(color, alpha))
    elif kind == "star":
        cx, cy, r = w / 2, h / 2, min(w, h) / 2 - 4
        pts = []
        for i in range(10):
            ang = math.pi * i / 5 - math.pi / 2
            rr = r if i % 2 == 0 else r * 0.45
            pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
        d.polygon(pts, fill=_rgba(color, alpha))
    elif kind == "bar":
        c2 = tuple(rng.randint(0, 255) for _ in range(3))
        for x in range(w):
            t = x / max(w - 1, 1)
            col = tuple(int(color[i] * (1 - t) + c2[i] * t) for i in range(3))
            d.line([(x, 0), (x, h)], fill=_rgba(col, alpha))
    else:
        d.polygon([(w / 2, 4), (w - 4, h - 4), (4, h - 4)], fill=_rgba(color, alpha))
    return img


def make_channel_bug(rng):
    text = rng.choice(BUG_TEXTS)
    font = _font(rng.randint(22, 40))
    tmp = Image.new("RGBA", (8, 8))
    d = ImageDraw.Draw(tmp)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = rng.randint(6, 12)
    img = Image.new("RGBA", (tw + 2 * pad, th + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    bg = rng.choice([(200, 0, 0), (0, 90, 200), (0, 0, 0), (255, 140, 0)])
    d.rounded_rectangle([0, 0, img.width - 1, img.height - 1],
                        radius=rng.randint(4, 10), fill=_rgba(bg, rng.randint(150, 235)))
    d.text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=(255, 255, 255, 255))
    return img


def random_logo(rng):
    r = rng.random()
    if r < 0.45:
        return make_text_logo(rng)
    if r < 0.75:
        return make_shape_logo(rng)
    return make_channel_bug(rng)

# ------------------------------------------------------------ logodet-3k

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _parse_voc(xml_path):
    try:
        tree = ET.parse(xml_path)
    except ET.ParseError:
        return []
    boxes = []
    for obj in tree.getroot().iter("object"):
        name_el, box_el = obj.find("name"), obj.find("bndbox")
        if name_el is None or box_el is None:
            continue
        try:
            box = tuple(int(float(box_el.find(t).text)) for t in ("xmin", "ymin", "xmax", "ymax"))
        except (AttributeError, TypeError, ValueError):
            continue
        boxes.append({"label": name_el.text or "logo", "box": box})
    return boxes


def _parse_yolo(txt_path, iw, ih):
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
        boxes.append({"label": parts[0], "box": (
            int((cx - w / 2) * iw), int((cy - h / 2) * ih),
            int((cx + w / 2) * iw), int((cy + h / 2) * ih))})
    return boxes


def iter_annotations(root):
    root = Path(root)
    for xml_path in sorted(root.rglob("*.xml")):
        img = next((xml_path.with_suffix(e) for e in IMAGE_EXTS
                    if xml_path.with_suffix(e).exists()), None)
        if img is None:
            continue
        boxes = _parse_voc(xml_path)
        if boxes:
            yield img, boxes
    for txt_path in sorted(root.rglob("*.txt")):
        img = next((txt_path.with_suffix(e) for e in IMAGE_EXTS
                    if txt_path.with_suffix(e).exists()), None)
        if img is None:
            continue
        try:
            with Image.open(img) as im:
                w, h = im.size
        except OSError:
            continue
        boxes = _parse_yolo(txt_path, w, h)
        if boxes:
            yield img, boxes


def build_logo_bank(root, out_dir, max_logos, seed=0):
    """Crop logos by streaming shuffled XML paths (no full-dataset parse)."""
    import time as _time
    rng = random.Random(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest, stats = [], {"images_seen": 0, "boxes_seen": 0, "logos_saved": 0, "skipped": 0}
    t0 = _time.time()
    xmls = sorted(Path(root).rglob("*.xml"))
    print(f"    found {len(xmls)} xml files in { _time.time() - t0:.0f}s", flush=True)
    stats["xml_files"] = len(xmls)
    rng.shuffle(xmls)
    for xml_path in xmls:
        if stats["logos_saved"] >= max_logos:
            break
        img_path = next((xml_path.with_suffix(e) for e in IMAGE_EXTS
                         if xml_path.with_suffix(e).exists()), None)
        if img_path is None:
            continue
        boxes = _parse_voc(xml_path)
        if not boxes:
            continue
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
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            bw, bh = x1 - x0, y1 - y0
            if bw < 16 or bh < 16 or bw > 0.6 * w or bh > 0.6 * h:
                stats["skipped"] += 1
                continue
            name = f"logodet_{stats['logos_saved']:05d}.png"
            img.crop((x0, y0, x1, y1)).save(out / name)
            manifest.append({"file": name, "source": str(img_path),
                             "label": box["label"], "box": [x0, y0, x1, y1]})
            stats["logos_saved"] += 1
        if stats["images_seen"] % 500 == 0:
            print(f"    ... {stats['images_seen']} images, {stats['logos_saved']} crops", flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return stats

# ------------------------------------------------------------ clean video

def find_frame_folders(root):
    """Find folders holding a sequence of .jpg frames (DAVIS layout)."""
    root = Path(root)
    folders = []
    for cand in sorted(root.rglob("*.jpg")):
        folders.append(cand.parent)
    # Deduplicate, keep folders with >= 8 frames.
    uniq = sorted(set(folders))
    return [f for f in uniq if len(list(f.glob("*.jpg"))) >= 8]


def load_frames(folder, start, length, size):
    files = sorted(Path(folder).glob("*.jpg")) or sorted(Path(folder).glob("*.png"))
    start = max(0, min(start, len(files) - 1))
    frames = []
    for i in range(length):
        idx = min(start + i, len(files) - 1)
        with Image.open(files[idx]) as im:
            frames.append(np.array(im.convert("RGB").resize(size, Image.BILINEAR)))
    return np.stack(frames)

# ------------------------------------------------------------- generator

def _pick_position(rng, fw, fh, lw, lh, margin=8):
    max_x, max_y = max(margin, fw - lw - margin), max(margin, fh - lh - margin)
    if rng.random() < 0.6:
        corner = rng.choice(["tl", "tr", "bl", "br"])
        return {"tl": (margin, margin), "tr": (max_x, margin),
                "bl": (margin, max_y), "br": (max_x, max_y)}[corner]
    if rng.random() < 0.5:
        edge = rng.choice(["top", "bottom", "left", "right"])
        if edge == "top":
            return rng.randint(margin, max_x), margin
        if edge == "bottom":
            return rng.randint(margin, max_x), max_y
        if edge == "left":
            return margin, rng.randint(margin, max_y)
        return max_x, rng.randint(margin, max_y)
    return rng.randint(margin, max_x), rng.randint(margin, max_y)


class Trajectory:
    def __init__(self, kind, start, frames, fw, fh, lw, lh, rng):
        self.kind, self.start, self.frames = kind, start, frames
        self.max_x, self.max_y = max(0, fw - lw), max(0, fh - lh)
        self._walk = [(0.0, 0.0)]
        vx, vy = rng.uniform(-2, 2), rng.uniform(-2, 2)
        for _ in range(frames):
            vx = max(-3, min(3, vx + rng.uniform(-1.5, 1.5)))
            vy = max(-3, min(3, vy + rng.uniform(-1.5, 1.5)))
            px, py = self._walk[-1]
            self._walk.append((px + vx, py + vy))
        self._drift = (rng.uniform(-60, 60), rng.uniform(-40, 40))
        self._bounce = (rng.uniform(1.5, 4.0), rng.uniform(1.5, 4.0))

    def position(self, t):
        x0, y0 = self.start
        if self.kind == "static":
            x, y = x0, y0
        elif self.kind == "linear":
            f = t / max(self.frames - 1, 1)
            x, y = x0 + self._drift[0] * f, y0 + self._drift[1] * f
        elif self.kind == "bounce":
            x = x0 + 30 * math.sin(t * 0.12 * self._bounce[0])
            y = y0 + 20 * math.sin(t * 0.09 * self._bounce[1] + 1.0)
        else:
            dx, dy = self._walk[t]
            x, y = x0 + dx, y0 + dy
        return int(max(0, min(self.max_x, x))), int(max(0, min(self.max_y, y)))


def overlay_logo(frames, logo, rng):
    n, fh, fw, _ = frames.shape
    opacity = rng.uniform(0.3, 1.0)
    size_frac = rng.uniform(0.03, 0.15)
    motion = "static" if rng.random() < 0.5 else rng.choice(["linear", "bounce", "wander"])
    tw = max(8, int(fw * size_frac))
    th = max(8, int(logo.height * tw / logo.width))
    logo_rs = logo.resize((tw, th), Image.LANCZOS)
    x0, y0 = _pick_position(rng, fw, fh, tw, th)
    traj = Trajectory(motion, (x0, y0), n, fw, fh, tw, th, rng)
    angle = rng.uniform(-10, 10) if motion != "static" and rng.random() < 0.4 else 0.0
    wm = frames.copy()
    mask = np.zeros((n, fh, fw), dtype=np.float32)
    for t in range(n):
        x, y = traj.position(t)
        lg = logo_rs.rotate(angle, expand=False, resample=Image.BICUBIC) if angle else logo_rs
        alpha = np.array(lg.split()[3], dtype=np.float32) / 255.0 * opacity
        rgb = np.array(lg.convert("RGB"), dtype=np.float32)
        lh, lw = alpha.shape
        x1, y1 = min(x + lw, fw), min(y + lh, fh)
        w_, h_ = x1 - x, y1 - y
        if w_ <= 0 or h_ <= 0:
            continue
        a = alpha[:h_, :w_, None]
        patch = wm[t, y:y1, x:x1].astype(np.float32)
        wm[t, y:y1, x:x1] = (patch * (1 - a) + rgb[:h_, :w_] * a).astype(np.uint8)
        mask[t, y:y1, x:x1] = np.maximum(mask[t, y:y1, x:x1], alpha[:h_, :w_])
    return wm, mask, {"opacity": round(opacity, 3), "size_frac": round(size_frac, 3),
                      "motion": motion, "angle": round(angle, 1), "start": [x0, y0]}


def generate_clip(clean, bank, rng):
    wm = clean.copy()
    mask = np.zeros(clean.shape[:1] + clean.shape[1:3], dtype=np.float32)
    metas = []
    for _ in range(1 if rng.random() < 0.7 else 2):
        wm, m, meta = overlay_logo(wm, rng.choice(bank), rng)
        mask = np.maximum(mask, m)
        metas.append(meta)
    return {"watermarked": wm, "clean": clean, "mask": (mask > 0.1).astype(np.float32),
            "meta": metas}


def save_contact_sheet(clip, path):
    wm, clean, mask = clip["watermarked"], clip["clean"], clip["mask"]
    n = wm.shape[0]
    idxs = sorted({0, n // 2, n - 1})
    h, w = wm.shape[1], wm.shape[2]
    sheet = np.zeros((3 * h, len(idxs) * w, 3), dtype=np.uint8)
    for j, t in enumerate(idxs):
        sheet[0 * h:1 * h, j * w:(j + 1) * w] = clean[t]
        sheet[1 * h:2 * h, j * w:(j + 1) * w] = wm[t]
        overlay = clean[t].astype(np.float32)
        m = mask[t][..., None]
        sheet[2 * h:3 * h, j * w:(j + 1) * w] = (
            overlay * (1 - m * 0.6) + np.array([255.0, 40.0, 40.0]) * (m * 0.6)
        ).astype(np.uint8)
    Image.fromarray(sheet).save(path)

# ------------------------------------------------------------------ main

def tree_summary(root, depth=2, limit=15):
    out = []
    root = Path(root)
    if not root.exists():
        return [f"MISSING: {root}"]
    for p in sorted(root.iterdir())[:limit]:
        out.append(f"{p.name}/" if p.is_dir() else p.name)
        if p.is_dir() and depth > 1:
            for q in sorted(p.iterdir())[:5]:
                out.append(f"  {q.name}/" if q.is_dir() else f"  {q.name}")
    return out


import sys
import traceback


class Tee:
    """Mirror stdout to a log file in /kaggle/working (survives errors)."""

    def __init__(self, path):
        self.file = open(path, "w")
        self.stdout = sys.stdout

    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def main():
    sys.stdout = Tee(str(WORK / "kernel.log"))
    report = {}
    print("=== input layout ===")
    for name in sorted(p.name for p in INPUT.iterdir()):
        print(f"-- /kaggle/input/{name}")
        for line in tree_summary(INPUT / name):
            print("   ", line)
        report[f"input_{name}"] = tree_summary(INPUT / name)

    # 1. LogoDet-3K logo bank.
    logodet_root = find_input_dir("logodet3k")
    print(f"    logodet root: {logodet_root} (exists={logodet_root.exists()})")
    bank_dir = WORK / "logo_bank"
    try:
        stats = build_logo_bank(logodet_root, bank_dir, N_LOGODET_CROPS, seed=0)
    except Exception:
        print("!!! LogoDet-3K bank FAILED", flush=True)
        traceback.print_exc()
        stats = {"error": traceback.format_exc(limit=3)}
    print(f"=== LogoDet-3K bank: {stats}")
    report["logodet3k"] = stats

    # 2. Procedural logos.
    rng = random.Random(0)
    synth_dir = WORK / "synth_logos"
    synth_dir.mkdir(parents=True, exist_ok=True)
    synth = []
    for i in range(N_SYNTH_LOGOS):
        logo = random_logo(rng)
        logo.save(synth_dir / f"synth_{i:04d}.png")
        synth.append(logo)
    print(f"=== procedural logos: {len(synth)}")
    report["synth_logos"] = len(synth)

    # 3. Clean videos (DAVIS).
    davis_root = find_input_dir("davis2017")
    print(f"    davis root: {davis_root} (exists={davis_root.exists()})")
    try:
        folders = find_frame_folders(davis_root)
    except Exception:
        print("!!! DAVIS scan FAILED", flush=True)
        traceback.print_exc()
        folders = []
        report["davis_error"] = traceback.format_exc(limit=3)
    print(f"=== DAVIS video folders: {len(folders)}")
    report["davis_videos"] = len(folders)
    report["davis_sample"] = [f.name for f in folders[:10]]

    # 4. Sample clips.
    bank = synth.copy()
    for png in sorted(bank_dir.glob("*.png")):
        try:
            bank.append(Image.open(png).convert("RGBA"))
        except OSError:
            continue
    print(f"=== total logo bank: {len(bank)}")
    report["total_logo_bank"] = len(bank)

    clips_dir, sheets_dir = WORK / "clips", WORK / "sheets"
    clips_dir.mkdir(exist_ok=True)
    sheets_dir.mkdir(exist_ok=True)
    clip_meta = {}
    rng = random.Random(1)
    made = 0
    if not folders:
        print("!!! no DAVIS folders found, skipping clip generation", flush=True)
    if not bank:
        print("!!! empty logo bank, skipping clip generation", flush=True)
    for i in range(N_CLIPS if (folders and bank) else 0):
        folder = rng.choice(folders)
        files = sorted(folder.glob("*.jpg"))
        start = rng.randint(0, max(0, len(files) - CLIP_LEN))
        clean = load_frames(folder, start, CLIP_LEN, SIZE)
        clip = generate_clip(clean, bank, rng)
        np.savez_compressed(clips_dir / f"clip_{i:03d}.npz",
                            watermarked=clip["watermarked"], clean=clip["clean"],
                            mask=clip["mask"])
        save_contact_sheet(clip, sheets_dir / f"clip_{i:03d}.png")
        clip_meta[f"clip_{i:03d}"] = {"video": folder.name, "start": start,
                                      "logos": clip["meta"]}
        made += 1
    print(f"=== clips made: {made}")
    report["clips"] = made
    report["clip_meta"] = clip_meta

    (WORK / "DATA_REPORT.json").write_text(json.dumps(report, indent=1))
    print("=== DONE ===")
    print(json.dumps({k: v for k, v in report.items() if k != "clip_meta"}, indent=1))


if __name__ == "__main__":
    main()
