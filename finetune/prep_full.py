#!/usr/bin/env python3
"""Full-run prep (local, CPU): stage the 1,000-triple training set + build
the held-out eval cases for the diffusion LoRA full run (plan §2.8).

Outputs under finetune/staging_full/:
  full_data/      1000 x .jpg + .txt (caption from manifest) — Design A input
  test_case_full/ 05_person_street.jpg + mask_detail.png (FIXED DETAIL mask)
  eval_eye/       10 cases: <name>.jpg + <name>_mask.png + <name>_prompt.txt
                  + <name>_highlight.png (eye-check overlay)
  eval_synth/     50 cases: same layout, ground truth = original image
  eval_manifest.json  all eval cases with mask frac/type + prompt

Held-out images (NOT in the 1,000 training triples): Picsum (real Unsplash
photos, fast CDN — HF parquet downloads are infeasible at ~70 KB/s here):
  eye:  01 person, 02 portrait, 03 perfume, 04 dog, 05 person (test images)
        + 5 new Picsum (eye_pic_00..04)
  synth: 50 Picsum (synth_pic_00..49)

Run: OMP_NUM_THREADS=4 <venv>/bin/python prep_full.py  (background, ~30 min)
"""
import json
import os
import shutil
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FINETUNE = HERE
PROJECT = os.path.dirname(FINETUNE)
DATA = os.path.join(FINETUNE, "diffusion-data")
STAGE = os.path.join(FINETUNE, "staging_full")
VENV = "/home/hatch/workspace/bg-removal-venv/bin/python"
sys.path.insert(0, os.path.join(PROJECT, "agentic"))
sys.path.insert(0, os.path.join(DATA, "scripts"))

MAX_SIDE = 512


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_resized(pil_img, path):
    img = pil_img.convert("RGB")
    w, h = img.size
    s = min(1.0, MAX_SIDE / max(w, h))
    if s < 1.0:
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))),
                         resample=3)
    img.save(path, "JPEG", quality=90)
    return img.size


# ---------- Stage 1: full_data (1000 jpg + txt) ----------
def stage_full_data():
    out = os.path.join(STAGE, "full_data")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(DATA, "manifest.json")) as f:
        manifest = json.load(f)
    n = 0
    for t in manifest["triples"]:
        src = os.path.join(DATA, "images", t["file"])
        dst = os.path.join(out, t["file"])
        if not os.path.exists(dst):
            shutil.copyfile(src, dst)
        txt = os.path.join(out, os.path.splitext(t["file"])[0] + ".txt")
        if not os.path.exists(txt):
            with open(txt, "w") as f:
                f.write(t["caption"])
        n += 1
    imgs = [f for f in os.listdir(out) if f.endswith(".jpg")]
    txts = [f for f in os.listdir(out) if f.endswith(".txt")]
    log(f"full_data staged: {len(imgs)} jpg + {len(txts)} txt (expected 1000+1000)")
    assert len(imgs) == 1000 and len(txts) == 1000, "full_data incomplete!"
    return out


# ---------- Stage 2: fetch held-out images (Picsum — fast, Unsplash photos) ----------
# NOTE: HF parquet downloads are infeasible here (472 MB / 413 MB files at
# ~70 KB/s through the egress proxy; the datasets-server rows API 404s for
# these datasets). Picsum serves real Unsplash photos by ID over a fast CDN
# (Unsplash Licence, same licence as the training Unsplash half). The eval
# only needs photos the model has NOT trained on, with ground truth — content
# mix does not bias the base-vs-LoRA comparison (both fill the same holes).
def fetch_heldout():
    import io
    import random as _random
    from concurrent.futures import ThreadPoolExecutor
    import urllib.request
    out = os.path.join(STAGE, "eval_images")
    os.makedirs(out, exist_ok=True)
    # Resume-safe: 55 held-out images already fetched.
    existing = [f for f in os.listdir(out) if f.endswith(".jpg")]
    if len(existing) >= 55:
        log(f"eval_images already present ({len(existing)} jpg) — skipping fetch")
        return out
    rng = _random.Random(20261123)
    ids = rng.sample(range(0, 1085), 200)

    def _get(i):
        url = f"https://picsum.photos/id/{i}/512/512"
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            img = Image.open(io.BytesIO(data)).convert("RGB")
            return i, img
        except Exception:
            return i, None

    good = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, img in ex.map(_get, ids):
            if img is None:
                continue
            good.append((i, img))
            if len(good) >= 70:
                break
    log(f"picsum: {len(good)} good images fetched")
    assert len(good) >= 55, f"only {len(good)} picsum images"
    names = ([f"eye_pic_{k:02d}.jpg" for k in range(5)] +
             [f"synth_pic_{k:02d}.jpg" for k in range(50)])
    for (pid, img), name in zip(good[:55], names):
        img.save(os.path.join(out, name), "JPEG", quality=90)
    n = len([f for f in os.listdir(out) if f.endswith(".jpg")])
    log(f"eval_images: {n} held-out images (expected 55)")
    assert n == 55, f"held-out fetch incomplete: {n}/55"
    return out


def _load_script_module(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------- Stage 3: BLIP captions for the 60 held-out images ----------
def caption_heldout(eval_images_dir):
    cap_path = os.path.join(STAGE, "heldout_captions.json")
    # Resume-safe: captions already done.
    if os.path.exists(cap_path):
        with open(cap_path) as f:
            caps = json.load(f)
        if len(caps) >= 60:
            log(f"heldout captions already present ({len(caps)}) — skipping BLIP")
            return caps
    cap04 = _load_script_module(
        "cap04", os.path.join(DATA, "scripts", "04_caption.py"))
    load_blip, caption_batch = cap04.load_blip, cap04.caption_batch
    proc, model = load_blip()
    files = sorted(f for f in os.listdir(eval_images_dir)
                   if f.endswith(".jpg"))
    # also caption the 5 test images used in the eye eval
    test_imgs = ["01_hair_light_bg.jpg", "02_portrait_dark_bg.jpg",
                 "03_product_perfume.jpg", "04_animal_dog_fur.jpg",
                 "05_person_street.jpg"]
    test_dir = os.path.join(PROJECT, "test-images")
    all_paths, all_names = [], []
    for f in files:
        all_paths.append(os.path.join(eval_images_dir, f))
        all_names.append(f)
    for f in test_imgs:
        all_paths.append(os.path.join(test_dir, f))
        all_names.append(f)
    log(f"BLIP captioning {len(all_paths)} images...")
    caps = {}
    B = 8
    for i in range(0, len(all_paths), B):
        batch = [Image.open(p).convert("RGB") for p in all_paths[i:i + B]]
        texts = caption_batch(proc, model, batch)
        for name, text in zip(all_names[i:i + B], texts):
            caps[name] = text
        log(f"  captioned {min(i + B, len(all_paths))}/{len(all_paths)}")
    with open(os.path.join(STAGE, "heldout_captions.json"), "w") as f:
        json.dump(caps, f, indent=1)
    log("captions saved: staging_full/heldout_captions.json")
    return caps


# ---------- Stage 4: SAM masks ----------
def build_masks(caps):
    import gc
    gc.collect()  # free BLIP (caption stage) before SAM loads
    from sam_detect import load_sam, detect_with_details, predict_point, highlight
    # Low-memory SAM embed: the stock attention materializes a ~1.5-2 GB
    # transient matrix and this VM OOM-kills the embed under load. The
    # chunked form is EXACT (verified earlier on 05: identical masks).
    try:
        from probe_handles import patch_sam_attention
        patch_sam_attention()
        log("SAM chunked-attention patch applied (low-memory embed)")
    except Exception as e:
        log(f"note: SAM attention patch unavailable ({e})")
    predictor = load_sam(os.path.join(PROJECT, "weights", "sam_vit_b_01ec64.pth"))
    log("SAM vit-b loaded")

    def _mask_detail(image_path, x, y):
        img = np.array(Image.open(image_path).convert("RGB"))
        predictor.set_image(img)
        m = detect_with_details(predictor, img, x, y)
        return img, m

    def _mask_grid(image_path):
        """Grid pick: largest in-range plain SAM mask (for synth + Unsplash eye)."""
        img = np.array(Image.open(image_path).convert("RGB"))
        h, w = img.shape[:2]
        predictor.set_image(img)
        best, best_frac = None, 0.0
        for fy in (0.25, 0.5, 0.75):
            for fx in (0.25, 0.5, 0.75):
                m = predict_point(predictor, int(w * fx), int(h * fy))
                frac = float(m.mean())
                if 0.05 <= frac <= 0.40 and frac > best_frac:
                    best, best_frac = m, frac
        return img, best, best_frac

    manifest = {"test_case_full": {}, "eval_eye": [], "eval_synth": []}

    def _load_mask_png(path):
        return np.array(Image.open(path).convert("L")) > 127

    # --- 05 fixed DETAIL mask (handbag, click 300,530) ---
    img05 = os.path.join(PROJECT, "test-images", "05_person_street.jpg")
    tc = os.path.join(STAGE, "test_case_full")
    os.makedirs(tc, exist_ok=True)
    shutil.copyfile(img05, os.path.join(tc, "image.jpg"))
    mask05_path = os.path.join(tc, "mask_detail.png")
    if os.path.exists(mask05_path):
        m = _load_mask_png(mask05_path)
        log(f"05 fixed DETAIL mask already present: {int(m.sum())} px "
            f"({m.mean() * 100:.2f}%) — reusing")
    else:
        img, m = _mask_detail(img05, 300, 530)
        Image.fromarray((m.astype(np.uint8)) * 255, "L").save(mask05_path)
        log(f"05 fixed DETAIL mask: {int(m.sum())} px "
            f"({m.mean() * 100:.2f}%) — expected ~15,912 px")
    manifest["test_case_full"] = {
        "image": "05_person_street.jpg", "mask_px": int(m.sum()),
        "mask_frac": round(float(m.mean()), 4),
        "prompt": caps["05_person_street.jpg"],
    }

    # --- Eye cases from test images ---
    eye_dir = os.path.join(STAGE, "eval_eye")
    os.makedirs(eye_dir, exist_ok=True)
    eye_clicks = [
        ("eye_01_person", "01_hair_light_bg.jpg", 600, 800),
        ("eye_02_portrait", "02_portrait_dark_bg.jpg", 563, 461),
        ("eye_03_perfume", "03_product_perfume.jpg", 576, 324),
        ("eye_04_dog", "04_animal_dog_fur.jpg", 495, 461),
        ("eye_05_person", "05_person_street.jpg", 440, 400),
    ]
    for name, fname, x, y in eye_clicks:
        path = os.path.join(PROJECT, "test-images", fname)
        mask_path = os.path.join(eye_dir, name + "_mask.png")
        if os.path.exists(mask_path):
            img = np.array(Image.open(path).convert("RGB"))
            m = _load_mask_png(mask_path)
            log(f"eye {name}: mask already present ({int(m.sum())} px) — reusing")
        else:
            img, m = _mask_detail(path, x, y)
            Image.fromarray(img).save(os.path.join(eye_dir, name + ".jpg"),
                                      quality=90)
            Image.fromarray((m.astype(np.uint8)) * 255, "L").save(mask_path)
            hl = highlight(img, m)
            Image.fromarray(hl).save(os.path.join(eye_dir, name + "_highlight.png"))
            log(f"eye {name}: mask {int(m.sum())} px ({m.mean() * 100:.1f}%)")
        with open(os.path.join(eye_dir, name + "_prompt.txt"), "w") as f:
            f.write(caps[fname])
        manifest["eval_eye"].append({
            "name": name, "source": fname, "mask_type": "sam_detail",
            "mask_px": int(m.sum()), "mask_frac": round(float(m.mean()), 4),
            "prompt": caps[fname],
        })

    # --- Eye cases: 5 new Picsum (grid pick) ---
    eval_images_dir = os.path.join(STAGE, "eval_images")
    for k in range(5):
        name = f"eye_pic_{k:02d}"
        path = os.path.join(eval_images_dir, name + ".jpg")
        mask_path = os.path.join(eye_dir, name + "_mask.png")
        if os.path.exists(mask_path):
            img = np.array(Image.open(path).convert("RGB"))
            m = _load_mask_png(mask_path)
            frac = float(m.mean())
            log(f"eye {name}: mask already present ({int(m.sum())} px) — reusing")
        else:
            img, m, frac = _mask_grid(path)
            if m is None:
                raise RuntimeError(f"no in-range SAM mask for {name}")
            Image.fromarray(img).save(os.path.join(eye_dir, name + ".jpg"),
                                      quality=90)
            Image.fromarray((m.astype(np.uint8)) * 255, "L").save(mask_path)
            hl = highlight(img, m)
            Image.fromarray(hl).save(os.path.join(eye_dir, name + "_highlight.png"))
            log(f"eye {name}: mask {int(m.sum())} px ({frac * 100:.1f}%)")
        with open(os.path.join(eye_dir, name + "_prompt.txt"), "w") as f:
            f.write(caps[name + ".jpg"])
        manifest["eval_eye"].append({
            "name": name, "source": name + ".jpg", "mask_type": "sam",
            "mask_px": int(m.sum()), "mask_frac": round(float(m.mean()), 4),
            "prompt": caps[name + ".jpg"],
        })

    # --- Synth cases: 25 SAM (grid) + 25 random ---
    rm02 = _load_script_module(
        "rm02", os.path.join(DATA, "scripts", "02_random_masks.py"))
    random_mask = rm02.random_mask
    synth_dir = os.path.join(STAGE, "eval_synth")
    os.makedirs(synth_dir, exist_ok=True)
    rng = np.random.default_rng(20261123)
    synth_files = [f"synth_pic_{k:02d}.jpg" for k in range(50)]
    for i, fname in enumerate(synth_files):
        name = os.path.splitext(fname)[0]
        path = os.path.join(eval_images_dir, fname)
        mask_path = os.path.join(synth_dir, name + "_mask.png")
        img = np.array(Image.open(path).convert("RGB"))
        h, w = img.shape[:2]
        if os.path.exists(mask_path):
            # Resume-safe: mask already built. Type from the deterministic
            # index rule (every 5th=SAM, else random); a rare random_fallback
            # would be mislabelled "sam" — cosmetic only, mask is unchanged.
            m = _load_mask_png(mask_path)
            mtype = "sam" if i % 5 == 0 else "random"
            log(f"synth {name}: mask already present — reusing")
        elif i % 5 == 0:  # SAM mask (every 5th: 10 SAM + 40 random — the
            # grid pick is slow on this VM (~2.5 min/embed under load);
            # plan §2.8 needs "random + SAM", not a fixed 25/25 split.
            _, m, frac = _mask_grid(path)
            mtype = "sam"
            if m is None:
                m = random_mask(rng, h, w) > 0
                mtype = "random_fallback"
            Image.fromarray((m.astype(np.uint8)) * 255, "L").save(mask_path)
        else:  # random mask
            m = random_mask(rng, h, w) > 0
            mtype = "random"
            Image.fromarray((m.astype(np.uint8)) * 255, "L").save(mask_path)
        Image.fromarray(img).save(os.path.join(synth_dir, name + ".jpg"),
                                  quality=90)
        with open(os.path.join(synth_dir, name + "_prompt.txt"), "w") as f:
            f.write(caps[fname])
        manifest["eval_synth"].append({
            "name": name, "source": fname, "mask_type": mtype,
            "mask_px": int(m.sum()), "mask_frac": round(float(m.mean()), 4),
            "prompt": caps[fname],
        })
        if (i + 1) % 10 == 0:
            log(f"synth {i + 1}/50 done")

    with open(os.path.join(STAGE, "eval_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    log(f"eval_manifest written: {len(manifest['eval_eye'])} eye + "
        f"{len(manifest['eval_synth'])} synth cases")
    return manifest


def main():
    t0 = time.time()
    stage_full_data()
    fetch_heldout()
    caps = caption_heldout(os.path.join(STAGE, "eval_images"))
    build_masks(caps)
    log(f"PREP DONE in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
