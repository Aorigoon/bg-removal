"""Probe: why do the 05 handbag loop handles escape detect_with_details?

Loads SAM once, embeds 05 once, then:
1. base = predict_point(bag 300,530); det = detect_with_details(bag).
2. Replays the detail rounds manually and prints per-component stats
   (area, bbox, PCA elongation, DT p90/mean, touches-base?) for every
   component of each candidate's added region (cand & ~base).
3. Probes point prompts ON the visible handle loops to see what SAM
   returns for a handle point.

Saves masks to /tmp/probe/ for reuse without re-embedding.
Run: ~/workspace/bg-removal-venv/bin/python probe_handles.py
"""

import os
import time

import cv2
import numpy as np
from PIL import Image

import sam_detect
from sam_detect import (detect_with_details, load_sam, predict_point)


def patch_sam_attention():
    """Monkey-patch SAM's image-encoder attention to a chunked form.

    WHY: the stock Attention.forward materializes the full
    (nHead, H*W, H*W) attention matrix — ~0.5 GB per global block, plus
    softmax + rel-pos copies, ~1.5-2 GB transient — and this VM OOM-kills
    the embed while the sibling data-prep jobs hold ~2 GB. Chunking
    over query ROWS is EXACT (softmax is per-row; rel-pos terms are
    precomputed for the full q and sliced per chunk), so masks are
    identical up to float noise. Probe-only: sam_detect.py is untouched.
    """
    import torch
    from segment_anything.modeling import image_encoder as ie

    _orig_add = ie.add_decomposed_rel_pos

    def chunked_forward(self, x):
        B, H, W, _ = x.shape
        qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)
        rel_h = rel_w = None
        if self.use_rel_pos:
            Rh = ie.get_rel_pos(H, H, self.rel_pos_h)
            Rw = ie.get_rel_pos(W, W, self.rel_pos_w)
            r_q = q.reshape(B * self.num_heads, H, W, -1)
            rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh)
            rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw)
        outs = []
        rows_per_chunk = 16  # 16x64=1024 query tokens -> ~160MB attn chunk
        for r0 in range(0, H, rows_per_chunk):
            r1 = min(H, r0 + rows_per_chunk)
            qi = q[:, r0 * W:r1 * W]
            attn = (qi * self.scale) @ k.transpose(-2, -1)
            if self.use_rel_pos:
                a = attn.view(B * self.num_heads, r1 - r0, W, H, W)
                a = (a + rel_h[:, r0:r1, :, :, None]
                     + rel_w[:, r0:r1, :, None, :])
                attn = a.view(B * self.num_heads, (r1 - r0) * W, H * W)
            attn = attn.softmax(dim=-1)
            outs.append(attn @ v)
        x = torch.cat(outs, dim=1)
        x = x.view(B, self.num_heads, H, W, -1)
        x = x.permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        return self.proj(x)

    ie.Attention.forward = chunked_forward
    print("patched SAM Attention.forward (chunked, exact)", flush=True)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
WEIGHTS = os.path.join(ROOT, "weights", "sam_vit_b_01ec64.pth")
OUT = "/tmp/probe"
os.makedirs(OUT, exist_ok=True)

HANDLE_REGION = (180, 460, 310, 580)  # x0,y0,x1,y1 around the loop handles


def comp_stats(added, base):
    """Per-component stats for components of `added` (bool mask)."""
    added_u8 = added.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(added_u8, 8)
    near = cv2.dilate(base.astype(np.uint8),
                      np.ones((11, 11), np.uint8)) > 0
    dt = cv2.distanceTransform(added_u8, cv2.DIST_L2, 5)
    rows = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 30:
            continue
        comp = labels == i
        x0, y0 = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
        rw, rh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        ys, xs = np.where(comp)
        pts = np.stack([xs, ys], axis=1).astype(np.float64)
        evals = np.linalg.eigvalsh(np.cov(pts.T))
        elong = float(np.sqrt(evals[1] / max(evals[0], 1e-9)))
        d = dt[comp]
        in_handle = not (x0 + rw < HANDLE_REGION[0] or x0 > HANDLE_REGION[2]
                         or y0 + rh < HANDLE_REGION[1] or y0 > HANDLE_REGION[3])
        rows.append({
            "area": area, "bbox": (x0, y0, x0 + rw, y0 + rh),
            "elong": round(elong, 2),
            "p90": round(float(np.percentile(d, 90)), 1),
            "mean": round(float(d.mean()), 1),
            "touches": bool((comp & near).any()),
            "in_handle_region": in_handle,
        })
    return sorted(rows, key=lambda r: -r["area"])


def main():
    patch_sam_attention()
    t0 = time.time()
    predictor = load_sam(WEIGHTS)
    print(f"load_sam: {time.time() - t0:.1f}s", flush=True)
    image = np.array(Image.open(
        os.path.join(ROOT, "test-images", "05_person_street.jpg")
    ).convert("RGB"))
    t0 = time.time()
    predictor.set_image(image)
    print(f"embed: {time.time() - t0:.1f}s", flush=True)

    x, y = 300, 530
    base = predict_point(predictor, x, y)
    np.save(os.path.join(OUT, "bag_base.npy"), base)
    print(f"base area={int(base.sum())}", flush=True)
    det = detect_with_details(predictor, image, x, y)
    np.save(os.path.join(OUT, "bag_details.npy"), det)
    print(f"details area={int(det.sum())} added={int((det & ~base).sum())}",
          flush=True)
    # Handle-region coverage of current masks
    hx0, hy0, hx1, hy1 = HANDLE_REGION
    print(f"handle-region px in base: {int(base[hy0:hy1, hx0:hx1].sum())}, "
          f"in details: {int(det[hy0:hy1, hx0:hx1].sum())}", flush=True)

    # Replay the detail rounds manually, printing candidate components.
    h, w = base.shape
    base_area = int(base.sum())
    ys, xs = np.where(base)
    bx0, by0 = int(xs.min()), int(ys.min())
    bx1, by1 = int(xs.max()) + 1, int(ys.max()) + 1
    step = max(25, int(0.5 * max(bx1 - bx0, by1 - by0)))
    box = [max(0, bx0 - step), max(0, by0 - step),
           min(w, bx1 + step), min(h, by1 + step)]
    mask = base.copy()
    print(f"base bbox=({bx0},{by0},{bx1},{by1}) step={step} box0={box}",
          flush=True)
    for rnd in range(4):
        masks, scores, _ = predictor.predict(
            point_coords=np.array([[x, y]]),
            point_labels=np.array([1]),
            box=np.array(box),
            multimask_output=True,
        )
        print(f"\n--- round {rnd} box={box} ---", flush=True)
        for mi, cand in enumerate(masks):
            cand = cand.astype(bool)
            has_click = bool(cand[y, x])
            area = int(cand.sum())
            ok = has_click and area <= 2.0 * base_area
            print(f" cand{mi} score={scores[mi]:.2f} area={area} "
                  f"click={has_click} accepted={ok}", flush=True)
            if not ok:
                continue
            for r in comp_stats(cand & ~base, mask):
                flag = " <== HANDLE REGION" if r["in_handle_region"] else ""
                print(f"   comp area={r['area']} bbox={r['bbox']} "
                      f"elong={r['elong']} p90={r['p90']} mean={r['mean']} "
                      f"touches={r['touches']}{flag}", flush=True)
        # advance exactly like detect_with_details
        votes = np.zeros(mask.shape, np.uint8)
        for cand in masks:
            cand = cand.astype(bool)
            if not cand[y, x]:
                continue
            if int(cand.sum()) > 2.0 * base_area:
                continue
            votes += sam_detect._thin_attached_parts(cand & ~base, mask)
        new = (votes >= 2) & ~mask
        print(f" round {rnd}: merged {int(new.sum())}px", flush=True)
        if not new.any():
            break
        mask |= new
        sides = sam_detect._touched_sides(mask, box)
        if not sides:
            break
        old = box[:]
        if "top" in sides:
            box[1] = max(0, box[1] - step)
        if "bottom" in sides:
            box[3] = min(h, box[3] + step)
        if "left" in sides:
            box[0] = max(0, box[0] - step)
        if "right" in sides:
            box[2] = min(w, box[2] + step)
        if box == old:
            break

    # Point prompts ON the visible handle loops.
    print("\n--- handle point prompts ---", flush=True)
    for hx, hy in [(225, 545), (240, 510), (260, 500), (285, 480),
                   (230, 530), (250, 545)]:
        masks, scores, _ = predictor.predict(
            point_coords=np.array([[hx, hy]]),
            point_labels=np.array([1]),
            multimask_output=True,
        )
        best = masks[int(np.argmax(scores))].astype(bool)
        areas = masks.reshape(len(masks), -1).sum(axis=1)
        print(f" point ({hx},{hy}): best score={scores.max():.2f} "
              f"area={int(best.sum())} contains bag click="
              f"{bool(best[y, x])} all areas={list(map(int, areas))}",
              flush=True)
        np.save(os.path.join(OUT, f"handle_pt_{hx}_{hy}.npy"), best)


if __name__ == "__main__":
    main()
