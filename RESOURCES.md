# RESOURCES.md — Licence Audit Trail

**What this file is for:** This is the legal audit trail for the agentic background-removal
project (repo: `Aorigoon/bg-removal`). It records **every model, dataset, and library** we use
or plan to use: **when we took it, from where, under what licence, and what the evidence is**.
If anyone ever questions our right to use something, this file is the proof that on the stated
date it was publicly available under the stated licence, with no user-count limit.

**The rule (Zain, standing):** everything we use must be commercially usable with **no
user-count limit** — MIT or Apache-2.0, code AND weights, with the source code available.
Anything that fails the rule is listed in the **Rejected** section with its reason, so the
record shows we checked and avoided it.

**How to read the verdicts:**
- ✅ **PASS** — verified from a primary source (the repo's LICENSE file, the Hugging Face
  model/dataset card, or the author's own words). Commercial use OK, no user limit.
- ⚠️ **PASS WITH FLAG** — the licence itself passes, but there is a real caveat (usually
  training-data provenance). Read the flag before relying on it.
- ❓ **UNVERIFIED** — no licence statement could be found from the author/upstream. Do NOT
  acquire or ship until resolved.
- ❌ **REJECTED** — checked and fails the rule. Do NOT use.

**Verification date:** 22 November 2026. Every entry below was checked against its primary
source on that date (unless noted otherwise). Re-verify before any commercial release — a
licence can change after we take the weights.

---

## 1. In use — models & data (acquired)

| Component | Source | Date acquired | Licence | Commercial use? | User limit? | Used for | Status | Evidence |
|---|---|---|---|---|---|---|---|---|
| BiRefNet (code + `BiRefNet-general` weights) | https://github.com/ZhengPeng7/BiRefNet · https://huggingface.co/ZhengPeng7/BiRefNet | 22 Nov 2026 (repo cloned 05:12 UTC, weights 05:18 UTC) | MIT (code + weights) | Yes | None | Base model for background removal, fine-tuned | ⚠️ PASS WITH FLAG — see Flag 1 (trained on DIS5K) | LICENSE: https://github.com/ZhengPeng7/BiRefNet/blob/main/LICENSE · Author confirmation (issue #316, 29 Jul 2026): https://github.com/zhengpeng7/birefnet/issues/316 ("All the codes and weights are under the MIT license") · HF card declares `license: mit` |
| SAM 1 (code + `sam_vit_b` weights) | https://github.com/facebookresearch/segment-anything | 22 Nov 2026 (`segment_anything` 1.0 installed 06:17 UTC, weights 06:19 UTC) | Apache-2.0 (code + weights) | Yes | None | Click-to-detect: segment the object the user clicks | ⚠️ PASS WITH FLAG — see Flag 6 (trained on SA-1B) | README: "The model is licensed under the Apache 2.0 license": https://github.com/facebookresearch/segment-anything/blob/dca509fe793f601edb92606367a655c15ac00fdf/README.md · HF weights tagged apache-2.0 |
| Test images (5) | Flickr / StockSnap — see `test-images/SOURCES.md` | 22 Nov 2026 | 4× CC BY 2.0, 1× CC0 | Yes (CC BY needs attribution) | None | Demo / evaluation photos (incl. the hair test) | ✅ PASS | `test-images/SOURCES.md` (attribution lines recorded there) |
| LogoDet-3K (mirror, 1,500 real crops) | Kaggle mirror `lyly99/logodet3k` · original https://github.com/Wangjing1551/LogoDet-3K-Dataset · paper https://arxiv.org/abs/2008.05359 | 18 Nov 2026 (first used in logo-removal v1 pipeline; Kaggle dataset dir 19 Nov 2026) | ❓ UNVERIFIED — no licence statement found from the authors | Unknown | Unknown | Logo bank for the (now stopped) logo-removal training | ❓ UNVERIFIED — see Flag 3 | Original repo has no licence statement found (checked 22 Nov 2026). A third-party Roboflow mirror claims "Public Domain" — that is NOT the authors' statement and is not relied on. |
| DAVIS 2017 (90 videos) | Kaggle mirror `lennelenne/davis2017` · original https://davischallenge.org/ | 18 Nov 2026 (first used in logo-removal v1 pipeline; Kaggle mirror used from 19 Nov 2026) | CC BY-NC 4.0 (data); evaluation code BSD-3-Clause | **No — non-commercial** | n/a | Training videos for the (now stopped) logo-removal model | ❌ Non-commercial data in training history — see Flag 4 | HF mirror card: https://huggingface.co/datasets/shijli/davis2017 — "DAVIS 2017 is released by its authors under CC BY-NC 4.0" |
| real-watermark-dataset v1 (339 images + masks) | Our own hand-labelled set (built 20–21 Nov 2026); Kaggle `zainislamicstudio/real-watermark-dataset` | 20 Nov 2026 | Masks/labelling: ours. Underlying images: copyrighted stock photos, **no licence** | No (underlying images unlicensed) | n/a | Real-watermark training/eval for the (now stopped) logo-removal model | ⚠️ FLAG — see Flag 5 | Built by us from Shutterstock / Dreamstime / Depositphotos / 123RF comp URLs; masks are our own work, the photos are not |
| real-watermark-dataset v3 (308 images, tight masks) | Our own set; Kaggle `zainislamicstudio/real-watermark-dataset-v3` | 21 Nov 2026 | Same as v1 (masks ours, photos unlicensed stock) | No (underlying images unlicensed) | n/a | Real-watermark training with tight masks (v21) | ⚠️ FLAG — see Flag 5 | Derived from v1; same provenance |
| watermark-templates (3 templates) | Derived by us from real-watermark-dataset images (template averaging) | 21 Nov 2026 | Derived from unlicensed stock comps | No (derived from unlicensed images) | n/a | Template-synthetic watermark generation (v19–v21) | ⚠️ FLAG — see Flag 5 | Kaggle `zainislamicstudio/watermark-templates`; dense test image + all 30 eval images excluded from averaging |
| FLUX.2-klein-4B (distilled) | https://huggingface.co/black-forest-labs/FLUX.2-klein-4B | 22 Nov 2026 (first on Colab 13:27 PKT for the fill demo; re-acquired on Modal 16:22 UTC for the LoRA smoke fill test) | Apache-2.0 | Yes | None | **Diffusion inpainting / fill** — the inference checkpoint for the fill pipeline (`Flux2KleinInpaintPipeline`, 4 steps) and the LoRA smoke test | ✅ PASS | Model card (read 22 Nov 2026): "Fully open under Apache 2.0" · "Open weights available for commercial use under the Apache 2.0 license" · "This model is licensed under the https://www.apache.org/licenses/LICENSE-2.0" · "Nothing contained in this Model Card should be interpreted as or deemed a restriction or modification to the license" — the card's Out-of-Scope list is NOT a licence restriction. **Do NOT confuse with FLUX.2-klein-9B, which is non-commercial.** |
| FLUX.2-klein-base-4B | https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B | 22 Nov 2026 (downloaded on Modal 16:16–16:20 UTC during the LoRA smoke run; cached on Modal volume `bgremoval-diffusion`) | Apache-2.0 | Yes | None | **LoRA training target** — train on the undistilled base, load the adapter onto the distilled 4B for inference (BFL's rule) | ✅ PASS | BFL training doc (docs.bfl.ai/flux_2/flux2_klein_training, read 22 Nov 2026): klein 4B Base is Apache-2.0; "Base models are ideal for fine-tuning due to their undistilled architecture, which preserves the full training signal" · HF LoRA guide (huggingface.co/blog/black-forest-labs/flux-2-klein-lora): "FLUX.2-klein-base-4B is Apache 2.0, so you can ship what you train." **Do NOT confuse with klein-base-9B (non-commercial).** |
| ostris/ai-toolkit (trainer) | https://github.com/ostris/ai-toolkit | 22 Nov 2026 (cloned at pinned commit `73c84b091dd0f5647fc6a4b59122a2efc1c8147b`, 2026-11-18, into the Modal training image) | MIT | Yes | None | LoRA trainer for the diffusion fill (klein-base-4B, rank 16 / alpha 32) | ✅ PASS | Repo LICENSE file (read from the pinned commit): "MIT License — Copyright (c) 2024 Ostris, LLC" · Pinned commit recorded in `finetune/modal_smoke.py` (`AI_TOOLKIT_PIN`) and `finetune/diffusion-smoke/results/smoke_summary.json` |
| diffusers (library) | https://github.com/huggingface/diffusers | 22 Nov 2026 (installed on Colab for the fill demo; pinned to git commit `c943837899b16cbae2f619b8dd4f7bb6f07dd81a` via ai-toolkit's requirements in the Modal training image) | Apache-2.0 | Yes | None | Running the diffusion models above (`Flux2KleinInpaintPipeline`, `load_lora_weights`) | ✅ PASS | Apache-2.0 header in the library's own source files (e.g. `src/diffusers/pipelines/kandinsky2_2/pipeline_kandinsky2_2_inpainting.py`) |

## 2. Planned — not yet acquired

| Component | Source | Date acquired | Licence | Commercial use? | User limit? | Used for | Status | Evidence |
|---|---|---|---|---|---|---|---|---|
| MI-GAN (code + weights) | https://github.com/Picsart-AI-Research/MI-GAN | Planned — not yet acquired | MIT (code AND weights — separate `LICENSE-WEIGHTS` file) | Yes | None | **Restore/fill** after object removal (the clean LaMa alternative) | ✅ PASS | Repo licence MIT; `LICENSE-WEIGHTS` is the full MIT text: https://github.com/Picsart-AI-Research/MI-GAN/blob/main/LICENSE-WEIGHTS · README: "Download pre-trained MI-GAN models from here (see LICENSE-WEIGHTS for the license)" · 5.95M params, ONNX export available. Training-data caveat (Places2) — see Flag 7 |
| LaMa (code + weights) | https://github.com/advimman/lama | Planned — **not acquired, do not acquire yet** | Code: Apache-2.0. **Weights: ❓ UNVERIFIED** | Code: yes. Weights: unknown | Unknown | Restore/fill after object removal | ❓ UNVERIFIED — see Flag 2 | Code licence: https://github.com/advimman/lama/blob/main/LICENSE (Apache-2.0). The upstream README contains NO licence statement for the weights (full README read 22 Nov 2026; zero matches for "license"). Best model is on a third-party HF mirror (`smartywu/big-lama`, labelled Apache-2.0 by the mirror, not the authors) and a Google Drive folder — neither is an upstream licence statement. |
| P3M-10k dataset | https://huggingface.co/datasets/nobg/P3M-10K | Planned — not yet downloaded (to be streamed from HF during fine-tune) | MIT | Yes | None | Fine-tune data for BiRefNet (10,421 face-blurred portraits + hand-labelled alpha mattes) | ✅ PASS | HF card: "Released under the MIT License, matching the original P3M-10K Dataset Release Agreement (MIT License)" · Agreement PDF: https://jizhizili.github.io/files/p3m_dataset_agreement/P3M-10k_Dataset_Release_Agreement.pdf ("The Dataset is under MIT license") |
| AIM-500 dataset | https://huggingface.co/datasets/nobg/AIM-500 | Planned — not yet downloaded | MIT | Yes | None | Evaluation data for the fine-tune (500 images, hand-labelled alpha mattes) | ✅ PASS | HF card: "MIT, stated by the authors in the dataset's own readme.txt" · Agreement PDF: https://jizhizili.github.io/files/aim_dataset_agreement/AIM-500_Dataset_Release_Agreement.pdf ("The Dataset is under MIT license") |
| Qwen-Image-Edit | https://huggingface.co/Qwen/Qwen-Image-Edit | Planned — not yet acquired | Apache-2.0 | Yes | None | Diffusion instruction-based editing (can remove/replace backgrounds by instruction); 20.4B params — heavy, needs ~20GB+ VRAM | ✅ PASS | HF licence tag `apache-2.0`, not gated; README: "Qwen-Image is licensed under Apache 2.0". **Do NOT confuse with Qwen-Image-2.1 (Sept 2026), which is research-only / non-commercial.** |
| FLUX.1-schnell | https://huggingface.co/black-forest-labs/FLUX.1-schnell | Planned — not yet acquired | Apache-2.0 | Yes | None | Diffusion background generation (text-to-image only — no inpainting); 12B, fast (1–4 steps) | ✅ PASS (T2I only) | Model card: "Released under the apache-2.0 licence, the model can be used for personal, scientific, and commercial purposes." |
| Kandinsky 2.2 (inpainting) | https://huggingface.co/kandinsky-community/kandinsky-2-2-decoder-inpaint · https://github.com/ai-forever/Kandinsky-2 | Planned — not yet acquired | Apache-2.0 | Yes | None | Diffusion inpainting fallback (older, 2023, lower quality than FLUX.2-klein-4B; ~10GB GPU RAM) | ✅ PASS (fallback) | Authors' paper (arXiv:2310.03502): "Apache 2.0 license makes it possible to use the model for both non-commercial and commercial purposes." · Diffusers `KandinskyV22InpaintPipeline` exists. |

## 3. Supporting libraries (installed in `~/workspace/bg-removal-venv/`, Python 3.12)

All verified 22 Nov 2026 from the installed packages' own `METADATA` / `LICENSE` files.
All are permissive licences with no user limit and no commercial restriction.

| Library | Version | Licence | Evidence |
|---|---|---|---|
| torch | 2.15.0+cpu | Apache-2.0 / BSD / MIT / BSL-1.0 / ISC / Zlib (multi-licence, all permissive) | Installed METADATA `License-Expression` |
| torchvision | 0.29.2+cpu | BSD | Installed METADATA |
| safetensors | 0.8.0 | Apache-2.0 | `dist-info/licenses/LICENSE` (Apache 2.0 text) |
| segment_anything | 1.0 | Apache-2.0 | `dist-info/licenses/LICENSE` (Apache 2.0 text); also upstream README |
| opencv-python-headless | 5.1.0.95 | Apache-2.0 | Installed METADATA |
| timm | 1.0.31 | Apache-2.0 | Installed METADATA |
| einops | 0.8.2 | MIT | Installed METADATA |
| kornia | 0.9.2 | Apache-2.0 | Installed METADATA |
| huggingface_hub | 2.4.0 | Apache-2.0 | Installed METADATA |
| onnxruntime | 1.32.0 | MIT | Installed METADATA |
| numpy | 2.5.4 | BSD-3-Clause (plus 0BSD / MIT / Zlib / CC0-1.0 components) | Installed METADATA |
| scipy | 1.18.1 | BSD | Installed `LICENSE.txt` (BSD redistribution text) |
| scikit-image | 0.26.0 | BSD-3-Clause | Installed `LICENSE.txt` |
| Pillow | 13.0.0 | MIT-CMU (HPND-style) | Installed METADATA |

## 4. Rejected — checked and avoided

| Component | Source | Licence found | Reason for rejection | Evidence |
|---|---|---|---|---|
| RMBG-2.0 | https://huggingface.co/briaai/RMBG-2.0 | CC BY-NC 4.0 | Non-commercial; commercial use needs a paid BRIA licence. Built on the BiRefNet architecture — but its licence is closed. Never acquired. | Model card: "The model is released under a CC BY-NC 4.0 license for non-commercial use. Commercial use is subject to a commercial agreement with BRIA." |
| DIS5K dataset | https://huggingface.co/datasets/not-lain/DIS5K | Non-commercial (Terms of Use) | Commercial use prohibited, even of processed/derived versions. Never used as training data by us. | Terms of Use PDF: "commercial use of this dataset is prohibited even after copying, editing, processing or any operations of this database." |
| SDXL Inpainting | https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1 | CreativeML Open RAIL++-M | Commercial use is allowed BUT with use-based restrictions (no illegal content, no CSAM, no automated legal/medical decisions, no targeted misinformation/harassment, no discrimination) that must be passed to downstream users. Not MIT/Apache → fails the no-restrictions rule. | HF licence tag `openrail++`; licence text: https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md |
| FLUX.1 Fill [dev] | https://huggingface.co/black-forest-labs/FLUX.1-fill-dev | FLUX.1 [dev] Non-Commercial License v1.1.1 | Non-commercial and non-production use only; a commercial licence must be bought from Black Forest Labs. | https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md · https://github.com/black-forest-labs/flux/blob/main/model_licenses/LICENSE-FLUX1-dev |
| FLUX.2-klein-9B | https://huggingface.co/black-forest-labs/FLUX.2-klein-9B | FLUX Non-Commercial License | Non-commercial. Only the 4B sibling is Apache-2.0 — the two must not be confused. | FLUX.2-klein-4B model card: "the release of the FLUX.2 [klein] 9B models under a non-commercial license" |
| RORem | (built on SDXL-inpainting) | Apache-2.0 code, but inherits Open RAIL++-M from its SDXL-inpainting base | Inherits the base model's use restrictions → fails the no-restrictions rule. | SDXL base licence (see SDXL Inpainting row above) |
| SAM 3 / SAM 3.1 | https://github.com/facebookresearch/sam3 | Meta custom "SAM License" (19 Nov 2025), gated | Not MIT/Apache: royalty-free commercial use is allowed with no user limit, BUT with use restrictions (no military/warfare, nuclear, espionage, weapons, ITAR-controlled work, sanctioned parties; no reverse engineering) and Meta can change the terms (continued use = acceptance). Gated download (must accept terms + authenticate). Fails the no-restrictions rule. SAM 1/2/2.1 remain Apache-2.0 — use those. | https://roboflow.com/model-licenses/segment-anything-3 · https://github.com/facebookresearch/sam3 |
| Qwen-Image-2.1 | https://huggingface.co/Qwen/Qwen-Image-2.1 | Research-only / non-commercial | Not commercial. Only the earlier Qwen-Image-Edit (Apache-2.0) passes — the two must not be confused. | (Checked 22 Nov 2026; see Qwen-Image-Edit row) |
| ProPainter (video inpainting) | NTU S-Lab | Non-commercial | Non-commercial licence (verified 20 Nov 2026 against the repo). Relevant only to the future video phase. | `~/workspace/research_notes/logo-watermark-removal-models-20261120-1755/report.md` |
| E2FGVI (video inpainting) | — | CC BY-NC | Non-commercial (verified 20 Nov 2026). Relevant only to the future video phase. | Same research report as above |

---

## 5. Flags & open questions — READ BEFORE SHIPPING

### ⚠️ Flag 1 — BIGGEST: BiRefNet-general was trained on DIS5K (non-commercial data)
**Confirmed from the primary source.** The BiRefNet README's model-zoo table (in our cloned
repo, `birefnet/README.md`) lists the **general-use** checkpoint's training sets as:
`DIS5K-TR, DIS-TEs, DUTS-TR_TE, HRSOD-TR_TE, UHRSD-TR_TE, HRS10K-TR_TE, TR-P3M-10k,
TE-P3M-500-NP, TE-P3M-500-P, TR-humans`. The `BiRefNet-general.safetensors` weights we
downloaded on 22 Nov 2026 are this checkpoint.

DIS5K's Terms of Use prohibit commercial use "even after copying, editing, processing or any
operations of this database" — wording written to cover derivatives. The MIT licence on
BiRefNet's code/weights (author-confirmed) and the DIS5K restriction on the data the weights
were built from are in **tension**. Whether dataset terms bind trained model weights is **not
settled in law** — this is a genuine grey area, not a clear pass or a clear fail.

What mitigates it: (a) the author explicitly grants MIT on "all the codes and weights"
(issue #316); (b) the whole industry ships BiRefNet commercially under MIT (rembg, ComfyUI,
etc.); (c) our fine-tune uses only MIT data (P3M-10k). None of these is a legal ruling.

**Possible cleaner alternative:** the `BiRefNet-matting` checkpoint's training sets (per its
HF model card) are P3M-10k, TR-humans, AM-2k, AIM-500, Human-2k, Distinctions-646, HIM2K,
PPM-100 — **no DIS5K**. Its own training-data licences would need checking before switching,
but it is worth evaluating as the base if the DIS5K provenance is judged unacceptable.

### ⚠️ Flag 2 — LaMa weights licence is UNVERIFIED from upstream
LaMa's **code** is Apache-2.0, but the authors have published **no licence statement for the
weights** anywhere — the upstream README never mentions a licence, and the best model is
distributed via a third-party Hugging Face mirror and a Google Drive folder. A third-party
mirror's "Apache-2.0" label is not the authors' statement. **Do not acquire LaMa weights
until this is resolved.** The clean replacement is **MI-GAN** (MIT code + MIT weights, see
Section 2) — same job (inpainting/fill), explicit licence, 5.95M params, ONNX export.

### ⚠️ Flag 3 — LogoDet-3K licence UNVERIFIED
No licence statement was found from the original authors (repo
https://github.com/Wangjing1551/LogoDet-3K-Dataset, paper arXiv:2008.05359). The only
"Public Domain" claim comes from a third-party Roboflow mirror, which is not authoritative.
The dataset also contains ~158,652 images of real brand logos collected from the internet
(third-party copyright/trademark material). It was used only in the now-stopped logo-removal
training; do not reuse without resolving this.

### ⚠️ Flag 4 — DAVIS 2017 is CC BY-NC 4.0 and was used in logo-removal training
The logo-removal model (v1–v21, now stopped) was trained on DAVIS 2017 videos, which are
released under CC BY-NC 4.0 (non-commercial). That training history is recorded here honestly.
The logo line is stopped; no DAVIS data is used in the agentic background-removal work.

### ⚠️ Flag 5 — real-watermark-dataset: our masks, their photos
The masks and labelling in our real-watermark dataset are our own work, but the underlying
images are copyrighted stock photos (Shutterstock, Dreamstime, Depositphotos, 123RF)
downloaded from public comp URLs without a licence. The dataset, its v3 tight-mask version,
and the derived watermark templates all carry this provenance. Used only in the now-stopped
logo-removal training.

### ⚠️ Flag 6 — SAM 1 trained on SA-1B (research licence)
SAM 1's weights are Apache-2.0 (clear), but they were trained on Meta's SA-1B dataset, which
is released under a research licence. Same class of provenance grey area as Flag 1, smaller
in practice: the weights' licence is explicit and permissive, and SA-1B's terms do not carry
DIS5K's "even after processing" wording. Recorded for completeness.

### ⚠️ Flag 7 — LaMa / MI-GAN trained on Places2 (non-commercial terms)
Both LaMa and MI-GAN were trained on Places2/Places365, whose terms restrict use to
"non-commercial research and educational purposes only". For MI-GAN this is mitigated by the
authors' explicit MIT weights licence (Flag 2's reasoning applies in reverse: an explicit
permissive weights licence from the authors is strong evidence). For LaMa there is no weights
licence at all, which is why LaMa stays UNVERIFIED.

---

## 6. How to maintain this file
- **Every new model, dataset, or library gets a row here BEFORE it is used** — with the real
  acquisition date and a link to the primary source (LICENSE file, model card, or author
  statement). Secondary articles are not enough.
- **Never claim a licence that was not verified.** If it cannot be verified, mark it
  UNVERIFIED and flag it.
- **Re-verify before any commercial release.** A licence can change after we take the weights;
  this file is a snapshot dated 22 November 2026.
