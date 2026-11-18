# Plan — logo removal first, then image, then video

Owner: Zain (Aorigoon). Timeline: ~2 months, result first, no rush.
Budget: $0 out of pocket. Modal 4 accounts x $30/mo = $120/mo free credits,
Kaggle 30h GPU/week, Colab 5-6 accounts (daily free use).

## Order of work

1. **Logo removal** (first). Prove the pipeline end to end: data -> train ->
   result. If good, continue to the next model.
2. **Image background removal** (second). Small model (~33M params),
   video-ready architecture (a clean bottleneck where a temporal module
   can slot in later).
3. **Video background removal** (third). Heavy fine-tune of the image model:
   add temporal memory + train on video sequences. Fallback if results are
   weak: separate from-scratch video model.
4. Logo is NEVER fine-tuned from the image model. It stays fully separate.

## Logo removal (v1)

**Task.** Detect a logo / watermark in an image, remove it, inpaint the
region so the result looks natural. Output also carries provenance
(invisible watermark + C2PA metadata) identifying the original owner.

**Architecture (~22M params).** Shared encoder + detection head (logo mask)
+ inpainting decoder (LaMa-style Fourier convolutions; LaMa itself is 27M
and SOTA-class for inpainting).

**Data.**
- LogoDet-3K: 158,652 images, 3,000 logo categories, ~200,000 annotated
  logo objects (detection training).
  Source: https://github.com/Wangjing1551/LogoDet-3K-Dataset
  (direct zip + Baidu Drive; Kaggle/Colab download preferred)
- Logo-2K+: 167,140 images (extra detection data).
- Synthetic removal pairs (unlimited): paste transparent logos onto clean
  COCO / OpenImages backgrounds -> (with-logo, clean) pairs.
- Real watermarked images held out for visual validation.
- Target: 30-50k removal pairs + detection on LogoDet-3K.

**Training.**
- Phase A: detection on LogoDet-3K.
- Phase B: inpainting on synthetic pairs.
- Phase C: joint fine-tune.
- Platform: data prep on Kaggle; training on Colab (account rotation).
- Estimate: ~30-50 T4-hours. Smoke run first (1 epoch) to measure the
  real per-epoch cost before committing the budget.

**Eval.**
- Detection mAP on LogoDet-3K test split.
- Inpainting quality (LPIPS / FID) on held-out pairs.
- Visual check on real watermarked images (hair/detail, no smearing).

## Image background removal (v2)

- Target ~33M params. Reference points (verified): BiRefNet 220M (SOTA),
  MVANet 93M (beats BiRefNet on some DIS metrics), UDUN/RISNet 25M
  (~3-4 F-beta points behind 220M).
- True alpha matting, not binary segmentation: gaps between flying hair
  must show background. Target 80-90ms per image (<=1024px, consumer GPU).
- Data: 50-70k curated (DIS-TR 3k + DUTS 10.5k + MSRA10k + HKU-IS 4.4k +
  P3M-10k + Adobe DIM 43k composites + MAGICK 150k + synthetic).
- Train 512px first, fine-tune at 1024px. Estimate ~60 T4-hours.
- Benchmark: DIS5K test set.

## Video background removal (v3)

- ~38M params: image backbone + temporal memory module.
- Reference: RVM ResNet50 26.9M (4K @ 76 FPS); RVM trains on 15-frame
  clips at 512px.
- Data: VideoMatte240K (484 videos, 240K frames, human-only) +
  PhotoMatte + Distinctions-646 + synthetic clips incl. animals/objects
  (RVM's human-only limit is the gap to beat).
- Estimate: ~80-120 T4-hours (least certain; smoke run decides).
  Platform: Modal ($120/mo credits, L40S/A100).
- Benchmark: VideoMatte test set (MAD / dtSSD temporal stability).

## Cost protection (Modal)

On every Modal account, BEFORE any job runs:
- Spend limit = $0 (only credit-funded work runs).
- Workspace budget = $30 (hard cap at the free credits).
Default spend limit is usage-limit-minus-credits, so setting these
explicitly is what guarantees the card is never charged.

## Ownership

No pretrained backbones, no third-party weights. Data licences checked
per dataset before commercial use. Model weights are 100% Aorigoon.
