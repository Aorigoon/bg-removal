#!/usr/bin/env python3
"""Build kaggle_train_v19_gpu.py v19.1: inline template_synth.py.

WHY: Kaggle `kernels push` uploads ONLY the code file (+ metadata);
helper .py files in the push dir NEVER reach the kernel. v19 FAILED
at 10 seconds with ModuleNotFoundError: No module named
'template_synth' — the file was in the push dir but never arrived
(proof: the v17/v18 logs both say "synthetic renderer: v16
generators (realistic_blend.py not in push dir)" although
realistic_blend.py was in both push dirs). The generator MUST live
inside the script.

This builder starts from the v19 script and the original
data-fix/template_synth.py and produces the v19.1 script in place
(same filename). Every splice asserts it happened exactly once.

Transform of the module (verbatim except):
  * shebang + module docstring + import lines dropped (the script
    already imports io, math, random, Path, numpy, PIL.Image;
    ImageFilter was imported by the module but never used).
  * generate_clip -> ts_generate_clip: the script already defines
    its own training generate_clip(clean, bank, rng) later, which
    would rebind the name. Call sites updated below.
  * _dilate_1px OMITTED: the script already defines _dilate_1px
    with logic identical to the module's (pad + 3x3 max-filter);
    the inlined code uses the script's version.
  * Everything else (Template, load_template, generate, _randint,
    _uniform, jpeg_recompress, _place_sprite, _place_full_frame,
    _composite, OPACITY_RANGE, JPEG_RANGE, HERE, TEMPLATES_DIR)
    copied verbatim.

Also in this build:
  * Dense-GT route order flipped: template placement FIRST (mounted
    dataset — works on Kaggle), push-dir file second (local fallback
    only — it never uploads either), GitHub raw last.
  * Docstring/comments updated to v19.1; no recipe change.

Usage: python3 build_v19_1_gpu_train.py
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "kaggle_train_v19_gpu.py"
MODULE = HERE / "data-fix" / "template_synth.py"


def replace_once(src, old, new, what):
    n = src.count(old)
    assert n == 1, f"{what}: expected 1 occurrence, found {n}"
    return src.replace(old, new)


def replace_between(src, start_marker, end_marker, new_text, what):
    """Replace from the line containing start_marker through the line
    containing end_marker (inclusive) with new_text. Exactly one span."""
    i = src.find(start_marker)
    assert i != -1, f"{what}: start marker not found: {start_marker!r}"
    j = src.find(end_marker, i)
    assert j != -1, f"{what}: end marker not found: {end_marker!r}"
    j_end = src.find("\n", j)
    assert j_end != -1, f"{what}: end marker has no newline"
    # start at the beginning of the start-marker line
    i_start = src.rfind("\n", 0, i) + 1
    assert src.count(src[i_start:j_end + 1]) == 1, f"{what}: span not unique"
    return src[:i_start] + new_text + src[j_end + 1:]


def transform_module(text):
    """template_synth.py -> inlined section body (verbatim except the
    two documented changes). Returns the body text."""
    lines = text.splitlines(keepends=True)
    # Drop the shebang.
    assert lines[0].startswith("#!"), "module shebang missing"
    lines = lines[1:]
    # Drop the module docstring: first line starts with triple-quote,
    # ends at the next line that is exactly triple-quote.
    assert lines[0].lstrip().startswith('"""'), "module docstring start missing"
    end = None
    for k in range(1, len(lines)):
        if lines[k].strip() == '"""':
            end = k
            break
    assert end is not None, "module docstring end missing"
    lines = lines[end + 1:]
    # Drop the import lines (already imported by the training script;
    # ImageFilter was imported but never used in the module).
    drop_imports = {
        "import io\n",
        "import math\n",
        "import random  # noqa: F401  (re-exported for callers)\n",
        "from pathlib import Path\n",
        "import numpy as np\n",
        "from PIL import Image, ImageFilter\n",
    }
    kept = []
    for ln in lines:
        if ln in drop_imports:
            continue
        kept.append(ln)
    body = "".join(kept)
    # Rename generate_clip -> ts_generate_clip (exactly one definition;
    # the module's generate/generate_clip never call each other).
    # Rename FIRST, then assert no other generate_clip( reference
    # remains (the def line itself contains the string, so the check
    # must run after the rename).
    assert body.count("def generate_clip(") == 1, "generate_clip def count"
    body = body.replace("def generate_clip(", "def ts_generate_clip(")
    assert "generate_clip(" not in body.replace("def ts_generate_clip(", ""), \
        "unexpected generate_clip reference in module body"
    # Drop the module's _dilate_1px (the script's own is identical).
    m = re.search(r"\ndef _dilate_1px\(mask2d\):.*?\n\n\ndef _randint", body, re.S)
    assert m is not None, "_dilate_1px block not found in module"
    body = body.replace(
        m.group(0),
        "\n# NOTE (v19.1): the module's _dilate_1px is OMITTED here — this\n"
        "# script already defines _dilate_1px with identical logic\n"
        "# (pad + 3x3 max-filter); the inlined code uses that one.\n"
        "\n\ndef _randint",
    )
    return body


def main():
    src = SCRIPT.read_text()
    orig_len = len(src)
    mod_text = MODULE.read_text()
    inlined = transform_module(mod_text)

    # --- 1. Replace the template_synth import block with the inlined
    # section (header + module body + footer). ---
    section = (
        "# ---------------------------------------------------------------------------\n"
        "# v19.1: INLINED template_synth (data-fix/template_synth.py, verbatim\n"
        "# except the two renames noted below) — DO NOT re-add an import.\n"
        "# WHY: Kaggle `kernels push` uploads ONLY the code file (+ metadata);\n"
        "# helper .py files in the push dir NEVER reach the kernel. v19 FAILED\n"
        "# at 10 seconds with ModuleNotFoundError: No module named\n"
        "# 'template_synth' — the file was in the push dir but never arrived.\n"
        "# PROOF: the v17 log says \"synthetic renderer: v16 generators\n"
        "# (realistic_blend.py not in push dir)\" and the v18 log says the same\n"
        "# — realistic_blend.py was in both push dirs but never reached the\n"
        "# kernels; both runs silently used the v16 generators. The generator\n"
        "# MUST live inside this script. The push dir keeps template_synth.py\n"
        "# only as a REFERENCE copy — it does not upload.\n"
        "# Renames (behaviour identical — the validator compares generate() /\n"
        "# ts_generate_clip() output against the original module exactly):\n"
        "#   * generate_clip -> ts_generate_clip: this script already defines\n"
        "#     its own training generate_clip(clean, bank, rng) later, which\n"
        "#     would rebind the name. Call sites updated below.\n"
        "#   * _dilate_1px OMITTED: this script already defines _dilate_1px\n"
        "#     with logic identical to the module's (pad + 3x3 max-filter);\n"
        "#     the inlined code uses the script's version.\n"
        "# Imports dropped (already imported above): io, math, random, Path,\n"
        "# numpy, PIL.Image. ImageFilter was imported by the module but never\n"
        "# used. HERE / TEMPLATES_DIR kept verbatim (load_template is only\n"
        "# ever called with explicit paths by setup_templates()).\n"
        "# ---------------------------------------------------------------------------\n"
        + inlined.rstrip("\n")
        + "\n\n"
        "# --- end of inlined template_synth (v19.1) ---\n"
    )
    src = replace_between(
        src,
        "# v19: REAL watermark templates (data-fix module, REQUIRED).",
        'f"ImportError: {e}")',
        section.rstrip("\n") + "\n",
        "template_synth import block",
    )

    # --- 2. Call sites: template_synth.generate_clip -> ts_generate_clip. ---
    assert src.count("template_synth.generate_clip(") == 2, \
        f"call sites: {src.count('template_synth.generate_clip(')}"
    src = src.replace("template_synth.generate_clip(", "ts_generate_clip(")

    # --- 3. TEMPLATES comment: Template objects are now the inlined ones. ---
    src = replace_once(
        src,
        "# (tiled). Values are template_synth.Template objects.",
        "# (tiled). Values are Template objects (inlined template_synth, v19.1).",
        "TEMPLATES comment",
    )

    # --- 4. Top docstring: v19.1 + inlined note. ---
    src = replace_once(
        src,
        '"""Kaggle GPU kernel: bg-removal v19 — FULL-UNFREEZE fine-tune from',
        '"""Kaggle GPU kernel: bg-removal v19.1 — FULL-UNFREEZE fine-tune from',
        "docstring version",
    )
    # NOTE: these lines are INSIDE the module docstring, so they have
    # no "# " prefix (the earlier version of this builder assumed one
    # and failed the occurrence assert).
    src = replace_once(
        src,
        "watermark-templates; template_synth.py MUST be in the push dir —\n"
        "the script fails fast without it.)",
        "watermark-templates. v19.1: the template generator\n"
        "(data-fix/template_synth.py) is INLINED in this script — Kaggle\n"
        "kernels push uploads ONLY the code file, so the helper .py file\n"
        "never arrived (v19 failed at 10s with ModuleNotFoundError).\n"
        "No push-dir helper file is needed for the templates.)",
        "docstring push-dir note",
    )

    # --- 4b. Docstring push-dir line: the extra files are reference only. ---
    src = replace_once(
        src,
        "Push with: kaggle kernels push -p <push dir containing\n"
        "kaggle_train_v19_gpu.py + template_synth.py + realistic_blend.py +\n"
        "dense_gt_mask.png + the metadata>.",
        "Push with: kaggle kernels push -p <push dir containing\n"
        "kaggle_train_v19_gpu.py + the metadata>. (v19.1: the push dir also\n"
        "holds template_synth.py + realistic_blend.py + dense_gt_mask.png as\n"
        "REFERENCE copies only — Kaggle uploads just the code file, so they\n"
        "never reach the kernel; the script is self-contained.)",
        "docstring push-dir line",
    )

    # --- 5. Dense-GT routes comment: template placement is now primary. ---
    src = replace_between(
        src,
        "# v19: letter-coverage GT for the dense test",
        "#      (that would reward broad firing, the exact error v19 fixes).",
        (
            "# v19.1: letter-coverage GT for the dense test — the v2 TIGHT mask for\n"
            "# the dense image (dreamstime_103752677, method dog_tight_hand_box,\n"
            "# frac 0.0722 vs v1 loose 0.2034). It covers ~50-60% of the letters\n"
            "# (verified from the overlay) — the metric is coverage on the KNOWN\n"
            "# letter pixels, which is still a valid signal (a model that fires\n"
            "# on all the letters scores 1.0 on them). Routes, most robust first:\n"
            "#   1. Template placement (PRIMARY): the dreamstime_b template alpha\n"
            "#      pasted on an 800x533 canvas at the wordmark's position (the v1\n"
            "#      loose stripe's centroid when available, else the frame centre).\n"
            "#      Uses the MOUNTED watermark-templates dataset (TEMPLATES, filled\n"
            "#      by setup_templates() before this call) — datasets DO mount, so\n"
            "#      this route works on Kaggle with no file and no network.\n"
            "#      Approximate, but NOT the loose band itself (that would reward\n"
            "#      broad firing, the exact error v19 fixes).\n"
            "#   2. dense_gt_mask.png in the push dir (next to this script) — a\n"
            "#      LOCAL fallback only. Kaggle `kernels push` uploads ONLY the\n"
            "#      code file, so this file NEVER reaches the kernel (the same\n"
            "#      failure as template_synth.py in v19); on Kaggle this route\n"
            "#      is dead.\n"
            "#   3. GitHub raw download — only works if the repo is public.\n"
            "#      Aorigoon/bg-removal is PRIVATE, so this is expected to fail;\n"
            "#      kept as a last fallback.\n"
        ),
        "dense-GT routes comment",
    )
    src = replace_once(
        src,
        'DENSE_GT_SOURCE = None  # "push_dir" | "github_raw" | "template_placement"',
        'DENSE_GT_SOURCE = None  # "template_placement" | "push_dir" | "github_raw"',
        "DENSE_GT_SOURCE comment",
    )

    # --- 6. load_dense_gt: template placement FIRST, push-dir second,
    # GitHub last. ---
    src = replace_between(
        src,
        "def load_dense_gt(real_dir=None):",
        "    return DENSE_GT",
        (
            'def load_dense_gt(real_dir=None):\n'
            '    """Load the dense-test letter-coverage GT mask at its native\n'
            '    800x533 size (see the routes above). Called from main() BEFORE\n'
            '    training — fail fast if all routes fail (cheap at startup,\n'
            '    expensive after a 55-min run). Route order (v19.1): template\n'
            '    placement FIRST (mounted dataset, works on Kaggle), then the\n'
            '    push-dir file (local fallback only — it never uploads), then\n'
            '    GitHub raw (expected to fail — private repo). Sets the module\n'
            '    globals DENSE_GT / DENSE_GT_SOURCE. Returns the mask."""\n'
            '    global DENSE_GT, DENSE_GT_SOURCE\n'
            '    mask = None\n'
            '    # Route 1 (PRIMARY): template placement — mounted dataset only.\n'
            '    try:\n'
            '        mask = _dense_gt_from_template(real_dir)\n'
            '        DENSE_GT_SOURCE = "template_placement"\n'
            '    except Exception as e:\n'
            '        print(f"dense GT: template placement failed ({e}) — "\n'
            '              "trying the push-dir file", flush=True)\n'
            '        mask = None\n'
            '    # Route 2 (local fallback): push-dir file.\n'
            '    if mask is None and DENSE_GT_FILE.is_file():\n'
            '        mask = np.asarray(Image.open(DENSE_GT_FILE).convert("L"),\n'
            '                          dtype=np.float32) / 255.0\n'
            '        DENSE_GT_SOURCE = "push_dir"\n'
            '    # Route 3 (last): GitHub raw (expected to fail — private repo).\n'
            '    if mask is None:\n'
            '        try:\n'
            '            req = urllib.request.Request(DENSE_GT_URL, headers=REAL_UA)\n'
            '            with urllib.request.urlopen(req, timeout=30) as resp:\n'
            '                data = resp.read()\n'
            '            mask = np.asarray(Image.open(io.BytesIO(data)).convert("L"),\n'
            '                              dtype=np.float32) / 255.0\n'
            '            DENSE_GT_SOURCE = "github_raw"\n'
            '        except Exception as e:\n'
            '            print(f"dense GT: GitHub download failed ({e}) — "\n'
            '                  "no route left", flush=True)\n'
            '            mask = None\n'
            '    assert mask is not None and mask.size > 0 and float((mask > 0.5).sum()) > 0, (\n'
            '        "FAIL FAST: could not obtain the dense-test GT letter mask "\n'
            '        "by any route (template placement, push-dir file, GitHub).")\n'
            '    DENSE_GT = (mask > 0.5).astype(np.float32)\n'
            '    print(f"dense GT letter mask: {DENSE_GT.shape}, "\n'
            '          f"frac {float(DENSE_GT.mean()):.4f}, source {DENSE_GT_SOURCE}",\n'
            '          flush=True)\n'
            '    return DENSE_GT'
        ),
        "load_dense_gt",
    )

    # --- 7. _dense_gt_from_template docstring: it IS the primary route now. ---
    src = replace_once(
        src,
        "    [533, 800] 0/1 (alpha > 0.02). Approximate — the push-dir mask\n"
        "    is the primary route.\"\"\"",
        "    [533, 800] 0/1 (alpha > 0.02). Approximate — in v19.1 this IS the\n"
        "    primary route (the push-dir file never uploads to Kaggle).\"\"\"",
        "_dense_gt_from_template docstring",
    )

    # --- Sanity: the script must compile and contain no import of the
    # removed module. ---
    compile(src, str(SCRIPT), "exec")
    assert "import template_synth" not in src, "import template_synth remains"
    assert "from template_synth import" not in src, "from template_synth remains"
    assert "template_synth.generate_clip" not in src, "old call site remains"
    assert "def ts_generate_clip(" in src, "ts_generate_clip missing"
    assert "def generate(" in src, "generate missing"
    assert "def load_template(" in src, "load_template missing"
    assert "class Template" in src, "Template class missing"
    assert src.count("def _dilate_1px(") == 1, "must be exactly one _dilate_1px"
    SCRIPT.write_text(src)
    print(f"wrote {SCRIPT} ({orig_len} -> {len(src)} bytes)")


if __name__ == "__main__":
    main()
