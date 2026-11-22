#!/usr/bin/env python3
"""Verify the patched flux_fill_bag_demo.ipynb.

Checks (no GPU, no execution — static only):
  1. Valid JSON / nbformat 4, 10 cells, clean (no outputs, no execution counts).
  2. Every code cell parses as Python (IPython !/% lines stripped first).
  3. The T4 fix is present: 512px working crop, sequential offload, VAE
     slicing/tiling, attention slicing, progressive log, MI-GAN compares,
     FLUX failure tolerated.
  4. padding_mask_crop is gone; the only from_pretrained model is klein-4B.
Run: python3 verify_flux_notebook.py  (exit 0 = all checks pass)
"""
import ast
import json
import sys

NB = '/home/hatch/workspace/bg-removal-agentic/finetune/flux_fill_bag_demo.ipynb'

ok = True


def check(passed, msg):
    global ok
    print(('PASS' if passed else 'FAIL'), '-', msg)
    ok = ok and passed


with open(NB) as f:
    nb = json.load(f)
check(nb['nbformat'] == 4, f"nbformat 4 (got {nb['nbformat']})")
cells = nb['cells']
check(len(cells) == 10, f'10 cells (got {len(cells)})')

for i, c in enumerate(cells):
    if c['cell_type'] != 'code':
        continue
    check(c.get('outputs') == [], f'cell {i}: no stored outputs')
    check(c.get('execution_count') is None, f'cell {i}: no execution count')
    src = ''.join(c['source'])
    stripped = '\n'.join(
        ln for ln in src.split('\n')
        if not ln.strip().startswith(('!', '%')))
    try:
        ast.parse(stripped)
        print(f'PASS - cell {i}: syntax OK ({len(src.splitlines())} lines)')
    except SyntaxError as e:
        check(False, f'cell {i}: SYNTAX ERROR: {e}')

full = ''.join(''.join(c['source']) for c in cells)
cell7 = ''.join(cells[7]['source'])
cell8 = ''.join(cells[8]['source'])

check('WORK_LONG_SIDE = 512' in cell7, 'cell 7: WORK_LONG_SIDE = 512')
check('MARGIN = 96' in cell7, 'cell 7: MARGIN = 96 crop margin')
check('enable_sequential_cpu_offload' in cell7, 'cell 7: sequential CPU offload')
check('enable_vae_slicing' in cell7, 'cell 7: VAE slicing')
check('enable_vae_tiling' in cell7, 'cell 7: VAE tiling')
check('enable_attention_slicing' in cell7, 'cell 7: attention slicing')
check("del globals()[_n]" in cell7, 'cell 7: SAM freed from GPU before FLUX')
check('padding_mask_crop=' not in full,
      'padding_mask_crop never passed as an argument (only mentioned in a comment)')
check('flux_ok' in cell7 and 'flux_ok' in cell8, 'flux_ok flag in cells 7+8')
check('FLUX FAILED' in cell7, 'cell 7: FLUX failure logged loudly')
check('def log(' in ''.join(cells[2]['source']), 'cell 2: progressive log() helper')
check("run_log.txt', 'w')" in ''.join(cells[2]['source']),
      'cell 2: log truncated fresh at start')
check("run_log.txt', 'w')" not in cell8, 'cell 8: no longer overwrites the log')
check('compare_migan_2way' in ''.join(cells[6]['source']),
      'cell 6: MI-GAN 2-way compare saved before FLUX')
check('compare_migan_crop' in ''.join(cells[6]['source']),
      'cell 6: MI-GAN crop compare saved before FLUX')
check('os.path.exists(p)' in cell8, 'cell 8: lists only files that exist')
check('filled_flux.shape == image.shape' in cell7,
      'cell 7: full-res output shape asserted')
check('(base * (1 - alpha) + up * alpha)' in cell7,
      'cell 7: hole-only composite onto original full-res image')
import re
bfl_ids = sorted(set(re.findall(r'black-forest-labs/[A-Za-z0-9._\-/]+', full)))
check(bfl_ids == ['black-forest-labs/FLUX.2-klein-4B'],
      f'only BFL model id is FLUX.2-klein-4B (found: {bfl_ids})')
check(full.count('from_pretrained(') == 1,
      'exactly one from_pretrained call')
check(all('not' in ln.lower() for ln in full.split('\n') if 'klein-9B' in ln),
      'klein-9B appears only in do-NOT warnings, never as a model id')

print('ALL CHECKS PASSED' if ok else 'CHECKS FAILED')
sys.exit(0 if ok else 1)
