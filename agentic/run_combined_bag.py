"""Re-run the combined bag demo with the chunked-SAM patch.

run.py's SAM embed OOM-kills on this VM while the sibling data-prep
jobs hold ~2 GB (stock attention materializes a ~0.5 GB matrix per
global block). This wrapper installs the exact chunked attention
forward from probe_handles, then runs run.py's --object-remove path
for the 05 handbag click. Same command as the original combined_bag
demo; outputs overwrite ../outputs-agentic/combined_bag/.

Run: ~/workspace/bg-removal-venv/bin/python run_combined_bag.py
"""

import sys

from probe_handles import patch_sam_attention

patch_sam_attention()

sys.argv = ["run.py",
            "--image", "../test-images/05_person_street.jpg",
            "--out", "../outputs-agentic/combined_bag",
            "--object-remove", "--clicks", "300,530",
            "--names", "handbag", "--device", "cpu"]

import run  # noqa: E402

sys.exit(run.main())
