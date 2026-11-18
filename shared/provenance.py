"""Provenance for outputs (v1 placeholder).

Zain's design: the visible logo/watermark is removed for humans, but
ownership stays embedded so a machine can still tell whose image it was
(e.g. a stock-photo site). That needs two layers:

1. An invisible watermark in the pixels (robust to re-encode/crop).
2. C2PA / Content Credentials metadata on the file.

This v1 implements the simplest possible invisible watermark (LSB
steganography) so the pipeline exists end to end. It is FRAGILE: any
re-encode, resize or screenshot destroys it. A robust frequency-domain
watermark (DCT / SynthID-style) replaces it in v1.1 — tracked in
PHASE1_V1_REPORT.md.

Only numpy + PIL are used here (no torch), so this module runs anywhere.
"""

import numpy as np
from PIL import Image

MARKER = b"AORIGOON-PV1:"


def embed_lsb(image: Image.Image, payload: str) -> Image.Image:
    """Embed a short UTF-8 string in the least-significant bits.

    Payload is stored as MARKER + text + NUL. Capacity is
    (H * W * channels) bits; raises if the payload does not fit.
    """
    data = MARKER + payload.encode("utf-8") + b"\x00"
    bits = "".join(f"{byte:08b}" for byte in data)
    arr = np.array(image.convert("RGB")).copy()
    flat = arr.reshape(-1)
    if len(bits) > flat.size:
        raise ValueError(f"payload too large: {len(bits)} bits > {flat.size} capacity")
    for i, bit in enumerate(bits):
        flat[i] = (flat[i] & 0xFE) | int(bit)
    return Image.fromarray(flat.reshape(arr.shape).astype(np.uint8))


def extract_lsb(image: Image.Image) -> str | None:
    """Extract a payload embedded with embed_lsb, or None if absent."""
    flat = np.array(image.convert("RGB")).reshape(-1)
    bits = "".join(str(int(v) & 1) for v in flat)
    out = bytearray()
    for i in range(0, len(bits) - 7, 8):
        byte = int(bits[i : i + 8], 2)
        if byte == 0:
            break
        out.append(byte)
    if not out.startswith(MARKER):
        return None
    return bytes(out[len(MARKER):]).decode("utf-8", errors="replace")
