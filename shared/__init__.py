"""Shared modules for the Aorigoon bg-removal models.

Everything in here is used by more than one model:

- ffc.py: Fast Fourier Convolution blocks (LaMa-style inpainting).
- temporal.py: ConvGRU temporal memory (video models).
- logo_detection.py: logo mask prediction head (image + video logo models).
- provenance.py: invisible watermark + ownership metadata for outputs.
"""
