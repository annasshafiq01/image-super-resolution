"""Realistic damage for training low-resolution inputs.

The HR target stays clean. Only the LR input is damaged, so the network learns
to remove blur, noise, compression artifacts and blocky enlargement while adding detail.

Order: blur (on HR) -> downscale with a random filter -> pixelate -> noise -> JPEG.
"""
import io
import random

import numpy as np
from PIL import Image, ImageFilter

DOWNSCALE_FILTERS = [
    Image.Resampling.BICUBIC,
    Image.Resampling.BILINEAR,
    Image.Resampling.BOX,
    Image.Resampling.LANCZOS,
]

DEFAULTS = {
    "random_filter_prob": 0.5,        # use a random downscale filter instead of bicubic
    "blur_prob": 0.4, "blur_radius": (0.3, 1.5),
    "pixelate_prob": 0.15, "pixelate_factor": (2, 3),
    "noise_prob": 0.4, "noise_sigma": (1.0, 12.0),   # on the 0-255 scale
    "jpeg_prob": 0.5, "jpeg_quality": (35, 95),
}


def degrade(hr, scale, cfg=None, rng=random):
    """Return a damaged LR PIL image of size (hr.width // scale, hr.height // scale).

    `rng` can be the `random` module or a `random.Random(seed)` instance
    (a seeded instance makes the damage reproducible, used by the evaluation).
    """
    c = {**DEFAULTS, **(cfg or {})}
    lr_size = (hr.width // scale, hr.height // scale)

    img = hr
    if rng.random() < c["blur_prob"]:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(*c["blur_radius"])))

    method = (rng.choice(DOWNSCALE_FILTERS)
              if rng.random() < c["random_filter_prob"] else Image.Resampling.BICUBIC)
    lr = img.resize(lr_size, method)

    if rng.random() < c["pixelate_prob"]:
        f = rng.randint(*c["pixelate_factor"])
        small = (max(1, lr.width // f), max(1, lr.height // f))
        lr = lr.resize(small, Image.Resampling.BICUBIC).resize(lr_size, Image.Resampling.NEAREST)

    if rng.random() < c["noise_prob"]:
        sigma = rng.uniform(*c["noise_sigma"])
        noise_rng = np.random.default_rng(rng.getrandbits(32))
        arr = np.asarray(lr, dtype=np.float32)
        arr = arr + noise_rng.normal(0.0, sigma, arr.shape)
        lr = Image.fromarray(np.clip(arr, 0, 255).round().astype(np.uint8))

    if rng.random() < c["jpeg_prob"]:
        buffer = io.BytesIO()
        lr.save(buffer, format="JPEG", quality=rng.randint(*c["jpeg_quality"]))
        buffer.seek(0)
        lr = Image.open(buffer).convert("RGB")

    return lr
