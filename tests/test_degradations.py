import random

import numpy as np
from PIL import Image

from src.datasets.degradations import degrade


def main():
    rng_img = np.random.default_rng(0)
    hr = Image.fromarray((rng_img.random((96, 96, 3)) * 255).astype("uint8"))

    for scale in (2, 4):
        everything = {"blur_prob": 1, "pixelate_prob": 1, "noise_prob": 1, "jpeg_prob": 1,
                      "random_filter_prob": 1}
        lr = degrade(hr, scale, everything, rng=random.Random(1))
        assert lr.size == (96 // scale, 96 // scale), lr.size
        assert lr.mode == "RGB"

        # Same seed gives identical damage (needed for fair model comparison)
        a = np.asarray(degrade(hr, scale, rng=random.Random(5)))
        b = np.asarray(degrade(hr, scale, rng=random.Random(5)))
        assert (a == b).all()

        # With every option off, the result is the clean bicubic downscale
        off = {"blur_prob": 0, "pixelate_prob": 0, "noise_prob": 0, "jpeg_prob": 0,
               "random_filter_prob": 0}
        clean = degrade(hr, scale, off, rng=random.Random(2))
        expected = hr.resize((96 // scale, 96 // scale), Image.Resampling.BICUBIC)
        assert (np.asarray(clean) == np.asarray(expected)).all()

        # Noise really changes pixels
        noisy = degrade(hr, scale, {**off, "noise_prob": 1, "noise_sigma": (10, 10)},
                        rng=random.Random(3))
        assert (np.asarray(noisy).astype(int) != np.asarray(expected).astype(int)).any()

    print("Degradation checks passed.")


if __name__ == "__main__":
    main()
