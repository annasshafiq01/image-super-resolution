import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save to file, no GUI window needed
import matplotlib.pyplot as plt
import torch.nn.functional as F

from src.datasets.sr_dataset import SRDataset


def main():
    parser = argparse.ArgumentParser(description="Sanity-check LR/HR patch pairs")
    parser.add_argument("--dir", required=True, help="folder of HR images")
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--patch", type=int, default=96)
    parser.add_argument("--n", type=int, default=4)
    args = parser.parse_args()

    ds = SRDataset(args.dir, scale=args.scale, hr_patch_size=args.patch, train=True)
    n = min(args.n, len(ds))
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6), squeeze=False)

    for i in range(n):
        lr, hr = ds[i]
        assert lr.shape == (3, args.patch // args.scale, args.patch // args.scale)
        assert hr.shape == (3, args.patch, args.patch)
        assert 0.0 <= lr.min() and lr.max() <= 1.0

        # Enlarge LR with nearest-neighbour just so both rows display at the same size
        lr_view = F.interpolate(lr[None], scale_factor=args.scale, mode="nearest")[0]
        axes[0][i].imshow(lr_view.permute(1, 2, 0).numpy())
        axes[0][i].set_title(f"LR {tuple(lr.shape[1:])}")
        axes[1][i].imshow(hr.permute(1, 2, 0).numpy())
        axes[1][i].set_title(f"HR {tuple(hr.shape[1:])}")
        axes[0][i].axis("off")
        axes[1][i].axis("off")

    out = Path("results/patch_check.png")
    out.parent.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"All shape and range checks passed. Saved {out}")


if __name__ == "__main__":
    main()
