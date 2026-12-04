import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from src.datasets.degradations import degrade
from src.evaluation.metrics import psnr, ssim
from src.inference.predictor import SuperResolver, pil_to_tensor

IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def save_comparison(name, lr, bicubic, sr, hr, scores, scale, crop, out_path):
    """Zoomed 4-panel figure: LR | bicubic | SRNet | ground-truth HR."""
    w, h = hr.size
    crop = min(crop, w, h)
    crop -= crop % scale
    left = ((w - crop) // 2) // scale * scale
    top = ((h - crop) // 2) // scale * scale
    box = (left, top, left + crop, top + crop)
    lr_box = tuple(v // scale for v in box)

    panels = [
        (f"Low-res input (x{scale} smaller)",
         lr.crop(lr_box).resize((crop, crop), Image.Resampling.NEAREST)),
        (f"Bicubic\nPSNR {scores['bicubic_psnr']:.2f}  SSIM {scores['bicubic_ssim']:.4f}",
         bicubic.crop(box)),
        (f"SRNet (ours)\nPSNR {scores['sr_psnr']:.2f}  SSIM {scores['sr_ssim']:.4f}",
         sr.crop(box)),
        ("Ground-truth HR", hr.crop(box)),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.8))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle(f"{name}: zoomed crop shown; scores are for the FULL image", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained SR model on full images")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--hr_dir", required=True, help="folder of ground-truth HR images")
    parser.add_argument("--out_dir", default="results/evaluation")
    parser.add_argument("--num_images", type=int, default=None, help="limit images (default: all)")
    parser.add_argument("--num_comparisons", type=int, default=6)
    parser.add_argument("--crop", type=int, default=192, help="zoom crop size (HR pixels)")
    parser.add_argument("--tile", type=int, default=128)
    parser.add_argument("--degrade", action="store_true",
                        help="damage the LR inputs (blur, noise, JPEG, pixelation) with a fixed seed")
    parser.add_argument("--seed", type=int, default=0, help="seed for --degrade (same seed = same damage)")
    args = parser.parse_args()

    sr_engine = SuperResolver(args.checkpoint)
    scale = sr_engine.scale
    print(f"Device: {sr_engine.device} | scale: x{scale}")

    paths = sorted(p for p in Path(args.hr_dir).iterdir() if p.suffix.lower() in IMG_EXTENSIONS)
    if args.num_images:
        paths = paths[: args.num_images]
    if not paths:
        raise FileNotFoundError(f"No images in {args.hr_dir}")

    out_dir = Path(args.out_dir)
    (out_dir / "comparisons").mkdir(parents=True, exist_ok=True)
    rows = []
    rng = random.Random(args.seed)

    for i, path in enumerate(paths):
        hr = Image.open(path).convert("RGB")
        w, h = hr.size
        hr = hr.crop((0, 0, w - w % scale, h - h % scale))   # size divisible by scale
        w, h = hr.size

        if args.degrade:
            lr = degrade(hr, scale, rng=rng)
        else:
            lr = hr.resize((w // scale, h // scale), Image.Resampling.BICUBIC)
        bicubic = lr.resize((w, h), Image.Resampling.BICUBIC)
        sr = sr_engine.enhance(lr, tile=args.tile)

        hr_t, bic_t, sr_t = pil_to_tensor(hr), pil_to_tensor(bicubic), pil_to_tensor(sr)
        scores = {
            "image": path.name,
            "bicubic_psnr": psnr(bic_t, hr_t, shave=scale),
            "sr_psnr": psnr(sr_t, hr_t, shave=scale),
            "bicubic_ssim": ssim(bic_t, hr_t, shave=scale),
            "sr_ssim": ssim(sr_t, hr_t, shave=scale),
        }
        rows.append(scores)
        print(f"[{i + 1}/{len(paths)}] {path.name}: "
              f"PSNR {scores['bicubic_psnr']:.2f} -> {scores['sr_psnr']:.2f} | "
              f"SSIM {scores['bicubic_ssim']:.4f} -> {scores['sr_ssim']:.4f}")

        if i < args.num_comparisons:
            save_comparison(path.stem, lr, bicubic, sr, hr, scores, scale, args.crop,
                            out_dir / "comparisons" / f"{path.stem}_x{scale}.png")

    with open(out_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    n = len(rows)
    mean = lambda key: sum(r[key] for r in rows) / n
    summary = {
        "num_images": n,
        "degraded_inputs": bool(args.degrade),
        "scale": scale,
        "bicubic_psnr": mean("bicubic_psnr"),
        "sr_psnr": mean("sr_psnr"),
        "bicubic_ssim": mean("bicubic_ssim"),
        "sr_ssim": mean("sr_ssim"),
        "images_where_sr_beats_bicubic_psnr": sum(r["sr_psnr"] > r["bicubic_psnr"] for r in rows),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Summary (Y channel, borders shaved, full images) ===")
    print(f"Images evaluated : {n}")
    print(f"PSNR  bicubic {summary['bicubic_psnr']:.2f} dB | SRNet {summary['sr_psnr']:.2f} dB "
          f"| gain {summary['sr_psnr'] - summary['bicubic_psnr']:+.2f} dB")
    print(f"SSIM  bicubic {summary['bicubic_ssim']:.4f} | SRNet {summary['sr_ssim']:.4f}")
    print(f"SRNet beats bicubic (PSNR) on {summary['images_where_sr_beats_bicubic_psnr']}/{n} images")
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
