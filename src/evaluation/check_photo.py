"""Fair test on your own photos, independent of DIV2K.

Step 1  make : turn a sharp photo into a low-resolution test image (plus a reference copy)
Step 2        upload the low-res image to the web app and download the enhanced result
Step 3  score: compare bicubic and SRNet against the reference

Photos from your own camera were never seen by the model during training or model selection.
Output goes to results/photo_check/ (ignored by Git, so personal photos are not committed).
"""
import argparse
from pathlib import Path

from PIL import Image, ImageOps

MAX_LR_SIDE = 800  # same limit as the web app


def make(args):
    s = args.scale
    img = ImageOps.exif_transpose(Image.open(args.input)).convert("RGB")
    w, h = img.size

    # Keep the low-res image within the web app limit, and make the size divisible by the scale.
    factor = min(1.0, s * args.max_lr_side / max(w, h))
    new_w = max(s, int(w * factor) // s * s)
    new_h = max(s, int(h * factor) // s * s)
    if factor < 1.0:
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    else:
        img = img.crop((0, 0, new_w, new_h))

    lr = img.resize((new_w // s, new_h // s), Image.Resampling.BICUBIC)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.input).stem
    ref_path = out / f"{stem}_ref.png"
    lr_path = out / f"{stem}_lowres_x{s}.png"
    img.save(ref_path)
    lr.save(lr_path)
    print(f"Reference (ground truth): {ref_path}  {img.size[0]}x{img.size[1]}")
    print(f"Low-res test image      : {lr_path}  {lr.size[0]}x{lr.size[1]}")
    print(f"Next: upload the low-res image in the web app with {s}x selected, then download the result.")


def score(args):
    from src.evaluation.metrics import psnr, ssim
    from src.inference.predictor import pil_to_tensor

    ref = Image.open(args.reference).convert("RGB")
    lr = Image.open(args.lowres).convert("RGB")
    sr = Image.open(args.enhanced).convert("RGB")
    if sr.size != ref.size:
        raise SystemExit(f"Size mismatch: enhanced {sr.size} vs reference {ref.size}. "
                         "Use the same scale for 'make' and for the web app.")
    scale = ref.size[0] // lr.size[0]
    bicubic = lr.resize(ref.size, Image.Resampling.BICUBIC)

    ref_t, bic_t, sr_t = (pil_to_tensor(x) for x in (ref, bicubic, sr))
    print(f"Scale: x{scale} | image: {ref.size[0]}x{ref.size[1]} | Y channel, borders shaved")
    print(f"Bicubic : PSNR {psnr(bic_t, ref_t, shave=scale):.2f} dB | SSIM {ssim(bic_t, ref_t, shave=scale):.4f}")
    print(f"SRNet   : PSNR {psnr(sr_t, ref_t, shave=scale):.2f} dB | SSIM {ssim(sr_t, ref_t, shave=scale):.4f}")


def main():
    parser = argparse.ArgumentParser(description="Fair test on your own photos")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("make", help="create a low-res test image and a reference")
    p.add_argument("--input", required=True, help="a sharp photo (PNG or JPEG)")
    p.add_argument("--scale", type=int, choices=[2, 4], default=2)
    p.add_argument("--max_lr_side", type=int, default=MAX_LR_SIDE,
                   help="longest side of the low-res image (use ~400 for x4 to keep results small)")
    p.add_argument("--out_dir", default="results/photo_check")
    p.set_defaults(func=make)

    p = sub.add_parser("score", help="compare bicubic and SRNet with the reference")
    p.add_argument("--reference", required=True)
    p.add_argument("--lowres", required=True)
    p.add_argument("--enhanced", required=True, help="the PNG downloaded from the web app")
    p.set_defaults(func=score)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
