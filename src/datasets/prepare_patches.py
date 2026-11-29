"""Cut large HR images into small patch files, once, so training does not
decode full 2K images on every step (the main slowdown of the first x2 run)."""
import argparse
from pathlib import Path

from PIL import Image
from tqdm import tqdm

IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def main():
    parser = argparse.ArgumentParser(description="Cut HR images into patch files")
    parser.add_argument("--src", required=True, help="folder of full HR images")
    parser.add_argument("--dst", required=True, help="output folder for patches")
    parser.add_argument("--patch", type=int, default=192, help="patch size in pixels")
    parser.add_argument("--stride", type=int, default=192, help="step between patches")
    args = parser.parse_args()

    paths = sorted(p for p in Path(args.src).iterdir() if p.suffix.lower() in IMG_EXTENSIONS)
    if not paths:
        raise FileNotFoundError(f"No images found in {args.src}")
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    count = 0
    for path in tqdm(paths, desc="images"):
        img = Image.open(path).convert("RGB")
        w, h = img.size
        for top in range(0, h - args.patch + 1, args.stride):
            for left in range(0, w - args.patch + 1, args.stride):
                patch = img.crop((left, top, left + args.patch, top + args.patch))
                patch.save(dst / f"{path.stem}_{top:04d}_{left:04d}.png", compress_level=1)
                count += 1
    print(f"Saved {count} patches ({args.patch}x{args.patch}) from {len(paths)} images to {dst}")


if __name__ == "__main__":
    main()
