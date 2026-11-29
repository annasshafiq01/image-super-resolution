from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# One checkpoint per scale factor. A scale is offered to users only if its file exists.
CHECKPOINTS = {
    2: ROOT / "checkpoints" / "srnet_x2" / "best.pth",
    4: ROOT / "checkpoints" / "srnet_x4" / "best.pth",
}

FRONTEND_DIR = ROOT / "frontend"

MAX_UPLOAD_BYTES = 10 * 1024 * 1024   # reject uploads larger than 10 MB
MAX_INPUT_SIDE = 800                  # longest allowed input side in pixels (keeps CPU time sane)
ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP", "BMP"}
TILE = 128                            # tile size for memory-friendly inference
