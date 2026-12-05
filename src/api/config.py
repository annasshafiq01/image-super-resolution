from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# mode -> {scale: checkpoint}. A mode or scale is offered only if its file exists.
#   standard: trained on clean bicubic-downscaled images
#   robust  : the standard model fine-tuned on blurred, noisy, JPEG-compressed and pixelated inputs
CHECKPOINTS = {
    "standard": {
        2: ROOT / "checkpoints" / "srnet_x2" / "best.pth",
        4: ROOT / "checkpoints" / "srnet_x4" / "best.pth",
    },
    "robust": {
        2: ROOT / "checkpoints" / "srnet_x2_robust" / "best.pth",
        4: ROOT / "checkpoints" / "srnet_x4_robust" / "best.pth",
    },
}

FRONTEND_DIR = ROOT / "frontend"

MAX_UPLOAD_BYTES = 10 * 1024 * 1024   # reject uploads larger than 10 MB
MAX_INPUT_SIDE = 800                  # longest allowed input side in pixels (keeps CPU time sane)
ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP", "BMP"}
TILE = 128                            # tile size for memory-friendly inference
