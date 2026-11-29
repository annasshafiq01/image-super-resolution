from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.models import build_model


@torch.no_grad()
def upscale_tensor(model, lr, tile=128, overlap=24):
    """Upscale an LR tensor (1,3,H,W) in [0,1], processing in overlapping tiles.

    Tiling keeps memory low on big images (CPU, web app). `overlap` must be at least
    the network's receptive-field radius (about 19 px for SRNet with 8 blocks) so
    tiled output matches full-image output; tests/test_tiling.py verifies this.
    """
    scale = model.scale
    _, _, h, w = lr.shape
    if tile is None or (h <= tile and w <= tile):
        return model(lr)

    out = lr.new_zeros(1, 3, h * scale, w * scale)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, x0 = max(y - overlap, 0), max(x - overlap, 0)
            y1, x1 = min(y + tile + overlap, h), min(x + tile + overlap, w)
            patch = model(lr[:, :, y0:y1, x0:x1])

            th, tw = min(tile, h - y) * scale, min(tile, w - x) * scale
            oy, ox = (y - y0) * scale, (x - x0) * scale
            out[:, :, y * scale:y * scale + th, x * scale:x * scale + tw] = \
                patch[:, :, oy:oy + th, ox:ox + tw]
    return out


def pil_to_tensor(img):
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def tensor_to_pil(t):
    arr = t.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((arr * 255.0).round().astype(np.uint8))


class SuperResolver:
    """Loads a trained checkpoint and enhances PIL images."""

    def __init__(self, checkpoint_path, device=None):
        if not Path(checkpoint_path).exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.scale = ckpt["scale"]
        cfg = dict(ckpt["model_cfg"])
        name = cfg.pop("name")
        self.model = build_model(name, scale=self.scale, **cfg).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    def enhance(self, img, tile=128, overlap=24):
        lr = pil_to_tensor(img).to(self.device)
        sr = upscale_tensor(self.model, lr, tile=tile, overlap=overlap)
        return tensor_to_pil(sr)
