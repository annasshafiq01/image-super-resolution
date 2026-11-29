import torch

from src.inference.predictor import upscale_tensor
from src.models import build_model


def main():
    torch.manual_seed(0)
    for scale in (2, 4):
        model = build_model("srnet", scale=scale, num_feats=16, num_blocks=8).eval()
        x = torch.rand(1, 3, 70, 90)
        with torch.no_grad():
            full = model(x)
        tiled = upscale_tensor(model, x, tile=32, overlap=24)
        assert full.shape == tiled.shape, (full.shape, tiled.shape)
        diff = (full - tiled).abs().max().item()
        print(f"x{scale}: max difference tiled vs full = {diff:.2e}")
        assert diff < 1e-4

    print("Tiling check passed: tiled output matches full-image output.")


if __name__ == "__main__":
    main()
