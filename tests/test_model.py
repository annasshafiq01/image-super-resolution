import torch

from src.models import build_model


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def main():
    for scale in (2, 4):
        model = build_model("srnet", scale=scale)
        print(f"x{scale}: {count_params(model):,} parameters")

        # 1) Output shape for a batch of LR patches
        x = torch.rand(2, 3, 48, 48)
        y = model(x)
        assert y.shape == (2, 3, 48 * scale, 48 * scale), y.shape

        # 2) Fully convolutional: works on any image size, not only square patches
        x = torch.rand(1, 3, 37, 53)
        y = model(x)
        assert y.shape == (1, 3, 37 * scale, 53 * scale), y.shape

        # 3) Gradients reach every parameter (the network is trainable)
        model.zero_grad()
        model(torch.rand(1, 3, 24, 24)).mean().backward()
        assert all(p.grad is not None for p in model.parameters())

    print("All model checks passed.")


if __name__ == "__main__":
    main()
