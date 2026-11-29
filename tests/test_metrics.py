import torch

from src.evaluation.metrics import psnr, ssim


def main():
    x = torch.rand(2, 3, 64, 64) * 0.8 + 0.1

    # A constant error of 0.1 gives MSE = 0.01, so PSNR must be exactly 20 dB
    assert abs(psnr(x + 0.1, x, y_channel=False) - 20.0) < 1e-3

    # Identical images: SSIM is 1 and PSNR is very high
    assert abs(ssim(x, x) - 1.0) < 1e-6
    assert psnr(x, x) > 90

    # A noisy copy must score lower than a clean copy
    noisy = (x + 0.1 * torch.randn_like(x)).clamp(0, 1)
    assert psnr(noisy, x) < psnr(x, x)
    assert ssim(noisy, x) < 1.0

    print("All metric checks passed.")


if __name__ == "__main__":
    main()
