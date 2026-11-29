import torch


def rgb_to_y(img):
    """RGB tensor (N,3,H,W) in [0,1] -> luminance Y (N,1,H,W) in [0,1] (ITU-R BT.601).

    SR papers usually report PSNR/SSIM on the Y channel of YCbCr, because human
    vision is most sensitive to luminance detail.
    """
    r, g, b = img[:, 0:1], img[:, 1:2], img[:, 2:3]
    return (16.0 + 65.481 * r + 128.553 * g + 24.966 * b) / 255.0


def _prepare(sr, hr, shave, y_channel):
    sr = sr.clamp(0.0, 1.0)
    hr = hr.clamp(0.0, 1.0)
    if y_channel:
        sr, hr = rgb_to_y(sr), rgb_to_y(hr)
    if shave > 0:  # border pixels are unreliable, standard practice is to ignore them
        sr = sr[..., shave:-shave, shave:-shave]
        hr = hr[..., shave:-shave, shave:-shave]
    return sr, hr


def psnr(sr, hr, shave=0, y_channel=True):
    """Mean PSNR (dB) over a batch. PSNR = 10 * log10(MAX^2 / MSE), with MAX = 1."""
    sr, hr = _prepare(sr, hr, shave, y_channel)
    mse = ((sr - hr) ** 2).flatten(1).mean(dim=1).clamp(min=1e-10)
    return (10.0 * torch.log10(1.0 / mse)).mean().item()


def ssim(sr, hr, shave=0, y_channel=True):
    """Mean SSIM over a batch (scikit-image implementation, data range 1)."""
    from skimage.metrics import structural_similarity

    sr, hr = _prepare(sr, hr, shave, y_channel)
    sr = sr.detach().cpu().float().numpy()
    hr = hr.detach().cpu().float().numpy()
    scores = []
    for a, b in zip(sr, hr):  # each is (C, H, W)
        if a.shape[0] == 1:
            scores.append(structural_similarity(a[0], b[0], data_range=1.0))
        else:
            scores.append(structural_similarity(a, b, data_range=1.0, channel_axis=0))
    return float(sum(scores) / len(scores))
