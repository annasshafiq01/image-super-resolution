# AI-Based Image Super-Resolution System

A deep-learning system that enlarges low-resolution images 2x or 4x using a convolutional neural network **trained from scratch** in PyTorch, with a FastAPI backend and a responsive web interface for before/after comparison.

## Results

Evaluated on the 100 DIV2K validation images, using the full images, the Y (luminance) channel and a border shave equal to the scale factor. The low-resolution inputs are made by bicubic downscaling of the ground-truth images.

| Scale | Method | PSNR (dB) | SSIM |
|---|---|---|---|
| x2 | Bicubic interpolation | 32.43 | 0.9117 |
| x2 | **SRNet (this project)** | **34.99** | **0.9424** |
| x4 | Bicubic interpolation | 28.10 | 0.7858 |
| x4 | **SRNet (this project)** | **30.03** | **0.8406** |

- x2: mean PSNR gain **+2.56 dB**; SRNet scored higher PSNR than bicubic on **100 of 100** images. Largest gains: images 0803 (+6.5 dB), 0821 (+6.4 dB), 0828 (+6.0 dB). Smallest gains: 0857 (+0.4 dB), 0829 (+0.8 dB).
- x4: mean PSNR gain **+1.92 dB**; higher PSNR than bicubic on **100 of 100** images.
- Per-image numbers are written to `metrics.csv` by `src.evaluation.evaluate`.

### Training curves

![x2 training curves](docs/images/training_curves_x2.png)
![x4 training curves](docs/images/training_curves_x4.png)

### Example comparisons (zoomed crops; scores are for the full image)

x2:

![x2 example 1](docs/images/comparison_0803_x2.png)
![x2 example 2](docs/images/comparison_0802_x2.png)

x4:

![x4 example 1](docs/images/comparison_0801_x4.png)
![x4 example 2](docs/images/comparison_0803_x4.png)

### Where the model helps least

![weak case 0857](docs/images/weak_0857_x2.png)
![weak case 0829](docs/images/weak_0829_x2.png)

- **0857** is a very soft, out-of-focus image. There is little fine detail in the low-resolution input to sharpen, and the ground truth contains fine grain that the model does not reproduce, so the result is close to bicubic (+0.4 dB).
- **0829** has dense, hair-like texture. The model sharpens edges, but the individual strands differ from the ground truth, and SSIM stays low (0.72) for both methods (+0.8 dB).

### How to read these numbers

- PSNR and SSIM measure closeness to the original pixels. A higher resolution does **not** automatically mean a more accurate reconstruction: the network produces *plausible* detail based on what it learned, and that detail may differ from what was in the real scene.
- The DIV2K validation set was also used to pick the best checkpoint during training. The effect is small here (the validation curves rose almost steadily), but a fully independent test set would be cleaner. `src/evaluation/check_photo.py` lets you test on your own photos, which the model has never seen.
- These numbers are **not comparable to published benchmark tables**, which use different datasets, protocols and much longer training.

## Model: SRNet

A small residual network with sub-pixel convolution (a hybrid of ideas from ESPCN and EDSR). It has **636,492 parameters at x2** and **657,264 at x4** (the last layer has more channels).

```mermaid
flowchart LR
    A[LR image] --> B[Head conv 3x3<br/>3 to 64 channels]
    B --> C[8 x Residual block<br/>conv, ReLU, conv, skip]
    C --> D[Conv 3x3]
    B -- global skip --> E((+))
    D --> E
    E --> F[Conv 3x3<br/>to 3 x scale^2 channels]
    F --> G[PixelShuffle<br/>x scale]
    G --> H((+))
    A -- bicubic upscale --> H
    H --> I[SR image]
```

- **Sub-pixel convolution (PixelShuffle):** almost all computation happens at low resolution, and the last layer rearranges `3 x scale^2` channels into a larger image.
- **Residual blocks without batch normalization:** each block learns a correction to its input.
- **Bicubic skip connection:** the network predicts only the missing high-frequency detail on top of a bicubic upscale.

Model code is in `src/models/`. New architectures can be added by registering them in `src/models/__init__.py`.

## Training (what was actually done)

Both models were **trained from scratch**. No pretrained weights were used.

| Setting | x2 | x4 |
|---|---|---|
| Dataset | DIV2K: 800 training, 100 validation images | same |
| LR generation | Bicubic downscaling of HR crops (Pillow), on the fly | same |
| Training patches | 96x96 HR crops (48x48 LR), 5 random crops per image per epoch (4,000 per epoch) | 192x192 HR patches (48x48 LR), cut once with `prepare_patches.py`: 55,510 per epoch |
| Augmentation | Random horizontal flip and 90-degree rotations | same |
| Loss | L1 | L1 |
| Optimizer / scheduler | Adam, learning rate 2e-4, cosine annealing to 1e-6 | same |
| Batch size / epochs | 16 / 30 | 16 / 10 |
| Hardware / time | Colab T4, about 330 s per epoch | Colab T4, about 195 s per epoch (about 33 minutes total) |
| Validation (center crops, Y channel) | bicubic 31.08 dB, SRNet 31.72 dB at epoch 1 and 33.53 dB at epoch 30 | bicubic 26.81 dB, SRNet 27.94 dB at epoch 1 and 28.60 dB at epoch 10 |

The full-image evaluation above uses a different protocol from these validation crops, so the numbers differ.

## Project structure

```
configs/            YAML experiment settings (x2, x4, smoke test)
src/
  datasets/         SRDataset (patches, augmentation), patch preparation, visual check
  models/           SRNet and model registry
  training/         train.py: loop, validation, scheduler, checkpoints, curves
  evaluation/       metrics.py (PSNR, SSIM), evaluate.py (full-image comparison),
                    check_photo.py (fair test on your own photos)
  inference/        predictor.py: checkpoint loading and tiled inference
  api/              FastAPI backend (config.py, main.py)
frontend/           index.html, style.css, app.js
tests/              model, metrics and tiling checks
checkpoints/        trained weights (not stored in Git)
docs/images/        figures used in this README
```

## Setup (Windows, PowerShell)

Python 3.12 is recommended (very new Python versions may lack PyTorch wheels).

```powershell
git clone https://github.com/annasshafiq01/image-super-resolution.git
cd image-super-resolution
py -3.12 -m venv venv
venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Run the checks:

```powershell
python -m tests.test_model
python -m tests.test_metrics
python -m tests.test_tiling
```

## Run the web app

1. From the repository's **Releases** page, download the trained weights and place them as follows. The app offers a scale only if its file exists.
   - x2: `best.pth` (release `v0.1-x2`) goes to `checkpoints/srnet_x2/best.pth`
   - x4: `best_x4.pth` (release `v0.2-x4`) goes to `checkpoints/srnet_x4/best.pth` (note the rename)
2. Start the server:

```powershell
uvicorn src.api.main:app --port 8000
```

3. Open http://127.0.0.1:8000. Upload an image (longest side up to 800 px, up to 10 MB), choose a scale, and compare the result with the slider. API docs are at `/docs`. A 4x result is 16 times the pixels of the input, so use smaller inputs for 4x.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Available scales, device, limits |
| `POST /api/enhance` | Multipart `file` and `scale`; returns dimensions, processing time and the enhanced PNG (base64) |

Inference runs on CPU if no GPU is present, using overlapping tiles to limit memory.

## Train and evaluate

A GPU is strongly recommended (both runs used a free Colab T4). Training expects DIV2K HR images:

```bash
python -m src.training.train --config configs/srnet_x2.yaml \
  --train_dir /path/to/DIV2K_train_HR --val_dir /path/to/DIV2K_valid_HR \
  --output_dir checkpoints/srnet_x2
```

For x4, first cut the training images into patches so training does not decode full images on every step:

```bash
python -m src.datasets.prepare_patches --src /path/to/DIV2K_train_HR --dst /path/to/DIV2K_train_patches
python -m src.training.train --config configs/srnet_x4.yaml \
  --train_dir /path/to/DIV2K_train_patches --val_dir /path/to/DIV2K_valid_HR \
  --output_dir checkpoints/srnet_x4
```

Add `--resume` to continue an interrupted run. A tiny CPU smoke test that checks the whole pipeline on a few images:

```powershell
python -m src.training.train --config configs/smoke_test.yaml
```

Evaluate on full images and create comparison figures:

```bash
python -m src.evaluation.evaluate --checkpoint checkpoints/srnet_x2/best.pth \
  --hr_dir /path/to/DIV2K_valid_HR --out_dir results/evaluation
```

### Test on your own photos

```powershell
python -m src.evaluation.check_photo make --input "C:\path\to\sharp_photo.jpg" --scale 2
# upload results\photo_check\sharp_photo_lowres_x2.png in the web app (2x) and download the result
python -m src.evaluation.check_photo score --reference results\photo_check\sharp_photo_ref.png `
  --lowres results\photo_check\sharp_photo_lowres_x2.png --enhanced "C:\path\to\downloaded_result.png"
```

## Limitations

- **Synthetic degradation only.** The models were trained on images shrunk by clean bicubic downscaling. Real-world images with JPEG compression, noise or camera blur are a different problem, and the model can treat compression artifacts as detail. On a small, heavily compressed web image, the 2x result showed blotchy areas and halos around edges, and the 4x result showed faint grid-like lines, which is consistent with compression block patterns being enlarged.
- **Plausible, not guaranteed accurate.** Added detail is a learned guess. Do not use the output where exact fidelity matters (for example forensic or medical work).
- **Small models, short training.** About 650k parameters, 30 epochs at x2 and only 10 epochs at x4. Output is noticeably sharper than bicubic but remains softer than the true high-resolution image.
- **Gains vary by image content.** Very blurry images and dense random textures benefit least (see the examples above).
- **Pixel-loss training.** L1 loss optimizes for numerical similarity and tends to produce smooth textures. GAN-based methods such as SRGAN can look sharper but behave differently on PSNR/SSIM and can invent more detail.
- **Input size limit.** The demo limits inputs to 800 px on the longest side to keep CPU processing time reasonable.

## Possible next steps

- Train the x4 model for longer.
- Add a held-out test set (for example Set5, Set14 or Urban100).
- Train with random blur, noise and JPEG compression to improve robustness on real photos.
- Add deeper variants (more residual blocks) or an adversarial and perceptual loss.

## References and data

- DIV2K dataset: Agustsson and Timofte, "NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study", CVPR Workshops 2017. Check the dataset's terms of use before redistributing any images.
- Shi et al., "Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network" (ESPCN), CVPR 2016.
- Lim et al., "Enhanced Deep Residual Networks for Single Image Super-Resolution" (EDSR), CVPR Workshops 2017.
