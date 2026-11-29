# AI-Based Image Super-Resolution System

A deep-learning system that enlarges low-resolution images 2x using a convolutional neural network **trained from scratch** in PyTorch, with a FastAPI backend and a responsive web interface for before/after comparison.

> **Status:** the x2 model is trained, evaluated and served through the web app. An x4 training configuration is included, but **no x4 model has been trained yet**, so the app currently offers 2x only.

## Results (x2)

Evaluated on the 100 DIV2K validation images, using the full images, the Y (luminance) channel and a border shave of 2 px. The low-resolution inputs are made by bicubic downscaling of the ground-truth images.

| Method | PSNR (dB) | SSIM |
|---|---|---|
| Bicubic interpolation | 32.43 | 0.9117 |
| **SRNet (this project)** | **34.99** | **0.9424** |

- Mean PSNR gain: **+2.56 dB**. SRNet scored higher PSNR than bicubic on **100 of 100** images.
- Largest gains: images 0803 (+6.5 dB), 0821 (+6.4 dB), 0828 (+6.0 dB). Smallest gains: 0857 (+0.4 dB), 0829 (+0.8 dB).
- Per-image numbers: `results/metrics.csv` produced by `src.evaluation.evaluate`.

![Training curves](docs/images/training_curves_x2.png)

![Comparison 1](docs/images/comparison_0803_x2.png)
![Comparison 2](docs/images/comparison_0802_x2.png)

**How to read these numbers**

- PSNR and SSIM measure closeness to the original pixels. A higher resolution does **not** automatically mean a more accurate reconstruction: the network produces *plausible* detail based on what it learned, and that detail may differ from what was in the real scene.
- The DIV2K validation set was also used to pick the best checkpoint during training. The effect is small here (the validation curve rose almost steadily), but a fully independent test set would be cleaner.
- These numbers are **not comparable to published benchmark tables**, which use different datasets, protocols and much longer training.

## Model: SRNet

A small residual network with sub-pixel convolution (a hybrid of ideas from ESPCN and EDSR), about **636,000 parameters**.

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

This model was **trained from scratch**. No pretrained weights were used.

| Setting | Value |
|---|---|
| Dataset | DIV2K: 800 training images, 100 validation images |
| LR generation | Bicubic downscaling of HR crops (Pillow), on the fly |
| Training patches | 96x96 HR (48x48 LR), 5 random crops per image per epoch (4,000 per epoch) |
| Augmentation | Random horizontal flip and 90-degree rotations |
| Loss | L1 |
| Optimizer | Adam, learning rate 2e-4 |
| Scheduler | Cosine annealing to 1e-6 over 30 epochs |
| Batch size / epochs | 16 / 30 |
| Hardware | Google Colab, Tesla T4 |
| Validation | Center crops (256x256) of the 100 validation images, PSNR on the Y channel |

During training, the validation PSNR rose from 31.72 dB (epoch 1) to 33.53 dB (epoch 30), against a bicubic baseline of 31.08 dB on the same crops. (The full-image evaluation above uses a different protocol, so its numbers differ.)

## Project structure

```
configs/            YAML experiment settings (x2, x4, smoke test)
src/
  datasets/         SRDataset (patches, augmentation), patch preparation, visual check
  models/           SRNet and model registry
  training/         train.py: loop, validation, scheduler, checkpoints, curves
  evaluation/       metrics.py (PSNR, SSIM), evaluate.py (full-image comparison)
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

1. Download the trained `best.pth` from the repository's **Releases** page and place it at `checkpoints/srnet_x2/best.pth`.
2. Start the server:

```powershell
uvicorn src.api.main:app --port 8000
```

3. Open http://127.0.0.1:8000. Upload an image (longest side up to 800 px, up to 10 MB), choose a scale, and compare the result with the slider. API docs are at `/docs`.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Available scales, device, limits |
| `POST /api/enhance` | Multipart `file` and `scale`; returns dimensions, processing time and the enhanced PNG (base64) |

Inference runs on CPU if no GPU is present, using overlapping tiles to limit memory.

## Train and evaluate

A GPU is strongly recommended (the x2 run used a free Colab T4). Training expects DIV2K HR images:

```bash
python -m src.training.train --config configs/srnet_x2.yaml \
  --train_dir /path/to/DIV2K_train_HR --val_dir /path/to/DIV2K_valid_HR \
  --output_dir checkpoints/srnet_x2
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

For x4, first cut the training images into patches (`python -m src.datasets.prepare_patches`) and use `configs/srnet_x4.yaml`. This configuration has not been run to completion yet.

## Limitations

- **Synthetic degradation only.** The model was trained on images shrunk by clean bicubic downscaling. Real-world images with JPEG compression, noise or camera blur are a different problem, and the model can treat compression artifacts as detail. Testing on a heavily compressed photo showed blotchy areas and halos around edges.
- **Plausible, not guaranteed accurate.** Added detail is a learned guess. Do not use the output where exact fidelity matters (for example forensic or medical work).
- **Small model, short training.** About 636k parameters and 30 epochs on one GPU session. Output is noticeably sharper than bicubic but remains softer than the true high-resolution image.
- **Pixel-loss training.** L1 loss optimizes for numerical similarity and tends to produce smooth textures. GAN-based methods such as SRGAN can look sharper but behave differently on PSNR/SSIM and can invent more detail.
- **x2 only for now.** No trained x4 model is included yet.
- **Input size limit.** The demo limits inputs to 800 px on the longest side to keep CPU processing time reasonable.

## Possible next steps

- Train and evaluate the x4 model.
- Add a held-out test set (for example Set5, Set14 or Urban100).
- Train with random blur, noise and JPEG compression to improve robustness on real photos.
- Add deeper variants (more residual blocks) or an adversarial and perceptual loss.

## References and data

- DIV2K dataset: Agustsson and Timofte, "NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study", CVPR Workshops 2017. Check the dataset's terms of use before redistributing any images.
- Shi et al., "Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network" (ESPCN), CVPR 2016.
- Lim et al., "Enhanced Deep Residual Networks for Single Image Super-Resolution" (EDSR), CVPR Workshops 2017.
