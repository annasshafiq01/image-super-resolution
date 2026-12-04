import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import yaml
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.sr_dataset import SRDataset
from src.evaluation.metrics import psnr
from src.models import build_model


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU (no GPU found)")
    return device


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total, count = 0.0, 0
    for lr_img, hr_img in tqdm(loader, desc="train", leave=False):
        lr_img, hr_img = lr_img.to(device), hr_img.to(device)
        optimizer.zero_grad()
        loss = criterion(model(lr_img), hr_img)
        loss.backward()
        optimizer.step()
        total += loss.item() * lr_img.size(0)
        count += lr_img.size(0)
    return total / count


@torch.no_grad()
def validate(model, loader, criterion, device, scale):
    model.eval()
    loss_sum, psnr_sum, count = 0.0, 0.0, 0
    for lr_img, hr_img in loader:
        lr_img, hr_img = lr_img.to(device), hr_img.to(device)
        sr = model(lr_img)
        n = lr_img.size(0)
        loss_sum += criterion(sr, hr_img).item() * n
        psnr_sum += psnr(sr, hr_img, shave=scale) * n
        count += n
    return loss_sum / count, psnr_sum / count


@torch.no_grad()
def bicubic_baseline_psnr(loader, device, scale):
    """PSNR of plain bicubic upscaling on the validation set: the number to beat."""
    total, count = 0.0, 0
    for lr_img, hr_img in loader:
        lr_img, hr_img = lr_img.to(device), hr_img.to(device)
        up = F.interpolate(lr_img, scale_factor=scale, mode="bicubic", align_corners=False)
        total += psnr(up, hr_img, shave=scale) * lr_img.size(0)
        count += lr_img.size(0)
    return total / count


def save_checkpoint(path, model, optimizer, scheduler, epoch, history, best_psnr, cfg):
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "history": history,
            "best_psnr": best_psnr,
            "scale": cfg["scale"],
            "model_cfg": cfg["model"],   # lets inference rebuild the exact model
        },
        path,
    )


def plot_history(history, bicubic_psnr, out_path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(epochs, history["train_loss"], label="train")
    ax1.plot(epochs, history["val_loss"], label="validation")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("L1 loss"); ax1.set_title("Loss"); ax1.legend()
    ax2.plot(epochs, history["val_psnr"], label="SRNet")
    ax2.axhline(bicubic_psnr, color="gray", linestyle="--", label="bicubic baseline")
    ax2.set_xlabel("epoch"); ax2.set_ylabel("PSNR (dB, Y channel)")
    ax2.set_title("Validation PSNR"); ax2.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train the super-resolution model")
    parser.add_argument("--config", required=True)
    parser.add_argument("--train_dir")
    parser.add_argument("--val_dir")
    parser.add_argument("--output_dir")
    parser.add_argument("--resume", action="store_true", help="continue from last.pth")
    parser.add_argument("--init_from", help="start from the model weights of an existing checkpoint (fine-tuning)")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.train_dir: cfg["data"]["train_dir"] = args.train_dir
    if args.val_dir: cfg["data"]["val_dir"] = args.val_dir
    if args.output_dir: cfg["output_dir"] = args.output_dir

    scale, d, t = cfg["scale"], cfg["data"], cfg["train"]
    random.seed(t["seed"])
    torch.manual_seed(t["seed"])
    device = get_device()
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = SRDataset(d["train_dir"], scale, d["hr_patch_size"], train=True, repeat=d["repeat"],
                        degradation=d.get("degradation"))
    val_ds = SRDataset(d["val_dir"], scale, d["val_patch_size"], train=False)
    workers = t["num_workers"]
    loader_kw = dict(num_workers=workers, pin_memory=device.type == "cuda",
                     persistent_workers=workers > 0)
    train_loader = DataLoader(train_ds, batch_size=t["batch_size"], shuffle=True,
                              drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=t["batch_size"], shuffle=False, **loader_kw)
    print(f"Train: {len(train_ds)} patches/epoch | Validation: {len(val_ds)} images")

    model_kw = {k: v for k, v in cfg["model"].items() if k != "name"}
    model = build_model(cfg["model"]["name"], scale=scale, **model_kw).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    if d.get("degradation") is not None:
        print("Training with degraded LR inputs (blur, noise, JPEG, pixelation)")
    if args.init_from:
        init = torch.load(args.init_from, map_location=device)
        model.load_state_dict(init["model_state"])
        print(f"Fine-tuning: model weights initialized from {args.init_from}")

    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=t["lr"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=t["epochs"], eta_min=t["min_lr"])

    history = {"train_loss": [], "val_loss": [], "val_psnr": []}
    best_psnr, start_epoch = float("-inf"), 1

    last_path = out_dir / "last.pth"
    if args.resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        history, best_psnr = ckpt["history"], ckpt["best_psnr"]
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from epoch {ckpt['epoch']}")

    bicubic_psnr = bicubic_baseline_psnr(val_loader, device, scale)
    print(f"Bicubic baseline validation PSNR: {bicubic_psnr:.2f} dB")

    for epoch in range(start_epoch, t["epochs"] + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_psnr = validate(model, val_loader, criterion, device, scale)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_psnr"].append(val_psnr)

        print(f"Epoch {epoch:3d}/{t['epochs']} | train {train_loss:.5f} | "
              f"val {val_loss:.5f} | PSNR {val_psnr:.2f} dB | "
              f"lr {current_lr:.2e} | {time.time() - start:.0f}s")

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            save_checkpoint(out_dir / "best.pth", model, optimizer, scheduler,
                            epoch, history, best_psnr, cfg)
        save_checkpoint(last_path, model, optimizer, scheduler, epoch, history, best_psnr, cfg)
        plot_history(history, bicubic_psnr, out_dir / "training_curves.png")
        with open(out_dir / "history.json", "w") as f:
            json.dump({**history, "bicubic_psnr": bicubic_psnr}, f, indent=2)

    print(f"Done. Best validation PSNR: {best_psnr:.2f} dB. Files saved in {out_dir}")


if __name__ == "__main__":
    main()
