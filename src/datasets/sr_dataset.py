import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.datasets.degradations import degrade

IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


class SRDataset(Dataset):
    """Yields (lr_patch, hr_patch) tensor pairs, created on the fly from HR images.

    Train mode: random crop + random flip/rotation.
    Eval mode:  deterministic center crop, no augmentation.
    """

    def __init__(self, image_dir, scale=2, hr_patch_size=96, train=True, repeat=1,
                 degradation=None):
        if hr_patch_size % scale != 0:
            raise ValueError("hr_patch_size must be divisible by scale")

        self.image_paths = sorted(
            p for p in Path(image_dir).iterdir() if p.suffix.lower() in IMG_EXTENSIONS
        )
        if not self.image_paths:
            raise FileNotFoundError(f"No images found in {image_dir}")

        self.scale = scale
        self.hr_patch_size = hr_patch_size
        self.train = train
        # dict of degradation settings (see degradations.py); None = clean bicubic only
        self.degradation = degradation
        # In train mode, each image is visited `repeat` times per epoch
        # (each visit gives a different random crop).
        self.repeat = repeat if train else 1

    def __len__(self):
        return len(self.image_paths) * self.repeat

    def __getitem__(self, idx):
        path = self.image_paths[idx % len(self.image_paths)]
        hr = Image.open(path).convert("RGB")

        hr = self._crop(hr, path)
        if self.train:
            hr = self._augment(hr)

        if self.train and self.degradation is not None:
            lr = degrade(hr, self.scale, self.degradation)
        else:
            lr_size = self.hr_patch_size // self.scale
            lr = hr.resize((lr_size, lr_size), Image.Resampling.BICUBIC)

        return self._to_tensor(lr), self._to_tensor(hr)

    def _crop(self, img, path):
        w, h = img.size
        p = self.hr_patch_size
        if w < p or h < p:
            raise ValueError(f"{path.name} ({w}x{h}) is smaller than patch size {p}")
        if self.train:
            left = random.randint(0, w - p)
            top = random.randint(0, h - p)
        else:
            left, top = (w - p) // 2, (h - p) // 2
        return img.crop((left, top, left + p, top + p))

    @staticmethod
    def _augment(img):
        if random.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        for _ in range(random.randint(0, 3)):
            img = img.transpose(Image.Transpose.ROTATE_90)
        return img

    @staticmethod
    def _to_tensor(img):
        arr = np.array(img, dtype=np.float32) / 255.0   # HWC, range [0, 1]
        return torch.from_numpy(arr).permute(2, 0, 1)    # CHW, as PyTorch expects
