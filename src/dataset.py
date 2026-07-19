import glob
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _to_tensor(image, mask):
    normalized = (image.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(normalized, (2, 0, 1))
    return torch.from_numpy(chw.copy()), torch.from_numpy((mask > 127).astype(np.float32)).unsqueeze(0)


def _augment(image, mask):
    if random.random() < 0.5:
        image = np.ascontiguousarray(image[:, ::-1, :])
        mask = np.ascontiguousarray(mask[:, ::-1])
    if random.random() < 0.3:
        alpha = random.uniform(0.8, 1.2)  # contrast
        beta = random.uniform(-20, 20)  # brightness
        image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return image, mask


class FloorSegDataset(Dataset):
    """Loads floor images + binary masks; resizes to `size`x`size`, applies
    light train-time augmentation (flip, brightness/contrast jitter), and
    normalizes with ImageNet stats to match the pretrained encoder."""

    def __init__(self, root, split, size=256):
        self.image_paths = sorted(glob.glob(os.path.join(root, split, "images", "*.jpg")))
        self.mask_dir = os.path.join(root, split, "masks")
        self.size = size
        self.is_train = split == "train"

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        stem = os.path.splitext(os.path.basename(img_path))[0]
        mask_path = os.path.join(self.mask_dir, f"{stem}.png")

        image = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        image = cv2.resize(image, (self.size, self.size))
        mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)

        if self.is_train:
            image, mask = _augment(image, mask)

        return _to_tensor(image, mask)
