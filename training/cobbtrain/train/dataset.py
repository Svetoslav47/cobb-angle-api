# Dataset structure follows https://github.com/yijingru/Vertebra-Landmark-Detection
# (dataset.BaseDataset, train.collater). Copyright (c) 2020 Jingru Yi. MIT License.
"""Torch Dataset over cobbtrain.datasets.load_aasce samples, plus the train/val split."""
from __future__ import annotations

import hashlib
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from cobbtrain.datasets import Sample
from spinecobb.model.codec import INPUT_H, INPUT_W, DOWN_RATIO

from .augment import AugConfig, augment_train
from .targets import generate_ground_truth


def is_val_id(sample_id: str, val_mod: int = 10) -> bool:
    """Deterministic ~1/val_mod hold-out by md5 of the sample id."""
    return int(hashlib.md5(sample_id.encode("utf-8")).hexdigest(), 16) % val_mod == 0


def split_train_val(samples: Sequence[Sample], val_mod: int = 10) -> Tuple[List[Sample], List[Sample]]:
    tr = [s for s in samples if not is_val_id(s.id, val_mod)]
    va = [s for s in samples if is_val_id(s.id, val_mod)]
    return tr, va


def read_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)  # 3-channel BGR like the reference
    if img is None:
        raise IOError("cannot read %s" % path)
    return img


class LandmarkTrainDataset(Dataset):
    """Each item: input (3,1024,512) float32 + reference targets at stride 4.

    aug=None gives the reference 'val' pipeline (resize only).
    Per-item randomness comes from np.random.default_rng((seed, epoch, index)),
    so results do not depend on the number of DataLoader workers.
    """

    def __init__(self, samples: Sequence[Sample], aug: Optional[AugConfig] = None, seed: int = 0,
                 input_h: int = INPUT_H, input_w: int = INPUT_W, down_ratio: int = DOWN_RATIO):
        self.samples = list(samples)
        self.aug = aug
        self.seed = int(seed)
        self.epoch = 0
        self.input_h, self.input_w, self.down_ratio = input_h, input_w, down_ratio

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        s = self.samples[index]
        rng = np.random.default_rng([self.seed, self.epoch, index])
        img = read_bgr(s.image_path)
        x, pts, _tag = augment_train(img, s.landmarks, rng, self.aug, self.input_h, self.input_w)
        t = generate_ground_truth(pts / float(self.down_ratio),
                                  self.input_h // self.down_ratio, self.input_w // self.down_ratio)
        t["input"] = x
        return t


def collate(batch):
    return {k: torch.from_numpy(np.stack([b[k] for b in batch])) for k in batch[0]}
