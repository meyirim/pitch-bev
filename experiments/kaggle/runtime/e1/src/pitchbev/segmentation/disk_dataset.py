"""Bounded-memory dataset with the exact E0 preprocessing contract."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from pitchbev.data.utils import sha256


class DiskDataset(Dataset):
    def __init__(self, records, image_size=(288, 512), verify_masks=True):
        self.records = records
        self.image_size = tuple(image_size)
        self.verify_masks = verify_masks

    def __len__(self):
        return len(self.records)

    def arrays(self, index):
        record = self.records[index]
        mask_path = Path(record['mask_file'])
        if self.verify_masks and sha256(mask_path) != record['mask_sha256']:
            raise ValueError(f'Mask changed: {record["id"]}')
        size = self.image_size[::-1]
        with Image.open(record['source_image']) as image:
            photo = np.array(image.convert('RGB').resize(size, Image.Resampling.BILINEAR))
        with Image.open(mask_path) as image:
            target = np.array(image.resize(size, Image.Resampling.NEAREST))
        if target.ndim != 2 or not np.isin(target, list(range(27)) + [255]).all():
            raise ValueError(f'Invalid target: {record["id"]}')
        return photo, target

    def __getitem__(self, index):
        photo, target = self.arrays(index)
        x = torch.from_numpy(photo).permute(2, 0, 1).float() / 255
        mean = torch.tensor([.485, .456, .406])[:, None, None]
        std = torch.tensor([.229, .224, .225])[:, None, None]
        return ((x - mean) / std).contiguous(), torch.from_numpy(target.astype(np.int64)), index
