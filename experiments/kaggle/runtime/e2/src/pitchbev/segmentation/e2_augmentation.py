"""E2 train-only horizontal reflection; CPU Torch RNG is checkpointed by the trainer."""
import torch
from torch.utils.data import Dataset
from pitchbev.classes import CLASS_NAMES, CLASS_TO_ID, FLIP_PAIRS

def flip_lut():
    lut = torch.arange(256, dtype=torch.long)
    for i, name in enumerate(CLASS_NAMES):
        lut[i] = CLASS_TO_ID[FLIP_PAIRS[name]]
    assert torch.equal(lut[lut], torch.arange(256))
    assert lut[0] == 0 and lut[255] == 255
    return lut

def reflect(x, y):
    # Normalization is per channel, hence commutes with horizontal reflection.
    return torch.flip(x, (-1,)).contiguous(), flip_lut()[torch.flip(y, (-1,))].contiguous()

class HorizontalFlipDataset(Dataset):
    def __init__(self, base, probability=0.5):
        self.base = base
        self.probability = probability
    def __len__(self):
        return len(self.base)
    def __getitem__(self, index):
        x, y, sample_id = self.base[index]
        if torch.rand(()).item() < self.probability:
            x, y = reflect(x, y)
        return x, y, sample_id
