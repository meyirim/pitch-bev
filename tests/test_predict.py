"""Inference contract tests without downloads or a trained checkpoint."""
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from pitchbev.segmentation import predict as inference


class RecordingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.input = None

    def forward(self, image):
        self.input = image.detach().clone()
        logits = torch.zeros(1, 27, *image.shape[-2:])
        logits[:, 8] = 1
        return logits


def test_predict_preserves_bgr_normalization_and_original_mask_contract():
    model = RecordingModel()
    bgr = np.full((19, 31, 3), [0, 127, 255], dtype=np.uint8)
    mask = inference.predict(model, bgr)
    expected = (torch.tensor([1., 127 / 255, 0.]) -
                torch.tensor([.485, .456, .406])) / torch.tensor([.229, .224, .225])
    assert model.input.shape == (1, 3, 288, 512)
    assert torch.equal(model.input[0, :, 0, 0], expected)
    assert mask.shape == (19, 31) and mask.dtype == np.uint8
    assert np.all(mask == 8) and not model.training
    with pytest.raises(ValueError, match='BGR'):
        inference.predict(model, np.zeros((19, 31), dtype=np.uint8))


def test_cli_saves_class_ids_and_refuses_overwrite(tmp_path, monkeypatch):
    photo = tmp_path / 'photo.jpg'
    Image.new('RGB', (31, 19), 'red').save(photo)
    output = tmp_path / 'nested' / 'ids.png'
    monkeypatch.setattr(inference, 'load_model', lambda *args: RecordingModel())
    monkeypatch.setattr(sys, 'argv', [
        'predict', '--checkpoint', 'best.pt', '--image', str(photo),
        '--out', str(output), '--device', 'cpu',
    ])
    inference.main()
    before = output.read_bytes()
    with Image.open(output) as mask:
        assert mask.mode == 'L' and mask.size == (31, 19)
        assert np.all(np.array(mask) == 8)
    with pytest.raises(SystemExit) as error:
        inference.main()
    assert error.value.code == 2 and output.read_bytes() == before
