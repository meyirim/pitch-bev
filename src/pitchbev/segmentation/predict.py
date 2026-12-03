"""Load the baseline and predict original-size class-ID masks from BGR frames.

CLI: python -m pitchbev.segmentation.predict --help
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from pitchbev.segmentation.models import build_model


def load_model(checkpoint_path, device=None):
    """Load best.pt strictly without downloading encoder weights.

    Defaults to MPS when available, otherwise CPU. An explicit device (including
    CUDA) can be supplied. The checkpoint must contain the baseline's model key.
    """
    device = device or ('mps' if torch.backends.mps.is_available() else 'cpu')
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model = build_model(encoder_weights=None)
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.to(device).eval()


def predict(model, image: np.ndarray) -> np.ndarray:
    """Return H×W uint8 IDs 0–26 for an H×W×3 BGR image.

    Match training's RGB conversion, 512×288 bilinear resize and ImageNet
    normalization. Resize logits back before argmax; do not resize class IDs.
    Ignore ID 255 belongs to targets only and is never predicted.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Expected HxWx3 BGR image')
    rgb = Image.fromarray(image[:, :, ::-1].copy()).resize(
        (512, 288), Image.Resampling.BILINEAR
    )
    x = torch.from_numpy(np.array(rgb).copy()).permute(2, 0, 1)[None].float() / 255
    mean = torch.tensor([.485, .456, .406])[None, :, None, None]
    std = torch.tensor([.229, .224, .225])[None, :, None, None]
    x = ((x - mean) / std).contiguous().to(next(model.parameters()).device)
    model.eval()
    with torch.no_grad():
        logits = model(x)
        logits = F.interpolate(
            logits, size=image.shape[:2], mode='bilinear', align_corners=False
        )
        return logits.argmax(1)[0].cpu().numpy().astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--image', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path, help='Fresh class-ID PNG path')
    parser.add_argument('--device', help='Torch device; default: MPS if available, else CPU')
    args = parser.parse_args()
    if args.out.suffix.lower() != '.png':
        parser.error('--out must end in .png to preserve class IDs losslessly')
    if args.out.exists():
        parser.error('--out already exists; choose a fresh path')
    with Image.open(args.image) as image:
        bgr = np.array(image.convert('RGB'))[:, :, ::-1].copy()
    mask = predict(load_model(args.checkpoint, args.device), bgr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also prevents overwriting an input or another run's mask.
    with args.out.open('xb') as stream:
        Image.fromarray(mask).save(stream, format='PNG')


if __name__ == '__main__':
    main()
