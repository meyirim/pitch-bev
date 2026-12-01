"""Evaluate segmentation (mIoU) and calibration (accuracy@5, completeness).

Usage:
    python scripts/eval.py --checkpoint checkpoints/unet_resnet34/best.pt --split test
    python scripts/eval.py --gt-masks --split test     # homography from ground-truth masks
"""

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--gt-masks", action="store_true", help="use rasterized annotations instead of a model")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    raise NotImplementedError
