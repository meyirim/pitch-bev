"""Train a segmentation model.

Usage:
    python scripts/train_seg.py --config configs/train.yaml
"""

import argparse

import yaml

from pitchbev.segmentation.train import train

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    args = parser.parse_args()
    with open(args.config) as f:
        train(yaml.safe_load(f))
