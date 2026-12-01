"""Video + tactical mini-map demo.

Usage:
    python scripts/run_demo.py --video match.mp4 --checkpoint checkpoints/unet_resnet34/best.pt --out outputs/demo.mp4
"""

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="outputs/demo.mp4")
    args = parser.parse_args()
    raise NotImplementedError
