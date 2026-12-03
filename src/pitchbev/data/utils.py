"""Shared preparation hashes and the fixed class display palette.

These colours are for inspection; saved target PNGs contain class IDs.
"""
import colorsys
import hashlib

from pitchbev.classes import NUM_CLASSES


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def palette():
    return [(0, 0, 0)] + [
        tuple(round(c * 255) for c in colorsys.hsv_to_rgb(i * 0.61803398875 % 1, .7, 1))
        for i in range(1, NUM_CLASSES)
    ]


def target_palette():
    """A 256-entry palette with ignore ID 255 displayed as gray."""
    return palette() + [(0, 0, 0)] * (255 - NUM_CLASSES) + [(128, 128, 128)]
