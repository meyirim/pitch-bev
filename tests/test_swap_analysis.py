import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import swap_analysis as sa  # noqa: E402
from pitchbev.classes import CLASS_TO_ID  # noqa: E402

L_MAIN = CLASS_TO_ID["Big rect. left main"]
R_MAIN = CLASS_TO_ID["Big rect. right main"]
L_POST = CLASS_TO_ID["Goal left post right"]
R_POST = CLASS_TO_ID["Goal right post left"]
MIDDLE = CLASS_TO_ID["Middle line"]


def test_side_follows_the_element_not_the_post():
    assert sa.side_of("Goal left post right") == 1
    assert sa.side_of("Goal right post left") == -1
    assert sa.side_of("Middle line") == 0
    assert sa.MIRROR[L_POST] == R_POST and sa.MIRROR[MIDDLE] == MIDDLE


def test_vote_relabels_minority_side_only():
    pred = np.array([[L_MAIN, L_MAIN, L_MAIN, R_MAIN, MIDDLE, 0]])
    out = sa.vote_one_side(pred)
    assert out.tolist() == [[L_MAIN, L_MAIN, L_MAIN, L_MAIN, MIDDLE, 0]]
    one_side = np.array([[R_MAIN, MIDDLE]])
    assert sa.vote_one_side(one_side) is one_side


def test_sided_counts_and_kind():
    target = np.array([[L_MAIN, L_MAIN, L_MAIN, L_MAIN, MIDDLE, 255]])
    pred = np.array([[L_MAIN, R_MAIN, R_MAIN, 0, R_MAIN, R_MAIN]])
    assert sa.sided_counts(pred, target) == (3, 2)
    assert sa.frame_kind(3, 2, min_pixels=1) == "mixed"
    assert sa.frame_kind(10, 9, min_pixels=1) == "flipped"
    assert sa.frame_kind(10, 0, min_pixels=1) == "clean"
    assert sa.frame_kind(3, 0, min_pixels=50) == "no_sided_lines"
