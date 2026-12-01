"""Pitch-marking classes shared by all parts of the project.

Names match the keys used in SoccerNet calibration annotations
(https://github.com/SoccerNet/sn-calibration). Id 0 is background.
"""

CLASS_NAMES = [
    "Background",
    "Big rect. left bottom",
    "Big rect. left main",
    "Big rect. left top",
    "Big rect. right bottom",
    "Big rect. right main",
    "Big rect. right top",
    "Circle central",
    "Circle left",
    "Circle right",
    "Goal left crossbar",
    "Goal left post left",
    "Goal left post right",
    "Goal right crossbar",
    "Goal right post left",
    "Goal right post right",
    "Middle line",
    "Side line bottom",
    "Side line left",
    "Side line right",
    "Side line top",
    "Small rect. left bottom",
    "Small rect. left main",
    "Small rect. left top",
    "Small rect. right bottom",
    "Small rect. right main",
    "Small rect. right top",
]

NUM_CLASSES = len(CLASS_NAMES)  # 27 = 26 pitch elements + background
BACKGROUND_ID = 0

CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS = dict(enumerate(CLASS_NAMES))

# Goal posts and crossbars are not on the ground plane, so they must not be
# used for the ground-plane homography.
GOAL_CLASSES = [name for name in CLASS_NAMES if name.startswith("Goal")]
GROUND_CLASSES = [name for name in CLASS_NAMES[1:] if name not in GOAL_CLASSES]

# Horizontal flip swaps left and right; used for data augmentation.
FLIP_PAIRS = {
    name: name.replace("left", "@").replace("right", "left").replace("@", "right")
    for name in CLASS_NAMES
}
