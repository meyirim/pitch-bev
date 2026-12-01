from pitchbev.classes import CLASS_NAMES, FLIP_PAIRS, GOAL_CLASSES, GROUND_CLASSES, NUM_CLASSES


def test_class_count():
    assert NUM_CLASSES == 27
    assert len(GOAL_CLASSES) == 6
    assert len(GROUND_CLASSES) == 20


def test_flip_is_symmetric():
    for name in CLASS_NAMES:
        assert FLIP_PAIRS[name] in CLASS_NAMES
        assert FLIP_PAIRS[FLIP_PAIRS[name]] == name
