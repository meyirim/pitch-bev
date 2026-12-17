import cv2
import numpy as np
import pytest

from pitchbev.demo import pipeline as dp
from pitchbev.demo import teams

GRASS = (40, 140, 50)  # BGR
RED = (40, 40, 200)
WHITE = (235, 235, 235)
YELLOW = (20, 220, 230)


def _scene(shirts, seed=0):
    """Green frame with one 'player' per shirt colour: shirt on top, dark shorts below."""
    rng = np.random.default_rng(seed)
    frame = np.full((400, 60 * len(shirts) + 40, 3), GRASS, np.uint8)
    boxes = []
    for i, shirt in enumerate(shirts):
        x1, y1 = 20 + 60 * i, 100
        x2, y2 = x1 + 30, y1 + 80
        noise = rng.integers(-12, 13, (40, 30, 3))
        frame[y1:y1 + 40, x1:x2] = np.clip(np.array(shirt) + noise, 0, 255)
        frame[y1 + 40:y2, x1:x2] = (30, 30, 30)
        boxes.append([x1, y1, x2, y2])
    return frame, np.array(boxes, dtype=float)


def test_torso_pixels_drop_grass():
    frame = np.full((100, 100, 3), GRASS, np.uint8)
    frame[20:40, 40:60] = RED
    pixels = teams.torso_pixels(frame, [30, 0, 70, 100])
    assert len(pixels) > 0
    assert (pixels == RED).all(axis=1).all()


def test_tiny_or_grass_only_box_is_unknown():
    frame = np.full((100, 100, 3), GRASS, np.uint8)
    features = teams.jersey_features(frame, [[10, 10, 40, 90], [50, 50, 52, 52]])
    assert np.isnan(features).all()


def test_two_teams_and_referee():
    shirts = [RED] * 6 + [WHITE] * 6 + [YELLOW]
    frame, boxes = _scene(shirts)
    features = teams.jersey_features(frame, boxes)
    classifier = teams.TeamClassifier().fit(features)
    labels = classifier.predict(features)

    assert len(set(labels[:6])) == 1 and len(set(labels[6:12])) == 1
    assert labels[0] != labels[6] and labels[0] >= 0 and labels[6] >= 0
    assert labels[12] == teams.OTHER
    assert labels[6] == 0  # teams are ordered by brightness: white is team A
    white, red = classifier.colors()
    assert min(white) > 200 and red[2] > 200 and red[0] < 100


def test_labels_do_not_depend_on_player_order():
    frame, boxes = _scene([WHITE] * 5 + [RED] * 5)
    features = teams.jersey_features(frame, boxes)
    a = teams.TeamClassifier().fit(features).predict(features)
    b = teams.TeamClassifier().fit(features[::-1]).predict(features)
    assert (a == b).all()


def test_unknown_rows_and_unfitted_errors():
    classifier = teams.TeamClassifier()
    with pytest.raises(RuntimeError):
        classifier.predict(np.zeros((1, 3)))
    with pytest.raises(ValueError):
        classifier.fit(np.full((3, 3), 100.0))
    frame, boxes = _scene([RED] * 3 + [WHITE] * 3)
    classifier.fit(teams.jersey_features(frame, boxes))
    labels = classifier.predict(np.array([[np.nan] * 3]))
    assert labels.tolist() == [teams.UNKNOWN]


class _Detector:
    def __init__(self, boxes):
        self.boxes = np.asarray(boxes, dtype=np.float32)

    def __call__(self, image, **kwargs):
        tensor = type("T", (), {"cpu": lambda s: s, "numpy": lambda s: self.boxes})()
        result = type("R", (), {})()
        result.boxes = type("B", (), {"xyxy": tensor})()
        return [result]


def test_pipeline_colours_players_by_team():
    frame, boxes = _scene([RED] * 4 + [WHITE] * 4 + [YELLOW])
    # image pixels -> metres: x/10 - 20, y/10 - 20 keeps every foot point on the pitch
    homography = np.array([[0.1, 0, -20.0], [0, 0.1, -20.0], [0, 0, 1]])
    demo = dp.DemoPipeline(segment=None, homography=dp.FixedHomography(homography), detector=_Detector(boxes))
    demo.teams = dp.fit_teams(demo, [frame, frame])

    result = demo.process(frame)
    assert len(result.teams) == 9
    assert len(set(result.teams[:4])) == 1 and len(set(result.teams[4:8])) == 1
    assert result.teams[0] != result.teams[4]
    assert result.teams[8] == teams.OTHER
    # the white player's box on the frame is drawn in the white team colour
    x1, y1 = boxes[4, :2].astype(int)
    assert min(result.image[y1, x1 + 5]) > 200


def test_display_color_is_vivid():
    dull_red = cv2.cvtColor(np.uint8([[[52, 74, 148]]]), cv2.COLOR_BGR2LAB)[0, 0]
    b, g, r = teams.display_color(dull_red)
    assert r > 200 and b < 80
