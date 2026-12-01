import numpy as np

from pitchbev.demo.players import boxes_to_foot_points, detect_players, on_pitch_mask


class _Tensor:
    def __init__(self, array):
        self.array = np.asarray(array, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class _FakeYOLO:
    """Mimics the Ultralytics result structure: model(img)[0].boxes.xyxy."""

    def __init__(self, boxes):
        self.boxes = boxes
        self.calls = []

    def __call__(self, image, **kwargs):
        self.calls.append(kwargs)
        result = type("Result", (), {})()
        result.boxes = type("Boxes", (), {"xyxy": _Tensor(self.boxes)})()
        return [result]


def test_foot_point_is_bottom_centre():
    points = boxes_to_foot_points(np.array([[10, 20, 30, 80], [100, 0, 110, 50]]))
    assert np.allclose(points, [[20, 80], [105, 50]])


def test_detect_players_uses_person_class():
    model = _FakeYOLO([[10, 20, 30, 80]])
    points = detect_players(np.zeros((100, 100, 3), np.uint8), model=model)
    assert np.allclose(points, [[20, 80]])
    assert model.calls[0]["classes"] == [0]


def test_no_detections():
    model = _FakeYOLO(np.zeros((0, 4)))
    points = detect_players(np.zeros((100, 100, 3), np.uint8), model=model)
    assert points.shape == (0, 2)


def test_on_pitch_filter():
    points = np.array([[0, 0], [52, 33], [60, 0], [0, -40]])
    assert on_pitch_mask(points).tolist() == [True, True, False, False]
