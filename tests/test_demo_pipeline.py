import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from pitchbev import pitch_model as pm
from pitchbev.demo import minimap
from pitchbev.demo import pipeline as dp

ROOT = Path(__file__).resolve().parents[1]

# A plausible broadcast-like homography (pitch metres -> image pixels) and its inverse.
PITCH_TO_IMAGE = np.array([[12.0, 2.0, 960.0], [0.0, 6.0, 600.0], [0.0, 0.004, 1.0]])
IMAGE_TO_PITCH = np.linalg.inv(PITCH_TO_IMAGE)


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _to_image(pitch_points):
    return dp.apply_homography(pitch_points, PITCH_TO_IMAGE)


class _FakeDetector:
    """Ultralytics-like model returning fixed boxes."""

    def __init__(self, boxes):
        self.boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)

    def __call__(self, image, **kwargs):
        tensor = type("T", (), {"cpu": lambda s: s, "numpy": lambda s: self.boxes})()
        result = type("R", (), {})()
        result.boxes = type("B", (), {"xyxy": tensor})()
        return [result]


def _box_with_foot_at(u, v):
    return [u - 10, v - 60, u + 10, v]


def test_landmarks_match_pitch_model():
    assert dp.LANDMARKS["corner_top_left"] == (-52.5, -34.0)
    assert dp.LANDMARKS["corner_bottom_right"] == (52.5, 34.0)
    assert dp.LANDMARKS["penalty_spot_right"] == (52.5 - pm.PENALTY_SPOT_DISTANCE, 0.0)
    assert dp.LANDMARKS["big_rect_left_top_main"] == pytest.approx((-52.5 + 16.5, -20.16))
    assert dp.LANDMARKS["small_rect_right_bottom_goal_line"] == pytest.approx((52.5, 9.16))


def test_homography_from_correspondences_recovers_mapping():
    names = ["corner_top_left", "middle_line_top", "big_rect_left_bottom_main", "penalty_spot_left", "centre_spot"]
    pitch = np.array([dp.LANDMARKS[n] for n in names])
    homography = dp.homography_from_correspondences(_to_image(pitch), pitch)
    probe = np.array([[-30.0, 10.0], [5.0, -20.0]])
    assert np.allclose(dp.apply_homography(_to_image(probe), homography), probe, atol=1e-6)


def test_homography_needs_four_points():
    with pytest.raises(ValueError):
        dp.homography_from_correspondences([[0, 0], [1, 0], [0, 1]], [[0, 0], [1, 0], [0, 1]])


def test_points_behind_horizon_become_nan():
    homography = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, -0.01, 1.0]])  # w = 1 - 0.01 v
    mapped = dp.apply_homography([[0, 50], [0, 100], [0, 150]], homography)
    assert np.isfinite(mapped[0]).all()
    assert np.isnan(mapped[1:]).all()


def test_load_homography_formats(tmp_path):
    np.save(tmp_path / "h.npy", IMAGE_TO_PITCH)
    (tmp_path / "h.json").write_text(json.dumps({"homography": IMAGE_TO_PITCH.tolist()}))
    names = ["corner_top_left", "corner_top_right", "big_rect_left_bottom_main", "big_rect_right_bottom_main"]
    image = _to_image([dp.LANDMARKS[n] for n in names])
    points = [{"image": list(p), "pitch": n} for p, n in zip(image, names)]
    points.append({"image": list(_to_image([[0.0, 20.0]])[0]), "pitch": [0.0, 20.0]})  # explicit metres
    (tmp_path / "points.json").write_text(json.dumps({"points": points}))

    for name in ("h.npy", "h.json", "points.json"):
        homography = dp.load_homography(tmp_path / name)
        probe = _to_image([[10.0, 10.0]])
        assert np.allclose(dp.apply_homography(probe, homography), [[10.0, 10.0]], atol=1e-6), name


def test_unknown_landmark_is_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"points": [{"image": [0, 0], "pitch": "corner_somewhere"}]}))
    with pytest.raises(ValueError, match="unknown landmark"):
        dp.load_correspondences(path)


def test_auto_homography_holds_last_good_matrix():
    results = iter([IMAGE_TO_PITCH, None, None, None])
    source = dp.AutoHomography(lambda mask: next(results), max_hold=2)
    assert source(None)[1] == "estimated"
    held, status = source(None)
    assert status == "held" and np.allclose(held, IMAGE_TO_PITCH)
    assert source(None)[1] == "held"
    assert source(None) == (None, "failed")


def test_pipeline_maps_players_and_drops_off_pitch():
    inside = [[-20.0, 5.0], [30.0, -10.0]]
    outside = [[0.0, -45.0]]  # 11 m behind the top touchline: a spectator
    feet = _to_image(inside + outside)
    detector = _FakeDetector([_box_with_foot_at(u, v) for u, v in feet])
    mask = np.zeros((1080, 1920), np.uint8)
    mask[500:505, :] = 7

    demo = dp.DemoPipeline(segment=lambda f: mask, homography=dp.FixedHomography(IMAGE_TO_PITCH),
                           detector=detector)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    result = demo.process(frame)

    assert result.status == "fixed"
    assert np.allclose(result.players_pitch, inside, atol=1e-6)
    mini_h, mini_w = minimap.template_size(demo.pixels_per_metre)
    assert result.image.shape == (1080, 1920 + round(mini_w * 1080 / mini_h), 3)
    assert result.image[502, 100].any()  # line overlay drawn


def test_pipeline_without_homography_still_renders():
    demo = dp.DemoPipeline(segment=None, homography=dp.AutoHomography(lambda m: None),
                           detector=_FakeDetector([[10, 10, 20, 50]]))
    result = demo.process(np.zeros((288, 512, 3), np.uint8))
    assert result.status == "failed"
    assert len(result.players_pitch) == 0


def test_overlay_mask_resizes_and_keeps_background():
    frame = np.full((40, 60, 3), 50, np.uint8)
    mask = np.zeros((20, 30), np.uint8)
    mask[0, 0] = 3
    out = dp.overlay_mask(frame, mask)
    assert (out[10:, 10:] == 50).all()
    assert not (out[0, 0] == 50).all()


def test_frame_io_roundtrip(tmp_path):
    frames = [np.full((48, 64, 3), 40 * i, np.uint8) for i in range(5)]

    video = tmp_path / "clip.avi"
    writer = dp.FrameWriter(video, fps=10)
    for frame in frames:
        writer.write(frame)
    writer.close()
    assert len(list(dp.iter_frames(video))) == 5
    assert len(list(dp.iter_frames(video, stride=2))) == 3
    assert len(list(dp.iter_frames(video, max_frames=2))) == 2
    assert dp.source_fps(video) == pytest.approx(10)

    folder = tmp_path / "frames"
    writer = dp.FrameWriter(folder)
    for frame in frames[:3]:
        writer.write(frame)
    assert len(list(dp.iter_frames(folder))) == 3

    single = tmp_path / "one.png"
    writer = dp.FrameWriter(single)
    writer.write(frames[1])
    with pytest.raises(ValueError):
        writer.write(frames[2])
    assert len(list(dp.iter_frames(single))) == 1


def test_run_demo_single_image(tmp_path):
    run_demo = _load_script("run_demo")
    image = tmp_path / "frame.jpg"
    cv2.imwrite(str(image), np.zeros((288, 512, 3), np.uint8))
    np.save(tmp_path / "h.npy", IMAGE_TO_PITCH)
    out = tmp_path / "out" / "demo.jpg"
    code = run_demo.main(["--input", str(image), "--homography", str(tmp_path / "h.npy"),
                          "--no-players", "--out", str(out), "--out-width", "800"])
    assert code == 0
    assert cv2.imread(str(out)).shape[1] == 800


def test_run_demo_auto_needs_geometry(tmp_path, monkeypatch):
    run_demo = _load_script("run_demo")
    image = tmp_path / "frame.jpg"
    cv2.imwrite(str(image), np.zeros((32, 32, 3), np.uint8))
    from pitchbev.geometry import homography

    def not_ready(mask):
        raise NotImplementedError

    monkeypatch.setattr(homography, "estimate_homography", not_ready)
    with pytest.raises(SystemExit):
        run_demo.main(["--input", str(image), "--checkpoint", "x.pt", "--out", str(tmp_path / "o.jpg")])


def test_pick_points_list(capsys):
    pick_points = _load_script("pick_points")
    assert pick_points.main(["--list"]) == 0
    assert "corner_top_left" in capsys.readouterr().out


def _textured_scene(size=(900, 1600), seed=0):
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, (size[0] // 8, size[1] // 8), dtype=np.uint8)
    scene = cv2.resize(noise, (size[1], size[0]), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(cv2.GaussianBlur(scene, (5, 5), 0), cv2.COLOR_GRAY2BGR)


def test_tracked_homography_follows_a_pan():
    scene = _textured_scene()
    view = (480, 640)  # camera window inside the scene

    def shot(dx, dy):
        return scene[100 + dy:100 + dy + view[0], 200 + dx:200 + dx + view[1]].copy()

    tracker = dp.TrackedHomography(IMAGE_TO_PITCH, work_width=640, min_inliers=20, rekey_inliers=200)
    assert tracker(None, shot(0, 0))[1] == "tracked"
    for step in range(1, 8):  # pan right and down; later frames need a new keyframe
        dx, dy = 40 * step, 10 * step
        homography, status = tracker(None, shot(dx, dy))
        assert status == "tracked"
        # a pixel of the new frame shows the scene point that was at (u + dx, v + dy) in frame 0
        probe = np.array([[300.0, 200.0]])
        expected = dp.apply_homography(probe + [dx, dy], IMAGE_TO_PITCH)
        assert np.allclose(dp.apply_homography(probe, homography), expected, atol=0.05)


def test_tracked_homography_holds_on_a_blank_frame():
    tracker = dp.TrackedHomography(IMAGE_TO_PITCH, max_hold=1)
    tracker(None, _textured_scene((480, 640)))
    blank = np.zeros((480, 640, 3), np.uint8)
    assert tracker(None, blank)[1] == "held"
    assert tracker(None, blank) == (None, "failed")


def test_pitch_reprojection_draws_lines():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    out = dp.draw_pitch_reprojection(frame, IMAGE_TO_PITCH)
    assert out.any()
    centre = dp.apply_homography([[0.0, 0.0]], PITCH_TO_IMAGE)[0]
    u, v = np.round(centre).astype(int)
    assert out[v - 3:v + 4, u - 3:u + 4].any()  # the middle line passes the centre spot
