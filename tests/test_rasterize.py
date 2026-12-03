import json

import numpy as np
import pytest
from PIL import Image

from pitchbev.classes import CLASS_TO_ID
from pitchbev.data.prepare_preview import prepare
from pitchbev.data.rasterize import order_circle, rasterize_with_report


def test_border_and_intersection_priority_independent_of_json_order():
    annotation = {
        "Middle line": [{"x": .5, "y": 0}, {"x": .5, "y": 1}],
        "Side line top": [{"x": 0, "y": .5}, {"x": 1, "y": .5}],
    }
    mask, report = rasterize_with_report(annotation, 10, 10, 1)
    other, _ = rasterize_with_report(dict(reversed(list(annotation.items()))), 10, 10, 1)
    assert np.array_equal(mask, other)
    assert mask.dtype == np.uint8 and mask.shape == (10, 10)
    assert mask[5, 5] == CLASS_TO_ID["Side line top"]
    assert mask[9, 5] == CLASS_TO_ID["Middle line"]
    assert mask[5, 9] == CLASS_TO_ID["Side line top"]
    assert report["overlap_pixels"] == 1


def test_circle_shuffle_recovers_open_path_and_flags_review():
    points = [(0, 0), (1, 0), (2, 1), (2, 2), (1, 3)]
    ordered, method = order_circle([points[i] for i in [2, 0, 4, 1, 3]])
    assert method == "mst_open_path"
    assert ordered in (points, list(reversed(points)))
    _, report = rasterize_with_report({"Circle left": [
        {"x": x / 4, "y": y / 4} for x, y in points]}, 40, 40)
    assert report["review_required"]


def test_branched_circle_fallback_is_explicit():
    points = [(0, 0), (1, 0), (-1, 0), (0, 1)]
    assert order_circle(points) == (points, "branched_mst_supplied_order")


def test_whitespace_normalization_and_collisions():
    points = [{"x": 0, "y": 0}, {"x": 1, "y": 1}]
    _, report = rasterize_with_report({"Goal left post left ": points}, 10, 10)
    assert report["normalized_class_names"] == {"Goal left post left ": "Goal left post left"}
    with pytest.raises(ValueError, match="Duplicate"):
        rasterize_with_report({"Middle line": points, "Middle line ": points}, 10, 10)


def test_offscreen_circle_bridge_is_split_without_losing_endpoints():
    annotation = {"Circle left": [
        {"x": .5, "y": .1}, {"x": 1., "y": .3},
        {"x": 1., "y": .7}, {"x": .5, "y": .9}]}
    mask, report = rasterize_with_report(annotation, 100, 100, 4)
    assert report["circles"][0]["boundary_break_after_indices"] == [1]
    assert mask[50, 99] == 0
    assert mask[30, 99] == mask[70, 99] == CLASS_TO_ID["Circle left"]
    assert report["review_required"]


def test_every_circle_vertex_is_covered_for_even_width():
    annotation = {"Circle left": [
        {"x": .1, "y": .8}, {"x": .7, "y": .5},
        {"x": .8, "y": .3}, {"x": .7, "y": .1}]}
    mask, _ = rasterize_with_report(annotation, 100, 100, 4)
    for p in annotation["Circle left"]:
        assert mask[round(p["y"] * 100), round(p["x"] * 100)] == 8


def test_small_boundary_excursions_are_clipped_logged_and_flagged():
    mask, report = rasterize_with_report({"Side line left": [
        {"x": .5, "y": -.00194}, {"x": .5, "y": 1.00001}]}, 540, 960)
    assert mask[0, 480] == mask[539, 480] == CLASS_TO_ID["Side line left"]
    assert len(report["clipped_annotation_points"]) == 2
    assert report["review_required"]
    with pytest.raises(ValueError, match="tolerance"):
        rasterize_with_report({"Side line left": [
            {"x": .5, "y": -.01}, {"x": .5, "y": 1}]}, 540, 960)


@pytest.mark.parametrize("annotation", [
    {"Unknown": [{"x": 0, "y": 0}, {"x": 1, "y": 1}]},
    {"Middle line": [{"x": float("nan"), "y": 0}, {"x": 1, "y": 1}]},
    {"Middle line": [{"x": 1.1, "y": 0}, {"x": 1, "y": 1}]},
    {"Middle line": []},
])
def test_bad_annotations_fail(annotation):
    with pytest.raises(ValueError):
        rasterize_with_report(annotation, 10, 10)


def test_pairing_roundtrip_and_source_preservation(tmp_path):
    source = tmp_path / "valid"
    source.mkdir()
    Image.new("RGB", (40, 30), "green").save(source / "00000.jpg")
    with pytest.raises(ValueError, match="Unmatched"):
        prepare(source, tmp_path / "bad", 1)
    (source / "00000.json").write_text(json.dumps({
        "Middle line": [{"x": .5, "y": 0}, {"x": .5, "y": 1}]}))
    (source / "match_info.json").write_text("{}")
    originals = {p.name: p.read_bytes() for p in source.iterdir()}
    report = prepare(source, tmp_path / "preview", 1)
    assert report["samples"][0]["height"] == 30
    assert {p.name: p.read_bytes() for p in source.iterdir()} == originals
    with Image.open(tmp_path / "preview" / "00000_mask_ids.png") as mask:
        assert mask.mode == "L" and mask.size == (40, 30)
        assert set(np.unique(mask)) == {0, CLASS_TO_ID["Middle line"]}
    with pytest.raises(ValueError, match="already exists"):
        prepare(source, tmp_path / "preview", 1)
    with pytest.raises(ValueError, match="outside"):
        prepare(source, source / "output", 1)
