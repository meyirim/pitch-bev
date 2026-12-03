import json

import pytest
from PIL import Image

from pitchbev.data.prepare_split import prepare_split


def pair(directory, color):
    directory.mkdir()
    Image.new("RGB", (40, 30), color).save(directory / "00000.jpg")
    (directory / "00000.json").write_text(json.dumps({
        "Middle line": [{"x": .5, "y": 0}, {"x": .5, "y": 1}]}))


def test_train_separation_and_all_mode(tmp_path):
    train, valid = tmp_path / "train", tmp_path / "valid"
    pair(train, "green")
    pair(valid, "blue")
    original = (valid / "00000.jpg").read_bytes()
    report = prepare_split(train, tmp_path / "outputs/train/all", "train", valid, count=None)
    assert report["count"] == 1 and report["split"] == "train"
    assert report["split_separation"]["exact_duplicate_images"] == []
    assert (valid / "00000.jpg").read_bytes() == original
    assert not (tmp_path / "outputs/valid").exists()


def test_train_rejects_validation_source_and_duplicate_images(tmp_path):
    train, valid = tmp_path / "train", tmp_path / "valid"
    pair(train, "green")
    pair(valid, "green")
    with pytest.raises(ValueError, match="Expected an extracted"):
        prepare_split(valid, tmp_path / "outputs/train/one", "train", valid, 1)
    with pytest.raises(ValueError, match="duplicates"):
        prepare_split(train, tmp_path / "outputs/train/one", "train", valid, 1)
    with pytest.raises(ValueError, match="requires --validation-source"):
        prepare_split(train, tmp_path / "outputs/train/one", "train", count=1)
    assert not (tmp_path / "outputs").exists()


def test_train_requires_split_output_and_available_data(tmp_path):
    with pytest.raises(ValueError, match="not available"):
        prepare_split(tmp_path / "train", tmp_path / "outputs/train/one", "train")
    pair(tmp_path / "train", "green")
    with pytest.raises(ValueError, match="Output path"):
        prepare_split(tmp_path / "train", tmp_path / "outputs/valid/one", "train")
