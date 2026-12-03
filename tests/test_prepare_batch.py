import json
from pathlib import Path

from PIL import Image

from pitchbev.data.prepare_batch import prepare_batch
from pitchbev.data.prepare_preview import sha256
from pitchbev.data.summarize_batch import summarize


def test_batch_continues_and_records_missing_invalid_oob_and_circles(tmp_path):
    train, valid = tmp_path / 'train', tmp_path / 'valid'
    train.mkdir(); valid.mkdir()
    Image.new('RGB', (40, 30), 'blue').save(valid / '00000.jpg')
    (valid / '00001.jpg').write_bytes((valid / '00000.jpg').read_bytes())
    line = {'Middle line': [{'x': .5, 'y': 0}, {'x': .5, 'y': 1}]}
    for stem in ('a', 'b', 'c', 'd', 'f'):
        Image.new('RGB', (40, 30), 'green').save(train / f'{stem}.jpg')
    (train / 'a.json').write_text(json.dumps(line))
    (train / 'b.json').write_text('{bad json')
    (train / 'c.json').write_text(json.dumps({'Circle left': [
        {'x': .1, 'y': -.001}, {'x': .5, 'y': .5}, {'x': .1, 'y': 1}]}))
    (train / 'e.json').write_text(json.dumps(line))
    (train / 'f.json').write_text(json.dumps({'Circle left': [
        {'x': -.1, 'y': .2}, {'x': .5, 'y': 1.1}]}))
    before = {p: p.read_bytes() for d in (train, valid) for p in d.iterdir()}
    out = tmp_path / 'outputs/train/all'
    summary = prepare_batch(train, valid, out, workers=2)
    assert summary['counts'] == {'processed': 2, 'invalid_annotation': 2, 'missing_annotation': 1, 'missing_image': 1}
    assert summary['total_samples'] == 6
    assert summary['validation_image_count'] == 2
    assert summary['validation_unique_image_hashes'] == 1
    assert summary['qa_counts']['out_of_bounds_coordinate_values'] == 3
    assert summary['qa_counts']['out_of_bounds_beyond_tolerance'] == 2
    assert summary['qa_counts']['uncertain_circle_samples'] == 2
    records = {r['stem']: r for r in map(json.loads, (out/'samples.jsonl').read_text().splitlines())}
    assert records['c']['circle_review_required'] and records['c']['clipped_annotation_points']
    assert records['f']['outputs'] == {} and not (out/'mask_ids/f.png').exists()
    assert summary['source_inventory_changes'] == {'train': [], 'valid': []}
    assert all(p.read_bytes() == value for p, value in before.items())
    assert sha256(out/'mask_ids/a.png') == records['a']['outputs']['mask_ids']['sha256']
    quality = summarize(out)
    assert quality['circle_annotations_including_rejected'] == 2
    assert quality['circle_annotations_successfully_rasterized'] == 1
    assert quality['first_failure_categories']['coordinate_beyond_tolerance'] == 1
    assert quality['processed_with_review_flags'] == 1
    assert len((out/'out_of_bounds.csv').read_text().splitlines()) == 4
