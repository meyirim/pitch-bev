"""Fault-tolerant full train preparation using the reviewed rasterizer."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import PIL
from PIL import Image

from pitchbev.classes import CLASS_NAMES, NUM_CLASSES
from pitchbev.data.prepare_preview import palette, sha256
from pitchbev.data.rasterize import rasterize_with_report


def inventory(folder):
    return {p.name: sha256(p) for p in sorted(folder.iterdir())
            if p.is_file() and p.suffix.lower() in {'.jpg', '.json'}}


def scan_annotation(annotation, width, height):
    """Record all observable issues even if rasterization later rejects a class."""
    oob, circles = [], []
    if not isinstance(annotation, dict):
        return oob, circles
    for name, points in annotation.items():
        if isinstance(name, str) and name.strip().startswith('Circle'):
            circles.append(name.strip())
        if not isinstance(points, list):
            continue
        for i, point in enumerate(points):
            if not isinstance(point, dict):
                continue
            for axis, dimension in [('x', width), ('y', height)]:
                value = point.get(axis)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                if not math.isfinite(value) or not 0 <= value <= 1:
                    allowed = math.isfinite(value) and -min(.005, 2 / dimension) <= value <= 1 + min(.005, 2 / dimension)
                    oob.append({'class': name, 'point_index': i, 'axis': axis,
                                'value': value if math.isfinite(value) else repr(value),
                                'within_reviewed_tolerance': allowed})
    return oob, circles


def prepare_batch(source, validation, out, workers=4):
    source, validation, out = map(lambda p: Path(p).resolve(), (source, validation, out))
    if source.name != 'train' or validation.name != 'valid' or not source.is_dir() or not validation.is_dir():
        raise ValueError('Require separate existing train and valid source directories')
    if source == validation or source in validation.parents or validation in source.parents:
        raise ValueError('Sources must be separate, non-nested directories')
    if any(out == p or p in out.parents for p in (source, validation)) or out.parent.name != 'train':
        raise ValueError('Use a fresh outputs/train/<run> directory outside both sources')
    if out.exists():
        raise ValueError(f'Output already exists: {out}')
    if workers < 1:
        raise ValueError('workers must be positive')
    start = time.monotonic()
    print('Hashing source inventories and checking train/validation duplicates...', flush=True)
    before = {'train': inventory(source), 'valid': inventory(validation)}
    valid_hashes = {v for k, v in before['valid'].items() if k.endswith('.jpg')}
    if not valid_hashes:
        raise ValueError('Validation has no JPG images')
    duplicates = [k for k, v in before['train'].items() if k.endswith('.jpg') and v in valid_hashes]
    images = {p.stem: p for p in source.glob('*.jpg')}
    annotations = {p.stem: p for p in source.glob('*.json') if p.stem not in {'match_info', 'per_match_info'}}
    stems = sorted(images.keys() | annotations.keys())
    if not stems:
        raise ValueError('No training samples')
    out.mkdir(parents=True)
    for sub in ('mask_ids', 'mask_colors', 'overlays'):
        (out / sub).mkdir()
    (out / 'source_inventory_before.json').write_text(json.dumps(before, indent=2) + '\n')
    if duplicates:
        (out / 'summary.json').write_text(json.dumps({'status': 'blocked_cross_split_duplicates', 'duplicates': duplicates}, indent=2) + '\n')
        raise ValueError(f'Exact train/validation duplicates: {len(duplicates)}; see summary.json')
    colors = np.array(palette(), dtype=np.uint8)

    def process(stem):
        record = {'stem': stem, 'split': 'train', 'review_required': False,
                  'circle_review_required': False, 'out_of_bounds_coordinates': [], 'outputs': {}}
        image_path, annotation_path = images.get(stem), annotations.get(stem)
        record['source_image'] = str(image_path) if image_path else None
        record['source_annotation'] = str(annotation_path) if annotation_path else None
        record['source_sha256'] = {key: before['train'][p.name] for key, p in
                                   [('image', image_path), ('annotation', annotation_path)] if p}
        if not image_path or not annotation_path:
            record.update(status='missing_annotation' if image_path else 'missing_image', review_required=True)
            return record
        try:
            with Image.open(image_path) as image:
                photo = image.convert('RGB')
            record.update(width=photo.width, height=photo.height)
        except (OSError, ValueError) as error:
            record.update(status='invalid_image', error=str(error), review_required=True)
            return record
        try:
            annotation = json.loads(annotation_path.read_text())
            oob, circles = scan_annotation(annotation, photo.width, photo.height)
            record.update(out_of_bounds_coordinates=oob, annotated_circles=circles,
                          circle_review_required=bool(circles))
            mask, details = rasterize_with_report(annotation, photo.height, photo.width, 4)
            record.update(details)
            if mask.shape != (photo.height, photo.width) or mask.dtype != np.uint8 or not set(np.unique(mask)) <= set(range(NUM_CLASSES)):
                raise ValueError('Invalid rasterized mask dimensions/dtype/IDs')
        except (ValueError, TypeError, KeyError, OSError) as error:
            record.update(status='invalid_annotation', error=str(error), review_required=True)
            return record
        try:
            color = Image.fromarray(colors[mask])
            overlay = Image.blend(photo, color, .75)
            overlay.paste(photo, mask=Image.fromarray(np.where(mask == 0, 255, 0).astype(np.uint8)))
            for sub, im in [('mask_ids', Image.fromarray(mask)), ('mask_colors', color), ('overlays', overlay)]:
                path = out / sub / f'{stem}.png'
                im.save(path, compress_level=1)
                with Image.open(path) as saved:
                    if saved.size != photo.size or (sub == 'mask_ids' and
                       (saved.mode != 'L' or not np.array_equal(np.array(saved), mask))):
                        raise ValueError('Saved PNG roundtrip verification failed')
                record['outputs'][sub] = {'file': str(path.relative_to(out)), 'sha256': sha256(path)}
            record['class_pixel_counts'] = {str(int(k)): int(v) for k, v in zip(*np.unique(mask, return_counts=True))}
            record['status'] = 'processed'
        except (OSError, ValueError) as error:
            for sub in ('mask_ids', 'mask_colors', 'overlays'):
                (out / sub / f'{stem}.png').unlink(missing_ok=True)
            record.update(status='output_error', error=str(error), review_required=True, outputs={})
        return record

    counts, reasons = Counter(), Counter()
    circle_methods = Counter()
    rows = []
    with (out / 'samples.jsonl').open('w') as all_records, (out / 'issues.jsonl').open('w') as issues:
        # executor.map keeps the manifest sorted; only a bounded number of images are active.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, record in enumerate(pool.map(process, stems), 1):
                all_records.write(json.dumps(record, allow_nan=False) + '\n')
                status = record['status']
                counts[status] += 1
                if record['review_required']:
                    issues.write(json.dumps(record, allow_nan=False) + '\n')
                reasons['review_required_samples'] += bool(record['review_required'])
                reasons['uncertain_circle_samples'] += bool(record['circle_review_required'])
                reasons['out_of_bounds_samples'] += bool(record['out_of_bounds_coordinates'])
                reasons['out_of_bounds_coordinate_values'] += len(record['out_of_bounds_coordinates'])
                reasons['out_of_bounds_beyond_tolerance'] += sum(not v['within_reviewed_tolerance'] for v in record['out_of_bounds_coordinates'])
                reasons['clipped_points'] += len(record.get('clipped_annotation_points', []))
                for circle in record.get('circles', []):
                    circle_methods[circle['method']] += 1
                    reasons['circle_boundary_breaks'] += len(circle['boundary_break_after_indices'])
                rows.append([record['stem'], status, record['review_required'], record['circle_review_required'],
                             len(record['out_of_bounds_coordinates']), len(record.get('clipped_annotation_points', [])), record.get('error', '')])
                if index % 250 == 0 or index == len(stems):
                    all_records.flush(); issues.flush()
                    print(f'{index}/{len(stems)} checked; {counts["processed"]} masks written; {dict(counts)}; {time.monotonic()-start:.0f}s', flush=True)
    with (out / 'sample_status.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['stem', 'status', 'review_required', 'circle_review_required', 'out_of_bounds_values', 'clipped_points', 'error'])
        writer.writerows(rows)
    print('Rechecking complete train/validation inventories for source preservation...', flush=True)
    after = {'train': inventory(source), 'valid': inventory(validation)}
    changed = {split: sorted(k for k in before[split].keys() | after[split].keys()
                             if before[split].get(k) != after[split].get(k)) for split in before}
    (out / 'source_inventory_after.json').write_text(json.dumps(after, indent=2) + '\n')
    summary = {'status': 'complete' if not any(changed.values()) else 'source_changed',
               'split': 'train', 'source': str(source), 'validation_source': str(validation),
               'total_samples': len(stems), 'matching_pairs': len(images.keys() & annotations.keys()),
               'image_count': len(images), 'annotation_count': len(annotations),
               'images_without_json': sorted(images.keys() - annotations.keys()),
               'json_without_images': sorted(annotations.keys() - images.keys()),
               'excluded_metadata': ['match_info.json', 'per_match_info.json'],
               'counts': dict(counts), 'qa_counts': dict(reasons), 'circle_methods': dict(circle_methods),
               'validation_image_count': sum(k.endswith('.jpg') for k in before['valid']),
               'validation_unique_image_hashes': len(valid_hashes), 'exact_cross_split_duplicates': duplicates,
               'source_inventory_changes': changed,
               'line_width_pixels': 4, 'intersection_rule': 'higher class ID wins',
               'coordinate_policy': 'reviewed 2px tolerance capped at .005 normalized; otherwise reject; all OOB values logged',
               'circle_policy': 'reviewed MST/open paths, branched fallback flagged, same-border splits, ALL circles uncertain',
               'classes': dict(enumerate(CLASS_NAMES)), 'colors': palette(),
               'versions': {'python': platform.python_version(), 'pillow': PIL.__version__, 'numpy': np.__version__},
               'implementation_sha256': {name: sha256(Path(__file__).with_name(name)) for name in
                                         ('prepare_batch.py', 'rasterize.py', 'prepare_preview.py')},
               'repository_head': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).parents[3], capture_output=True, text=True, check=True).stdout.strip(),
               'elapsed_seconds': round(time.monotonic()-start, 1),
               'limitations': 'Exact byte duplicates only; no exhaustive visual review; rejected annotations have NO masks. Flags are not training approvals. No model trained.'}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary['counts']), flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--validation-source', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    prepare_batch(args.source, args.validation_source, args.out, args.workers)
