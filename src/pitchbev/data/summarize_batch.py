"""Expand a completed batch manifest into searchable QA tables."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def write_csv(path, fields, records):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def summarize(out):
    out = Path(out)
    summary = json.loads((out / 'summary.json').read_text())
    records = [json.loads(line) for line in (out / 'samples.jsonl').read_text().splitlines()]
    if len(records) != summary['total_samples']:
        raise ValueError('Incomplete batch manifest')
    circles, coordinates, failures = [], [], []
    errors = Counter()
    categories = Counter()
    for r in records:
        if r['status'] != 'processed':
            error = r.get('error', r['status'])
            errors[error] += 1
            category = ('unknown_class' if 'Unknown annotation classes' in error else
                        'insufficient_points' if 'at least two points' in error or 'distinct pixel points' in error else
                        'coordinate_beyond_tolerance' if 'boundary tolerance' in error else r['status'])
            categories[category] += 1
            failures.append({'stem': r['stem'], 'status': r['status'], 'first_error_category': category,
                             'error': error, 'source_annotation': r['source_annotation']})
        for c in r.get('circles', []):
            circles.append({'stem': r['stem'], 'class': c['class'], 'method': c['method'],
                            'point_count': c['point_count'], 'boundary_break_count': len(c['boundary_break_after_indices']),
                            'review_required': True, 'status': r['status'],
                            'mask': r['outputs'].get('mask_ids', {}).get('file', '')})
        # Rejected samples can have raw circle labels even though ordering was never reached.
        if r['status'] != 'processed':
            for name in r.get('annotated_circles', []):
                circles.append({'stem': r['stem'], 'class': name, 'method': 'not_rasterized_invalid_annotation',
                                'point_count': '', 'boundary_break_count': '', 'review_required': True,
                                'status': r['status'], 'mask': ''})
        for coordinate in r['out_of_bounds_coordinates']:
            coordinates.append({'stem': r['stem'], 'status': r['status'], **coordinate})
    write_csv(out / 'uncertain_circles.csv', ['stem', 'class', 'method', 'point_count', 'boundary_break_count', 'review_required', 'status', 'mask'], circles)
    write_csv(out / 'out_of_bounds.csv', ['stem', 'status', 'class', 'point_index', 'axis', 'value', 'within_reviewed_tolerance'], coordinates)
    write_csv(out / 'failed_samples.csv', ['stem', 'status', 'first_error_category', 'error', 'source_annotation'], failures)
    quality = {'first_failure_categories': dict(categories), 'first_failure_messages': dict(errors),
               'note': 'Failure categories count the first rasterizer error per rejected sample; a source may have multiple problems. OOB scanning covers all parseable numeric points in image-readable paired annotations.',
               'processed_with_review_flags': sum(r['status'] == 'processed' and r['review_required'] for r in records),
               'processed_without_detected_review_flags': sum(r['status'] == 'processed' and not r['review_required'] for r in records),
               'circle_annotations_including_rejected': len(circles),
               'circle_annotations_successfully_rasterized': sum(r['status'] == 'processed' for r in circles),
               'branched_circle_samples': sorted({c['stem'] for c in circles if c['method'] == 'branched_mst_supplied_order'}),
               'insufficient_circle_samples': sorted({c['stem'] for c in circles if c['method'] == 'insufficient_points_supplied_order'}),
               'boundary_split_circle_samples': sorted({c['stem'] for c in circles if c['boundary_break_count'] and c['status'] == 'processed'}),
               'processed_samples_with_clipped_coordinates': sum(r['status'] == 'processed' and bool(r.get('clipped_annotation_points')) for r in records),
               'rejected_samples_with_out_of_bounds_coordinates': sum(r['status'] != 'processed' and bool(r['out_of_bounds_coordinates']) for r in records)}
    (out / 'quality_summary.json').write_text(json.dumps(quality, indent=2) + '\n')
    return quality


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    summarize(parser.parse_args().out)
