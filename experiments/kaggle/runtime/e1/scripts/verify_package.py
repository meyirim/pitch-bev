"""Verify portable E1 inventory, split membership and preprocessing without training."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import platform
import sys
import time

import numpy as np
from PIL import Image, __version__ as pillow_version


class RasterizationMismatch(ValueError):
    def __init__(self, report):
        self.report = report
        count = len(report['regenerated_validation']['different_ids'])
        super().__init__(f'Meiirim rasterizer differs from saved E1 masks on {count} frames; '
                         'inspect the JSON report before training')


def runtime_identity():
    return {'python': sys.version, 'platform': platform.platform(),
            'machine': platform.machine(), 'numpy': np.__version__, 'pillow': pillow_version}


def compare_validation(root, records, loader=None):
    """Measure every mismatch without changing the saved targets or accepting drift."""
    if loader is None:
        from pitchbev.evaluation.seg_eval import load_sample
        loader = load_sample
    differences = []
    errors = []
    for index, record in enumerate(records, 1):
        try:
            _, generated = loader(root / record['source_image'])
        except (ValueError, KeyError, TypeError, OSError) as error:
            errors.append({'id': record['id'], 'error': str(error)})
            continue
        with Image.open(root / record['mask_file']) as image:
            saved = np.array(image)
        if not np.array_equal(generated, saved):
            detail = {'id': record['id'], 'saved_shape': list(saved.shape),
                      'generated_shape': list(generated.shape)}
            if generated.shape == saved.shape:
                changed = generated != saved
                ys, xs = np.nonzero(changed)
                pairs, counts = np.unique(np.stack([saved[changed], generated[changed]], axis=1),
                                          axis=0, return_counts=True)
                detail.update(different_pixels=int(changed.sum()),
                              bbox_xyxy=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                              class_changes=[{'saved': int(a), 'generated': int(b), 'pixels': int(n)}
                                             for (a, b), n in zip(pairs, counts)])
            differences.append(detail)
        if index % 500 == 0:
            print(f'Rasterization: {index}/{len(records)}, mismatches: {len(differences)}, '
                  f'errors: {len(errors)}', flush=True)
    return {'different_ids': [r['id'] for r in differences] + [r['id'] for r in errors],
            'all_match': not differences and not errors, 'differences': differences, 'errors': errors,
            'different_pixels': sum(r.get('different_pixels', 0) for r in differences)}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify(root, regenerate_validation=False):
    root = Path(root).resolve()
    metadata = json.loads((root / 'PACKAGE.json').read_text())
    start = time.monotonic()
    checked = 0
    for line in (root / 'CHECKSUMS.sha256').read_text().splitlines():
        expected, name = line.split('  ', 1)
        p = Path(name)
        if p.is_absolute() or '..' in p.parts or not (root / p).resolve().is_relative_to(root):
            raise ValueError('Unsafe inventory path')
        if digest(root / p) != expected:
            raise ValueError(f'File changed: {name}')
        checked += 1
    manifest = json.loads((root / 'manifests/e1.json').read_text())
    if digest(root / 'manifests/e1.json') != metadata['manifest_sha256']:
        raise ValueError('Manifest identity mismatch')
    support = {}
    for split, expected_count in [('train', 16445), ('valid', 3209)]:
        records = manifest[split]
        ids = [r['id'] for r in records]
        expected_ids = (root / f'manifests/{split}_ids.txt').read_text().splitlines()
        if len(records) != expected_count or ids != expected_ids or len(set(ids)) != expected_count:
            raise ValueError(f'{split} membership/order/uniqueness changed')
        counts = np.zeros(27, dtype=np.int64)
        for r in records:
            if r['split'] != split:
                raise ValueError('Split mixing')
            for key, expected in [('source_image', r['source_sha256']['image']),
                                  ('source_annotation', r['source_sha256']['annotation']),
                                  ('mask_file', r['mask_sha256'])]:
                relative = Path(r[key])
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError('Manifest paths must be relative')
                # All bytes were already verified by CHECKSUMS; ensure the
                # manifest agrees with the independent inventory as well.
                if metadata['data_hashes'][str(relative)] != expected:
                    raise ValueError('Manifest and inventory hashes differ')
            with Image.open(root / r['mask_file']) as im:
                if im.mode != 'L':
                    raise ValueError('Mask is not an 8-bit class-ID image')
                target = np.array(im.resize((512, 288), Image.Resampling.NEAREST))
            if not np.isin(target, list(range(27)) + [255]).all():
                raise ValueError('Unknown target ID')
            if not ((target > 0) & (target < 27)).any():
                raise ValueError('Foreground-free example in training/evaluation list')
            counts += np.bincount(target[target != 255], minlength=27)
        support[split] = counts.tolist()
        if support[split] != manifest['full_eligible_pixel_support'][split]:
            raise ValueError(f'{split} target support changed')
    if ({r['source_sha256']['image'] for r in manifest['train']}
            & {r['source_sha256']['image'] for r in manifest['valid']}):
        raise ValueError('Exact train/valid image overlap')
    if [r['stem'] for r in manifest['validation_excluded']] != ['00249', '00262', '02702']:
        raise ValueError('Excluded validation membership changed')
    for test in manifest['preprocessing_checks']:
        r = next(r for r in manifest[test['split']] if r['id'] == test['id'])
        with Image.open(root / r['source_image']) as im:
            rgb = np.array(im.convert('RGB').resize((512, 288), Image.Resampling.BILINEAR))
        with Image.open(root / r['mask_file']) as im:
            target = np.array(im.resize((512, 288), Image.Resampling.NEAREST))
        if hashlib.sha256(rgb.tobytes()).hexdigest() != test['rgb_sha256']:
            raise ValueError(f'Image preprocessing differs from Mac E1: {test["id"]}; inspect Pillow version')
        if hashlib.sha256(target.tobytes()).hexdigest() != test['target_sha256']:
            raise ValueError(f'Target preprocessing differs: {test["id"]}')
    regenerated = None
    if regenerate_validation:
        regenerated = compare_validation(root, manifest['valid'])
    report = {'verified_files': checked, 'train': 16445, 'valid': 3209,
            'excluded_valid': 3, 'all_hashes_and_support_match': True,
            'runtime': runtime_identity(),
            'regenerated_validation': regenerated, 'elapsed_seconds': time.monotonic() - start}
    if regenerated is not None and not regenerated['all_match']:
        raise RasterizationMismatch(report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--regenerate-validation', action='store_true')
    parser.add_argument('--diagnose-rasterization', action='store_true',
                        help='Only compare validation masks; does not verify package integrity or authorize training')
    args = parser.parse_args()
    try:
        if args.diagnose_rasterization:
            manifest = json.loads((args.root / 'manifests/e1.json').read_text())
            result = {'diagnostic_only': True, 'all_hashes_and_support_match': None,
                      'runtime': runtime_identity(),
                      'regenerated_validation': compare_validation(args.root, manifest['valid'])}
            if not result['regenerated_validation']['all_match']:
                raise RasterizationMismatch(result)
        else:
            result = verify(args.root, args.regenerate_validation)
    except RasterizationMismatch as error:
        if args.report:
            args.report.write_text(json.dumps(error.report, indent=2) + '\n')
            print(f'Diagnostics saved: {args.report}', flush=True)
        raise
    if args.report:
        args.report.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
