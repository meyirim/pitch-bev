"""Stage the archived E1/E2 code against the original external data package.

This copies code and writes a config; it never starts training or copies weights/data.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import yaml

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stage(package, experiment, destination, results):
    package, destination, results = (Path(p).resolve() for p in (package, destination, results))
    if experiment not in ('E1', 'E2'):
        raise ValueError('Select E1 or E2')
    if destination.exists() or results.exists():
        raise ValueError('Runtime and results paths must both be fresh; do not overwrite a run')
    if destination == results or destination in results.parents or results in destination.parents:
        raise ValueError('Runtime and results must be separate, non-nested directories')
    if package == destination or package in destination.parents or package == results or package in results.parents:
        raise ValueError('Do not write inside the input package')
    provenance = json.loads((HERE / 'provenance.json').read_text())
    metadata = json.loads((package / 'PACKAGE.json').read_text())
    if (metadata['schema'] != provenance['package_schema']
            or metadata['manifest_sha256'] != provenance['package_manifest_sha256']
            or metadata['initialization_sha256'] != provenance['initialization_sha256']
            or digest(package / 'manifests/e1.json') != provenance['package_manifest_sha256']):
        raise ValueError('Use the original E1 package: schema, manifest or initialization identity differs')
    # Check every original code file against the package inventory before copying.
    checked = set()
    for line in (package / 'CHECKSUMS.sha256').read_text().splitlines():
        expected, relative = line.split('  ', 1)
        p = Path(relative)
        if p.is_absolute() or '..' in p.parts:
            raise ValueError('Unsafe inventory path')
        if p.parts[0] == 'code':
            if digest(package / p) != expected:
                raise ValueError(f'Original package code changed: {relative}')
            checked.add(p.relative_to('code').as_posix())
    actual = {p.relative_to(package / 'code').as_posix()
              for p in (package / 'code').rglob('*') if p.is_file()
              and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    if actual != checked:
        raise ValueError('Package code and inventory membership differ')
    layers = ['E1'] + (['E2'] if experiment == 'E2' else [])
    for layer in layers:
        for relative, expected in provenance['runtime_overlay_sha256'][layer].items():
            if digest(HERE / 'runtime' / layer.lower() / relative) != expected:
                raise ValueError(f'Archived source changed: {layer}/{relative}')
    shutil.copytree(package / 'code', destination,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for layer in layers:
        for relative in provenance['runtime_overlay_sha256'][layer]:
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(HERE / 'runtime' / layer.lower() / relative, target)
    config = yaml.safe_load((package / 'configs/e1_cuda.yaml').read_text())
    config['output_dir'] = str(results)
    if experiment == 'E2':
        config['augmentation'] = {'horizontal_flip_probability': 0.5}
    target = destination / 'experiment.yaml'
    target.write_text(yaml.safe_dump(config, sort_keys=False))
    print(f'Staged {experiment}: {destination}')
    print(f'Config: {target}')
    print('No training started. Set E1_PACKAGE_ROOT to the original package before running.')
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--experiment', choices=['E1', 'E2'], required=True)
    parser.add_argument('--out', type=Path, required=True, help='Fresh directory for the runtime code copy')
    parser.add_argument('--results', type=Path, required=True, help='Fresh separate directory for training outputs')
    args = parser.parse_args()
    stage(args.package, args.experiment, args.out, args.results)
