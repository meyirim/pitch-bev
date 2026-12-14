"""Offline paths and initialization bridge for the separately packaged CUDA E1."""
import json
import os
from functools import lru_cache
from pathlib import Path
import platform

import numpy as np
import PIL
import torch

from pitchbev.data.utils import sha256

SCHEMA = 'pitchbev-e1-cuda-v1'


@lru_cache(maxsize=4)
def _package_info(value):
    root = Path(value).resolve()
    metadata = json.loads((root / 'PACKAGE.json').read_text())
    if metadata['schema'] != SCHEMA:
        raise ValueError('Wrong package schema')
    return root, metadata


def package_root():
    value = os.environ.get('E1_PACKAGE_ROOT')
    if not value:
        raise ValueError('Set E1_PACKAGE_ROOT to the package directory under /kaggle/input')
    return _package_info(value)[0]


def input_path(relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Input path must be package-relative: {relative}')
    root = package_root()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Input escaped the package')
    return path


def validate_initialization(config, expected_spec):
    path = input_path(config['initialization_checkpoint'])
    metadata = _package_info(os.environ['E1_PACKAGE_ROOT'])[1]
    if sha256(path) != metadata['initialization_sha256']:
        raise ValueError('Initial weights changed')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    spec = dict(saved.get('spec', {}))
    # Tensor weights are portable; source Torch version is retained as provenance.
    # It is deliberately not relabeled as the target Torch version.
    origin_torch = spec.pop('torch', None)
    expected = dict(expected_spec)
    expected.pop('torch')
    if (saved.get('kind') != 'fresh_imagenet_initialization'
            or saved.get('optimizer_steps') != 0 or spec != expected
            or 'optimizer' in saved):
        raise ValueError('Not the pinned fresh E1 initialization')
    if origin_torch != metadata['initialization_origin_torch']:
        raise ValueError('Initialization provenance changed')
    return saved


def restore_rng(state, allow_initial_backend_bridge=False):
    import random
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), *n[2:]))
    torch.set_rng_state(state['torch'].cpu())
    if torch.cuda.is_available():
        if 'cuda' in state:
            if len(state['cuda']) != torch.cuda.device_count():
                raise ValueError('CUDA device count differs from the saved RNG topology')
            torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])
        elif not allow_initial_backend_bridge:
            raise ValueError('CUDA RNG is missing; a Mac checkpoint is not a CUDA resume checkpoint')
        # Fresh initialization only: seed_all(42) has initialized the CUDA RNG.
    # MPS RNG from the original fresh seed checkpoint is intentionally not
    # restored on CUDA/CPU. Training on the Mac is a separate, unchanged run.


def runtime_identity(device):
    return {
        'schema': SCHEMA, 'torch': str(torch.__version__), 'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version() if device.type == 'cuda' else None,
        'numpy': str(np.__version__), 'pillow': PIL.__version__,
        'gpu_names': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                     if device.type == 'cuda' else [],
        'gpu_capabilities': [list(torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())]
                            if device.type == 'cuda' else [],
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
        'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
    }


def stage_resume(source, output):
    """Restore an offline Kaggle output bundle; do not overwrite a different run."""
    import shutil
    source, output = Path(source), Path(output)
    state = torch.load(source / 'last.pt', map_location='cpu', weights_only=True)
    if state.get('identity', {}).get('runtime', {}).get('schema') != SCHEMA:
        raise ValueError('Resume requires a checkpoint made by this portable CUDA runner')
    if state.get('best_epoch') is not None and not (source / 'best.pt').is_file():
        raise ValueError('Restore best.pt together with last.pt to preserve the earlier best model')
    if output.exists():
        if not (output / 'last.pt').is_file() or sha256(output / 'last.pt') != sha256(source / 'last.pt'):
            raise ValueError('Output already contains a different run; do not overwrite it')
        return
    shutil.copytree(source, output)
