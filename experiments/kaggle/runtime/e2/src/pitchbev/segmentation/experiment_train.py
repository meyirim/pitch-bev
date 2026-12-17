"""Configurable disk-backed experiments; historical E0 trainer stays frozen.

Run with --prepare-only to freeze fresh initialization without training.
Checkpoints commit completed batches and can resume in the middle of an epoch.
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import platform
import random
import signal
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler
import yaml

from pitchbev.data.utils import sha256
from pitchbev.segmentation.disk_dataset import DiskDataset
from pitchbev.segmentation.e2_augmentation import HorizontalFlipDataset
from pitchbev.segmentation.models import build_model, WEIGHTS_URL
from pitchbev.segmentation.losses import build_loss
from pitchbev.segmentation.train import evaluate
from pitchbev.segmentation.portable_runtime import input_path, validate_initialization, runtime_identity, restore_rng


def seed_all(seed, threads=4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def rng_state():
    n = np.random.get_state()
    state = {'python': random.getstate(), 'numpy': (n[0], n[1].tolist(), *n[2:]),
             'torch': torch.get_rng_state()}
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


class ResumableBatchSampler(Sampler):
    """An explicit permutation and cursor advanced only after optimizer.step."""
    def __init__(self, size, batch_size, seed):
        self.size, self.batch_size = size, batch_size
        self.generator = torch.Generator().manual_seed(seed)
        self.epoch = 0
        self.order = torch.empty(0, dtype=torch.int64)
        self.cursor = 0

    def start_epoch(self, epoch):
        if self.epoch == epoch:
            return
        if self.order.numel() and self.cursor != self.size:
            raise ValueError('Previous epoch not committed')
        self.order = torch.randperm(self.size, generator=self.generator)
        self.cursor, self.epoch = 0, epoch

    def __iter__(self):
        for offset in range(self.cursor, self.size, self.batch_size):
            yield self.order[offset:offset + self.batch_size].tolist()

    def __len__(self):
        return math.ceil((self.size - self.cursor) / self.batch_size)

    def commit(self, count):
        self.cursor += count
        if self.cursor > self.size:
            raise ValueError('Sampler cursor exceeds dataset')

    def state_dict(self):
        return {'size': self.size, 'batch_size': self.batch_size, 'epoch': self.epoch,
                'order': self.order.clone(), 'cursor': self.cursor,
                'generator': self.generator.get_state()}

    def load_state_dict(self, state):
        if (state['size'], state['batch_size']) != (self.size, self.batch_size):
            raise ValueError('Sampler configuration changed')
        order, cursor = state['order'], state['cursor']
        if not 0 <= cursor <= self.size or (state['epoch'] and not torch.equal(order.sort().values, torch.arange(self.size))):
            raise ValueError('Invalid sampler state')
        self.epoch, self.order, self.cursor = state['epoch'], order.clone(), cursor
        self.generator.set_state(state['generator'])


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def device_for(config):
    device = torch.device(config['device'])
    if device.type not in ('cuda', 'cpu'):
        raise ValueError('Portable runner supports CUDA; CPU is for bounded local checks only')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('CUDA unavailable; no automatic CPU fallback')
        if not str(torch.__version__).startswith('2.11.'):
            raise ValueError('This package targets existing PyTorch 2.11.x; do not reinstall the stack automatically')
    return device


def validate_config(config):
    if config['epochs'] < 1 or config['batch_size'] < 1 or config['checkpoint_every_batches'] < 1:
        raise ValueError('Epochs, batch size and checkpoint interval must be positive')
    if config['augmentation'] != {'horizontal_flip_probability': 0.5}:
        raise ValueError('E2 requires horizontal flip p=0.5 only')
    if config['num_workers'] != 0:
        raise ValueError('Exact batch cursor resume currently requires num_workers=0')
    if config['image_size'] != [288, 512]:
        raise ValueError('Preserve the verified E0 image resolution')


def initialization_spec(config):
    return {'seed': config['seed'], 'encoder': 'resnet18', 'architecture': 'Unet',
            'weights_url': WEIGHTS_URL, 'torch': str(torch.__version__),
            'model_source_sha256': sha256(Path(__file__).with_name('models.py'))}


def prepare_initialization(config):
    """Use identical saved tensor weights offline; bridge only fresh backend RNG."""
    return validate_initialization(config, initialization_spec(config))


def read_inputs(config):
    manifest_path = input_path(config['subsets'])
    manifest = json.loads(manifest_path.read_text())
    datasets = {}
    for split in ('train', 'valid'):
        records = [dict(r) for r in manifest[split]]
        for r in records:
            for key in ('source_image', 'source_annotation', 'mask_file'):
                r[key] = str(input_path(r[key]))
        limit = config.get(split + '_limit')
        if limit is not None:
            if limit < 1:
                raise ValueError('Limits must be positive or null')
            records = records[:limit]
        if not records or any(r['split'] != split for r in records):
            raise ValueError('Empty or mixed split')
        expected = config.get('expected_' + split + '_count')
        if expected is not None and len(records) != expected:
            raise ValueError(f'Unexpected {split} count: {len(records)} != {expected}')
        datasets[split] = DiskDataset(records, config['image_size'])
    hashes = [{r['source_sha256']['image'] for r in datasets[s].records} for s in ('train', 'valid')]
    if hashes[0] & hashes[1]:
        raise ValueError('Exact cross-split duplicate')
    for dataset in datasets.values():
        for r in dataset.records:
            for kind in ('image', 'annotation'):
                if sha256(Path(r['source_' + kind])) != r['source_sha256'][kind]:
                    raise ValueError(f'Source changed: {r["id"]}')
            if sha256(Path(r['mask_file'])) != r['mask_sha256']:
                raise ValueError(f'Mask changed: {r["id"]}')
    return datasets


def make_model_optimizer(config, device):
    model = build_model(encoder_weights=None).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    return model, optimizer


def freeze_encoder_bn(model):
    model.train()
    for layer in model.encoder.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.eval()


def optimization_step(model, optimizer, loss_fn, batch, device):
    x, y, _ = batch
    optimizer.zero_grad(set_to_none=True)
    loss = loss_fn(model(x.to(device)), y.to(device))
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite training loss')
    loss.backward()
    optimizer.step()
    return float(loss.detach()), len(x)


def training_iterator(loader):
    # Iterator creation consumes CPU RNG even with num_workers=0; isolate that
    # bookkeeping so recreating a loader after a mid-epoch resume changes no RNG.
    state = torch.get_rng_state()
    iterator = iter(loader)
    torch.set_rng_state(state)
    return iterator


def implementation_hashes():
    paths = [Path(__file__).with_name('e2_augmentation.py'), Path(__file__), Path(__file__).with_name('disk_dataset.py'),
             Path(__file__).with_name('models.py'), Path(__file__).with_name('losses.py'),
             Path(__file__).with_name('train.py'), Path(__file__).with_name('experiment_metrics.py'),
             Path('src/pitchbev/evaluation/seg_metrics.py'),
             Path(__file__).with_name('portable_runtime.py')]
    return {p.name: sha256(p) for p in paths}


def train(config, resume=False):
    validate_config(config)
    out = Path(config['output_dir'])
    if out.exists() and not resume:
        raise ValueError('Fresh output required; existing experiments are never overwritten')
    if resume and not (out / 'last.pt').exists():
        raise ValueError('No matching last.pt for resume')
    initial = prepare_initialization(config)
    seed_all(config['seed'], config['cpu_threads'])
    datasets = read_inputs(config)
    device = device_for(config)
    sampler = ResumableBatchSampler(len(datasets['train']), config['batch_size'], config['seed'])
    training_data = HorizontalFlipDataset(datasets['train'], 0.5)
    training = DataLoader(training_data, batch_sampler=sampler, num_workers=0)
    evaluation = {s: DataLoader(d, batch_size=config['batch_size'], shuffle=False, num_workers=0) for s, d in datasets.items()}
    e0_path = input_path(config['class_weights_e0_config'])
    e0 = json.loads(e0_path.read_text())
    weights = torch.tensor(e0['class_weights_training_only'], dtype=torch.float32)
    loss_fn = build_loss(weights=weights).to(device)
    model, optimizer = make_model_optimizer(config, device)
    identity = {'config': config, 'manifest_sha256': sha256(input_path(config['subsets'])),
                'initialization_sha256': sha256(input_path(config['initialization_checkpoint'])),
                'e0_class_weights_source_sha256': sha256(e0_path), 'implementation_sha256': implementation_hashes(),
                'device': str(device), 'torch': str(torch.__version__), 'runtime': runtime_identity(device),
                'class_weights_training_only': weights.tolist(),
                'class_weights_policy': 'Exact numeric E0 weights pinned; no validation-derived weights',
                'counts': {s: len(d) for s, d in datasets.items()}}
    history, best, best_epoch, epoch, step, running, seen = [], -1., None, 1, 0, 0., 0
    if resume:
        state = torch.load(out / 'last.pt', map_location='cpu', weights_only=True)
        if state['identity'] != identity:
            raise ValueError('Run inputs, implementation, device or configuration changed; refusing resume')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        sampler.load_state_dict(state['sampler'])
        history, best, best_epoch = state['history'], state['best'], state['best_epoch']
        epoch, step, running, seen = state['next_epoch'], state['step'], state['running_loss_sum'], state['seen']
        restore_rng(state['rng'])
    else:
        out.mkdir(parents=True)
        model.load_state_dict(initial['model'], strict=True)
        restore_rng(initial['rng'], allow_initial_backend_bridge=True)
        (out / 'config.json').write_text(json.dumps(identity, indent=2) + '\n')
    stop_requested = []
    old_handlers = {}
    def request_stop(signum, frame):
        stop_requested.append(signum)
    for sig in (signal.SIGINT, signal.SIGTERM):
        old_handlers[sig] = signal.signal(sig, request_stop)

    def checkpoint():
        return {'kind': 'training_resume', 'identity': identity, 'model': cpu_state(model),
                'optimizer': optimizer.state_dict(), 'sampler': sampler.state_dict(), 'rng': rng_state(),
                'history': copy.deepcopy(history), 'best': best, 'best_epoch': best_epoch,
                'next_epoch': epoch, 'epoch': len(history), 'step': step,
                'running_loss_sum': running, 'seen': seen}
    start = time.monotonic()
    try:
        if not resume:
            atomic_save(checkpoint(), out / 'last.pt')
        while epoch <= config['epochs']:
            sampler.start_epoch(epoch)
            freeze_encoder_bn(model)
            for batch in training_iterator(training):
                loss, count = optimization_step(model, optimizer, loss_fn, batch, device)
                sampler.commit(count)
                running += loss * count
                seen += count
                step += 1
                if step % config['checkpoint_every_batches'] == 0 or stop_requested:
                    atomic_save(checkpoint(), out / 'last.pt')
                    print(f'epoch={epoch}/{config["epochs"]} samples={sampler.cursor}/{sampler.size} step={step} loss={running/seen:.4f}', flush=True)
                if stop_requested:
                    return {'interrupted': True, 'step': step, 'checkpoint': str(out / 'last.pt')}
            train_metrics, _ = evaluate(model, evaluation['train'], loss_fn, device)
            valid_metrics, _ = evaluate(model, evaluation['valid'], loss_fn, device)
            history.append({'epoch': epoch, 'optimization_train_loss': running / seen,
                            'train': train_metrics, 'valid': valid_metrics,
                            'session_elapsed_seconds': time.monotonic() - start})
            improved = valid_metrics['foreground_miou'] > best
            if improved:
                best, best_epoch = valid_metrics['foreground_miou'], epoch
            epoch += 1
            running, seen = 0., 0
            state = checkpoint()
            if improved:
                # Full optimizer/RNG/sampler state is retained in both best and last.
                state['validation_metrics'] = valid_metrics
                atomic_save(state, out / 'best.pt')
            atomic_save(state, out / 'last.pt')
            (out / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
            print(f'Epoch {epoch-1}: validation foreground mIoU={valid_metrics["foreground_miou"]:.6f}; best={best:.6f}', flush=True)
            if stop_requested:
                return {'interrupted': True, 'step': step, 'checkpoint': str(out / 'last.pt')}
        result = {'epochs_completed': len(history), 'optimizer_steps': step, 'best_epoch': best_epoch,
                  'best_validation_foreground_miou': best, 'test_used': False}
        (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        return result
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    validate_config(config)
    if args.prepare_only:
        prepare_initialization(config)
        print('Fresh initialization frozen; no optimizer step performed.', flush=True)
    else:
        print(train(config, args.resume), flush=True)


if __name__ == '__main__':
    main()
