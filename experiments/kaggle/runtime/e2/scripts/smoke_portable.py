"""Bounded offline check: two updates plus one replay, never a full epoch."""
import argparse
import itertools
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader, Subset
import yaml

from pitchbev.segmentation.experiment_train import (
    ResumableBatchSampler, atomic_save, cpu_state, device_for, freeze_encoder_bn,
    make_model_optimizer, optimization_step, prepare_initialization, read_inputs,
    restore_rng, rng_state, seed_all, training_iterator,
)
from pitchbev.segmentation.portable_runtime import input_path, runtime_identity
from pitchbev.segmentation.losses import build_loss
from pitchbev.segmentation.e2_augmentation import HorizontalFlipDataset
from pitchbev.segmentation.train import evaluate


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()


def run(config_path, out, cpu=False):
    config = yaml.safe_load(Path(config_path).read_text())
    if cpu:
        config['device'] = 'cpu'
    device = device_for(config)
    if not cpu and not torch.cuda.is_available():
        raise ValueError('CUDA is required for the Kaggle check; no CPU fallback or batch-size change')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    seed_all(config['seed'], config['cpu_threads'])
    initial = prepare_initialization(config)
    datasets = read_inputs(config)
    weights = torch.tensor(json.loads(input_path(config['class_weights_e0_config']).read_text())['class_weights_training_only'])
    criterion = build_loss(weights=weights).to(device)
    model, optimizer = make_model_optimizer(config, device)
    model.load_state_dict(initial['model'], strict=True)
    restore_rng(initial['rng'], allow_initial_backend_bridge=True)
    sampler = ResumableBatchSampler(len(datasets['train']), config['batch_size'], config['seed'])
    sampler.start_epoch(1)
    loader = DataLoader(HorizontalFlipDataset(datasets['train'], 0.5), batch_sampler=sampler, num_workers=0)
    iterator = training_iterator(loader)
    freeze_encoder_bn(model)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    times, losses, ids = [], [], []
    for step in range(2):
        sync(device)
        start = time.monotonic()
        batch = next(iterator)
        loss, count = optimization_step(model, optimizer, criterion, batch, device)
        sampler.commit(count)
        sync(device)
        times.append(time.monotonic() - start)
        losses.append(loss)
        ids.append(batch[2].tolist())
        if step == 0:
            atomic_save({'model': cpu_state(model), 'optimizer': optimizer.state_dict(),
                         'rng': rng_state(), 'sampler': sampler.state_dict()}, out / 'probe.pt')
    reference = cpu_state(model)
    saved = torch.load(out / 'probe.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(saved['model'], strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    sampler.load_state_dict(saved['sampler'])
    restore_rng(saved['rng'])
    for key, state in optimizer.state_dict()['state'].items():
        for name, value in state.items():
            if torch.is_tensor(value) and not torch.equal(value.cpu(), saved['optimizer']['state'][key][name]):
                raise ValueError('Optimizer state was not exactly restored')
    random_state = rng_state()
    expected_random = torch.rand(12, device=device)
    restore_rng(random_state)
    if not torch.equal(torch.rand(12, device=device), expected_random):
        raise ValueError('Device RNG did not round-trip')
    restore_rng(random_state)
    batch = next(training_iterator(loader))
    if batch[2].tolist() != ids[1]:
        raise ValueError('Sampler next batch changed')
    freeze_encoder_bn(model)
    optimization_step(model, optimizer, criterion, batch, device)
    sampler.commit(len(batch[0]))
    max_difference = max(float((reference[k] - v.cpu()).abs().max()) for k, v in model.state_dict().items())
    if max_difference > 1e-4:
        raise ValueError(f'Next-update difference is too large: {max_difference}')
    validation = DataLoader(datasets['valid'], batch_size=2, shuffle=False, num_workers=0)
    sync(device)
    start = time.monotonic()
    metrics, _ = evaluate(model, itertools.islice(validation, 2), criterion, device)
    sync(device)
    eval_seconds = time.monotonic() - start
    # Both full splits have an odd count: validate the last size-one batch too.
    last = DataLoader(Subset(datasets['valid'], [len(datasets['valid']) - 1]), batch_size=2, num_workers=0)
    odd_metrics, _ = evaluate(model, last, criterion, device)
    result = {
        'runtime': runtime_identity(device), 'device': str(device),
        'batch_size': 2, 'train_examples': len(datasets['train']), 'valid_examples': len(datasets['valid']),
        'optimizer_updates': 3, 'completed_epochs': 0, 'losses': losses,
        'train_step_seconds': times, 'evaluation_2_batches_seconds': eval_seconds,
        'validation_metrics_smoke_only': metrics, 'last_size_one_batch_loss': odd_metrics['loss'],
        'sampler_and_optimizer_restore_passed': True, 'device_rng_roundtrip_passed': True,
        'max_next_update_model_difference': max_difference,
        'cuda_rng_saved': 'cuda' in saved['rng'],
        'cuda_peak_allocated_mib': torch.cuda.max_memory_allocated() / 1024**2 if device.type == 'cuda' else None,
        'cuda_peak_reserved_mib': torch.cuda.max_memory_reserved() / 1024**2 if device.type == 'cuda' else None,
        'timing_note': 'Very short check, includes warmup; no reliable full-training ETA yet.',
    }
    (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--cpu', action='store_true', help='Bounded local compatibility test only')
    args = parser.parse_args()
    run(args.config, args.out, args.cpu)
