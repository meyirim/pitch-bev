"""Offline CUDA E1 curves and Meiirim's full-validation evaluation, without E0 weights."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import yaml

from pitchbev.segmentation.portable_runtime import input_path


def finalize(config_path):
    config = yaml.safe_load(Path(config_path).read_text())
    out = Path(config['output_dir'])
    result = json.loads((out / 'result.json').read_text())
    if result['epochs_completed'] != 15:
        raise ValueError('Finalization requires all 15 epochs')
    history = json.loads((out / 'history.json').read_text())
    target = out / 'full_validation_meiirim'
    if not target.exists():
        subprocess.run([sys.executable, '-u', 'scripts/eval.py', 'seg', '--checkpoint', str(out / 'best.pt'),
                        '--data', str(input_path('data/valid')), '--out', str(target),
                        '--device', config['device'], '--tolerance', '2'], check=True)
    full = json.loads((target / 'metrics.json').read_text())
    if full['evaluated_images'] != 3209 or full['skipped_images'] != 3:
        raise ValueError('Full evaluation membership changed')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for split in ('train', 'valid'):
        axes[0].plot([h['epoch'] for h in history], [h[split]['loss'] for h in history], marker='o', label=split)
        axes[1].plot([h['epoch'] for h in history], [h[split]['foreground_miou'] for h in history], marker='o', label=split)
    axes[0].set(xlabel='Epoch', ylabel='Weighted CE + Dice')
    axes[1].set(xlabel='Epoch', ylabel='Foreground mIoU', ylim=(0, 1))
    for axis in axes:
        axis.legend();axis.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out / 'learning_curves.png', dpi=160);plt.close(fig)
    with (out / 'epoch_metrics.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['epoch', 'optimization_train_loss', 'train_loss', 'valid_loss', 'train_foreground_miou', 'valid_foreground_miou'])
        for h in history:
            writer.writerow([h['epoch'], h['optimization_train_loss'], h['train']['loss'], h['valid']['loss'],
                             h['train']['foreground_miou'], h['valid']['foreground_miou']])
    # Generate predictions on the same E0 examples using published helpers.
    from PIL import Image
    from pitchbev.evaluation.seg_eval import load_sample, contact_sheet
    from pitchbev.segmentation.predict import load_model, predict
    groups = json.loads(input_path('manifests/e0_example_groups.json').read_text())
    samples = out / 'same_e0_examples'
    samples.mkdir(exist_ok=True)
    model = load_model(out / 'best.pt', config['device'])
    for name, ids in groups.items():
        rows = []
        for image in ids:
            rgb, target_mask = load_sample(input_path('data/valid/' + image))
            prediction = predict(model, rgb[:, :, ::-1].copy())
            Image.fromarray(prediction).save(samples / (Path(image).stem + '_prediction_ids.png'))
            rows.append((image, rgb, target_mask, prediction))
        contact_sheet(rows).save(samples / (name + '.jpg'), quality=94)
    summary = {**result, 'full_validation_foreground_miou': full['foreground_miou'],
               'e0_reported_foreground_miou': .32033757712821576,
               'delta_vs_e0_reported': full['foreground_miou'] - .32033757712821576,
               'test_used': False, 'e0_model_weights_included': False}
    (out / 'final_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (out / 'REPORT.md').write_text(
        f'# E2 CUDA\n\nBest epoch: {result["best_epoch"]}. '
        f'Full-validation foreground mIoU: {full["foreground_miou"]:.8f}.\n\n'
        f'16,445 train / 3,209 valid, 15 epochs, batch 2, seed 42, train-only horizontal flip p=0.5 with class remapping. '
        f'Fresh shared initialization; E0 weights not included. No test split used.\n\n'
        f'[Curves](learning_curves.png) · [Metrics](full_validation_meiirim/metrics.json) · '
        f'[Epoch CSV](epoch_metrics.csv) · [Predictions](same_e0_examples/)\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/e1_cuda.yaml', type=Path)
    finalize(parser.parse_args().config)
