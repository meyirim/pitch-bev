"""Verify the fixed five-epoch experiment and write its review report."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
import torch
from pitchbev.data.prepare_preview import sha256
from pitchbev.segmentation.models import build_model
from pitchbev.segmentation.losses import build_loss
from pitchbev.segmentation.train import FixedDataset,evaluate
from torch.utils.data import DataLoader


def report(root):
    root=Path(root).resolve();run=root/'run_5epochs';subsets=root/'subsets/manifest.json'
    result=json.loads((run/'result.json').read_text());config=json.loads((run/'config.json').read_text());history=json.loads((run/'history.json').read_text());m=json.loads(subsets.read_text())
    assert len(history)==5 and [h['epoch'] for h in history]==list(range(1,6))
    assert config['subsets_sha256']==sha256(subsets)==result['subsets_sha256']
    assert result['best_checkpoint_sha256']==sha256(run/'best.pt')
    assert result['best_epoch']==max(history,key=lambda h:h['valid']['foreground_miou'])['epoch']
    assert len(m['train'])==1000 and len(m['valid'])==200
    assert not ({r['source_sha256']['image'] for r in m['train']} & {r['source_sha256']['image'] for r in m['valid']})
    for name,digest in config['implementation_sha256'].items():assert sha256(Path(__file__).with_name(name))==digest
    checks=[]
    for s in ('train','valid'):
        for r in m[s]:
            for k in ('image','annotation'):checks.append((Path(r['source_'+k]),r['source_sha256'][k]))
            checks.append((Path(r['mask_file']),r['mask_sha256']))
    def verify(pair):
        path,digest=pair;assert sha256(path)==digest,str(path);return 1
    with ThreadPoolExecutor(max_workers=4) as pool:n=sum(pool.map(verify,checks))
    torch.set_num_threads(4);device=torch.device(config['device'])
    checkpoint=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    model=build_model(encoder_weights=None).to(device);model.load_state_dict(checkpoint['model'],strict=True)
    ds=FixedDataset(m['valid']);loader=DataLoader(ds,batch_size=2,shuffle=False,num_workers=0)
    loss=build_loss(weights=torch.tensor(config['class_weights_training_only'],dtype=torch.float32)).to(device)
    recheck,preds=evaluate(model,loader,loss,device,collect=range(8));expected=checkpoint['validation_metrics']
    assert abs(recheck['foreground_miou']-expected['foreground_miou'])<1e-8
    assert abs(recheck['loss']-expected['loss'])<1e-5
    from PIL import Image
    for i,p in preds.items():assert np.array_equal(p,np.array(Image.open(run/'best_validation_predictions'/(m['valid'][i]['stem']+'_prediction_ids.png'))))
    verification={'fixed_source_and_target_file_hashes_checked':n,'all_match':True,'exact_cross_split_duplicates':0,'all_5_epochs_accounted_for':True,'best_checkpoint_selected_by_validation_miou':True,'best_checkpoint_reload_validation_metrics_match':True,'all_8_saved_prediction_masks_match':True,'code_hashes_verified':True,'validation_recheck':recheck,'no_additional_training':True}
    (run/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    best=result['best_epoch_metrics'];partial={s:sum(r['partial_supervision'] for r in m[s]) for s in ('train','valid')}
    lines=['# Fixed 1,000-train / 200-validation experiment — five epochs','',
           'The authorized five-epoch experiment is complete. No extra epochs, larger subsets, architecture changes or hyperparameter trials were run. The checkpoint was selected on this validation subset, so its score is a validation result, not a held-out test estimate.','',
           '## Fixed data and preparation','',
           'Seeded selection fixed 1,000 training images (seed 42) and 200 official validation images (seed 43) before fitting. `subsets/train_ids.txt` and `subsets/valid_ids.txt` record split-qualified IDs. The manifest records source paths, SHA-256, mask paths/hashes, eligibility skips and per-validation-label rasterization decisions. Exact image duplicates were checked across the complete source splits; none were found. Numeric filenames may coincide across splits; source paths and content hashes remain distinct.','',
           f'Training uses the existing corrected V2 targets; validation uses the same floating-point geometric clipping, class mapping, ignore ID 255 and partial-label rules, plus the same rounded-path crossing screen used by the earlier audit. There are {partial["train"]} partial-label training images and {partial["valid"]} partial-label validation images. Routine circle flags remain metadata, not blanket exclusions. Unsupported/no-supported-target candidates were skipped only by predeclared label eligibility, never by model performance. Originals were preserved.','',
           'No augmentation was applied to either split. Photos resize bilinearly and class masks use nearest-neighbour to 512×288. Support and reported metrics refer to that resolution after ignore masking.','',
           '## Model and settings','',
           'The same 27-output compact U-Net/ResNet-18 architecture was initialized with fresh official ImageNet encoder weights and a random decoder. The eight-image sanity checkpoint was not loaded. AdamW uses learning rate 0.0003, weight decay 0, batch size 2, seed 42, five epochs (2,500 optimizer steps), Apple MPS, and the existing 8 GiB machine. Encoder BN running statistics stay frozen for small-batch stability; affine parameters and encoder weights learn. Decoder BN trains normally. Class weights are computed from training masks only.','',
           'Loss is weighted cross-entropy plus foreground soft Dice with ignore ID 255. Reported train and validation losses use the same fixed two-image batching and criterion in `model.eval()`; the separate optimization loss is the average observed during weight updates. The loss is sample-weighted across those mini-batches rather than a single corpus-wide Dice ratio. Validation never updates weights or BN statistics.','',
           '## Epoch results','',
           '| Epoch | Train eval loss | Validation loss | Train foreground mIoU | Validation foreground mIoU |','|---|---:|---:|---:|---:|']
    for h in history:lines.append(f'| {h["epoch"]} | {h["train"]["loss"]:.4f} | {h["valid"]["loss"]:.4f} | {h["train"]["foreground_miou"]:.4f} | {h["valid"]["foreground_miou"]:.4f} |')
    lines+=['',f'**Best validation checkpoint: epoch {result["best_epoch"]}, foreground mIoU {result["best_validation_foreground_miou"]:.4f}.** Selection maximizes validation foreground mIoU; earliest epoch wins ties. `best.pt` stores model/config/epoch/validation metrics. `last.pt` additionally stores optimizer and sampler state for provenance, not permission to extend this experiment.','',
            'Foreground mIoU is computed from an accumulated confusion matrix, excluding background from the average and all target-255 pixels from the matrix. The primary mean includes only classes with positive ground-truth support in that split. Unsupported classes would therefore not receive a fictitious perfect score. Prediction-only absent classes still have their false-positive support and IoU recorded, and a union-present alternative mIoU is provided in JSON. All 26 foreground classes actually have target support in both fixed subsets; none are omitted here. Image counts count images with at least one nonignored target pixel of the class.','',
            '## Per-class IoU and support at the best epoch','',
            '| ID | Class | Train IoU | Validation IoU | Train target pixels | Validation target pixels | Train / validation target images |','|---:|---|---:|---:|---:|---:|---:|']
    for t,v in zip(best['train']['per_class'],best['valid']['per_class']):
        def fmt(x):return 'absent' if x is None else f'{x:.4f}'
        lines.append(f'| {t["id"]} | {t["name"]} | {fmt(t["iou"])} | {fmt(v["iou"])} | {t["target_pixels"]:,} | {v["target_pixels"]:,} | {t["target_images"]} / {v["target_images"]} |')
    lines+=['','Background (row 0) is shown for diagnostics but excluded from foreground mIoU. `run_5epochs/per_class_iou.csv` records every epoch/split, including intersection/union and prediction support. Uneven class support and thin rasterized lines limit how much a small validation score can establish.','',
            '## Predictions and artifacts','',
            '- [Learning curves](run_5epochs/learning_curves.png)','- [Unseen validation photo/target/prediction sheet](run_5epochs/best_validation_predictions/contact_sheet.jpg)','- [Per-class IoU and support, all epochs](run_5epochs/per_class_iou.csv)','- [Epoch metrics CSV](run_5epochs/epoch_metrics.csv)','- [Best validation checkpoint](run_5epochs/best.pt)','- [Run configuration](run_5epochs/config.json)','- [Fixed subset manifest](subsets/manifest.json)','- [Training IDs](subsets/train_ids.txt)','- [Validation IDs](subsets/valid_ids.txt)','- [Verification](run_5epochs/verification.json)','',
            'The overlay sheet uses the first eight entries of the fixed validation manifest, chosen before fitting rather than selected for good predictions. None of those image contents appear in the training subset. Individual prediction-ID PNGs and overlays are saved beside the sheet. Predictions may appear on ignored pixels; those pixels do not contribute to any loss or IoU.','',
            'The best checkpoint was reloaded and rescored on the same 200 validation examples: metrics match, and all eight saved prediction-ID masks match exactly. Source/target hashes and code hashes were rechecked. This verification is not another training or tuning run.','',
            '## Reproduce the fixed scope','',
            'From the repository root, using the existing sanity environment:',
            '```bash',
            'PYTHONPATH=src python3 -m pitchbev.segmentation.train \\',
            '  --subsets outputs/experiment_1000_200/subsets/manifest.json \\',
            '  --out outputs/experiment_1000_200/run_5epochs_rerun',
            '```','',
            'The runner enforces exactly five epochs and requires a fresh output directory. `--resume` only resumes this exact saved five-epoch configuration after interruption; it does not authorize further epochs. No official test evaluation, full-dataset fitting, or GitHub push was performed. Inspect these results before changing the scope.','']
    (root/'REPORT.md').write_text('\n'.join(lines))
    print('Verified best checkpoint and wrote REPORT.md',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,type=Path);a=p.parse_args();report(a.root)
