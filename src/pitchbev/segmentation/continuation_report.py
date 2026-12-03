"""Verify the epoch-15 continuation and compare it with the preserved five-epoch run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
from torch.utils.data import DataLoader
from pitchbev.data.prepare_preview import sha256,palette
from pitchbev.segmentation.continue_experiment import parent_snapshot
from pitchbev.segmentation.models import build_model
from pitchbev.segmentation.losses import build_loss
from pitchbev.segmentation.train import FixedDataset,evaluate


def report(out):
    out=Path(out).resolve();config=json.loads((out/'config.json').read_text());parent=Path(config['parent_run'])
    oldconfig=json.loads((parent/'config.json').read_text());oldhistory=json.loads((parent/'history.json').read_text());history=json.loads((out/'history.json').read_text());result=json.loads((out/'result.json').read_text())
    assert parent_snapshot(parent)==json.loads((out/'parent_artifact_hashes.json').read_text())
    assert history[:5]==oldhistory and [h['epoch'] for h in history]==list(range(1,16))
    for key in oldconfig:
        if key not in ('epochs','initialization'):assert config[key]==oldconfig[key],key
    assert config['epochs']==15 and config['augmentation'] is None
    assert sha256(Path(__file__).with_name('continue_experiment.py'))==config['continuation_implementation_sha256']
    for name,digest in config['implementation_sha256'].items():assert sha256(Path(__file__).with_name(name))==digest
    subset=Path(config['subsets']);assert sha256(subset)==config['subsets_sha256']==result['subsets_sha256']
    manifest=json.loads(subset.read_text());assert len(manifest['train'])==1000 and len(manifest['valid'])==200
    assert not ({r['source_sha256']['image'] for r in manifest['train']} & {r['source_sha256']['image'] for r in manifest['valid']})
    for h in history:
        for split in ('train','valid'):
            for before,after in zip(oldhistory[-1][split]['per_class'],h[split]['per_class']):
                assert before['target_pixels']==after['target_pixels'] and before['target_images']==after['target_images']
    expected_best=max(history,key=lambda h:h['valid']['foreground_miou'])
    assert expected_best['epoch']==result['best_epoch']
    assert sha256(out/'best.pt')==result['best_checkpoint_sha256'] and sha256(out/'last.pt')==result['last_checkpoint_sha256']
    state=torch.load(out/'last.pt',map_location='cpu',weights_only=True);steps=[float(v['step']) for v in state['optimizer']['state'].values()]
    assert state['epoch']==15 and min(steps)==max(steps)==7500
    del state
    checks=[]
    for split in ('train','valid'):
        for r in manifest[split]:
            for kind in ('image','annotation'):checks.append((Path(r['source_'+kind]),r['source_sha256'][kind]))
            checks.append((Path(r['mask_file']),r['mask_sha256']))
    def verify(pair):
        path,digest=pair;assert sha256(path)==digest,str(path);return 1
    with ThreadPoolExecutor(max_workers=4) as pool:n=sum(pool.map(verify,checks))
    torch.set_num_threads(4);device=torch.device(config['device']);ds=FixedDataset(manifest['valid']);loader=DataLoader(ds,batch_size=2,shuffle=False,num_workers=0)
    checkpoint=torch.load(out/'best.pt',map_location='cpu',weights_only=True);model=build_model(encoder_weights=None).to(device);model.load_state_dict(checkpoint['model'],strict=True)
    criterion=build_loss(weights=torch.tensor(config['class_weights_training_only'],dtype=torch.float32)).to(device)
    metrics,predictions=evaluate(model,loader,criterion,device,collect=range(8))
    assert abs(metrics['foreground_miou']-expected_best['valid']['foreground_miou'])<1e-8
    assert abs(metrics['loss']-expected_best['valid']['loss'])<1e-5
    old_ids=json.loads((parent/'best_validation_predictions/overlay_ids.json').read_text());new_ids=json.loads((out/'best_validation_predictions/overlay_ids.json').read_text())
    assert old_ids==new_ids
    for i,pred in predictions.items():assert np.array_equal(pred,np.array(Image.open(out/'best_validation_predictions'/(manifest['valid'][i]['stem']+'_prediction_ids.png'))))
    verification={'total_epochs':15,'parent_artifacts_unchanged':True,'first_5_history_records_unchanged':True,'fixed_subset_manifest_hash_unchanged':True,'optimizer_step_min':min(steps),'optimizer_step_max':max(steps),'optimizer_resume_state_verified':json.loads((out/'resume_verification.json').read_text())['model_and_optimizer_tensors_exactly_restored'],'source_target_hashes_verified':n,'class_support_unchanged_all_epochs':True,'best_validation_checkpoint_recheck':metrics,'same_eight_overlay_ids':True,'all_eight_best_prediction_masks_reproduced':True,'no_training_after_epoch15':True}
    (out/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    oldbest=json.loads((parent/'result.json').read_text())['best_epoch_metrics'];newbest=result['best_epoch_metrics'];last=history[-1]
    with (out/'per_class_comparison.csv').open('w',newline='') as stream:
        fields=['id','name','epoch5_train_iou','epoch5_valid_iou','extended_best_epoch','extended_best_train_iou','extended_best_valid_iou','valid_iou_change','epoch15_valid_iou','train_target_pixels','valid_target_pixels','train_target_images','valid_target_images']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for i in range(27):
            a=oldbest['valid']['per_class'][i];b=newbest['valid']['per_class'][i];t=newbest['train']['per_class'][i]
            writer.writerow({'id':i,'name':a['name'],'epoch5_train_iou':oldbest['train']['per_class'][i]['iou'],'epoch5_valid_iou':a['iou'],'extended_best_epoch':result['best_epoch'],'extended_best_train_iou':t['iou'],'extended_best_valid_iou':b['iou'],'valid_iou_change':None if a['iou'] is None or b['iou'] is None else b['iou']-a['iou'],'epoch15_valid_iou':last['valid']['per_class'][i]['iou'],'train_target_pixels':t['target_pixels'],'valid_target_pixels':b['target_pixels'],'train_target_images':t['target_images'],'valid_target_images':b['target_images']})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4));epochs=[h['epoch'] for h in history]
    for split in ('train','valid'):
        axes[0].plot(epochs,[h[split]['loss'] for h in history],marker='o',label=split);axes[1].plot(epochs,[h[split]['foreground_miou'] for h in history],marker='o',label=split)
    axes[0].set(xlabel='Total epoch',ylabel='Weighted CE + Dice',title='Same fixed-subset evaluation loss');axes[1].set(xlabel='Total epoch',ylabel='Foreground mIoU',ylim=(0,1),title='Same GT-supported foreground classes')
    for ax in axes:ax.axvline(5.5,color='gray',linestyle='--',label='Continuation starts');ax.legend();ax.set_xticks([1,5,10,15])
    fig.tight_layout();fig.savefig(out/'comparison_learning_curves.png',dpi=150);plt.close(fig)
    oldious=[c['iou'] or 0 for c in oldbest['valid']['per_class'][1:]];newious=[c['iou'] or 0 for c in newbest['valid']['per_class'][1:]];y=np.arange(26)
    fig,ax=plt.subplots(figsize=(10,11));ax.barh(y-.18,oldious,.35,label='Best through epoch 5');ax.barh(y+.18,newious,.35,label=f'Best through epoch 15 (epoch {result["best_epoch"]})');ax.set_yticks(y,[f'{c["id"]}: {c["name"]}' for c in newbest['valid']['per_class'][1:]]);ax.invert_yaxis();ax.set(xlim=(0,1),xlabel='Validation IoU',title='Unchanged class support; background and ignore excluded');ax.legend();fig.tight_layout();fig.savefig(out/'comparison_per_class_iou.png',dpi=150);plt.close(fig)
    sheet=Image.new('RGB',(512*4,318*8),'white');draw=ImageDraw.Draw(sheet);colors=np.array(palette()+[(0,0,0)]*228+[(128,128,128)],dtype=np.uint8)
    for row in range(8):
        r=manifest['valid'][row];photo=Image.fromarray(ds.photos[row]);target=ds.targets[row];target_overlay=photo.copy();target_overlay.paste(Image.blend(photo,Image.fromarray(colors[target]),.8),mask=Image.fromarray(np.where(target>0,255,0).astype(np.uint8)))
        oldpred=Image.open(parent/'best_validation_predictions'/(r['stem']+'_prediction_overlay.png')).convert('RGB');newpred=Image.open(out/'best_validation_predictions'/(r['stem']+'_prediction_overlay.png')).convert('RGB')
        for col,(label,im) in enumerate(zip(['Photo','Target (gray = ignore)','Best through 5: epoch 5',f'Best through 15: epoch {result["best_epoch"]}'],[photo,target_overlay,oldpred,newpred])):
            draw.text((col*512+5,row*318+5),r['id']+' '+label,fill='black');sheet.paste(im,(col*512,row*318+25))
    sheet.save(out/'comparison_validation_overlays.jpg',quality=95)
    lines=['# Same-subset experiment: continuation to 15 total epochs','',
           'The original five-epoch results were preserved. Exactly ten new epochs (6–15) continued from `run_5epochs/last.pt`; no subset, architecture, loss, resolution, class weighting, augmentation or learning-rate change was made. Training stopped at epoch 15.','',
           '## Resume and unchanged protocol','',
           'The epoch-5 checkpoint contained AdamW moment tensors at step 2,500, model state, CPU RNG and sampler generator state. All model and optimizer tensors were checked after restore. A pre-update validation pass reproduced the epoch-5 loss/mIoU, then RNG/sampler state was restored again before training. The final optimizer states are at step 7,500, confirming 5,000 new updates, not a restart. No learning-rate scheduler was introduced.','',
           'The exact original manifest hash, 1,000 training IDs, 200 validation IDs, 512×288 resolution, batch size 2, learning rate 0.0003, AdamW weight decay 0, encoder BN running-stat freeze, and no augmentation were retained. Class weights still come only from the same training targets. Model evaluation, support-aware foreground mIoU and ignore ID 255 handling are unchanged. All 26 foreground classes have target support in both splits.','',
           'Validation checkpoint selection maximizes validation foreground mIoU across all epochs 1–15; earliest epoch wins ties. These remain validation results used for model selection, not an official test estimate.','',
           '## Learning curves and epoch results','',
           '| Epoch | Train eval loss | Validation loss | Train FG mIoU | Validation FG mIoU |','|---:|---:|---:|---:|---:|']
    for h in history:lines.append(f'| {h["epoch"]} | {h["train"]["loss"]:.4f} | {h["valid"]["loss"]:.4f} | {h["train"]["foreground_miou"]:.4f} | {h["valid"]["foreground_miou"]:.4f} |')
    lines+=['',f'Best through epoch 5: epoch {oldbest["epoch"]}, validation foreground mIoU **{oldbest["valid"]["foreground_miou"]:.4f}**. Best through epoch 15: epoch **{result["best_epoch"]}**, validation foreground mIoU **{result["best_validation_foreground_miou"]:.4f}**. Change: **{result["best_validation_foreground_miou"]-oldbest["valid"]["foreground_miou"]:+.4f}**. Epoch-15 validation loss is {last["valid"]["loss"]:.4f} and foreground mIoU {last["valid"]["foreground_miou"]:.4f}.','',
            'Losses in this table use eval mode on the complete fixed subsets, making train/validation comparable. Optimization-time average loss is separately recorded in `epoch_metrics.csv`. All target-255 pixels are excluded; background is excluded from foreground IoU. Class support has been verified identical at every epoch.','',
            '## Per-class comparison','',
            '| ID | Class | Epoch-5 train IoU | Epoch-5 val IoU | Extended-best train IoU | Extended-best val IoU | Val change | Val pixels / images |','|---:|---|---:|---:|---:|---:|---:|---:|']
    for i in range(1,27):
        a=oldbest['valid']['per_class'][i];b=newbest['valid']['per_class'][i]
        lines.append(f'| {i} | {a["name"]} | {oldbest["train"]["per_class"][i]["iou"]:.4f} | {a["iou"]:.4f} | {newbest["train"]["per_class"][i]["iou"]:.4f} | {b["iou"]:.4f} | {b["iou"]-a["iou"]:+.4f} | {b["target_pixels"]:,} / {b["target_images"]} |')
    lines+=['','The mean includes supported foreground classes only; all 26 are supported here. `per_class_comparison.csv` also includes background diagnostics, training support, and epoch-15 per-class IoU if the best checkpoint is earlier. `per_class_iou.csv` retains every epoch and split, including intersections, unions, prediction support and ground-truth support.','',
            '## Identical validation overlays','',
            'The comparison uses exactly the same eight validation IDs, originally fixed before training. Columns are photo, target, original five-epoch best prediction and extended best prediction. No examples were changed or selected for good predictions. Individual predictions and the standard three-column sheet are in `best_validation_predictions/`; `epoch15_validation_predictions/` separately records the final epoch even if another epoch wins.','',
            '- [Learning curves, epochs 1–15](comparison_learning_curves.png)','- [Per-class IoU comparison](comparison_per_class_iou.png)','- [Same eight validation overlays: before/after](comparison_validation_overlays.jpg)','- [Per-class comparison CSV and support](per_class_comparison.csv)','- [All epoch metrics](epoch_metrics.csv)','- [Best validation checkpoint](best.pt)','- [Final epoch-15 checkpoint with optimizer state](last.pt)','- [Resume verification](resume_verification.json)','- [Final verification](verification.json)','- [Original five-epoch report, preserved](../REPORT.md)','- [Original fixed subset IDs and manifest](../subsets/manifest.json)','',
            '## Preservation and verification','',
            'All original five-epoch files and its report were hashed before continuation; their hashes and first five history records remain unchanged. The fixed subset manifest and original model/loss/metric implementation hashes match. All 3,600 selected source/target file hashes were rechecked. The best checkpoint was reloaded and rescored on the same 200 validation examples; loss/mIoU and all eight prediction-ID masks match. Source originals and corrected target files were not edited.','',
            '## Reproduce/resume','',
            'From the repository root:', '```bash',
            'PYTHONPATH=src python3 -m pitchbev.segmentation.continue_experiment \\',
            '  --parent outputs/experiment_1000_200/run_5epochs \\',
            '  --out outputs/experiment_1000_200/run_15epochs_rerun',
            '```','',
            'The continuation requires a separate output directory and restores the original last checkpoint. `--resume` can complete an interrupted continuation in its own directory, using its saved optimizer/RNG/sampler state and unchanged configuration. The hard stop remains total epoch 15. No training beyond epoch 15, new split, new model, official test evaluation or GitHub push was performed.','']
    (out/'REPORT.md').write_text('\n'.join(lines));print('Verified continuation and wrote REPORT.md/comparisons',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);a=p.parse_args();report(a.out)
