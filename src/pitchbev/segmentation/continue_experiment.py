"""Resume the existing fixed-subset experiment at epoch 6; stop at total epoch 15."""
import argparse
import csv
import json
from pathlib import Path
import random
import shutil
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from pitchbev.data.prepare_preview import sha256
from pitchbev.segmentation.models import build_model
from pitchbev.segmentation.losses import build_loss
from pitchbev.segmentation.train import FixedDataset,evaluate,export_validation


def assert_state_equal(a,b):
    if torch.is_tensor(a):
        if not torch.is_tensor(b) or a.dtype!=b.dtype or not torch.equal(a.cpu(),b.cpu()):raise ValueError('Restored tensor state mismatch')
    elif isinstance(a,dict):
        if a.keys()!=b.keys():raise ValueError('State keys mismatch')
        for k in a:assert_state_equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        if len(a)!=len(b):raise ValueError('State length mismatch')
        for x,y in zip(a,b):assert_state_equal(x,y)
    elif a!=b:raise ValueError('Scalar state mismatch')


def restore(model,optimizer,generator,state):
    required={'model','optimizer','epoch','best','best_epoch','loader_generator_state','rng_state'}
    if not required<=state.keys():raise ValueError('Checkpoint lacks required continuation state')
    model.load_state_dict(state['model'],strict=True);optimizer.load_state_dict(state['optimizer'])
    assert_state_equal(state['model'],model.state_dict());assert_state_equal(state['optimizer'],optimizer.state_dict())
    generator.set_state(state['loader_generator_state']);torch.set_rng_state(state['rng_state'])
    return state['epoch']+1


def parent_snapshot(parent):
    files={str(p.relative_to(parent)):sha256(p) for p in sorted(parent.rglob('*')) if p.is_file()}
    report=parent.parent/'REPORT.md'
    if report.exists():files['../REPORT.md']=sha256(report)
    return files


def write_tables(out,history):
    with (out/'epoch_metrics.csv').open('w',newline='') as stream:
        w=csv.writer(stream);w.writerow(['epoch','optimization_train_loss','train_loss','valid_loss','train_foreground_miou','valid_foreground_miou'])
        for h in history:w.writerow([h['epoch'],h['optimization_train_loss'],h['train']['loss'],h['valid']['loss'],h['train']['foreground_miou'],h['valid']['foreground_miou']])
    with (out/'per_class_iou.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=['epoch','split']+list(history[0]['train']['per_class'][0]));w.writeheader()
        for h in history:
            for s in ('train','valid'):
                for c in h[s]['per_class']:w.writerow({'epoch':h['epoch'],'split':s,**c})


def run(parent,out,resume=False):
    parent,out=Path(parent).resolve(),Path(out).resolve()
    if parent==out or parent in out.parents:raise ValueError('Use a separate sibling output directory')
    if out.exists() and not resume:raise ValueError('Fresh output required')
    if resume and not (out/'last.pt').exists():raise ValueError('No saved continuation checkpoint')
    base=json.loads((parent/'config.json').read_text());subset=Path(base['subsets'])
    if base['epochs']!=5 or sha256(subset)!=base['subsets_sha256']:raise ValueError('Parent protocol/subset changed')
    for name,digest in base['implementation_sha256'].items():
        if sha256(Path(__file__).with_name(name))!=digest:raise ValueError(f'Original implementation changed: {name}')
    manifest=json.loads(subset.read_text())
    if len(manifest['train'])!=1000 or len(manifest['valid'])!=200:raise ValueError('Changed subset sizes')
    if any(r['split']!=s for s in ('train','valid') for r in manifest[s]):raise ValueError('Split mixing')
    if {r['source_sha256']['image'] for r in manifest['train']} & {r['source_sha256']['image'] for r in manifest['valid']}:raise ValueError('Exact split duplicate')
    for split in ('train','valid'):
        for record in manifest[split]:
            for kind in ('image','annotation'):
                if sha256(Path(record['source_'+kind]))!=record['source_sha256'][kind]:raise ValueError('Selected original source changed')
    torch.manual_seed(42);random.seed(42);np.random.seed(42);torch.set_num_threads(4)
    if base['torch']!=str(torch.__version__):raise ValueError('Torch version changed')
    device=torch.device(base['device'])
    if device.type=='mps' and not torch.backends.mps.is_available():raise ValueError('Original MPS hardware unavailable')
    print('Loading identical fixed datasets and continuation state on',device,flush=True)
    datasets={s:FixedDataset(manifest[s]) for s in ('train','valid')}
    generator=torch.Generator()
    training=DataLoader(datasets['train'],batch_size=base['batch_size'],shuffle=True,num_workers=0,generator=generator)
    evaluation={s:DataLoader(datasets[s],batch_size=base['batch_size'],shuffle=False,num_workers=0) for s in datasets}
    weights=torch.tensor(base['class_weights_training_only'],dtype=torch.float32)
    expected=torch.tensor(np.minimum(30,np.sqrt(datasets['train'].support.max()/np.maximum(datasets['train'].support,1))),dtype=torch.float32);expected[datasets['train'].support==0]=1
    if not torch.equal(weights,expected):raise ValueError('Training class support/weights changed')
    model=build_model(encoder_weights=None).to(device);loss_fn=build_loss(weights=weights).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=base['lr'],weight_decay=0)
    config={**base,'epochs':15,'parent_run':str(parent),'parent_last_sha256':sha256(parent/'last.pt'),'parent_best_sha256':sha256(parent/'best.pt'),'initialization':'resume epoch-5 last.pt with optimizer, sampler and CPU RNG state','continuation_implementation_sha256':sha256(Path(__file__))}
    if resume:
        saved=json.loads((out/'config.json').read_text())
        if config!=saved:raise ValueError('Continuation configuration changed')
        if parent_snapshot(parent)!=json.loads((out/'parent_artifact_hashes.json').read_text()):raise ValueError('Parent artifacts changed')
        state=torch.load(out/'last.pt',map_location='cpu',weights_only=True);history=json.loads((out/'history.json').read_text())
    else:
        state=torch.load(parent/'last.pt',map_location='cpu',weights_only=True)
        if state['epoch']!=5:raise ValueError('Expected last checkpoint from epoch 5')
        history=json.loads((parent/'history.json').read_text())
        if [h['epoch'] for h in history]!=list(range(1,6)):raise ValueError('Incomplete parent history')
        out.mkdir(parents=True)
        (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
        (out/'parent_artifact_hashes.json').write_text(json.dumps(parent_snapshot(parent),indent=2)+'\n')
        shutil.copy2(parent/'best.pt',out/'best.pt');shutil.copytree(parent/'best_validation_predictions',out/'best_validation_predictions')
        (out/'history.json').write_text(json.dumps(history,indent=2)+'\n')
    start_epoch=restore(model,optimizer,generator,state)
    best,best_epoch=state['best'],state['best_epoch']
    if not resume:
        metrics,_=evaluate(model,evaluation['valid'],loss_fn,device)
        old=history[-1]['valid']
        if abs(metrics['foreground_miou']-old['foreground_miou'])>1e-8 or abs(metrics['loss']-old['loss'])>1e-5:raise ValueError('Resumed model does not reproduce epoch-5 metrics')
        # Evaluation creates a DataLoader iterator and consumes CPU RNG. Restore again
        # so the first optimizer batch starts at the saved continuation state.
        start_epoch=restore(model,optimizer,generator,state)
        steps=[float(v['step']) for v in state['optimizer']['state'].values()]
        (out/'resume_verification.json').write_text(json.dumps({'resumed_from':str(parent/'last.pt'),'parent_epoch':5,'optimizer_states_verified':len(steps),'optimizer_step_min':min(steps),'optimizer_step_max':max(steps),'model_and_optimizer_tensors_exactly_restored':True,'sampler_and_cpu_rng_restored':True,'validation_recheck':metrics,'first_new_epoch':start_epoch,'stop_after_total_epoch':15},indent=2)+'\n')
        print('Resume verified: epoch 5 validation loss',metrics['loss'],'FG mIoU',metrics['foreground_miou'],'optimizer step',min(steps),flush=True)
    previous_elapsed=history[-1]['elapsed_seconds'];start=time.monotonic()
    for epoch in range(start_epoch,16):
        model.train()
        for layer in model.encoder.modules():
            if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
        total=0.;seen=0
        for batch,(x,y,_) in enumerate(training,1):
            x=x.to(device);y=y.to(device);optimizer.zero_grad(set_to_none=True);logits=model(x);loss=loss_fn(logits,y)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            loss.backward();optimizer.step();total+=float(loss.detach())*len(x);seen+=len(x)
            if batch%50==0:print(f'epoch {epoch}/15 batch {batch}/500 optimization loss {total/seen:.4f} continuation elapsed {time.monotonic()-start:.0f}s',flush=True)
        train_metrics,_=evaluate(model,evaluation['train'],loss_fn,device)
        valid_metrics,predictions=evaluate(model,evaluation['valid'],loss_fn,device,collect=range(8))
        h={'epoch':epoch,'optimization_train_loss':total/seen,'train':train_metrics,'valid':valid_metrics,'elapsed_seconds':round(previous_elapsed+time.monotonic()-start,1)};history.append(h)
        print(f'EPOCH {epoch}: train loss={train_metrics["loss"]:.4f} FG mIoU={train_metrics["foreground_miou"]:.4f}; valid loss={valid_metrics["loss"]:.4f} FG mIoU={valid_metrics["foreground_miou"]:.4f}',flush=True)
        if valid_metrics['foreground_miou']>best:
            best,best_epoch=valid_metrics['foreground_miou'],epoch
            torch.save({'model':{k:v.cpu() for k,v in model.state_dict().items()},'config':config,'epoch':epoch,'validation_metrics':valid_metrics},out/'best.pt')
            export_validation(datasets['valid'],predictions,out/'best_validation_predictions')
        if epoch==15:export_validation(datasets['valid'],predictions,out/'epoch15_validation_predictions')
        (out/'history.json').write_text(json.dumps(history,indent=2)+'\n');write_tables(out,history)
        torch.save({'model':{k:v.cpu() for k,v in model.state_dict().items()},'optimizer':optimizer.state_dict(),'epoch':epoch,'best':best,'best_epoch':best_epoch,'loader_generator_state':generator.get_state(),'rng_state':torch.get_rng_state()},out/'last.pt')
    if parent_snapshot(parent)!=json.loads((out/'parent_artifact_hashes.json').read_text()):raise ValueError('Original five-epoch artifacts changed')
    result={'epochs_completed':len(history),'new_epochs_trained':10,'last_epoch':15,'total_optimizer_steps':7500,'best_epoch':best_epoch,'best_validation_foreground_miou':best,'best_epoch_metrics':history[best_epoch-1],'epoch15_metrics':history[-1],'best_checkpoint_sha256':sha256(out/'best.pt'),'last_checkpoint_sha256':sha256(out/'last.pt'),'subsets_sha256':sha256(subset),'original_five_epoch_artifacts_unchanged':True,'stopped_at_authorized_scope':True}
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print('COMPLETE: stopped at total epoch 15. Best epoch',best_epoch,'validation FG mIoU',best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--resume',action='store_true');a=p.parse_args();run(a.parent,a.out,a.resume)
