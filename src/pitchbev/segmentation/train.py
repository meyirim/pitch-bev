"""Fixed five-epoch train1000/valid200 experiment; no scope expansion."""
import argparse
import csv
import json
from pathlib import Path
import platform
import random
import time
import numpy as np
import torch
from PIL import Image,ImageDraw
from torch.utils.data import Dataset,DataLoader
from pitchbev.data.prepare_preview import sha256,palette
from pitchbev.segmentation.models import build_model,WEIGHTS_URL
from pitchbev.segmentation.losses import build_loss
from pitchbev.segmentation.experiment_metrics import SegmentationMetrics


class FixedDataset(Dataset):
    """Keep uint8 images/masks in CPU memory; normalize only the current mini-batch."""
    def __init__(self,records):
        self.records=records;self.photos=[];self.targets=[]
        for r in records:
            p=Path(r['mask_file'])
            if sha256(p)!=r['mask_sha256']:raise ValueError(f'Mask changed: {r["id"]}')
            with Image.open(r['source_image']) as im:self.photos.append(np.array(im.convert('RGB').resize((512,288),Image.Resampling.BILINEAR)))
            with Image.open(p) as im:self.targets.append(np.array(im.resize((512,288),Image.Resampling.NEAREST)))
        self.support=np.bincount(np.concatenate([t[t!=255].ravel() for t in self.targets]),minlength=27)
    def __len__(self):return len(self.records)
    def __getitem__(self,index):
        x=torch.from_numpy(self.photos[index].copy()).permute(2,0,1).float()/255
        mean=torch.tensor([.485,.456,.406])[:,None,None];std=torch.tensor([.229,.224,.225])[:,None,None]
        return ((x-mean)/std).contiguous(),torch.from_numpy(self.targets[index].astype(np.int64)),index


def evaluate(model,loader,loss_fn,device,collect=()):
    model.eval();metric=SegmentationMetrics();total=0.;n=0;predictions={}
    with torch.no_grad():
        for x,y,indices in loader:
            x=x.to(device);y=y.to(device);logits=model(x);loss=loss_fn(logits,y)
            if not torch.isfinite(loss):raise ValueError('Nonfinite evaluation loss')
            total+=float(loss)*len(x);n+=len(x)
            p=logits.argmax(1).cpu().numpy();metric.update(p,y.cpu().numpy())
            for i,index in enumerate(indices.tolist()):
                if index in collect:predictions[index]=p[i].astype(np.uint8)
    return {'loss':total/n,**metric.result()},predictions


def export_validation(dataset,predictions,out):
    out.mkdir(exist_ok=True);colors=np.array(palette()+[(0,0,0)]*228+[(128,128,128)],dtype=np.uint8)
    sheet=Image.new('RGB',(1536,318*len(predictions)),'white');draw=ImageDraw.Draw(sheet)
    info=[]
    for row,(index,pred) in enumerate(sorted(predictions.items())):
        r=dataset.records[index];photo=Image.fromarray(dataset.photos[index]);target=dataset.targets[index]
        panels=[photo]
        for mask in (target,pred):
            color=Image.fromarray(colors[mask]);overlay=photo.copy();overlay.paste(Image.blend(photo,color,.8),mask=Image.fromarray(np.where(mask>0,255,0).astype(np.uint8)));panels.append(overlay)
        Image.fromarray(pred).save(out/(r['stem']+'_prediction_ids.png'));panels[-1].save(out/(r['stem']+'_prediction_overlay.png'))
        for col,(label,im) in enumerate(zip(['Photo','Target (gray = ignored)','Prediction'],panels)):
            draw.text((col*512+5,row*318+5),r['id']+' '+label+' | VALIDATION',fill='black');sheet.paste(im,(col*512,row*318+25))
        info.append({'id':r['id'],'partial_supervision':r['partial_supervision'],'selection':'fixed first 8 validation subset entries, chosen before model fitting'})
    sheet.save(out/'contact_sheet.jpg',quality=95);(out/'overlay_ids.json').write_text(json.dumps(info,indent=2)+'\n')


def train(config):
    if config.get('epochs',5)!=5:raise ValueError('Authorized experiment is exactly five epochs')
    torch.manual_seed(42);random.seed(42);np.random.seed(42);torch.set_num_threads(4)
    subset=Path(config['subsets']);manifest=json.loads(subset.read_text());out=Path(config['output_dir'])
    if len(manifest['train'])!=1000 or len(manifest['valid'])!=200:raise ValueError('Expected fixed 1000/200 subsets')
    if any(r['split']!=s for s in ('train','valid') for r in manifest[s]):raise ValueError('Split mixing')
    if {r['source_sha256']['image'] for r in manifest['train']} & {r['source_sha256']['image'] for r in manifest['valid']}:raise ValueError('Cross-split image duplicate')
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    if out.exists() and not config.get('resume'):raise ValueError('Fresh output required; --resume only resumes this exact five-epoch run')
    out.mkdir(parents=True,exist_ok=True)
    print('Loading fixed uint8 datasets on CPU; device',device,flush=True)
    datasets={s:FixedDataset(manifest[s]) for s in ('train','valid')}
    generator=torch.Generator().manual_seed(42)
    training=DataLoader(datasets['train'],batch_size=2,shuffle=True,num_workers=0,generator=generator)
    evaluation={s:DataLoader(datasets[s],batch_size=2,shuffle=False,num_workers=0) for s in datasets}
    counts=datasets['train'].support
    weights=torch.tensor(np.minimum(30,np.sqrt(counts.max()/np.maximum(counts,1))),dtype=torch.float32);weights[counts==0]=1
    loss_fn=build_loss(weights=weights).to(device)
    model=build_model(encoder_weights=None if config.get('resume') else 'imagenet').to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=0)
    run_config={'epochs':5,'train_count':1000,'valid_count':200,'subsets':str(subset.resolve()),'subsets_sha256':sha256(subset),'seed':42,'device':str(device),'platform':platform.platform(),'torch':str(torch.__version__),'image_size':[288,512],'batch_size':2,'lr':.0003,'optimizer':'AdamW, weight_decay=0','augmentation':None,'encoder':'resnet18','weights_url':WEIGHTS_URL,'initialization':'fresh ImageNet encoder and randomly initialized decoder; NOT eight-image checkpoint','encoder_bn':'running stats frozen; affine parameters trained','class_weights_training_only':weights.tolist(),'loss':'weighted CE + foreground soft Dice, ignore_index=255','loss_aggregation':'sample-weighted mean of fixed two-image batch losses; train/valid evaluation use same criterion in eval mode','primary_foreground_miou':'macro IoU on corpus confusion matrix for foreground classes with >0 target support; excludes background and ignored targets','absent_class_policy':'GT-absent classes omitted from primary mean; any false positives still listed in per-class prediction support; union-present mean also recorded','best_checkpoint_criterion':'maximum validation primary foreground mIoU; earliest epoch wins ties','overlay_selection':'first 8 fixed validation manifest entries, not selected by prediction quality','implementation_sha256':{name:sha256(Path(__file__).with_name(name)) for name in ['train.py','models.py','losses.py','experiment_metrics.py']}}
    start_epoch=1;best=-1.;best_epoch=None;history=[]
    if config.get('resume'):
        old=json.loads((out/'config.json').read_text())
        if old!=run_config:raise ValueError('Run configuration changed; refusing resume')
        state=torch.load(out/'last.pt',map_location='cpu',weights_only=True);model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);start_epoch=state['epoch']+1;best=state['best'];best_epoch=state['best_epoch'];history=json.loads((out/'history.json').read_text());generator.set_state(state['loader_generator_state']);torch.set_rng_state(state['rng_state'])
    else:
        (out/'config.json').write_text(json.dumps(run_config,indent=2)+'\n')
        support={s:datasets[s].support.tolist() for s in datasets};(out/'initial_class_pixel_support.json').write_text(json.dumps(support,indent=2)+'\n')
    start=time.monotonic()
    for epoch in range(start_epoch,6):
        model.train()
        for layer in model.encoder.modules():
            if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
        running=0.;seen=0
        for batch,(x,y,_) in enumerate(training,1):
            x=x.to(device);y=y.to(device);optimizer.zero_grad(set_to_none=True);logits=model(x);loss=loss_fn(logits,y)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            loss.backward();optimizer.step();running+=float(loss.detach())*len(x);seen+=len(x)
            if batch%50==0:print(f'epoch {epoch}/5 batch {batch}/500 optimization loss {running/seen:.4f} elapsed {time.monotonic()-start:.0f}s',flush=True)
        train_metrics,_=evaluate(model,evaluation['train'],loss_fn,device)
        valid_metrics,predictions=evaluate(model,evaluation['valid'],loss_fn,device,collect=range(8))
        result={'epoch':epoch,'optimization_train_loss':running/seen,'train':train_metrics,'valid':valid_metrics,'elapsed_seconds':round(time.monotonic()-start,1)};history.append(result)
        print(f'EPOCH {epoch}: train loss={train_metrics["loss"]:.4f} FG mIoU={train_metrics["foreground_miou"]:.4f}; valid loss={valid_metrics["loss"]:.4f} FG mIoU={valid_metrics["foreground_miou"]:.4f}',flush=True)
        if valid_metrics['foreground_miou']>best:
            best=valid_metrics['foreground_miou'];best_epoch=epoch
            torch.save({'model':{k:v.cpu() for k,v in model.state_dict().items()},'config':run_config,'epoch':epoch,'validation_metrics':valid_metrics},out/'best.pt')
            export_validation(datasets['valid'],predictions,out/'best_validation_predictions')
        (out/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        torch.save({'model':{k:v.cpu() for k,v in model.state_dict().items()},'optimizer':optimizer.state_dict(),'epoch':epoch,'best':best,'best_epoch':best_epoch,'loader_generator_state':generator.get_state(),'rng_state':torch.get_rng_state()},out/'last.pt')
        with (out/'epoch_metrics.csv').open('w',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(['epoch','optimization_train_loss','train_loss','valid_loss','train_foreground_miou','valid_foreground_miou'])
            for h in history:writer.writerow([h['epoch'],h['optimization_train_loss'],h['train']['loss'],h['valid']['loss'],h['train']['foreground_miou'],h['valid']['foreground_miou']])
        with (out/'per_class_iou.csv').open('w',newline='') as stream:
            fields=['epoch','split']+list(history[0]['train']['per_class'][0]);writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            for h in history:
                for s in ('train','valid'):
                    for c in h[s]['per_class']:writer.writerow({'epoch':h['epoch'],'split':s,**c})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,4));epochs=[h['epoch'] for h in history]
    for s in ('train','valid'):
        ax[0].plot(epochs,[h[s]['loss'] for h in history],marker='o',label=s);ax[1].plot(epochs,[h[s]['foreground_miou'] for h in history],marker='o',label=s)
    ax[0].set(xlabel='Epoch',ylabel='Weighted CE + Dice',title='Fixed-subset evaluation loss');ax[1].set(xlabel='Epoch',ylabel='Foreground mIoU',ylim=(0,1),title='GT-supported foreground classes')
    for a in ax:a.legend();a.set_xticks(epochs)
    fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=150);plt.close(fig)
    summary={'epochs_completed':len(history),'train_samples':1000,'validation_samples':200,'best_epoch':best_epoch,'best_validation_foreground_miou':best,'best_epoch_metrics':history[best_epoch-1],'best_checkpoint_sha256':sha256(out/'best.pt'),'subsets_sha256':sha256(subset),'stopped_at_authorized_scope':True}
    (out/'result.json').write_text(json.dumps(summary,indent=2)+'\n');print('COMPLETE: 5 epochs. Best validation epoch',best_epoch,'FG mIoU',best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--subsets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--resume',action='store_true');a=p.parse_args();train({'subsets':str(a.subsets),'output_dir':str(a.out),'epochs':5,'resume':a.resume})
