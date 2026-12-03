"""Eight-image TRAIN-only overfit sanity check; never a validation evaluation."""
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
from pitchbev.classes import CLASS_NAMES
from pitchbev.data.prepare_preview import palette,sha256
from pitchbev.segmentation.models import build_model,WEIGHTS_URL
from pitchbev.segmentation.losses import build_loss

STEMS=['00000','00001','00002','00004','00007','00008','00009','00010']


def run(data,out,max_steps=1200):
    torch.manual_seed(42);random.seed(42);np.random.seed(42);torch.set_num_threads(4)
    data,out=Path(data),Path(out)
    if out.exists():raise ValueError('Fresh output required')
    records={r['stem']:r for r in map(json.loads,(data/'samples.jsonl').read_text().splitlines())}
    imgs=[];targets=[];manifest=[]
    for stem in STEMS:
        r=records[stem]
        if r['split']!='train' or r['partial_supervision'] or not r['usable_target']:raise ValueError(f'Unclean or non-training sample: {stem}')
        photo=Image.open(r['source_image']).convert('RGB').resize((512,288),Image.Resampling.BILINEAR)
        mask=Image.open(data/r['outputs']['mask_ids']['file']).resize((512,288),Image.Resampling.NEAREST)
        imgs.append(np.array(photo));targets.append(np.array(mask).astype(np.int64))
        manifest.append({'stem':stem,'source_image':r['source_image'],'source_annotation':r['source_annotation'],'mask_file':str(data/r['outputs']['mask_ids']['file']),'mask_sha256':sha256(data/r['outputs']['mask_ids']['file']),'source_sha256':r['source_sha256'],'routine_circle_flag_retained':r['circle_review_required'],'selection_reason':'visually reviewed training-only preview; no excluded labels; simple arc geometry'})
    out.mkdir(parents=True)
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    images=np.stack(imgs);truth=np.stack(targets)
    x=torch.from_numpy(images.copy()).permute(0,3,1,2).float()/255
    mean=torch.tensor([.485,.456,.406])[None,:,None,None];std=torch.tensor([.229,.224,.225])[None,:,None,None]
    x=((x-mean)/std).contiguous().to(device);y=torch.from_numpy(truth).to(device)
    counts=np.bincount(truth[truth!=255].ravel(),minlength=27)
    weights=torch.tensor(np.minimum(30,np.sqrt(counts.max()/np.maximum(counts,1))),dtype=torch.float32);weights[counts==0]=1
    loss_fn=build_loss(weights=weights).to(device);model=build_model().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=0)
    config={'purpose':'8-image training overfit only; no validation or generalization claim','stems':STEMS,'seed':42,'device':str(device),'platform':platform.platform(),'torch':torch.__version__,'image_size':[288,512],'batch_size':2,'max_steps':max_steps,'lr':1e-3,'pretrained_encoder':'ResNet18 ImageNet1K_V1','weights_url':WEIGHTS_URL,'decoder':'U-Net skip connections, bilinear upsampling, random initialization','classes':dict(enumerate(CLASS_NAMES)),'class_pixel_counts':counts.tolist(),'class_weights':weights.tolist(),'loss':'weighted CE + foreground soft Dice; ignore=255','augmentation':None,'trainable_encoder':True,'success_threshold':'same-eight-image foreground mIoU >= 0.90, minimum per-image foreground mIoU >= 0.80','implementation_sha256':{n:sha256(Path(__file__).with_name(n)) for n in ['models.py','losses.py','overfit.py']},'subset':manifest}
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    history=[];best=-1;start=time.monotonic()
    def evaluate():
        model.eval();preds=[];loss=0
        with torch.no_grad():
            for i in range(0,len(x),2):
                logits=model(x[i:i+2]);loss+=float(loss_fn(logits,y[i:i+2]))*2;preds.extend(logits.argmax(1).cpu().numpy())
        pred=np.stack(preds);valid=truth!=255
        conf=np.bincount((truth[valid]*27+pred[valid]).ravel(),minlength=27**2).reshape(27,27)
        union=conf.sum(0)+conf.sum(1)-np.diag(conf);ious=np.divide(np.diag(conf),union,out=np.full(27,np.nan),where=union>0)
        miou=float(np.nanmean(ious[1:]));per=[]
        for a,b in zip(pred,truth):
            ids=np.unique(b);ids=ids[(ids>0)&(ids<27)]
            per.append(float(np.mean([((a==c)&(b==c)).sum()/max(1,((a==c)|(b==c)).sum()) for c in ids])))
        return {'loss':loss/len(x),'foreground_miou':miou,'min_image_foreground_miou':min(per),'per_image_foreground_miou':per,'per_class_iou':[None if np.isnan(v) else float(v) for v in ious]},pred
    def export(pred,suffix):
        colors=np.array(palette(),dtype=np.uint8)
        sheet=Image.new('RGB',(512*3,8*318),'white');draw=ImageDraw.Draw(sheet)
        for i,(stem,photo,t,p) in enumerate(zip(STEMS,images,truth,pred)):
            Image.fromarray(p.astype('uint8')).save(out/f'{stem}_{suffix}_prediction_ids.png')
            original=Image.fromarray(photo);tcolor=Image.fromarray(colors[np.where(t==255,0,t)]);pcolor=Image.fromarray(colors[p])
            overlays=[]
            for mask,color in [(t,tcolor),(p,pcolor)]:
                overlay=original.copy();overlay.paste(Image.blend(original,color,.8),mask=Image.fromarray(np.where(mask>0,255,0).astype('uint8')));overlays.append(overlay)
            overlays[-1].save(out/f'{stem}_{suffix}_prediction_overlay.png')
            for j,(label,im) in enumerate(zip(['Photo','Target overlay','Prediction overlay'],[original]+overlays)):
                draw.text((j*512+5,i*318+5),stem+' '+label+' | TRAIN sanity check',fill='black');sheet.paste(im,(j*512,i*318+25))
        sheet.save(out/f'{suffix}_contact_sheet.jpg',quality=95)
    initial,pred=evaluate();export(pred,'initial');history.append({'step':0,**initial,'seconds':0})
    print('Initial',initial,flush=True)
    order=torch.randperm(8).tolist();cursor=0
    for step in range(1,max_steps+1):
        model.train()
        # Freeze encoder BN running stats on the tiny batch; all weights still learn.
        for layer in model.encoder.modules():
            if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
        if cursor>=8:order=torch.randperm(8).tolist();cursor=0
        ix=order[cursor:cursor+2];cursor+=2
        optimizer.zero_grad(set_to_none=True);logits=model(x[ix]);loss=loss_fn(logits,y[ix]);loss.backward();optimizer.step()
        if step%25==0 or step==max_steps:
            metrics,pred=evaluate();row={'step':step,**metrics,'seconds':round(time.monotonic()-start,1)};history.append(row)
            (out/'history.json').write_text(json.dumps(history,indent=2)+'\n')
            print('Step',step,'loss',round(metrics['loss'],4),'FG IoU',round(metrics['foreground_miou'],4),'min image',round(metrics['min_image_foreground_miou'],4),'seconds',row['seconds'],flush=True)
            if metrics['foreground_miou']>best:
                best=metrics['foreground_miou'];torch.save({'model':{k:v.cpu() for k,v in model.state_dict().items()},'config':config,'metrics':metrics,'step':step},out/'best.pt')
            if metrics['foreground_miou']>=.90 and metrics['min_image_foreground_miou']>=.80:break
    state=torch.load(out/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model']);final,pred=evaluate();export(pred,'final')
    passed=final['foreground_miou']>=.90 and final['min_image_foreground_miou']>=.80
    result={'passed':passed,'initial':initial,'final':final,'best_step':state['step'],'completed_step':step,'elapsed_seconds':round(time.monotonic()-start,1),'claim':'Memorization of eight training images only. No official validation/test evaluated.','checkpoint_sha256':sha256(out/'best.pt')}
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,4));ax[0].plot([r['step'] for r in history],[r['loss'] for r in history]);ax[0].set(xlabel='Optimizer steps',ylabel='Weighted CE + Dice',title='Same-eight-image loss')
    ax[1].plot([r['step'] for r in history],[r['foreground_miou'] for r in history]);ax[1].set(xlabel='Optimizer steps',ylabel='Foreground mIoU',ylim=(0,1),title='Training memorization only');fig.tight_layout();fig.savefig(out/'loss_curve.png',dpi=150);plt.close(fig)
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--max-steps',type=int,default=1200);a=p.parse_args();run(a.data,a.out,a.max_steps)
