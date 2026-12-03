"""Freeze train1000/valid200 IDs before fitting; prepare only selected validation masks."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import numpy as np
from PIL import Image
from pitchbev.data.prepare_preview import sha256,palette
from pitchbev.data.rasterize_reviewed import rasterize_reviewed
from pitchbev.data.rasterize import order_circle
from pitchbev.data.audit_pretraining import crossing


def rounded_circle_exclusions(annotation,width,height):
    """Apply the earlier audit's rounded-path screen as well as native V2 screening."""
    bad=[]
    for name,points in annotation.items():
        if not name.strip().startswith('Circle') or len(points)<2:continue
        pts=list(dict.fromkeys((max(0,min(width-1,round(p['x']*width))),max(0,min(height-1,round(p['y']*height)))) for p in points))
        pts,_=order_circle(pts)
        breaks={i for i,(a,b) in enumerate(zip(pts,pts[1:])) if ((a[0]==b[0] and a[0] in (0,width-1)) or (a[1]==b[1] and a[1] in (0,height-1))) and np.linalg.norm(np.array(a)-b)>1}
        if any(crossing(a,b,pts[j],pts[j+1]) for i,(a,b) in enumerate(zip(pts,pts[1:])) if i not in breaks for j in range(i+2,len(pts)-1) if j not in breaks):bad.append(name.strip())
    return bad


def prepare(train_data,validation,out,seed=42):
    train_data,validation,out=map(lambda p:Path(p).resolve(),(train_data,validation,out))
    if out.exists():raise ValueError('Fresh subset directory required')
    if validation.name!='valid' or not validation.is_dir():raise ValueError('Use official valid source')
    records=[json.loads(line) for line in (train_data/'samples.jsonl').read_text().splitlines()]
    if any(r['split']!='train' for r in records):raise ValueError('Training manifest contains another split')
    # Full-source exact leakage check, not numeric stem comparisons.
    validation_images=sorted(validation.glob('*.jpg'))
    vhash={p.name:sha256(p) for p in validation_images};vset=set(vhash.values())
    duplicate=[r['stem'] for r in records if r['source_sha256']['image'] in vset]
    if duplicate:raise ValueError(f'Exact split overlap: {duplicate}')
    out.mkdir(parents=True);(out/'valid_masks').mkdir();(out/'valid_overlays').mkdir()
    rng=random.Random(seed);rng.shuffle(records)
    selected_train=[];skipped=[];seen=set()
    for r in records:
        if len(selected_train)==1000:break
        if not r['usable_target']:
            skipped.append({'split':'train','stem':r['stem'],'reason':'no_supported_target'});continue
        digest=r['source_sha256']['image']
        if digest in seen:
            skipped.append({'split':'train','stem':r['stem'],'reason':'within_subset_exact_image_duplicate'});continue
        mask=train_data/r['outputs']['mask_ids']['file']
        small=np.array(Image.open(mask).resize((512,288),Image.Resampling.NEAREST))
        if not ((small>0)&(small<27)).any():
            skipped.append({'split':'train','stem':r['stem'],'reason':'no_foreground_after_resize'});continue
        if sha256(mask)!=r['outputs']['mask_ids']['sha256']:raise ValueError('Training mask changed')
        for key in ('image','annotation'):
            if sha256(Path(r['source_'+key]))!=r['source_sha256'][key]:raise ValueError('Training source changed')
        selected_train.append({'id':'train/'+r['stem'],'stem':r['stem'],'split':'train','source_image':r['source_image'],'source_annotation':r['source_annotation'],'source_sha256':r['source_sha256'],'mask_file':str(mask),'mask_sha256':sha256(mask),'partial_supervision':r['partial_supervision'],'circle_review_required':r['circle_review_required']});seen.add(digest)
    if len(selected_train)!=1000:raise ValueError('Insufficient eligible training images')
    candidates=validation_images.copy();random.Random(seed+1).shuffle(candidates);selected_valid=[];seen=set();colors=np.array(palette()+[(0,0,0)]*228+[(128,128,128)],dtype=np.uint8)
    for photo_path in candidates:
        if len(selected_valid)==200:break
        annotation_path=photo_path.with_suffix('.json')
        if not annotation_path.exists():
            skipped.append({'split':'valid','stem':photo_path.stem,'reason':'missing_annotation'});continue
        digest=vhash[photo_path.name]
        if digest in seen:
            skipped.append({'split':'valid','stem':photo_path.stem,'reason':'within_subset_exact_image_duplicate'});continue
        try:
            with Image.open(photo_path) as image:photo=image.convert('RGB')
            annotation=json.loads(annotation_path.read_text())
            excluded=rounded_circle_exclusions(annotation,photo.width,photo.height)
            mask,report=rasterize_reviewed(annotation,photo.height,photo.width,excluded)
            small=np.array(Image.fromarray(mask).resize((512,288),Image.Resampling.NEAREST))
            if not ((small>0)&(small<27)).any():
                skipped.append({'split':'valid','stem':photo_path.stem,'reason':'no_supported_target_after_resize','preparation':report});continue
        except (ValueError,TypeError,KeyError,OSError) as e:
            skipped.append({'split':'valid','stem':photo_path.stem,'reason':str(e)});continue
        mask_path=out/'valid_masks'/(photo_path.stem+'.png');Image.fromarray(mask).save(mask_path)
        overlay=photo.copy();overlay.paste(Image.blend(photo,Image.fromarray(colors[mask]),.75),mask=Image.fromarray(np.where(mask>0,255,0).astype('uint8')));overlay.save(out/'valid_overlays'/(photo_path.stem+'.jpg'),quality=92)
        selected_valid.append({'id':'valid/'+photo_path.stem,'stem':photo_path.stem,'split':'valid','source_image':str(photo_path),'source_annotation':str(annotation_path),'source_sha256':{'image':digest,'annotation':sha256(annotation_path)},'mask_file':str(mask_path),'mask_sha256':sha256(mask_path),'partial_supervision':report['partial_supervision'],'circle_review_required':report['circle_review_required'],'preparation':report,'rounded_circle_exclusions':excluded});seen.add(digest)
    if len(selected_valid)!=200:raise ValueError('Insufficient eligible validation examples')
    result={'seed_train':seed,'seed_valid':seed+1,'selection':'seeded shuffled source list; choose first eligible unique-image examples; no model scores used','train':selected_train,'valid':selected_valid,'skipped_candidates':skipped,'exact_cross_split_duplicates':duplicate,'full_train_source_count':len(records),'full_valid_source_count':len(validation_images),'source_paths_separate':True,'rasterizer_sha256':sha256(Path(__file__).with_name('rasterize_reviewed.py')),'subset_preparation_sha256':sha256(Path(__file__)),'image_size':[288,512],'augmentation':None}
    (out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    for split in ('train','valid'):(out/(split+'_ids.txt')).write_text('\n'.join(r['id'] for r in result[split])+'\n')
    print({split:{'count':len(result[split]),'partial':sum(r['partial_supervision'] for r in result[split]),'circles':sum(r['circle_review_required'] for r in result[split])} for split in ('train','valid')},flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train-data',type=Path,required=True);p.add_argument('--validation',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();prepare(a.train_data,a.validation,a.out)
