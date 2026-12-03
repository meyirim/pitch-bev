"""Rebuild all train targets into a fresh versioned output; preserve old runs."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from pitchbev.data.prepare_preview import palette,sha256
from pitchbev.data.rasterize_reviewed import rasterize_reviewed


def run(batch,audit,out):
    batch,audit,out=map(Path,(batch,audit,out))
    if out.exists():raise ValueError('Choose a fresh output directory')
    if out.resolve().parent.name!='train':raise ValueError('Require outputs/train/<version>')
    records=[json.loads(line) for line in (batch/'samples.jsonl').read_text().splitlines()]
    bad=defaultdict(set)
    for g in json.loads((audit/'geometry_evidence.json').read_text()):bad[g['stem']].add(g['class'])
    out.mkdir(parents=True)
    for name in ['mask_ids','mask_colors','overlays']:(out/name).mkdir()
    colors=np.array(palette()+[(0,0,0)]*(255-27)+[(128,128,128)],dtype=np.uint8)
    def process(old):
        stem=old['stem'];image_path=Path(old['source_image']);annotation_path=Path(old['source_annotation'])
        for key,p in [('image',image_path),('annotation',annotation_path)]:
            if sha256(p)!=old['source_sha256'][key]:raise ValueError(f'Source changed: {p}')
        with Image.open(image_path) as im:photo=im.convert('RGB')
        target,report=rasterize_reviewed(json.loads(annotation_path.read_text()),photo.height,photo.width,bad.get(stem,()))
        record={**report,'stem':stem,'split':'train','source_image':str(image_path),'source_annotation':str(annotation_path),'source_sha256':old['source_sha256'],'width':photo.width,'height':photo.height,'outputs':{}}
        colored=Image.fromarray(colors[target]);overlay=photo.copy();overlay.paste(Image.blend(photo,colored,.75),mask=Image.fromarray(np.where(target>0,255,0).astype(np.uint8)))
        for sub,im in [('mask_ids',Image.fromarray(target)),('mask_colors',colored),('overlays',overlay)]:
            p=out/sub/(stem+'.png');im.save(p,compress_level=1)
            with Image.open(p) as saved:
                if sub=='mask_ids':assert saved.mode=='L' and np.array_equal(np.array(saved),target)
                assert saved.size==photo.size
            record['outputs'][sub]={'file':str(p.relative_to(out)),'sha256':sha256(p)}
        return record
    counts=Counter();excluded=Counter();actions=Counter();start=time.monotonic()
    with (out/'samples.jsonl').open('w') as stream,ThreadPoolExecutor(max_workers=4) as pool:
        for i,r in enumerate(pool.map(process,records),1):
            stream.write(json.dumps(r)+'\n')
            counts['samples']+=1;counts['partial_supervision']+=r['partial_supervision'];counts['no_supported_target']+=not r['usable_target'];counts['circle_review_samples']+=r['circle_review_required']
            for d in r['decisions']:
                actions[d['action']]+=1
                if d['action']=='exclude_label':excluded[d['reason']]+=1
            if i%500==0:stream.flush();print(i,dict(counts),round(time.monotonic()-start),flush=True)
    summary={'counts':dict(counts),'excluded_label_reasons':dict(excluded),'actions':dict(actions),'known_bad_circle_samples':len(bad),'known_bad_circle_classes':sum(map(len,bad.values())),'ignore_id':255,'policy':'geometric segment clipping before pixel conversion; exclude audited/new self-crossing classes; unsupported/degenerate labels excluded; all unspecified background ignored in partial-label samples','unsupported_names':sorted({d['class'] for r in map(json.loads,(out/'samples.jsonl').read_text().splitlines()) for d in r['decisions'] if d.get('reason')=='unsupported_class_no_semantic_assignment'}),'implementation_sha256':{name:sha256(Path(__file__).with_name(name)) for name in ['rasterize_reviewed.py','reprepare.py']},'base_inventory':str(batch/'source_inventory_before.json'),'training_started':False}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.batch,a.audit,a.out)
