"""Read-only mask audit. Produces recommendations, never changes targets."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from pitchbev.classes import CLASS_TO_ID
from pitchbev.data.prepare_preview import sha256
from pitchbev.data.rasterize import rasterize_with_report


def crossing(a,b,c,d):
    ax,ay=a;bx,by=b;cx,cy=c;dx,dy=d
    ux,uy=bx-ax,by-ay;vx,vy=dx-cx,dy-cy
    determinant=ux*vy-uy*vx
    if not determinant:
        return None
    t=((cx-ax)*vy-(cy-ay)*vx)/determinant
    s=((cx-ax)*uy-(cy-ay)*ux)/determinant
    # Exclude tiny duplicate-point jitter and shared endpoints.
    if 0<t<1 and 0<s<1 and min(t,1-t)*math.hypot(ux,uy)>3 and min(s,1-s)*math.hypot(vx,vy)>3:
        return [ax+t*ux,ay+t*uy]
    return None


def clip_segment(a,b,width,height):
    dx,dy=b[0]-a[0],b[1]-a[1]
    lo,hi=0.,1.
    for p,q in [(-dx,a[0]),(dx,width-a[0]),(-dy,a[1]),(dy,height-a[1])]:
        if p==0:
            if q<0:return None
        elif p<0:lo=max(lo,q/p)
        else:hi=min(hi,q/p)
    if lo>hi:return None
    return [(a[0]+lo*dx,a[1]+lo*dy),(a[0]+hi*dx,a[1]+hi*dy)]


def write_csv(path, rows, fields):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def audit(batch,out):
    batch,out=Path(batch),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    records=[json.loads(line) for line in (batch/'samples.jsonl').read_text().splitlines()]
    rows=[];elements=[];geometry=[];oob=[];clipping=[];first_errors=Counter();rejected_reasons=Counter()
    for r in records:
        reasons=[]; known=[]
        for c in r.get('circles',[]):
            points=c['ordered_pixels'];breaks=c['boundary_break_after_indices']
            for i,(a,b) in enumerate(zip(points,points[1:])):
                if i in breaks:continue
                for j in range(i+2,len(points)-1):
                    if j in breaks:continue
                    hit=crossing(a,b,points[j],points[j+1])
                    if hit:
                        evidence={'stem':r['stem'],'class':c['class'],'edge_indices':[i,j],'intersection':hit,'endpoints':[a,b,points[j],points[j+1]]}
                        geometry.append(evidence);known.append('circle_self_intersection')
            if c['method']!='mst_open_path':reasons.append(c['method'])
            if breaks:reasons.append('boundary_split')
        if r['status']=='processed' and r.get('clipped_annotation_points'):
            annotation=json.loads(Path(r['source_annotation']).read_text())
            width,height=r['width'],r['height']
            for name,points in annotation.items():
                if name.startswith('Circle') or len(points)!=2 or all(0<=p['x']<=1 and 0<=p['y']<=1 for p in points):continue
                raw=[(p['x']*width,p['y']*height) for p in points]
                clipped=clip_segment(*raw,width,height)
                snapped=[(min(width,max(0,x)),min(height,max(0,y))) for x,y in raw]
                distance=max(math.dist(a,b) for a,b in zip(clipped,snapped)) if clipped else None
                sensitivity=clipped is None or distance>4
                clipping.append({'stem':r['stem'],'class':name,'raw_points':points,
                                 'displacement_pixels':distance,'entire_segment_outside':clipped is None,
                                 'sensitive':sensitivity})
                if sensitivity:reasons.append('endpoint_clamping_sensitive')
        valid_count=invalid_count=0
        if r['status']!='processed':
            first_errors[r.get('error',r['status'])]+=1
            annotation=json.loads(Path(r['source_annotation']).read_text())
            categories=set()
            for name,points in annotation.items():
                clean=name.strip(); issues=[]
                if clean not in CLASS_TO_ID:issues.append('unmapped_class')
                if len(points)<2:issues.append('single_point' if points else 'empty_points')
                if len(points)>=2:
                    pixels={(max(0,min(r['width']-1,round(p['x']*r['width']))),max(0,min(r['height']-1,round(p['y']*r['height'])))) for p in points}
                    if len(pixels)<2:issues.append('duplicate_or_collapsed_points')
                if any(not v['within_reviewed_tolerance'] and v['class']==name for v in r['out_of_bounds_coordinates']):issues.append('beyond_boundary_tolerance')
                try:
                    rasterize_with_report({name:points},r['height'],r['width'])
                    valid_count+=1
                except (ValueError,TypeError,KeyError) as e:
                    invalid_count+=1
                    elements.append({'stem':r['stem'],'class':name,'point_count':len(points),'issues':';'.join(issues),'error':str(e),'raw_points':json.dumps(points)})
                categories.update(issues)
            rejected_reasons.update(categories)
            reasons.extend(sorted(categories))
        for v in r['out_of_bounds_coordinates']:
            dim=r['width'] if v['axis']=='x' else r['height'];value=v['value']
            excess=max(-value,value-1)*dim if isinstance(value,(int,float)) else None
            oob.append({'stem':r['stem'],'status':r['status'],**v,'excess_pixels':excess})
        if r['status']!='processed':
            category='needs_preparation_repair' if valid_count else 'no_supported_class_targets'
        elif known:
            category='known_mask_geometry_problem'
        elif reasons:
            category='uncertain_prepared'
        else:
            category='usable_candidate'
        rows.append({'stem':r['stem'],'assessment':category,'preparation_status':r['status'],
                     'reasons':';'.join(sorted(set(reasons+known))),
                     'routine_circle_flag':r['circle_review_required'],
                     'clipped_points':len(r.get('clipped_annotation_points',[])),
                     'valid_elements_in_rejected_sample':valid_count if r['status']!='processed' else '',
                     'invalid_elements_in_rejected_sample':invalid_count if r['status']!='processed' else '',
                     'mask':r['outputs'].get('mask_ids',{}).get('file','')})
    write_csv(out/'sample_assessments.csv',rows,list(rows[0]))
    write_csv(out/'rejected_elements.csv',elements,['stem','class','point_count','issues','error','raw_points'])
    write_csv(out/'coordinate_audit.csv',oob,['stem','status','class','point_index','axis','value','within_reviewed_tolerance','excess_pixels'])
    (out/'geometry_evidence.json').write_text(json.dumps(geometry,indent=2)+'\n')
    for category in {r['assessment'] for r in rows}:
        (out/(category+'.txt')).write_text('\n'.join(r['stem'] for r in rows if r['assessment']==category)+'\n')
    excess=[v['excess_pixels'] for v in oob if v['excess_pixels'] is not None]
    histogram={label:sum(lo<v<=hi for v in excess) for label,lo,hi in [('<=0.01px',0,.01),('0.01-1px',.01,1),('1-2px',1,2),('2-5px',2,5),('5-10px',5,10),('>10px',10,float('inf'))]}
    (out/'clipping_comparison.json').write_text(json.dumps({'scope':'Processed two-point straight annotations with recorded OOB values; continuous clipping vs componentwise snapping. >4px displacement or wholly outside => uncertain, not automatic exclusion.', 'segments':clipping},indent=2)+'\n')
    summary={'sample_counts':dict(Counter(r['assessment'] for r in rows)),
             'first_failure_messages':dict(first_errors),'overlapping_rejected_issue_samples':dict(rejected_reasons),
             'invalid_elements':len(elements),
             'clipping_sensitive_samples':sorted({v['stem'] for v in clipping if v['sensitive']}),
             'clipping_segments_compared':len(clipping),'coordinate_excess_histogram':histogram,
             'largest_coordinate_excursions':sorted(oob,key=lambda x:x['excess_pixels'] or 0,reverse=True)[:12],
             'known_self_intersections':len(geometry),'self_intersection_samples':sorted({g['stem'] for g in geometry}),
             'routine_circle_flagged_usable_candidates':sum(r['assessment']=='usable_candidate' and r['routine_circle_flag'] for r in rows),
             'clipped_usable_candidates':sum(r['assessment']=='usable_candidate' and r['clipped_points']>0 for r in rows),
             'limits':'Usable candidate = no detected structural ordering defect; NOT exhaustive visual certification. All routine circle flags preserved. A self-crossing proves invalid circle path topology, not invalid source image. Rejected samples assessed per element; no masks repaired or discarded.',
             'inputs_sha256':{'samples.jsonl':sha256(batch/'samples.jsonl'),'rasterize.py':sha256(Path(__file__).with_name('rasterize.py'))},
             'audit_implementation_sha256':sha256(Path(__file__))}
    (out/'audit_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['first_failure_messages','largest_coordinate_excursions']},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args();audit(a.batch,a.out)
