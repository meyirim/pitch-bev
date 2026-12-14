"""Version 2 targets: geometric clipping and explicit partial-label supervision.

Historical rasterize.py remains unchanged to reproduce previous artifacts.
"""
import math
from pitchbev.data.portable_raster import draw_e1_line
import numpy as np
from PIL import Image, ImageDraw
from pitchbev.classes import CLASS_TO_ID
from pitchbev.data.annotation_geometry import clip_segment, crossing
from pitchbev.data.rasterize import order_circle

IGNORE_ID = 255


def rasterize_reviewed(annotation, height, width, excluded_circles=(), line_width=4):
    if not isinstance(annotation, dict):
        raise ValueError('Annotation must be a mapping')
    if not annotation:
        raise ValueError('Empty annotation has no verified background supervision')
    mask=Image.new('L',(width,height),0)
    report={'decisions':[], 'circle_review_required':False,'review_required':False,
            'excluded_classes':[], 'partial_supervision':False}
    cleaned={}
    for raw,points in annotation.items():
        name=raw.strip()
        if name in cleaned:raise ValueError('Duplicate class after whitespace normalization')
        cleaned[name]=points
        if raw!=name:report['decisions'].append({'class':name,'action':'normalize_whitespace','original':raw})
    for name in sorted(cleaned,key=lambda k:CLASS_TO_ID.get(k,999)):
        points=cleaned[name];reason=None
        if name.startswith('Circle'):report['circle_review_required']=True
        if name not in CLASS_TO_ID or name=='Background':reason='unsupported_class_no_semantic_assignment'
        elif not isinstance(points,list) or len(points)<2:reason='insufficient_points'
        elif any(not isinstance(p,dict) or any(isinstance(p.get(c),bool) or not isinstance(p.get(c),(int,float)) or not math.isfinite(p[c]) for c in ('x','y')) for p in points):reason='invalid_coordinates'
        if reason:
            report['excluded_classes'].append(name);report['decisions'].append({'class':name,'action':'exclude_label','reason':reason,'raw_points':points});continue
        # Keep float coordinates, including off-screen points, until after clipping.
        coords=list(dict.fromkeys((p['x']*width,p['y']*height) for p in points))
        if len(coords)<2:
            reason='duplicate_endpoints'
        is_circle=name.startswith('Circle')
        if is_circle:
            report['circle_review_required']=True
            # Ordering is on original pixel-space points, not clipped endpoints.
            coords,method=order_circle(coords)
            if name in excluded_circles:reason='audited_self_crossing_class'
            # Independently detect other crossing paths; never silently accept them.
            if not reason and any(crossing(a,b,coords[j],coords[j+1]) for i,(a,b) in enumerate(zip(coords,coords[1:])) for j in range(i+2,len(coords)-1)):
                reason='self_crossing_class_detected_v2'
            report['decisions'].append({'class':name,'action':'circle_order','method':method,'routine_review_flag':True})
        if reason:
            report['excluded_classes'].append(name);report['decisions'].append({'class':name,'action':'exclude_label','reason':reason,'raw_points':points});continue
        layer=Image.new('L',mask.size,0);draw=ImageDraw.Draw(layer);segments=[]
        for a,b in zip(coords,coords[1:]):
            # Conservative circle split for two endpoints at the same clipping boundary.
            if is_circle and (((a[0]<=0 and b[0]<=0) or (a[0]>=width and b[0]>=width) or (a[1]<=0 and b[1]<=0) or (a[1]>=height and b[1]>=height)) and math.dist(a,b)>1):
                report['decisions'].append({'class':name,'action':'circle_border_split','raw_segment':[a,b]});continue
            clipped=clip_segment(a,b,width,height)
            if clipped is None:
                report['decisions'].append({'class':name,'action':'omit_offscreen_segment','raw_segment':[a,b]});continue
            if math.dist(*clipped)<.5:continue
            pixels=[(min(width-1,max(0,round(x))),min(height-1,max(0,round(y)))) for x,y in clipped]
            draw_e1_line(layer,pixels,width=line_width,fill=255)
            radius=(line_width-1)/2
            for x,y in pixels:draw.ellipse((math.ceil(x-radius),math.ceil(y-radius),math.floor(x+radius),math.floor(y+radius)),fill=255)
            segments.append({'raw':[a,b],'clipped':clipped,'pixels':pixels})
        if not segments:
            report['excluded_classes'].append(name);report['decisions'].append({'class':name,'action':'exclude_label','reason':'no_visible_segment','raw_points':points});continue
        mask.paste(CLASS_TO_ID[name],(0,0,width,height),layer)
        changed=[s for s in segments if s['raw']!=s['clipped']]
        if changed:report['decisions'].append({'class':name,'action':'geometric_clip','segments':changed})
    target=np.array(mask,dtype=np.uint8)
    # Unknown extent of excluded labels: do NOT assert all other pixels are background.
    if report['excluded_classes']:
        target[target==0]=IGNORE_ID
        report['partial_supervision']=True
        report['decisions'].append({'action':'ignore_remaining_background','ignore_id':IGNORE_ID,'reason':'excluded marking extent unknown; preserve supported positive labels only'})
    report['review_required']=report['circle_review_required'] or bool(report['excluded_classes']) or any(d['action'] in {'geometric_clip','omit_offscreen_segment','circle_border_split'} for d in report['decisions'])
    report['supervised_pixels']=int((target!=IGNORE_ID).sum())
    report['usable_target']=bool(((target>0)&(target<27)).any())
    return target,report
