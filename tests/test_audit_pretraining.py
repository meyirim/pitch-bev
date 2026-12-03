import json
from PIL import Image

from pitchbev.data.audit_pretraining import audit, crossing, clip_segment
from pitchbev.data.prepare_batch import prepare_batch


def test_geometry_evidence_avoids_shared_endpoints_and_clips_segments():
    assert crossing((0,0),(20,20),(0,20),(20,0)) == [10,10]
    assert crossing((0,0),(20,20),(20,20),(30,10)) is None
    assert clip_segment((-1,5),(10,5),10,10) == [(0,5),(10,5)]
    assert clip_segment((0,11),(10,11),10,10) is None


def test_audit_does_not_exclude_routine_circles_or_call_partial_samples_invalid(tmp_path):
    train,valid=tmp_path/'train',tmp_path/'valid'
    train.mkdir();valid.mkdir()
    Image.new('RGB',(100,100),'blue').save(valid/'v.jpg')
    for stem in ('a','b','c'):
        Image.new('RGB',(100,100),'green').save(train/(stem+'.jpg'))
    line=[{'x':.1,'y':.2},{'x':.9,'y':.8}]
    (train/'a.json').write_text(json.dumps({'Circle left':[{'x':.1,'y':.5},{'x':.5,'y':.1},{'x':.9,'y':.5}]}))
    (train/'b.json').write_text(json.dumps({'Middle line':line,'Side line top':[{'x':.1,'y':.1}]}))
    (train/'c.json').write_text(json.dumps({'Line unknown':line}))
    batch=tmp_path/'outputs/train/all';prepare_batch(train,valid,batch,workers=1)
    original=(batch/'mask_ids/a.png').read_bytes()
    out=tmp_path/'audit';audit(batch,out)
    s=json.loads((out/'audit_summary.json').read_text())
    assert s['sample_counts']=={'usable_candidate':1,'needs_preparation_repair':1,'no_supported_class_targets':1}
    assert s['routine_circle_flagged_usable_candidates']==1
    assert (batch/'mask_ids/a.png').read_bytes()==original
