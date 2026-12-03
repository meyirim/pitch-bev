import numpy as np
import torch
from pitchbev.data.rasterize_reviewed import rasterize_reviewed


def test_proper_clipping_preserves_slope_instead_of_snapping():
    m,r=rasterize_reviewed({'Middle line':[{'x':-.2,'y':0},{'x':.8,'y':1}]},100,100,line_width=1)
    assert m[0,0]==0 and m[20,0]==16 and m[100-1,80]==16
    assert any(d['action']=='geometric_clip' for d in r['decisions'])


def test_insufficient_and_unknown_are_ignore_not_background():
    m,r=rasterize_reviewed({'Middle line':[{'x':.5,'y':0},{'x':.5,'y':1}], 'Circle left':[{'x':.1,'y':.2}], 'Line unknown':[{'x':0,'y':0},{'x':1,'y':1}]},100,100)
    assert set(np.unique(m))=={16,255} and m[10,10]==255 and r['partial_supervision']
    assert r['circle_review_required'] and len(r['excluded_classes'])==2


def test_affected_circle_class_excluded_but_others_kept():
    a={'Circle left':[{'x':.1,'y':.1},{'x':.9,'y':.9},{'x':.1,'y':.9},{'x':.9,'y':.1}], 'Middle line':[{'x':.5,'y':0},{'x':.5,'y':1}]}
    m,r=rasterize_reviewed(a,100,100,['Circle left'])
    assert 8 not in m and 16 in m and 255 in m
    assert any(d.get('reason')=='audited_self_crossing_class' for d in r['decisions'])


def test_loss_ignores_255_and_all_ignore_is_finite():
    from pitchbev.segmentation.losses import build_loss
    loss=build_loss()
    logits=torch.randn(1,27,4,4,requires_grad=True)
    target=torch.full((1,4,4),255,dtype=torch.long);target[0,0,0]=8
    value=loss(logits,target);value.backward()
    assert torch.isfinite(value) and logits.grad[:,:,1:,1:].abs().sum()==0
    assert loss(logits,torch.full_like(target,255)).item()==0


def test_unet_returns_project_logits_at_input_size():
    from pitchbev.segmentation.models import build_model
    torch.set_num_threads(2)
    model=build_model(encoder_weights=None).eval()
    with torch.no_grad():output=model(torch.zeros(1,3,64,96))
    assert output.shape==(1,27,64,96)
