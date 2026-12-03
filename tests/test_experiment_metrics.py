import numpy as np
import pytest
from pitchbev.segmentation.experiment_metrics import SegmentationMetrics
from pitchbev.data.experiment_subsets import rounded_circle_exclusions


def test_ignore_background_and_absent_classes_do_not_distort_primary_mean():
    m=SegmentationMetrics()
    m.update(np.array([[0,1,2,26]]),np.array([[0,1,0,255]]))
    r=m.result()
    assert r['foreground_miou']==pytest.approx(1)
    assert r['foreground_miou_union_present']==pytest.approx(.5)
    assert r['foreground_classes_supported']==1
    assert r['per_class'][2]['target_pixels']==0 and r['per_class'][2]['iou']==0
    assert not r['per_class'][2]['included_in_foreground_mean']
    assert r['per_class'][26]['predicted_pixels_on_supervised_targets']==0
    assert r['supervised_pixels']==3


def test_corpus_support_and_image_counts_accumulate():
    m=SegmentationMetrics();m.update(np.array([[1,0]]),np.array([[1,1]]));m.update(np.array([[1,255]]),np.array([[1,255]]))
    c=m.result()['per_class'][1]
    assert c['target_pixels']==3 and c['target_images']==2 and c['iou']==pytest.approx(2/3)


def test_rounded_circle_audit_detects_branched_crossing_fallback():
    a={'Circle left':[{'x':.1,'y':.1},{'x':.9,'y':.9},{'x':.1,'y':.9},{'x':.9,'y':.1},{'x':.5,'y':.5}]}
    assert rounded_circle_exclusions(a,100,100)==['Circle left']
