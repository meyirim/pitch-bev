"""Support-aware corpus metrics; ignored targets never enter the confusion matrix."""
import numpy as np
from pitchbev.classes import CLASS_NAMES


class SegmentationMetrics:
    def __init__(self):
        self.conf=np.zeros((27,27),dtype=np.int64)
        self.images=np.zeros(27,dtype=np.int64)
    def update(self,pred,target):
        pred,target=np.asarray(pred),np.asarray(target)
        if pred.shape!=target.shape:raise ValueError('Prediction/target shape mismatch')
        if target.ndim==2:pred,target=pred[None],target[None]
        if not np.isin(target,list(range(27))+[255]).all():raise ValueError('Unknown target ID')
        valid=target!=255
        if not np.isin(pred[valid],range(27)).all():raise ValueError('Unknown predicted ID')
        index=target[valid].astype(np.int64)*27+pred[valid].astype(np.int64)
        self.conf+=np.bincount(index,minlength=27*27).reshape(27,27)
        for t in target:
            ids=np.unique(t);self.images[ids[ids<27]]+=1
    def result(self):
        gt=self.conf.sum(1);pred=self.conf.sum(0);inter=np.diag(self.conf);union=gt+pred-inter
        iou=np.divide(inter,union,out=np.full(27,np.nan),where=union>0)
        included=(gt>0);included[0]=False
        union_present=union>0;union_present[0]=False
        return {'foreground_miou':float(iou[included].mean()) if included.any() else None,
                'foreground_miou_union_present':float(iou[union_present].mean()) if union_present.any() else None,
                'foreground_classes_supported':int(included.sum()),'supervised_pixels':int(gt.sum()),
                'per_class':[{'id':i,'name':name,'target_pixels':int(gt[i]),'target_images':int(self.images[i]),'predicted_pixels_on_supervised_targets':int(pred[i]),'intersection_pixels':int(inter[i]),'union_pixels':int(union[i]),'iou':None if np.isnan(iou[i]) else float(iou[i]),'included_in_foreground_mean':bool(included[i])} for i,name in enumerate(CLASS_NAMES)]}
