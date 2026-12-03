"""Ignore-aware weighted CE plus foreground multiclass Dice."""
import torch
from torch import nn
from torch.nn import functional as F


class CEDice(nn.Module):
    def __init__(self,weights=None,ignore_index=255):
        super().__init__();self.register_buffer('weights',weights);self.ignore_index=ignore_index
    def forward(self,logits,target):
        valid=target!=self.ignore_index
        if not valid.any():return logits.sum()*0
        ce=F.cross_entropy(logits.contiguous(),target.contiguous(),weight=self.weights,ignore_index=self.ignore_index)
        safe=target.masked_fill(~valid,0)
        onehot=F.one_hot(safe,logits.shape[1]).permute(0,3,1,2).contiguous().float()*valid[:,None]
        p=logits.softmax(1)*valid[:,None]
        intersection=(p*onehot).sum((0,2,3));denom=(p+onehot).sum((0,2,3))
        present=onehot.sum((0,2,3))>0;present[0]=False
        dice=(1-(2*intersection+1e-6)/(denom+1e-6))[present].mean() if present.any() else logits.sum()*0
        return ce+dice


def build_loss(name='ce_dice',weights=None):
    if name=='ce_dice':return CEDice(weights)
    if name=='ce':return nn.CrossEntropyLoss(weight=weights,ignore_index=255)
    raise ValueError('Supported verified losses: ce and ce_dice')
