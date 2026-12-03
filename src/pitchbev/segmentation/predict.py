"""Inference for the verified U-Net baseline; input frames follow the BGR contract."""
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from pitchbev.segmentation.models import build_model


def load_model(checkpoint_path,device=None):
    device=device or ('mps' if torch.backends.mps.is_available() else 'cpu')
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    model=build_model(encoder_weights=None)
    model.load_state_dict(checkpoint['model'],strict=True)
    return model.to(device).eval()


def predict(model,image:np.ndarray)->np.ndarray:
    if image.ndim!=3 or image.shape[2]!=3:raise ValueError('Expected HxWx3 BGR image')
    rgb=Image.fromarray(image[:,:,::-1].copy()).resize((512,288),Image.Resampling.BILINEAR)
    x=torch.from_numpy(np.array(rgb).copy()).permute(2,0,1)[None].float()/255
    mean=torch.tensor([.485,.456,.406])[None,:,None,None];std=torch.tensor([.229,.224,.225])[None,:,None,None]
    x=((x-mean)/std).contiguous().to(next(model.parameters()).device)
    model.eval()
    with torch.no_grad():
        logits=model(x)
        logits=F.interpolate(logits,size=image.shape[:2],mode='bilinear',align_corners=False)
        return logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
