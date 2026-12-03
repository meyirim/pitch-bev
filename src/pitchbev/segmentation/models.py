"""Compact U-Net with a strictly loaded ImageNet ResNet-18 encoder.

Encoder key/layout follows torchvision ResNet (BSD-3-Clause):
https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py
No torchvision binary extension dependency is needed.
"""
import torch
from torch import nn
from torch.nn import functional as F
from pitchbev.classes import NUM_CLASSES

WEIGHTS_URL='https://download.pytorch.org/models/resnet18-f37072fd.pth'


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1=nn.Conv2d(cin,cout,3,stride,1,bias=False);self.bn1=nn.BatchNorm2d(cout)
        self.relu=nn.ReLU(inplace=True);self.conv2=nn.Conv2d(cout,cout,3,1,1,bias=False);self.bn2=nn.BatchNorm2d(cout)
        self.downsample=nn.Sequential(nn.Conv2d(cin,cout,1,stride,bias=False),nn.BatchNorm2d(cout)) if stride!=1 or cin!=cout else None
        self.stride=stride
    def forward(self,x):
        identity=x if self.downsample is None else self.downsample(x)
        return self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))+identity)


class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(3,64,7,2,3,bias=False);self.bn1=nn.BatchNorm2d(64);self.relu=nn.ReLU(inplace=True);self.maxpool=nn.MaxPool2d(3,2,1)
        self.layer1=nn.Sequential(BasicBlock(64,64),BasicBlock(64,64))
        self.layer2=nn.Sequential(BasicBlock(64,128,2),BasicBlock(128,128))
        self.layer3=nn.Sequential(BasicBlock(128,256,2),BasicBlock(256,256))
        self.layer4=nn.Sequential(BasicBlock(256,512,2),BasicBlock(512,512))
        self.avgpool=nn.AdaptiveAvgPool2d((1,1));self.fc=nn.Linear(512,1000)
    def forward(self,x):
        a=self.relu(self.bn1(self.conv1(x)));b=self.layer1(self.maxpool(a));c=self.layer2(b);d=self.layer3(c);e=self.layer4(d)
        return a,b,c,d,e


def convs(cin,cout):
    return nn.Sequential(nn.Conv2d(cin,cout,3,padding=1,bias=False),nn.BatchNorm2d(cout),nn.ReLU(inplace=True),nn.Conv2d(cout,cout,3,padding=1,bias=False),nn.BatchNorm2d(cout),nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self,encoder_weights='imagenet'):
        super().__init__();self.encoder=ResNet18()
        if encoder_weights=='imagenet':
            weights=torch.hub.load_state_dict_from_url(WEIGHTS_URL,map_location='cpu',check_hash=True,weights_only=True)
            self.encoder.load_state_dict(weights,strict=True)
        elif encoder_weights is not None:raise ValueError('encoder_weights must be imagenet or None')
        self.pretrained=encoder_weights=='imagenet'
        self.decoder=nn.ModuleList([convs(512+256,128),convs(128+128,64),convs(64+64,32),convs(32+64,32),convs(32,16)])
        self.head=nn.Conv2d(16,NUM_CLASSES,1)
    def forward(self,x):
        a,b,c,d,e=self.encoder(x);z=e
        for block,skip in zip(self.decoder[:4],(d,c,b,a)):
            z=block(torch.cat([F.interpolate(z,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],dim=1))
        z=self.decoder[4](F.interpolate(z,size=x.shape[-2:],mode='bilinear',align_corners=False))
        return self.head(z)


def build_model(arch='Unet',encoder='resnet18',encoder_weights='imagenet'):
    if arch!='Unet' or encoder!='resnet18':raise ValueError('This verified baseline implements Unet/resnet18')
    return UNet(encoder_weights)
