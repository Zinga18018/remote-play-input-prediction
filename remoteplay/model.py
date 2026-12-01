"""Compare history-only, CNN and patch-attention models with the same action head."""
import torch
from torch import nn
from .data import HISTORY, VISUAL_HISTORY, HORIZONS

class PatchEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.patch = nn.Conv2d(3, width, 8, 8)
        self.pos = nn.Parameter(torch.randn(1, 96, width)*.02)
        self.blocks = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, 4, width*2, dropout=.1, batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
    def forward(self, x):
        p = self.patch(x).flatten(2).transpose(1, 2)
        return self.blocks(p + self.pos).mean(1)

class Predictor(nn.Module):
    def __init__(self, kind='vit', width=64):
        super().__init__()
        self.kind = kind
        self.action = nn.Linear(6, width)
        self.pos = nn.Parameter(torch.randn(1, HISTORY+VISUAL_HISTORY, width)*.02)
        if kind == 'cnn':
            self.vision = nn.Sequential(nn.Conv2d(3, 16, 5, 2, 2), nn.GELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.GELU(), nn.AdaptiveAvgPool2d((2,3)), nn.Flatten(), nn.Linear(192,width))
        elif kind == 'vit':
            self.vision = PatchEncoder(width)
        elif kind == 'pretrained':
            from torchvision.models import vit_b_16, ViT_B_16_Weights
            backbone = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
            backbone.heads = nn.Identity()
            backbone.requires_grad_(False)
            self.backbone = backbone.eval()
            self.vision = nn.Linear(768, width)
        elif kind != 'history':
            raise ValueError(kind)
        self.temporal = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, 4, width*2, dropout=.1, batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
        self.head = nn.Linear(width, len(HORIZONS)*6*2)

    def forward(self, frames, history):
        x = self.action(history)
        if self.kind != 'history':
            b, t, c, h, w = frames.shape
            images = frames.reshape(b*t,c,h,w)
            if self.kind == 'pretrained':
                self.backbone.eval()
                images = torch.nn.functional.interpolate(images, size=(224,224), mode='bilinear', align_corners=False)
                mean = images.new_tensor([.485,.456,.406])[None,:,None,None]
                std = images.new_tensor([.229,.224,.225])[None,:,None,None]
                with torch.no_grad():
                    features = self.backbone((images-mean)/std)
                v = self.vision(features)
            else:
                v = self.vision(images)
            x = torch.cat((v.reshape(b,t,-1), x), dim=1)
        x = self.temporal(x + self.pos[:,:x.shape[1]])[:, -1]
        raw, log_scale = self.head(x).reshape(-1,len(HORIZONS),6,2).unbind(-1)
        mean = torch.cat((raw[...,:4].tanh(), raw[...,4:].sigmoid()), -1)
        return mean, log_scale.clamp(-4, 1)


def loss_fn(mean, log_scale, target):
    # Laplace negative log likelihood: the scale is an uncertainty proxy, not calibrated confidence.
    return ((mean-target).abs()*torch.exp(-log_scale) + log_scale).mean()
