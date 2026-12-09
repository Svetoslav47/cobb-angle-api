# Ported from https://github.com/yijingru/Vertebra-Landmark-Detection
# (models/spinal_net.py, dec_net.py, model_parts.py, resnet.py).
# Copyright (c) 2020 Jingru Yi. MIT License.
# Changes: trimmed to ResNet34 + decoder only, no ImageNet download, forward()
# returns a (hm, wh, reg) tuple instead of a dict so it exports cleanly to ONNX.
# Module/attribute names are kept identical so the authors' checkpoint loads
# with strict=True.
"""Torch network for the vertebra landmark model. Imported only by the torch backend."""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_H = 1024
INPUT_W = 512
DOWN_RATIO = 4


def _conv3x3(cin: int, cout: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(cin, cout, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample=None):
        super().__init__()
        self.conv1 = _conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = _conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResNet34Encoder(nn.Module):
    """torchvision-style ResNet34 that returns the multi-scale feature list."""

    def __init__(self):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 3)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=2)

    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [BasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(planes, planes))
        return nn.Sequential(*layers)

    def forward(self, x) -> List[torch.Tensor]:
        feat = [x]
        x = self.relu(self.bn1(self.conv1(x)))
        feat.append(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        feat.append(x)
        x = self.layer2(x)
        feat.append(x)
        x = self.layer3(x)
        feat.append(x)
        x = self.layer4(x)
        feat.append(x)
        return feat


class CombinationModule(nn.Module):
    def __init__(self, c_low: int, c_up: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.Conv2d(c_low, c_up, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(c_up),
            nn.ReLU(inplace=True),
        )
        self.cat_conv = nn.Sequential(
            nn.Conv2d(c_up * 2, c_up, kernel_size=1, stride=1),
            nn.BatchNorm2d(c_up),
            nn.ReLU(inplace=True),
        )

    def forward(self, x_low, x_up):
        x_low = self.up(F.interpolate(x_low, x_up.shape[2:], mode="bilinear", align_corners=False))
        return self.cat_conv(torch.cat((x_up, x_low), 1))


class DecNet(nn.Module):
    def __init__(self, channel: int = 64, head_conv: int = 256):
        super().__init__()
        self.dec_c2 = CombinationModule(128, 64)
        self.dec_c3 = CombinationModule(256, 128)
        self.dec_c4 = CombinationModule(512, 256)
        # hm: centre heatmap (1), reg: centre sub-pixel offset (2),
        # wh: 4 corner vectors centre - corner (8), order tl, tr, bl, br.
        self.hm = nn.Sequential(
            nn.Conv2d(channel, head_conv, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_conv, 1, 1, bias=True),
        )
        self.reg = nn.Sequential(
            nn.Conv2d(channel, head_conv, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_conv, 2, 1, bias=True),
        )
        self.wh = nn.Sequential(
            nn.Conv2d(channel, head_conv, 7, padding=3, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_conv, 8, 7, padding=3, bias=True),
        )

    def forward(self, x: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c4 = self.dec_c4(x[-1], x[-2])
        c3 = self.dec_c3(c4, x[-3])
        c2 = self.dec_c2(c3, x[-4])
        return torch.sigmoid(self.hm(c2)), self.wh(c2), self.reg(c2)


class SpineNet(nn.Module):
    """Input (B,3,1024,512) -> hm (B,1,256,128) sigmoid, wh (B,8,256,128), reg (B,2,256,128)."""

    def __init__(self):
        super().__init__()
        self.base_network = ResNet34Encoder()
        self.dec_net = DecNet()

    def forward(self, x):
        return self.dec_net(self.base_network(x))


def load_spinenet(path: str, device: str = "cpu") -> SpineNet:
    """Build the network and load the authors' checkpoint (safe loader only)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model = SpineNet()
    model.load_state_dict(state, strict=True)
    model.eval()
    return model.to(device)
