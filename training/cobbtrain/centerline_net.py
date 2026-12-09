"""U-Net with a ResNet18 encoder for the spine region + centreline. Torch only;
imported by the torch backend, training and export, never by the onnx path."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _cbr(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class _Up(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.conv = nn.Sequential(_cbr(cin + cskip, cout), _cbr(cout, cout))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class CenterlineNet(nn.Module):
    """Input (B,1,H,W) normalised grey; output (B,2,H,W) logits [region, centreline]."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        import torchvision

        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=weights)
        conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            conv1.weight.copy_(r.conv1.weight.sum(dim=1, keepdim=True))
        self.stem = nn.Sequential(conv1, r.bn1, r.relu)  # 1/2, 64
        self.pool = r.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.up4 = _Up(512, 256, 192)
        self.up3 = _Up(192, 128, 96)
        self.up2 = _Up(96, 64, 64)
        self.up1 = _Up(64, 64, 32)
        self.head = nn.Sequential(_cbr(32 + 1, 24), nn.Conv2d(24, 2, 1))

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.layer1(self.pool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.layer4(s3)
        d = self.up4(s4, s3)
        d = self.up3(d, s2)
        d = self.up2(d, s1)
        d = self.up1(d, s0)
        d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(torch.cat([d, x], dim=1))


class CenterlineExport(nn.Module):
    """Wraps the net with a sigmoid: the ONNX graph outputs probabilities."""

    def __init__(self, net: CenterlineNet):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.sigmoid(self.net(x))


def load_centerline_net(path: str, device: str = "cpu") -> CenterlineNet:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    net = CenterlineNet(pretrained=False)
    net.load_state_dict(state, strict=True)
    return net.to(device).eval()
