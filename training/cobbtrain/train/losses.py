# Ported from https://github.com/yijingru/Vertebra-Landmark-Detection (loss.py).
# Copyright (c) 2020 Jingru Yi. MIT License.
# Changes: takes the (hm, wh, reg) tuple our SpineNet returns; the focal loss
# clamps the sigmoid output to [1e-4, 1-1e-4] (as CenterNet does) so log() can
# never hit -inf; returns the three parts for logging.
"""Training losses: focal loss on the centre heatmap + masked L1 on offsets and corner vectors."""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gather_feat(feat: torch.Tensor, ind: torch.Tensor) -> torch.Tensor:
    dim = feat.size(2)
    ind = ind.unsqueeze(2).expand(ind.size(0), ind.size(1), dim)
    return feat.gather(1, ind)


def transpose_and_gather_feat(feat: torch.Tensor, ind: torch.Tensor) -> torch.Tensor:
    feat = feat.permute(0, 2, 3, 1).contiguous()
    feat = feat.view(feat.size(0), -1, feat.size(3))
    return _gather_feat(feat, ind)


class RegL1Loss(nn.Module):
    def forward(self, output, mask, ind, target):
        pred = transpose_and_gather_feat(output, ind)
        mask = mask.unsqueeze(2).expand_as(pred).float()
        loss = F.l1_loss(pred * mask, target * mask, reduction="sum")
        return loss / (mask.sum() + 1e-4)


class FocalLoss(nn.Module):
    def forward(self, pred, gt):
        pred = pred.clamp(1e-4, 1 - 1e-4)
        pos_inds = gt.eq(1).float()
        neg_inds = gt.lt(1).float()
        neg_weights = torch.pow(1 - gt, 4)
        pos_loss = (torch.log(pred) * torch.pow(1 - pred, 2) * pos_inds).sum()
        neg_loss = (torch.log(1 - pred) * torch.pow(pred, 2) * neg_weights * neg_inds).sum()
        num_pos = pos_inds.sum()
        if num_pos == 0:
            return -neg_loss
        return -(pos_loss + neg_loss) / num_pos


class LossAll(nn.Module):
    def __init__(self):
        super().__init__()
        self.L_hm = FocalLoss()
        self.L_off = RegL1Loss()
        self.L_wh = RegL1Loss()

    def forward(self, outputs: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                gt: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        hm, wh, reg = outputs
        hm_loss = self.L_hm(hm, gt["hm"])
        wh_loss = self.L_wh(wh, gt["reg_mask"], gt["ind"], gt["wh"])
        off_loss = self.L_off(reg, gt["reg_mask"], gt["ind"], gt["reg"])
        total = hm_loss + off_loss + wh_loss
        return total, {"hm": float(hm_loss.detach()), "wh": float(wh_loss.detach()),
                       "off": float(off_loss.detach())}
