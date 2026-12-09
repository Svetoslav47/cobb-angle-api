# Ported from https://github.com/yijingru/Vertebra-Landmark-Detection
# (draw_gaussian.py, pre_proc.generate_ground_truth, pre_proc.rearrange_pts).
# Copyright (c) 2020 Jingru Yi. MIT License.
"""Ground-truth target generation for the landmark network. NumPy only.

Encoding, exactly as the reference:
  * landmarks are first scaled to OUTPUT-stride pixels (input pixels / 4).
  * centre ct = mean of the 4 corners; ct_int = int(ct) (truncation).
  * hm: CornerNet "umich" Gaussian at ct_int, radius = gaussian_radius of the
    vertebra's (mean height, mean width), min_overlap 0.7.
  * ind = ct_int_y * W_out + ct_int_x; reg = ct - ct_int (x, y).
  * wh[2i:2i+2] = ct - corner_i for i in [tl, tr, bl, br]  (centre minus corner).
Decoding (codec.decode) does corner_i = (ct_int + reg) - wh[2i:2i+2].

Deviation from the reference, only for points the reference would never see
(its augmentation never moves a vertebra off the canvas, ours can via rotation /
perspective): a vertebra whose centre falls outside the output grid gets
reg_mask = 0 and no Gaussian, instead of an out-of-range index.
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np

NUM_VERTEBRAE = 17


def gaussian_radius(det_size, min_overlap: float = 0.7) -> float:
    height, width = det_size

    a1 = 1
    b1 = height + width
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    sq1 = np.sqrt(b1 ** 2 - 4 * a1 * c1)
    r1 = (b1 + sq1) / 2

    a2 = 4
    b2 = 2 * (height + width)
    c2 = (1 - min_overlap) * width * height
    sq2 = np.sqrt(b2 ** 2 - 4 * a2 * c2)
    r2 = (b2 + sq2) / 2

    a3 = 4 * min_overlap
    b3 = -2 * min_overlap * (height + width)
    c3 = (min_overlap - 1) * width * height
    sq3 = np.sqrt(b3 ** 2 - 4 * a3 * c3)
    r3 = (b3 + sq3) / 2
    return min(r1, r2, r3)


def gaussian2d(shape, sigma: float = 1.0) -> np.ndarray:
    m, n = [(ss - 1.0) / 2.0 for ss in shape]
    y, x = np.ogrid[-m:m + 1, -n:n + 1]
    h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    return h


def draw_umich_gaussian(heatmap: np.ndarray, center, radius: int, k: float = 1) -> np.ndarray:
    diameter = 2 * radius + 1
    gaussian = gaussian2d((diameter, diameter), sigma=diameter / 6)
    x, y = int(center[0]), int(center[1])
    height, width = heatmap.shape[0:2]
    left, right = min(x, radius), min(width - x, radius + 1)
    top, bottom = min(y, radius), min(height - y, radius + 1)
    masked_heatmap = heatmap[y - top:y + bottom, x - left:x + right]
    masked_gaussian = gaussian[radius - top:radius + bottom, radius - left:radius + right]
    if min(masked_gaussian.shape) > 0 and min(masked_heatmap.shape) > 0:
        np.maximum(masked_heatmap, masked_gaussian * k, out=masked_heatmap)
    return heatmap


def rearrange_pts(landmarks: np.ndarray) -> np.ndarray:
    """Reference pre_proc.rearrange_pts on (N,4,2): per vertebra, 2 smallest x are
    left, then smaller y is top -> [tl, tr, bl, br]; then vertebrae sorted top ->
    bottom by centre y. Uses numpy's default argsort like the reference."""
    lm = np.asarray(landmarks, dtype=np.float32).reshape(-1, 4, 2)
    out = np.empty_like(lm)
    for k, pts4 in enumerate(lm):
        x_inds = np.argsort(pts4[:, 0])
        pt_l = pts4[x_inds[:2]]
        pt_r = pts4[x_inds[2:]]
        pt_l = pt_l[np.argsort(pt_l[:, 1])]
        pt_r = pt_r[np.argsort(pt_r[:, 1])]
        out[k] = np.stack([pt_l[0], pt_r[0], pt_l[1], pt_r[1]])
    order = np.argsort(out.mean(axis=1)[:, 1])
    return out[order]


def generate_ground_truth(pts_out: np.ndarray, out_h: int, out_w: int) -> Dict[str, np.ndarray]:
    """pts_out: (17,4,2) corners [tl,tr,bl,br] in OUTPUT-stride pixels.

    Returns hm (1,h,w) float32, ind (17,) int64, reg (17,2) float32,
    wh (17,8) float32, reg_mask (17,) uint8 (reference names and dtypes).
    """
    pts_out = np.asarray(pts_out, dtype=np.float32).reshape(-1, 4, 2)
    n = pts_out.shape[0]
    if n != NUM_VERTEBRAE:
        raise ValueError("expected %d vertebrae, got %d" % (NUM_VERTEBRAE, n))
    hm = np.zeros((1, out_h, out_w), dtype=np.float32)
    wh = np.zeros((n, 8), dtype=np.float32)
    reg = np.zeros((n, 2), dtype=np.float32)
    ind = np.zeros((n,), dtype=np.int64)
    reg_mask = np.zeros((n,), dtype=np.uint8)
    for k in range(n):
        pts = pts_out[k]
        bbox_h = np.mean([np.sqrt(np.sum((pts[0, :] - pts[2, :]) ** 2)),
                          np.sqrt(np.sum((pts[1, :] - pts[3, :]) ** 2))])
        bbox_w = np.mean([np.sqrt(np.sum((pts[0, :] - pts[1, :]) ** 2)),
                          np.sqrt(np.sum((pts[2, :] - pts[3, :]) ** 2))])
        cen_x, cen_y = np.mean(pts, axis=0)
        ct = np.asarray([cen_x, cen_y], dtype=np.float32)
        if not (0 <= ct[0] < out_w and 0 <= ct[1] < out_h):
            continue  # off-canvas vertebra (see module docstring)
        ct_int = ct.astype(np.int32)
        radius = gaussian_radius((math.ceil(bbox_h), math.ceil(bbox_w)))
        radius = max(0, int(radius))
        draw_umich_gaussian(hm[0], ct_int, radius=radius)
        ind[k] = ct_int[1] * out_w + ct_int[0]
        reg[k] = ct - ct_int
        reg_mask[k] = 1
        for i in range(4):
            wh[k, 2 * i:2 * i + 2] = ct - pts[i, :]
    return {"hm": hm, "ind": ind, "reg": reg, "wh": wh, "reg_mask": reg_mask}


def targets_to_raw_outputs(t: Dict[str, np.ndarray], out_h: int, out_w: int):
    """Paint targets into dense (hm, wh, reg) arrays shaped like the network's raw
    outputs (1,1,h,w), (1,8,h,w), (1,2,h,w), so codec.decode can read them back.
    Used for the round-trip check only."""
    hm = t["hm"][None].astype(np.float32)
    wh = np.zeros((1, 8, out_h, out_w), np.float32)
    reg = np.zeros((1, 2, out_h, out_w), np.float32)
    for k in range(len(t["ind"])):
        if not t["reg_mask"][k]:
            continue
        y, x = divmod(int(t["ind"][k]), out_w)
        wh[0, :, y, x] = t["wh"][k]
        reg[0, :, y, x] = t["reg"][k]
    return hm, wh, reg
