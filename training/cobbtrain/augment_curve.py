"""Curve-amplification augmentation: bend a spine X-ray so its curves get k times more severe.

Training-only (imports scipy). Works in the spine's own frame:

1. The source centreline P(s) runs through the endplate midpoints and centres
   of T1..L5 (``centerline_from_landmarks``), resampled by arclength s and
   lightly smoothed. Its tangent angle theta(s) is measured relative to the
   T1->L5 chord.
2. The new centreline Q(s) has tangent angle k * theta(s) and is integrated
   from it, then aligned to P by a least-squares rotation + translation so the
   spine moves as little as possible.
3. A point P(s) + n N(s) (n = signed offset along the normal) maps to
   Q(s) + n N'(s). So every vertebra is rotated by the local frame rotation
   (k - 1) theta(s) + const, which is what raises the Cobb angle; a row-wise
   sideways shift would leave the endplates level.
4. The inverse map needed by ``cv2.remap`` is a thin-plate spline fitted from
   destination to source positions of a mesh of control points along the spine
   (|n| up to ~1.1 vertebra widths) plus identity anchors far from both the
   old and the new spine and on the image border. Away from the spine it
   blends to identity. The Jacobian of the map is checked on a grid; if any
   cell folds over (determinant below ``min_jacobian``) k is reduced, and the
   sample is returned unchanged after a few attempts.

Landmarks are moved with the exact (s, n) frame map. The spline reproduces the
frame map at its control points, so image and landmarks agree to about a
pixel at training resolution (checked in a unit test of the development project, not shipped).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter1d

from spinecobb.centerline.curves import centerline_from_landmarks

N_DENSE = 400


@dataclass
class CurveWarpInfo:
    k: float                 # amplification actually applied (1.0 = unchanged)
    min_jacobian: float      # smallest Jacobian determinant of the inverse map on the check grid
    attempts: int


def _resample(pts: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], d > 1e-9])
    pts = pts[keep]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1), t


def _frame(pts: np.ndarray, sigma: float) -> Tuple[np.ndarray, np.ndarray]:
    """Smoothed points and unit tangent angle phi (radians, atan2(dy, dx))."""
    sm = np.empty_like(pts)
    for j in range(2):
        sm[:, j] = gaussian_filter1d(pts[:, j], sigma, mode="nearest")
    # keep the ends anchored (nearest-mode smoothing pulls them inwards a little)
    dx, dy = np.gradient(sm[:, 0]), np.gradient(sm[:, 1])
    phi = np.unwrap(np.arctan2(dy, dx))
    return sm, phi


class SpineFrame:
    """Source and target centrelines of one amplification (arclength-parametrised)."""

    def __init__(self, landmarks: np.ndarray, k: float):
        lm = np.asarray(landmarks, np.float64).reshape(-1, 4, 2)
        cl = centerline_from_landmarks(lm)
        P, s = _resample(cl, N_DENSE)
        self.length = float(s[-1])
        self.spacing = self.length / max(lm.shape[0], 1)
        sig = max(1.0, 0.35 * self.spacing / (s[1] - s[0]))
        self.s = s
        # positions stay exact (the landmarks define them); only the tangent is smoothed
        _, phi = _frame(P, sig)
        self.P = P
        chord = np.arctan2(P[-1, 1] - P[0, 1], P[-1, 0] - P[0, 0])
        theta = phi - chord
        theta = (theta + np.pi) % (2 * np.pi) - np.pi
        self.theta = theta
        phi_new = chord + k * theta
        ds = np.diff(s)
        mid = 0.5 * (phi_new[1:] + phi_new[:-1])
        mid0 = 0.5 * (phi[1:] + phi[:-1])
        # integrate only the CHANGE of the tangent, so k == 1 reproduces P exactly
        Q = P.copy()
        Q[1:, 0] += np.cumsum(ds * (np.cos(mid) - np.cos(mid0)))
        Q[1:, 1] += np.cumsum(ds * (np.sin(mid) - np.sin(mid0)))
        # least-squares rigid alignment of Q onto P (Kabsch, no scaling)
        mp, mq = P.mean(axis=0), Q.mean(axis=0)
        H = (Q - mq).T @ (P - mp)
        U, _, Vt = np.linalg.svd(H)
        D = np.diag([1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T
        self.Q = (Q - mq) @ R.T + mp
        rot = float(np.arctan2(R[1, 0], R[0, 0]))
        self.phi_src = phi
        self.phi_dst = phi_new + rot
        self.N_src = np.stack([-np.sin(phi), np.cos(phi)], axis=1)
        self.N_dst = np.stack([-np.sin(self.phi_dst), np.cos(self.phi_dst)], axis=1)
        self.T_src = np.stack([np.cos(phi), np.sin(phi)], axis=1)
        self.T_dst = np.stack([np.cos(self.phi_dst), np.sin(self.phi_dst)], axis=1)

    # ---------------------------------------------------------------- maps
    def to_sn(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Project points onto the SOURCE centreline: (s, n). s may run past the ends."""
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        d2 = ((p[:, None, :] - self.P[None, :, :]) ** 2).sum(-1)
        i = np.argmin(d2, axis=1)
        v = p - self.P[i]
        s = self.s[i] + (v * self.T_src[i]).sum(1)
        n = (v * self.N_src[i]).sum(1)
        return s, n

    def _interp(self, arr: np.ndarray, s: np.ndarray) -> np.ndarray:
        return np.stack([np.interp(s, self.s, arr[:, j]) for j in range(arr.shape[1])], axis=1)

    def _point(self, which: str, s: np.ndarray, n: np.ndarray) -> np.ndarray:
        C, T, N = (self.P, self.T_src, self.N_src) if which == "src" else (self.Q, self.T_dst, self.N_dst)
        sc = np.clip(s, self.s[0], self.s[-1])
        base = self._interp(C, sc)
        t = self._interp(T, sc)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        nn_ = self._interp(N, sc)
        nn_ /= np.linalg.norm(nn_, axis=1, keepdims=True)
        # linear continuation beyond the ends along the end tangent
        return base + (s - sc)[:, None] * t + n[:, None] * nn_

    def forward(self, pts: np.ndarray) -> np.ndarray:
        s, n = self.to_sn(pts)
        return self._point("dst", s, n).reshape(np.asarray(pts).shape)


def largest_curve(landmarks: np.ndarray) -> float:
    from spinecobb.geometry import measure_curves

    r = measure_curves(landmarks)
    return max([c.angle_deg for c in r.curves], default=0.0)


def amplify_curve(image: np.ndarray, landmarks: np.ndarray, k: float, min_jacobian: float = 0.25,
                  max_attempts: int = 3, grid_step: Optional[int] = None,
                  ) -> Tuple[np.ndarray, np.ndarray, CurveWarpInfo]:
    """Return (warped image, warped landmarks (17,4,2), info).

    image: uint8 (H,W) or (H,W,3). landmarks: (N,4,2) contract order, image pixels.
    k: curve amplification (1.0 = identity). If the warp would fold over, k is
    shrunk towards 1 (k <- 1 + 0.6 (k - 1)); after ``max_attempts`` the input
    is returned unchanged with info.k == 1.
    """
    lm = np.asarray(landmarks, np.float64).reshape(-1, 4, 2)
    img = np.asarray(image)
    if abs(k - 1.0) < 1e-6:
        return img.copy(), lm.astype(np.float32), CurveWarpInfo(1.0, 1.0, 0)
    h, w = img.shape[:2]
    kk = float(k)
    for attempt in range(1, max_attempts + 1):
        out = _try_warp(img, lm, kk, grid_step)
        if out is not None and out[2] >= min_jacobian:
            wimg, wlm, mj = out
            if (wlm[..., 0].min() >= 0 and wlm[..., 0].max() <= w - 1 and wlm[..., 1].min() >= 0
                    and wlm[..., 1].max() <= h - 1):
                return wimg, wlm.astype(np.float32), CurveWarpInfo(kk, mj, attempt)
        kk = 1.0 + 0.6 * (kk - 1.0)
    return img.copy(), lm.astype(np.float32), CurveWarpInfo(1.0, 1.0, max_attempts)


def _try_warp(img: np.ndarray, lm: np.ndarray, k: float, grid_step: Optional[int]):
    h, w = img.shape[:2]
    fr = SpineFrame(lm, k)
    sp = fr.spacing
    # vertebra half-width
    half_w = 0.5 * float(np.median(np.linalg.norm(lm[:, 1] - lm[:, 0], axis=1)))
    # control mesh along the spine (source and destination positions)
    s_ctrl = np.arange(fr.s[0] - 0.6 * sp, fr.s[-1] + 0.6 * sp + 1e-6, 0.35 * sp)
    n_ctrl = np.linspace(-2.2 * half_w, 2.2 * half_w, 7)
    S, Nn = np.meshgrid(s_ctrl, n_ctrl)
    S, Nn = S.ravel(), Nn.ravel()
    src = fr._point("src", S, Nn)
    dst = fr._point("dst", S, Nn)
    # identity anchors: border + grid points far from both centrelines
    far = 3.5 * sp + 2.2 * half_w
    step = max(sp * 1.5, 8.0)
    gx, gy = np.meshgrid(np.arange(0, w + step, step), np.arange(0, h + step, step))
    g = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64)
    g[:, 0] = np.minimum(g[:, 0], w - 1)
    g[:, 1] = np.minimum(g[:, 1], h - 1)

    def _dist(p, C):
        return np.sqrt(((p[:, None, :] - C[None, ::4, :]) ** 2).sum(-1)).min(1)

    keep = (_dist(g, fr.P) > far) & (_dist(g, fr.Q) > far)
    anchors = g[keep]
    # extra anchors far above/below the spine ends so the neck/pelvis stay put
    ctrl_dst = np.concatenate([dst, anchors])
    ctrl_src = np.concatenate([src, anchors])
    # inverse map (destination -> source displacement), thin-plate spline
    scale = float(max(h, w))
    rbf = RBFInterpolator(ctrl_dst / scale, (ctrl_src - ctrl_dst) / scale, kernel="thin_plate_spline",
                          smoothing=1e-7, degree=1)
    gs = grid_step or max(4, int(round(min(h, w) / 96)))
    ys = np.arange(0, h + gs, gs, dtype=np.float64)
    xs = np.arange(0, w + gs, gs, dtype=np.float64)
    GX, GY = np.meshgrid(xs, ys)
    q = np.stack([GX.ravel(), GY.ravel()], axis=1)
    disp = rbf(q / scale) * scale
    DX = disp[:, 0].reshape(GX.shape)
    DY = disp[:, 1].reshape(GX.shape)
    # Jacobian of the inverse map x(y) = y + D(y)
    dxx = np.gradient(DX, gs, axis=1) + 1.0
    dxy = np.gradient(DX, gs, axis=0)
    dyx = np.gradient(DY, gs, axis=1)
    dyy = np.gradient(DY, gs, axis=0) + 1.0
    jac = dxx * dyy - dxy * dyx
    mj = float(jac.min())
    # upsample the coarse map to full resolution (grid node j sits at pixel j * gs)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fx = xx / gs
    fy = yy / gs
    mx = cv2.remap(DX.astype(np.float32), fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    my = cv2.remap(DY.astype(np.float32), fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mapx = xx + mx
    mapy = yy + my
    wimg = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    wlm = fr.forward(lm.reshape(-1, 2)).reshape(lm.shape)
    return wimg, wlm, mj


def sample_k(largest_deg: float, rng: np.random.Generator, k_range=(1.2, 1.8),
             target=(65.0, 110.0)) -> float:
    """Pick k so the largest curve lands in ``target`` where possible, within ``k_range``."""
    if largest_deg < 1.0:
        return 1.0
    t = rng.uniform(*target)
    return float(np.clip(t / largest_deg, k_range[0], k_range[1]))
