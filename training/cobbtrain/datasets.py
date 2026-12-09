"""Dataset loaders for the Cobb-angle POC.

AASCE 2019 / SpineWeb dataset 16 ("boostnet_labeldata")
-------------------------------------------------------
Layout on disk (unchanged from the original archive)::

    <root>/aasce/boostnet_labeldata/data/{training,test}/<name>.jpg
    <root>/aasce/boostnet_labeldata/labels/{training,test}/<name>.jpg.mat
    <root>/aasce/boostnet_labeldata/labels/{training,test}/{filenames,angles,landmarks}.csv
    <root>/aasce/bad_labels.txt            (written by ``python training/audit_labels.py``)

Verified conventions (checked by plotting landmarks on real images):
  * ``<name>.jpg.mat`` holds one array ``p2`` of shape (68, 2): (x, y) in
    ORIGINAL image pixels, 17 vertebrae top -> bottom (T1..L5), 4 corners each
    in order [top-left, top-right, bottom-left, bottom-right]. This is exactly
    the order of ``spinecobb.types``; no reordering is needed.
  * ``landmarks.csv`` is the same data normalised: 136 values per row, the
    first 68 are x / image_width, the last 68 are y / image_height. The loader
    uses the .mat files (pixel coordinates).
  * ``angles.csv`` has 3 columns: [main (largest), upper, lower] Cobb angles in
    degrees, i.e. the output order of the official AASCE-2019 evaluation formula
    (angles between vertebra mid-lines, left-mid -> right-mid). Recomputing that
    formula from the landmarks reproduces the file for ~97% of images; column 0
    is always >= columns 1 and 2. Papers often call the columns "PT, MT, TL/L";
    that naming is only approximately right, the numbers come from the formula.
  * ``Sample.id`` is the image file name without ``.jpg``.

Spinal-AI2024
-------------
See ``load_spinal_ai2024`` (synthetic data, 4-corner quads per vertebra, variable count).

Default data root: ``$SPINECOBB_DATA`` if set, else ``../cobb-angle-data`` next to the
repository (see ``cobbtrain.paths``). Every script also takes ``--data-root``.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

__all__ = [
    "Sample",
    "data_root",
    "load_aasce",
    "load_spinal_ai2024",
    "label_problems",
    "aasce_eval_angles",
    "read_bad_labels",
]

_SPLITS = {"train": "training", "test": "test"}


@dataclass
class Sample:
    id: str
    image_path: str
    landmarks: np.ndarray  # (17, 4, 2) float32, contract order, ORIGINAL image pixels
    angles: np.ndarray  # (3,) float32 as given by the dataset (AASCE: [main, upper, lower] degrees)
    split: str


# --------------------------------------------------------------------------- paths


def data_root() -> str:
    """$SPINECOBB_DATA if set, else the default of cobbtrain.paths (a folder next to the repository)."""
    from .paths import default_data_root
    return default_data_root()


def _aasce_dirs(root: Optional[str]) -> Tuple[str, str]:
    """Return (aasce_dir, boostnet_labeldata_dir).

    ``root`` may point at the data root, at ``.../aasce`` or directly at
    ``.../boostnet_labeldata``.
    """
    base = os.path.abspath(root) if root else data_root()
    for cand in (base, os.path.join(base, "aasce")):
        bl = os.path.join(cand, "boostnet_labeldata")
        if os.path.isdir(bl):
            return cand, bl
    if os.path.basename(base.rstrip(os.sep)) == "boostnet_labeldata" and os.path.isdir(base):
        return os.path.dirname(base), base
    raise FileNotFoundError(
        "AASCE data not found under %r (expected aasce/boostnet_labeldata). "
        "Run training/fetch_data.sh or set SPINECOBB_DATA." % base
    )


# --------------------------------------------------------------------------- AASCE


def _read_filenames(path: str) -> List[str]:
    with open(path, newline="") as f:
        return [row[0].strip() for row in csv.reader(f) if row and row[0].strip()]


def read_bad_labels(aasce_dir: Optional[str] = None) -> Dict[str, str]:
    """Return {"<split>/<id>": reason} from bad_labels.txt (empty if absent)."""
    d = aasce_dir if aasce_dir else _aasce_dirs(None)[0]
    path = os.path.join(d, "bad_labels.txt")
    out: Dict[str, str] = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            key, _, reason = line.partition("\t")
            out[key.strip()] = reason.strip()
    return out


def load_aasce(split: str, root: Optional[str] = None, skip_bad: bool = True) -> List[Sample]:
    """Load AASCE-2019 (SpineWeb dataset 16).

    split: "train" (481 images) or "test" (128 images; this is the BoostNet
        test split, not the 98-image hidden AASCE challenge test set).
    root: data root, the ``aasce`` dir, or the ``boostnet_labeldata`` dir.
        Default: ``data_root()``.
    skip_bad: drop images listed in ``aasce/bad_labels.txt`` (landmark
        ordering / geometry errors).

    Landmarks are (17, 4, 2) float32 (x, y) original-image pixels, corners
    [TL, TR, BL, BR], vertebrae top -> bottom. Angles are float32
    [main, upper, lower] degrees, copied from angles.csv.
    """
    from scipy.io import loadmat  # local import keeps module import cheap

    if split not in _SPLITS:
        raise ValueError("split must be one of %s, got %r" % (sorted(_SPLITS), split))
    sub = _SPLITS[split]
    aasce_dir, bl = _aasce_dirs(root)
    lab_dir = os.path.join(bl, "labels", sub)
    img_dir = os.path.join(bl, "data", sub)
    names = _read_filenames(os.path.join(lab_dir, "filenames.csv"))
    angles = np.loadtxt(os.path.join(lab_dir, "angles.csv"), delimiter=",", dtype=np.float64, ndmin=2)
    if len(names) != angles.shape[0]:
        raise ValueError("filenames.csv (%d) and angles.csv (%d) disagree" % (len(names), angles.shape[0]))
    bad = read_bad_labels(aasce_dir) if skip_bad else {}

    out: List[Sample] = []
    for name, ang in zip(names, angles):
        sid = name[:-4] if name.lower().endswith(".jpg") else name
        if "%s/%s" % (split, sid) in bad:
            continue
        mat = loadmat(os.path.join(lab_dir, name + ".mat"))
        p2 = np.asarray(mat["p2"], dtype=np.float32)
        if p2.shape != (68, 2):
            raise ValueError("%s: unexpected p2 shape %s" % (name, p2.shape))
        out.append(
            Sample(
                id=sid,
                image_path=os.path.join(img_dir, name),
                landmarks=p2.reshape(17, 4, 2).copy(),
                angles=np.asarray(ang, dtype=np.float32),
                split=split,
            )
        )
    return out


# --------------------------------------------------------------------------- label QA


def label_problems(landmarks: np.ndarray, image_hw: Optional[Tuple[int, int]] = None) -> List[str]:
    """Heuristic sanity checks for one (N, 4, 2) landmark set in contract order.

    Returns a list of human-readable problems (empty list == looks fine).
    """
    lm = np.asarray(landmarks, dtype=np.float64)
    probs: List[str] = []
    if lm.ndim != 3 or lm.shape[1:] != (4, 2):
        return ["bad shape %s" % (lm.shape,)]
    if not np.all(np.isfinite(lm)):
        return ["non-finite coordinates"]
    n = lm.shape[0]
    tl, tr, bl, br = lm[:, 0], lm[:, 1], lm[:, 2], lm[:, 3]
    centre = lm.mean(axis=1)

    # 1. vertebra order top -> bottom
    dy = np.diff(centre[:, 1])
    nonmono = np.where(dy <= 0)[0]
    if len(nonmono):
        probs.append("non-monotonic vertebra order (centre y not increasing after vertebra %s)"
                     % ",".join(str(int(i)) for i in nonmono))

    # 2. left/right and top/bottom swaps inside a vertebra
    lr = np.where((tl[:, 0] >= tr[:, 0]) | (bl[:, 0] >= br[:, 0]))[0]
    if len(lr):
        probs.append("left/right corners swapped in vertebra %s" % ",".join(str(int(i)) for i in lr))
    tb = np.where((tl[:, 1] >= bl[:, 1]) | (tr[:, 1] >= br[:, 1]))[0]
    if len(tb):
        probs.append("top/bottom corners swapped in vertebra %s" % ",".join(str(int(i)) for i in tb))

    # 3. crossed / non-convex quads (polygon TL -> TR -> BR -> BL)
    crossed = []
    for i in range(n):
        poly = np.stack([tl[i], tr[i], br[i], bl[i]])
        e = np.roll(poly, -1, axis=0) - poly
        z = e[:, 0] * np.roll(e, -1, axis=0)[:, 1] - e[:, 1] * np.roll(e, -1, axis=0)[:, 0]
        if not (np.all(z > 0) or np.all(z < 0)):
            crossed.append(i)
    if crossed:
        probs.append("crossed or non-convex quad in vertebra %s" % ",".join(str(i) for i in crossed))

    # 4. gross outliers in size and spacing
    width = 0.5 * (np.linalg.norm(tr - tl, axis=1) + np.linalg.norm(br - bl, axis=1))
    height = 0.5 * (np.linalg.norm(bl - tl, axis=1) + np.linalg.norm(br - tr, axis=1))
    mw, mh = np.median(width), np.median(height)
    odd_w = np.where((width > 2.0 * mw) | (width < 0.5 * mw))[0]
    odd_h = np.where((height > 2.5 * mh) | (height < 0.25 * mh))[0]
    if len(odd_w):
        probs.append("vertebra width outlier at %s" % ",".join(str(int(i)) for i in odd_w))
    if len(odd_h):
        probs.append("vertebra height outlier at %s" % ",".join(str(int(i)) for i in odd_h))
    if n > 2:
        gaps = np.linalg.norm(np.diff(centre, axis=0), axis=1)
        mg = np.median(gaps)
        odd_g = np.where((gaps > 2.2 * mg) | (gaps < 0.3 * mg))[0]
        if len(odd_g):
            probs.append("centre spacing outlier between vertebrae %s"
                         % ",".join("%d-%d" % (i, i + 1) for i in odd_g))
        # lateral jump: centre moves sideways by more than one vertebra width
        jump = np.where(np.abs(np.diff(centre[:, 0])) > 1.05 * mw)[0]
        if len(jump):
            probs.append("lateral jump between vertebrae %s" % ",".join("%d-%d" % (i, i + 1) for i in jump))

    if image_hw is not None:
        h, w = image_hw
        tol = 2.0
        oob = (lm[..., 0] < -tol) | (lm[..., 0] > w - 1 + tol) | (lm[..., 1] < -tol) | (lm[..., 1] > h - 1 + tol)
        if np.any(oob):
            probs.append("%d landmark(s) outside the image" % int(oob.sum()))
    return probs


def aasce_eval_angles(landmarks: np.ndarray, image_h: int) -> np.ndarray:
    """Port of the official AASCE-2019 angle formula, for label QA only.

    Returns float64 [main, upper, lower] degrees. The product's Cobb code lives
    elsewhere; this exists to cross-check angles.csv against the landmarks.
    """
    pts = np.asarray(landmarks, dtype=np.float64).reshape(-1, 2)
    n = pts.shape[0]
    mid_p_v = (pts[0::2] + pts[1::2]) / 2.0
    left = (pts[0::4] + pts[2::4]) / 2.0
    right = (pts[1::4] + pts[3::4]) / 2.0
    vec = right - left
    vnum = vec.shape[0] - 1
    mod = np.linalg.norm(vec, axis=1)[:, None]
    ang = np.arccos(np.clip((vec @ vec.T) / (mod @ mod.T), 0.0, 1.0))
    pos1 = ang.argmax(axis=1)
    maxt = ang.max(axis=1)
    pos2 = int(maxt.argmax())
    a1 = maxt.max()

    def _is_s(m: np.ndarray) -> bool:
        k = m.shape[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            ll = np.array([(m[i, 1] - m[k - 1, 1]) / (m[0, 1] - m[k - 1, 1])
                           - (m[i, 0] - m[k - 1, 0]) / (m[0, 0] - m[k - 1, 0]) for i in range(k - 2)])
            pair = np.outer(ll, ll)
            return bool(abs(pair.sum() - np.abs(pair).sum()) >= 1e-4)

    if not _is_s(mid_p_v):
        a2 = ang[0, pos2]
        a3 = ang[vnum, pos1[pos2]]
    elif mid_p_v[pos2 * 2, 1] + mid_p_v[pos1[pos2] * 2, 1] < image_h:
        a2 = ang[pos2, : pos2 + 1].max()
        a3 = ang[pos1[pos2], pos1[pos2]: vnum + 1].max()
    else:
        a2 = ang[pos2, : pos2 + 1].max()
        p11 = int(ang[pos2, : pos2 + 1].argmax())
        a3 = ang[p11, : p11 + 1].max()
    del n
    return np.degrees(np.array([a1, a2, a3], dtype=np.float64))


def audit_aasce(root: Optional[str] = None, angle_tol: float = 1.0) -> Tuple[List[str], List[str]]:
    """Run label_problems + angle cross-check over both splits.

    Returns (bad_label_lines, angle_mismatch_lines), each "split/id\\treason".
    """
    import cv2

    aasce_dir, _ = _aasce_dirs(root)
    bad, mism = [], []
    for split in ("train", "test"):
        for s in load_aasce(split, root=root, skip_bad=False):
            im = cv2.imread(s.image_path, cv2.IMREAD_GRAYSCALE)
            hw = im.shape[:2]
            probs = label_problems(s.landmarks, hw)
            if probs:
                bad.append("%s/%s\t%s" % (split, s.id, "; ".join(probs)))
            ref = aasce_eval_angles(s.landmarks, hw[0])
            diff = np.abs(ref - s.angles)
            if np.nanmax(diff) > angle_tol:
                mism.append("%s/%s\tangles.csv=%s official_formula=%s" % (
                    split, s.id, np.round(s.angles, 2).tolist(), np.round(ref, 2).tolist()))
    del aasce_dir
    return bad, mism


# --------------------------------------------------------------------------- Spinal-AI2024


_SAI_FILES = {
    "train": ("Spinal_AI2024_train__annotation.json", "Cobb_spinal-AI2024-train_gt.txt"),
    "test": ("Spinal_AI2024_test_annotation.json", "Cobb_spinal-AI2024-test_gt.txt"),
}


def _sai_root(root: Optional[str]) -> str:
    base = os.path.abspath(root) if root else data_root()
    for cand in (base, os.path.join(base, "spinal_ai2024")):
        if os.path.isdir(os.path.join(cand, "Spinal-AI2024-subset1")) or os.path.isdir(
                os.path.join(cand, "Spinal-AI2024-subset5")):
            return cand
    raise FileNotFoundError("Spinal-AI2024 not found under %r" % base)


def load_spinal_ai2024(split: str, root: Optional[str] = None, limit: Optional[int] = None,
                       require_17: bool = True) -> List[Sample]:
    """Spinal-AI2024: 20,000 SYNTHETIC (diffusion-generated) 512x512 RGB spine X-rays.

    split: "train" (subsets 1-4, 16,000 images) or "test" (subset 5, 4,000).
    Annotations (COCO "text" format, one 4-point polygon per vertebra) are
    machine-generated. Polygon points are [TL, TR, BL, BR] (x, y) pixels,
    which is the contract order; quads are sorted top -> bottom here.

    The number of vertebra quads per image varies (11..21, mostly 16-18) and
    vertebra identity (T1..L5) is NOT given. With ``require_17=True`` (default)
    only images with exactly 17 quads are returned (~42%), so landmarks are
    (17, 4, 2) - but even then quad 0 is not guaranteed to be T1. With
    ``require_17=False`` landmarks are (N, 4, 2).

    angles: float32 3-vector from Cobb_spinal-AI2024-*_gt.txt. Order there is
    regional [PT, MT, TL/L] (column 0 is almost never the largest), which is
    DIFFERENT from AASCE's [main, upper, lower]. Images without an angle row
    get NaN angles.
    """
    if split not in _SAI_FILES:
        raise ValueError("split must be 'train' or 'test', got %r" % split)
    base = _sai_root(root)
    jname, gname = _SAI_FILES[split]
    jpath = os.path.join(base, "annotations", jname)
    if not os.path.exists(jpath):
        import zipfile

        zpath = os.path.join(base, jname.replace(".json", ".zip"))
        with zipfile.ZipFile(zpath) as zf:
            if zf.namelist() != [jname]:
                raise ValueError("unexpected zip contents in %s" % zpath)
            zf.extract(jname, os.path.join(base, "annotations"))
    with open(jpath) as f:
        coco = json.load(f)
    angles: Dict[str, np.ndarray] = {}
    with open(os.path.join(base, gname)) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) == 4:
                angles[parts[0]] = np.asarray([float(x) for x in parts[1:]], dtype=np.float32)
    quads: Dict[int, List[np.ndarray]] = {}
    for a in coco["annotations"]:
        seg = a["segmentation"][0]
        if len(seg) == 8:
            quads.setdefault(a["image_id"], []).append(np.asarray(seg, dtype=np.float32).reshape(4, 2))
    subdirs = [d for d in sorted(os.listdir(base)) if d.startswith("Spinal-AI2024-subset")]
    out: List[Sample] = []
    for im in sorted(coco["images"], key=lambda r: r["id"]):
        q = quads.get(im["id"], [])
        if not q or (require_17 and len(q) != 17):
            continue
        lm = np.stack(q)
        lm = lm[np.argsort(lm[:, :, 1].mean(axis=1))]
        fname = im["file_name"]
        path = None
        for d in subdirs:
            p = os.path.join(base, d, fname)
            if os.path.exists(p):
                path = p
                break
        if path is None:
            continue
        out.append(Sample(
            id=os.path.splitext(fname)[0],
            image_path=path,
            landmarks=lm.astype(np.float32),
            angles=angles.get(fname, np.full(3, np.nan, dtype=np.float32)),
            split=split,
        ))
        if limit is not None and len(out) >= limit:
            break
    return out


# --------------------------------------------------------------------------- CLI


def _main(argv: List[str]) -> int:
    if not argv or argv[0] not in ("audit", "summary"):
        print("usage: training/audit_labels.py {audit|summary} [root]")
        return 2
    root = argv[1] if len(argv) > 1 else None
    if argv[0] == "summary":
        for split in ("train", "test"):
            all_ = load_aasce(split, root, skip_bad=False)
            good = load_aasce(split, root, skip_bad=True)
            print(json.dumps({"split": split, "n": len(all_), "n_clean": len(good)}))
        return 0
    bad, mism = audit_aasce(root)
    aasce_dir, _ = _aasce_dirs(root)
    with open(os.path.join(aasce_dir, "bad_labels.txt"), "w") as f:
        f.write("# AASCE images with landmark errors; skipped by load_aasce(skip_bad=True).\n")
        f.write("# Generated by `python training/audit_labels.py` (cobbtrain.datasets.label_problems).\n")
        f.write("# format: <split>/<id>\\t<reasons>\n")
        for line in bad:
            f.write(line + "\n")
    with open(os.path.join(aasce_dir, "angle_mismatch.txt"), "w") as f:
        f.write("# Informational: angles.csv differs by >1 deg from the official AASCE formula\n")
        f.write("# recomputed from the landmarks (NOT skipped by the loader).\n")
        for line in mism:
            f.write(line + "\n")
    print("bad labels: %d, angle mismatches: %d" % (len(bad), len(mism)))
    for line in bad:
        print("  BAD ", line)
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
