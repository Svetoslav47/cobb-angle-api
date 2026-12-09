"""Train the spine centreline U-Net (method 2: crop and cross-check).

    python training/train_centerline.py --recipe base --cache <dir> --data-root <data> --out <dir> \
        [--epochs 60] [--minutes 28]
        # from ImageNet ResNet18 weights, AASCE train split only (weights/centerline.onnx was made so)
    python training/train_centerline.py --export-only --out <dir>   # ONNX from <out>/centerline_best.pth
    python training/train_centerline.py --recipe framing --init <centerline_best.pth> --cache <dir> \
        --data-root <data> --out <dir> [--minutes 30]
        # fine-tune on AASCE + the non-held-out full-length films with framing, resolution and
        # curve-amplification augmentation (tried once, not adopted; see HANDOFF.md)

The base recipe downloads the torchvision ImageNet ResNet18 weights on first use.
Smoke test: --recipe base --epochs 1 --max-steps 2 --limit-val 4 --val-every 1.

* Validation = ~10% of train chosen by crc32(id) % 10 == 0; model selection by
  the mean absolute error of the upper and lower angles on the validation
  images (clean + 3 fixed degradations each) against measure_curves on the
  ground-truth landmarks.
* Images are cached once at height 1024 (aspect kept) so degrade() runs fast.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cobbtrain.paths import default_runs_root, set_data_root, setup_sys_path  # noqa: E402

setup_sys_path()

from cobbtrain.datasets import load_aasce  # noqa: E402
from cobbtrain.degrade import KINDS, degrade  # noqa: E402
from spinecobb.centerline import codec  # noqa: E402
from spinecobb.centerline.estimator import result_from_prob  # noqa: E402
from spinecobb.geometry import measure_curves  # noqa: E402

CACHE_H = 1024
SEV_P = np.array([0.25, 0.32, 0.25, 0.13, 0.05])
VAL_KINDS = ["defocus_blur", "low_contrast", "combo"]


def is_val(sid: str) -> bool:
    return zlib.crc32(sid.encode()) % 10 == 0


def build_cache(cache: Path):
    cache.mkdir(parents=True, exist_ok=True)
    items = []
    for s in load_aasce("train"):
        f = cache / (str(zlib.crc32(s.id.encode())) + ".npz")
        if not f.exists():
            g = cv2.imread(s.image_path, cv2.IMREAD_GRAYSCALE)
            h, w = g.shape
            sc = CACHE_H / h
            nw = max(8, int(round(w * sc)))
            img = cv2.resize(g, (nw, CACHE_H), interpolation=cv2.INTER_AREA)
            lm = s.landmarks.astype(np.float64).copy()
            lm[..., 0] = (lm[..., 0] + 0.5) * nw / w - 0.5
            lm[..., 1] = (lm[..., 1] + 0.5) * CACHE_H / h - 0.5
            np.savez(f, img=img, lm=lm.astype(np.float32))
        items.append((s.id, str(f)))
    return items


def augment(img: np.ndarray, lm: np.ndarray, rng: np.random.Generator):
    """degrade (70%), crop/pad, flip. Returns uint8 image and landmarks in its pixels."""
    if rng.random() < 0.7:
        kind = KINDS[int(rng.integers(len(KINDS)))]
        sev = int(rng.choice(5, p=SEV_P)) + 1
        img, lm = degrade(img, lm, kind, sev, seed=int(rng.integers(2 ** 31 - 1)))
    lm = np.asarray(lm, np.float64)
    h, w = img.shape[:2]
    x0s, x1s = lm[..., 0].min(), lm[..., 0].max()
    y0s, y1s = lm[..., 1].min(), lm[..., 1].max()
    if rng.random() < 0.5:  # crop that keeps the whole spine
        l = rng.uniform(0, max(0.0, x0s) * 0.9)
        r = w - rng.uniform(0, max(0.0, w - x1s) * 0.9)
        t = rng.uniform(0, max(0.0, y0s) * 0.8)
        b = h - rng.uniform(0, max(0.0, h - y1s) * 0.8)
        l, t, r, b = int(l), int(t), int(math.ceil(r)), int(math.ceil(b))
        if r - l > 32 and b - t > 64:
            img = img[t:b, l:r]
            lm = lm - np.array([l, t])
            h, w = img.shape[:2]
    if rng.random() < 0.3:  # zoom out: pad
        pl, pr = (rng.uniform(0, 0.3, 2) * w).astype(int)
        pt, pb = (rng.uniform(0, 0.15, 2) * h).astype(int)
        val = int(rng.choice([0, int(np.median(img[:, :8])), 255 if rng.random() < 0.1 else 0]))
        img = cv2.copyMakeBorder(img, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=val)
        lm = lm + np.array([pl, pt])
        h, w = img.shape[:2]
    if rng.random() < 0.5:
        img = img[:, ::-1]
        lm = lm.copy()
        lm[..., 0] = (w - 1) - lm[..., 0]  # corner order irrelevant for the targets
    if rng.random() < 0.15:  # mild gamma jitter
        gam = rng.uniform(0.7, 1.4)
        img = (255.0 * (img.astype(np.float32) / 255.0) ** gam).astype(np.uint8)
    return np.ascontiguousarray(img), lm


def sample_tensors(img, lm):
    x, hw = codec.preprocess(img)
    y = codec.make_targets(codec.to_net(lm, hw))
    return x[0], y


class TrainSet:
    """Map-style dataset (module level so DataLoader workers can pickle it)."""

    def __init__(self, its):
        self.its = its

    def __len__(self):
        return len(self.its)

    def __getitem__(self, i):
        import torch

        d = np.load(self.its[i][1])
        rng = np.random.default_rng()
        img, lm = augment(d["img"], d["lm"], rng)
        x, y = sample_tensors(img, lm)
        return torch.from_numpy(x), torch.from_numpy(y)


def _device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _empty_cache(dev):
    import torch
    if dev == "mps":
        torch.mps.empty_cache()
    elif dev.startswith("cuda"):
        torch.cuda.empty_cache()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", default="base", choices=["base", "framing"])
    ap.add_argument("--data-root", default=None, help="data folder (default $SPINECOBB_DATA or ../cobb-angle-data)")
    ap.add_argument("--cache", default=None, help="image cache folder (default <out>/cache)")
    ap.add_argument("--out", default=None, help="output folder (default <runs>/weights/centerline_<recipe>)")
    ap.add_argument("--export-only", action="store_true")
    g = ap.add_argument_group("recipe base")
    g.add_argument("--epochs", type=int, default=60)
    g.add_argument("--minutes", type=float, default=None, help="time budget (default 28 base / 30 framing)")
    g.add_argument("--batch", type=int, default=8)
    g.add_argument("--lr", type=float, default=None, help="default 6e-4 (base) / 2e-4 (framing)")
    g.add_argument("--workers", type=int, default=2)
    g.add_argument("--val-every", type=int, default=3)
    g.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (smoke runs)")
    g.add_argument("--limit-val", type=int, default=0, help="first N validation images only (smoke runs)")
    g = ap.add_argument_group("recipe framing")
    g.add_argument("--init", default=None, help="start checkpoint (centerline_best.pth of a base run)")
    g.add_argument("--epoch-size", type=int, default=480)
    g.add_argument("--max-epochs", type=int, default=60)
    g.add_argument("--seed", type=int, default=2026)
    g.add_argument("--sai-train", type=int, default=0, help="Spinal-AI2024 train images to add (subsets 1-4)")
    g.add_argument("--sai-val", type=int, default=150)
    g.add_argument("--sai-share", type=float, default=0.35, help="share of draws from the Spinal-AI2024 images")
    g.add_argument("--p-blur-gap", type=float, default=0.0)
    g.add_argument("--strong-aug", action="store_true",
                   help="stronger curve amplification (to ~100 deg), torso framing, 250-300 px, + torso_severe val")
    args = ap.parse_args(argv)
    set_data_root(args.data_root)
    if args.out is None:
        args.out = os.path.join(default_runs_root(), "weights", "centerline_" + args.recipe)
    if args.cache is None:
        args.cache = os.path.join(args.out, "cache")
    if args.minutes is None:
        args.minutes = 28.0 if args.recipe == "base" else 30.0
    if args.lr is None:
        args.lr = 6e-4 if args.recipe == "base" else 2e-4
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.export_only:
        export_onnx(out)
        return
    if args.recipe == "framing":
        return main_framing(args)

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from cobbtrain.centerline_net import CenterlineNet

    items = build_cache(Path(args.cache))
    tr = [it for it in items if not is_val(it[0])]
    va = [it for it in items if is_val(it[0])]
    if args.limit_val:
        va = va[:args.limit_val]
    print(f"train {len(tr)} val {len(va)}", flush=True)

    # fixed validation set: (x, gt upper, gt lower, hw)
    val = []
    for sid, f in va:
        d = np.load(f)
        seed = zlib.crc32(sid.encode())
        conds = [(d["img"], d["lm"])] + [degrade(d["img"], d["lm"], k, 3, seed=seed) for k in VAL_KINDS]
        for img, lm in conds:
            r = measure_curves(lm)
            x, hw = codec.preprocess(img)
            val.append((x, r.upper.angle_deg if r.upper else 0.0, r.lower.angle_deg if r.lower else 0.0, hw,
                        codec.make_targets(codec.to_net(lm, hw))[0]))

    dev = _device()
    net = CenterlineNet(pretrained=True).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(tr) / args.batch)
    total = max(steps_per_epoch * args.epochs, args.max_steps or 0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.08)
    dl = DataLoader(TrainSet(tr), batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True,
                    persistent_workers=args.workers > 0)
    pos_w = torch.tensor(4.0, device=dev)

    def loss_fn(logit, y):
        lb = F.binary_cross_entropy_with_logits(logit[:, 0], y[:, 0])
        p = torch.sigmoid(logit[:, 0])
        dice = 1 - (2 * (p * y[:, 0]).sum((1, 2)) + 1) / (p.sum((1, 2)) + y[:, 0].sum((1, 2)) + 1)
        ll = F.binary_cross_entropy_with_logits(logit[:, 1], y[:, 1], pos_weight=pos_w)
        return lb + dice.mean() + 2.0 * ll

    def validate():
        net.eval()
        errs, dices = [], []
        with torch.inference_mode():
            for i in range(0, len(val), 8):
                chunk = val[i:i + 8]
                xb = torch.from_numpy(np.concatenate([c[0] for c in chunk])).to(dev)
                pb = torch.sigmoid(net(xb)).cpu().numpy()
                for c, p in zip(chunk, pb):
                    res = result_from_prob(p, c[3])
                    u = res.upper.angle_deg if res.upper else 0.0
                    lo = res.lower.angle_deg if res.lower else 0.0
                    errs.append((abs(u - c[1]), abs(lo - c[2])))
                    m = p[0] > 0.5
                    dices.append(2 * (m & (c[4] > 0.5)).sum() / max(m.sum() + (c[4] > 0.5).sum(), 1))
        net.train()
        e = np.array(errs)
        return float(e.mean()), float(e[:, 0].mean()), float(e[:, 1].mean()), float(np.mean(dices))

    t0 = time.time()
    best = float("inf")
    log = []
    stop = False
    for ep in range(args.epochs):
        net.train()
        tl, nb = 0.0, 0
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            loss = loss_fn(net(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl += float(loss.detach())
            nb += 1
            if (time.time() - t0) / 60 > args.minutes or (args.max_steps and nb >= args.max_steps):
                stop = True
                break
        msg = {"epoch": ep + 1, "loss": tl / max(nb, 1), "min": (time.time() - t0) / 60}
        if (ep + 1) % args.val_every == 0 or ep + 1 == args.epochs or stop:
            mae, mu, ml, dice = validate()
            msg.update({"val_mae": mae, "val_upper": mu, "val_lower": ml, "val_dice": dice})
            torch.save({"model": net.state_dict(), "epoch": ep + 1, "val": msg}, out / "centerline_last.pth")
            if mae < best:
                best = mae
                torch.save({"model": net.state_dict(), "epoch": ep + 1, "val": msg}, out / "centerline_best.pth")
                msg["best"] = True
        log.append(msg)
        print(json.dumps(msg), flush=True)
        if stop:
            print("stopped: time budget or --max-steps reached", flush=True)
            break
    (out / "train_log.json").write_text(json.dumps(log, indent=1))
    print(f"done in {(time.time() - t0) / 60:.1f} min, best val MAE {best:.2f}", flush=True)
    export_onnx(out)


def export_onnx(out: Path):
    import onnxruntime as ort
    import torch

    from cobbtrain.centerline_net import CenterlineExport, load_centerline_net

    net = load_centerline_net(str(out / "centerline_best.pth"), device="cpu")
    wrap = CenterlineExport(net).eval()
    x = torch.randn(1, 1, codec.INPUT_H, codec.INPUT_W)
    path = out / "centerline.onnx"
    torch.onnx.export(wrap, x, str(path), input_names=["image"], output_names=["prob"], opset_version=17,
                      dynamic_axes={"image": {0: "batch"}, "prob": {0: "batch"}}, dynamo=False)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = wrap(x).numpy()
    got = sess.run(None, {"image": x.numpy()})[0]
    print(f"onnx export {path} ({path.stat().st_size / 1e6:.1f} MB), max |onnx - torch| = "
          f"{np.abs(ref - got).max():.2e}", flush=True)


# =============================================================================== recipe "framing"
CL_WORK_H = 1100  # images are brought to at most this height before augmentation (net input is 512 tall)
R2_GROUPS = ("clean", "degraded", "severe", "film", "film_small", "torso_severe", "sai")
SAI_VAL_SALT = "r4-sai-val"


def sai_items(cache: str, n_train: int, n_val: int, seed: int = 2026):
    """Spinal-AI2024 TRAIN images (subsets 1-4 only; 17-quad labels) as training Items.
    Validation ids are chosen by crc32(salt|id) and never trained on."""
    from cobbtrain.augment_curve import largest_curve
    from cobbtrain.datasets import load_spinal_ai2024
    from cobbtrain.train.film_aug import Item, _cache_one

    samples = [s for s in load_spinal_ai2024("train") if "subset5" not in s.image_path.lower()]
    order = sorted(samples, key=lambda s: zlib.crc32((SAI_VAL_SALT + "|" + s.id).encode()))
    va, tr = order[:n_val], order[n_val:n_val + n_train]
    out = []
    for group in (tr, va):
        its = []
        for s in group:
            pth, lm = _cache_one(s.image_path, s.landmarks, cache, "s_%s" % s.id, 1536)
            its.append(Item(s.id, "sai", pth, lm, largest_curve(lm)))
        out.append(its)
    return out[0], out[1]


def blur_gap(img: np.ndarray, lm: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Blur a band of 3-7 consecutive vertebrae (soft edges); the target stays continuous."""
    n = lm.shape[0]
    a = int(rng.integers(1, max(2, n - 4)))
    b = min(n - 1, a + int(rng.integers(3, 8)))
    y0, y1 = float(lm[a, :, 1].min()), float(lm[b, :, 1].max())
    sig = float(rng.uniform(1.5, 4.0)) * max(1.0, img.shape[0] / 500.0)
    bl = cv2.GaussianBlur(img, (0, 0), sig)
    yy = np.arange(img.shape[0], dtype=np.float32)
    ramp = max(3.0, 0.15 * (y1 - y0))
    al = np.clip(np.minimum((yy - y0 + ramp) / ramp, (y1 + ramp - yy) / ramp), 0, 1)[:, None]
    if rng.random() < 0.5:   # sometimes also wash out contrast in the band
        bl = (bl.astype(np.float32) * 0.6 + float(bl.mean()) * 0.4)
    out = img.astype(np.float32) * (1 - al) + bl.astype(np.float32) * al
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _shrink(img: np.ndarray, lm: np.ndarray, max_h: int = CL_WORK_H):
    h, w = img.shape[:2]
    if h <= max_h:
        return img, lm
    sc = max_h / float(h)
    nw = max(8, int(round(w * sc)))
    out = cv2.resize(img, (nw, max_h), interpolation=cv2.INTER_AREA)
    l2 = np.asarray(lm, np.float64).copy()
    l2[..., 0] = (l2[..., 0] + 0.5) * nw / w - 0.5
    l2[..., 1] = (l2[..., 1] + 0.5) * max_h / h - 0.5
    return out, l2.astype(np.float32)


class FilmSet:
    """Weighted draws over AASCE train + training films with the framing augmentation."""

    def __init__(self, items, probs, epoch_size: int, seed: int, cfg=None, p_blur_gap: float = 0.0):
        self.items, self.probs, self.n, self.seed = list(items), np.asarray(probs), int(epoch_size), int(seed)
        self.epoch = 0
        self.cfg = cfg
        self.p_blur_gap = float(p_blur_gap)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        import copy

        import torch

        from cobbtrain.train.film_aug import FilmAug, load_image, make_sample

        rng = np.random.default_rng([self.seed, self.epoch, i])
        it = self.items[int(rng.choice(len(self.items), p=self.probs))]
        img, lm = _shrink(load_image(it), it.lm)
        it2 = copy.copy(it)
        it2.lm = lm
        img, lm, _ = make_sample(it2, rng, self.cfg or FilmAug(), img=img)
        lm = np.asarray(lm, np.float64)
        if self.p_blur_gap and rng.random() < self.p_blur_gap and lm.shape[0] >= 8:
            img = blur_gap(img, lm, rng)
        h, w = img.shape[:2]
        if rng.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
            lm = lm.copy()
            lm[..., 0] = (w - 1) - lm[..., 0]
            lm = lm[:, [1, 0, 3, 2]]
        x, y = sample_tensors(img, lm)
        return torch.from_numpy(x), torch.from_numpy(y)


def _extent_err(res, lm: np.ndarray) -> tuple:
    """(top, bottom) error of the decoded line ends vs T1 superior / L5 inferior endplate
    midpoints, in vertebra spacings along y (positive = line too long)."""
    lm = np.asarray(lm, np.float64)
    c = lm.mean(axis=1)
    sp = float(np.median(np.abs(np.diff(c[:, 1]))))
    top = 0.5 * (lm[0, 0, 1] + lm[0, 1, 1])
    bot = 0.5 * (lm[-1, 2, 1] + lm[-1, 3, 1])
    if res.points is None or len(res.points) < 2:
        return 17.0, 17.0
    return float((top - res.points[0, 1]) / sp), float((res.points[-1, 1] - bot) / sp)


def main_framing(args):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from cobbtrain.centerline_net import load_centerline_net
    from cobbtrain.train.film_aug import assign_weights, build_items, validation_cases

    if not args.init:
        raise SystemExit("--recipe framing needs --init <centerline_best.pth>")
    args.workers = min(args.workers, 2)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    a_tr, a_va, f_tr, f_va = build_items(args.cache, aasce_val_fn=is_val)
    if args.limit_val:
        a_va, f_va = a_va[:args.limit_val], f_va[:1]
    print("aasce train %d val %d | films train %d val %d" % (len(a_tr), len(a_va), len(f_tr), len(f_va)), flush=True)
    items = a_tr + f_tr
    probs = assign_weights(items)
    s_va = []
    if args.sai_train:
        s_tr, s_va = sai_items(args.cache, args.sai_train, args.sai_val)
        ps = np.full(len(s_tr), args.sai_share / len(s_tr))
        probs = np.concatenate([probs * (1 - args.sai_share), ps])
        items = items + s_tr
        print("SAI train %d (share %.2f) val %d" % (len(s_tr), args.sai_share, len(s_va)), flush=True)
    from cobbtrain.train.film_aug import FilmAug, load_image as _load_item
    cfg = (FilmAug(p_curve=0.5, k_range=(1.2, 3.0), curve_target=(65.0, 100.0), film_modes=(0.2, 0.6, 0.2),
                   small_width=(250, 300), p_small_film=0.6) if args.strong_aug else FilmAug())
    vcases = list(validation_cases(a_va, f_va, torso_severe=args.strong_aug))
    vcases += [("sai", it.id, _load_item(it), it.lm) for it in s_va]
    cases = []
    for g, sid, img, lm in vcases:
        img, lm = _shrink(img, lm)
        r = measure_curves(lm)
        x, hw = codec.preprocess(img)
        cases.append((g, x, r.upper.angle_deg if r.upper else 0.0, r.lower.angle_deg if r.lower else 0.0, hw, lm))
    print("validation cases: %s" % {g: sum(c[0] == g for c in cases) for g in R2_GROUPS}, flush=True)

    dev = _device()
    net = load_centerline_net(args.init, device=dev)
    net.train()
    pos_w = torch.tensor(4.0, device=dev)

    def loss_fn(logit, y):
        lb = F.binary_cross_entropy_with_logits(logit[:, 0], y[:, 0])
        p = torch.sigmoid(logit[:, 0])
        dice = 1 - (2 * (p * y[:, 0]).sum((1, 2)) + 1) / (p.sum((1, 2)) + y[:, 0].sum((1, 2)) + 1)
        ll = F.binary_cross_entropy_with_logits(logit[:, 1], y[:, 1], pos_weight=pos_w)
        return lb + dice.mean() + 2.0 * ll

    def validate():
        net.eval()
        per = {g: [] for g in R2_GROUPS}
        with torch.inference_mode():
            for i in range(0, len(cases), 8):
                chunk = cases[i:i + 8]
                xb = torch.from_numpy(np.concatenate([c[1] for c in chunk])).to(dev)
                pb = torch.sigmoid(net(xb)).float().cpu().numpy()
                for c, p in zip(chunk, pb):
                    res = result_from_prob(p, c[4])
                    u = res.upper.angle_deg if res.upper else 0.0
                    lo = res.lower.angle_deg if res.lower else 0.0
                    et, eb = _extent_err(res, c[5])
                    per[c[0]].append((abs(u - c[2]), abs(lo - c[3]), et, eb))
        net.train()
        rep, scores = {}, []
        for g, rows in per.items():
            if not rows:
                continue
            a = np.array(rows)
            mae = float(a[:, :2].mean())
            ext = float(np.abs(a[:, 2:]).mean())
            sc = mae + 2.0 * ext
            rep[g] = {"mae": mae, "upper": float(a[:, 0].mean()), "lower": float(a[:, 1].mean()),
                      "top_err_sp": float(a[:, 2].mean()), "bottom_err_sp": float(a[:, 3].mean()),
                      "abs_extent_sp": ext, "score": sc}
            scores.append(sc)
        return float(np.mean(scores)), rep

    def fmt(sc, rep):
        return "score %.2f | " % sc + " | ".join(
            "%s mae %.2f top %+.2f bot %+.2f" % (g, r["mae"], r["top_err_sp"], r["bottom_err_sp"]) for g, r in rep.items())

    t0 = time.time()
    s0, r0 = validate()
    print("init %s: %s [%.0fs]" % (args.init, fmt(s0, r0), time.time() - t0), flush=True)
    log = [{"epoch": 0, "score": s0, "val": r0}]
    best = s0
    best_epoch = 0
    ds = FilmSet(items, probs, args.epoch_size, args.seed, cfg=cfg, p_blur_gap=args.p_blur_gap)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = args.epoch_size // args.batch
    total = {"n": args.max_steps or steps_per_epoch * args.max_epochs}

    def lr_at(step):
        warm = 50
        if step < warm:
            return args.lr * (step + 1) / warm
        p = min(1.0, (step - warm) / max(1, total["n"] - warm))
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))

    step = 0
    t_train = 0.0
    for ep in range(1, args.max_epochs + 1):
        ds.epoch = ep
        dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, drop_last=True)
        te = time.time()
        tl, nb = 0.0, 0
        for xb, yb in dl:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            xb, yb = xb.to(dev), yb.to(dev)
            loss = loss_fn(net(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl += float(loss.detach())
            nb += 1
            step += 1
            if step == 15 and not args.max_steps:
                per = (time.time() - te) / 15.0
                total["n"] = int(min(steps_per_epoch * args.max_epochs, args.minutes * 60.0 / per))
                print("  %.2fs/step -> schedule %d steps (~%d epochs)" % (per, total["n"], total["n"] // steps_per_epoch),
                      flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        t_train += time.time() - te
        sc, rep = validate()
        ck = {"model": net.state_dict(), "epoch": ep, "val": {"score": sc, **{g: r for g, r in rep.items()}}}
        torch.save(ck, out / "centerline_last.pth")
        msg = {"epoch": ep, "loss": tl / max(nb, 1), "min": (time.time() - t0) / 60, "score": sc, "val": rep}
        if sc < best:
            best, best_epoch = sc, ep
            torch.save(ck, out / "centerline_best.pth")
            msg["best"] = True
        log.append(msg)
        (out / "train_log.json").write_text(json.dumps(log, indent=1))
        print("epoch %d loss %.4f [%.1f min] %s%s" % (ep, msg["loss"], msg["min"], fmt(sc, rep),
                                                      "  *best*" if msg.get("best") else ""), flush=True)
        _empty_cache(dev)
        if args.max_steps or step >= total["n"] or t_train > args.minutes * 60.0:
            break
    print("done: best epoch %d score %.3f (epoch 0 = init %.3f)" % (best_epoch, best, s0), flush=True)
    if best_epoch > 0:
        export_onnx(out)
    else:
        print("no improvement over the initial weights; no ONNX written", flush=True)


if __name__ == "__main__":
    main()
