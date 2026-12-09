#!/usr/bin/env python
"""Fine-tune the vertebra corner (landmark) network.

Two recipes (HANDOFF.md, "How each model was made", says which file came from which):

  degrade   AASCE train split minus a hash-held-out ~10% validation set, with
            image degradations (cobbtrain.degrade) and, with --p-photo > 0, the
            phone-photo augmentation (cobbtrain.train.photo_aug). The checkpoint
            is selected by a validation score averaged over clean and degraded
            (and, with --p-photo, photo) versions of the validation images.
            weights/landmark.onnx and weights/landmark_photo.onnx were made with it.
  framing   AASCE train + the full-length films that are not held out, with
            framing (whole / torso / tight), downscaling and curve
            amplification (cobbtrain.train.film_aug). Needs --cache. Not used by
            any released model (both runs with it were rejected).

Neither recipe ever loads the AASCE test split or the held-out films.

  python training/finetune_landmarks.py --recipe degrade --init <model_last.pth> \\
      --data-root <data> --out <dir> --epochs 4 --time-budget-min 28
  python training/finetune_landmarks.py --recipe degrade --init <model_ft.pth> --p-photo 0.5 ...
  python training/finetune_landmarks.py --recipe framing --init <pth> --cache <dir> --minutes 70 ...

Smoke test: add --max-iters 3 --skip-baseline-val (degrade) or --max-iters 3 (framing).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cobbtrain.paths import default_runs_root, rel_or_abs, set_data_root, setup_sys_path, upstream_weights  # noqa: E402

setup_sys_path()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

VAL_SEVERITIES = (2, 4)


def _torch():
    import torch
    return torch


def default_device() -> str:
    torch = _torch()
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def empty_cache(device: str) -> None:
    torch = _torch()
    if device == "mps":
        torch.mps.empty_cache()
    elif device.startswith("cuda"):
        torch.cuda.empty_cache()


def load_base(path: Path):
    torch = _torch()
    from cobbtrain.landmark_net import SpineNet
    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model = SpineNet()
    model.load_state_dict(state, strict=True)
    return model


def set_train_mode(model, bn: str) -> None:
    torch = _torch()
    model.train()
    if bn == "frozen":
        for m in model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()  # use and keep the checkpoint's running statistics


def val_conditions(sample_id: str, idx: int):
    """Clean + two degraded versions per held-out image: kinds cycle through
    KINDS by image index, one at severity 2 and one at severity 4."""
    from cobbtrain.degrade import KINDS
    k1 = KINDS[(2 * idx) % len(KINDS)]
    k2 = KINDS[(2 * idx + 1) % len(KINDS)]
    return [("clean", 0), (k1, VAL_SEVERITIES[0]), (k2, VAL_SEVERITIES[1])]


def validate(model, val_samples, device: str, photo: bool = False):
    from cobbtrain.degrade import degrade
    from cobbtrain.train.dataset import read_bgr
    from cobbtrain.train.metrics import aggregate, image_metrics, predict_with_model, selection_score, stable_seed
    model.eval()
    clean_rows, deg_rows, photo_rows = [], [], []
    for idx, s in enumerate(val_samples):
        img0 = read_bgr(s.image_path)
        for kind, sev in val_conditions(s.id, idx):
            if kind == "clean":
                img, gt = img0, s.landmarks
            else:
                img, gt = degrade(img0, s.landmarks, kind, sev, seed=stable_seed("val", s.id, kind, sev))
            pred = predict_with_model(model, img, device)
            m = image_metrics(pred, np.asarray(gt), img.shape[0])
            (clean_rows if kind == "clean" else deg_rows).append(m)
        if photo:
            from cobbtrain.train.photo_aug import photo_augment
            for v in range(2):
                img, gt, _ = photo_augment(img0, s.landmarks, np.random.default_rng(stable_seed("valphoto", s.id, v)),
                                           p_raw=0.0)
                pred = predict_with_model(model, img, device)
                photo_rows.append(image_metrics(pred, np.asarray(gt), img.shape[0]))
    c, d = aggregate(clean_rows), aggregate(deg_rows)
    if photo:
        ph = aggregate(photo_rows)
        score = (selection_score(c) + selection_score(d) + selection_score(ph)) / 3.0
        return {"clean": c, "degraded": d, "photo": ph, "score": score}
    score = 0.5 * (selection_score(c) + selection_score(d))
    return {"clean": c, "degraded": d, "score": score}


def fmt_val(v) -> str:
    c, d = v["clean"], v["degraded"]
    extra = ""
    if "photo" in v:
        p = v["photo"]
        extra = " | photo lm %.4f ang %.2f curves %.2f/%.2f shift %d" % (
            p["lm_err_mean_frac"], p["aasce_mae_mean"], p["upper_mae"], p["lower_mae"], p["shifted"])
    return ("score %.3f | clean lm %.4f ang %.2f curves %.2f/%.2f shift %d | "
            "deg lm %.4f ang %.2f curves %.2f/%.2f shift %d" % (
                v["score"], c["lm_err_mean_frac"], c["aasce_mae_mean"], c["upper_mae"], c["lower_mae"], c["shifted"],
                d["lm_err_mean_frac"], d["aasce_mae_mean"], d["upper_mae"], d["lower_mae"], d["shifted"])) + extra


def lr_schedule(lr: float, min_lr_frac: float, warmup: int, total: int):
    """Linear warm-up, then cosine decay to min_lr_frac * lr at ``total``."""
    def lr_at(it: int) -> float:
        if it < warmup:
            return lr * (it + 1) / warmup
        p = (it - warmup) / max(1, total - warmup)
        return lr * (min_lr_frac + (1 - min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))
    return lr_at


# =============================================================================== recipe "degrade"
def main_degrade(args) -> int:
    torch = _torch()
    from torch.utils.data import DataLoader

    from cobbtrain.datasets import load_aasce
    from cobbtrain.train.augment import AugConfig
    from cobbtrain.train.dataset import LandmarkTrainDataset, collate, split_train_val
    from cobbtrain.train.losses import LossAll

    torch.manual_seed(args.seed)
    out_dir = Path(args.out)
    run_dir = out_dir / "runs" / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    samples = load_aasce("train", skip_bad=True)
    tr, va = split_train_val(samples)
    if args.limit_val:
        va = va[:args.limit_val]
    print("train %d  val %d  (test split not loaded)" % (len(tr), len(va)), flush=True)

    aug = AugConfig(p_degrade=args.p_degrade, p_photo=args.p_photo)
    photo_val = args.p_photo > 0
    ds = LandmarkTrainDataset(tr, aug=aug, seed=args.seed)
    loader_kw = dict(batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=collate,
                     num_workers=args.workers)
    if args.workers > 0:
        loader_kw["prefetch_factor"] = 2

    init = Path(upstream_weights(args.init))
    model = load_base(init).to(device)
    criterion = LossAll()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    iters_per_epoch = len(tr) // args.batch_size
    total_iters = args.max_iters if args.max_iters else args.epochs * iters_per_epoch
    lr_at = lr_schedule(args.lr, args.min_lr_frac, args.warmup_iters, total_iters)

    history = {"args": vars(args), "init": str(init), "epochs": []}
    best_score, best_epoch = float("inf"), 0
    if not args.skip_baseline_val:
        t0 = time.time()
        v0 = validate(model, va, device, photo=photo_val)
        print("epoch 0 (start weights) val: %s  [%.0fs]" % (fmt_val(v0), time.time() - t0), flush=True)
        history["baseline_val"] = v0
        best_score = v0["score"]

    start = time.time()
    it = 0
    epoch = 0
    stop = False
    while not stop:
        epoch += 1
        if not args.max_iters and epoch > args.epochs:
            break
        ds.set_epoch(epoch)
        loader = DataLoader(ds, **loader_kw)
        set_train_mode(model, args.bn)
        ep_t0 = time.time()
        sums = {"loss": 0.0, "hm": 0.0, "wh": 0.0, "off": 0.0}
        n = 0
        for batch in loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(it)
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(batch["input"])
            loss, parts = criterion(out, batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            li = float(loss.detach())
            if not math.isfinite(li):
                raise RuntimeError("non-finite loss at iter %d" % it)
            sums["loss"] += li
            for k in parts:
                sums[k] += parts[k]
            n += 1
            it += 1
            if it % 25 == 0 or args.max_iters:
                print("  ep %d it %d/%d loss %.4f (hm %.3f wh %.3f off %.3f) lr %.2e  %.2fs/it" % (
                    epoch, it, total_iters, sums["loss"] / n, sums["hm"] / n, sums["wh"] / n, sums["off"] / n,
                    lr_at(it), (time.time() - ep_t0) / n), flush=True)
            if args.max_iters and it >= args.max_iters:
                stop = True
                break
        train_time = time.time() - ep_t0
        ckpt_path = run_dir / ("epoch_%02d.pth" % epoch)
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, str(ckpt_path))
        v_t0 = time.time()
        v = validate(model, va, device, photo=photo_val)
        rec = {"epoch": epoch, "iters": it, "train_loss": sums["loss"] / max(n, 1),
               "parts": {k: sums[k] / max(n, 1) for k in ("hm", "wh", "off")},
               "train_time_s": train_time, "val_time_s": time.time() - v_t0, "val": v,
               "checkpoint": str(ckpt_path)}
        history["epochs"].append(rec)
        improved = v["score"] < best_score
        if improved:
            best_score, best_epoch = v["score"], epoch
        history["best_epoch"] = best_epoch
        history["best_score"] = best_score
        history["elapsed_s"] = time.time() - start
        (run_dir / "history.json").write_text(json.dumps(history, indent=1))
        print("epoch %d train loss %.4f [%.0fs] val: %s [%.0fs]%s" % (
            epoch, rec["train_loss"], train_time, fmt_val(v), rec["val_time_s"], "  *best*" if improved else ""),
            flush=True)
        empty_cache(device)
        elapsed = time.time() - start
        per_epoch = elapsed / epoch
        if not args.max_iters and elapsed + per_epoch > args.time_budget_min * 60:
            print("stopping: time budget (%.1f min elapsed, %.1f min/epoch)" % (elapsed / 60, per_epoch / 60))
            break

    print("best epoch %d score %.3f (epoch 0 = start weights)" % (best_epoch, best_score), flush=True)
    if best_epoch > 0:
        src = run_dir / ("epoch_%02d.pth" % best_epoch)
        shutil.copyfile(str(src), str(out_dir / args.save_name))
        (out_dir / "selection.json").write_text(json.dumps(
            {"recipe": "degrade", "run": args.tag, "best_epoch": best_epoch, "best_score": best_score,
             "source": str(src), "init": str(init)}, indent=1))
        print("wrote %s" % (out_dir / args.save_name))
    else:
        print("no epoch beat the start weights; nothing written")
    return 0


# =============================================================================== recipe "framing"
GROUPS = ("clean", "degraded", "severe", "film", "film_small", "torso_severe")
SHIFT_PENALTY = 20.0  # score units per fraction of images with a level shift


def validate_framing(model, cases, device: str):
    """Per-group metrics on the fixed validation cases (cobbtrain.train.film_aug.validation_cases)."""
    from cobbtrain.augment_curve import largest_curve
    from cobbtrain.train.film_aug import largest_signed
    from cobbtrain.train.metrics import aggregate, image_metrics, predict_with_model, selection_score

    model.eval()
    rows = {g: [] for g in GROUPS}
    signed = {"severe": [], "real_severe": []}
    for group, sid, g, lm in cases:
        img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        pred = predict_with_model(model, img, device)
        m = image_metrics(pred, np.asarray(lm), img.shape[0])
        rows[group].append(m)
        if group == "severe":
            signed["severe"].append(largest_signed(pred, lm))
        if group == "clean" and largest_curve(lm) >= 55.0:
            signed["real_severe"].append(largest_signed(pred, lm))
    out = {"groups": {}}
    scores = []
    for gname in GROUPS:
        if not rows[gname]:
            continue
        agg = aggregate(rows[gname])
        both10 = float(np.mean([(r["upper_ae"] <= 10) and (r["lower_ae"] <= 10) for r in rows[gname]]) * 100)
        agg["both_within10"] = both10
        sc = selection_score(agg) + SHIFT_PENALTY * agg["shifted"] / agg["n"]
        agg["score"] = sc
        out["groups"][gname] = agg
        scores.append(sc)
    out["signed_largest"] = {k: (float(np.mean(v)) if v else None) for k, v in signed.items()}
    out["n_signed"] = {k: len(v) for k, v in signed.items()}
    out["score"] = float(np.mean(scores))
    return out


def fmt_framing(v) -> str:
    parts = ["score %.2f" % v["score"]]
    for g, a in v["groups"].items():
        parts.append("%s ang %.2f cur %.1f/%.1f sh %d b10 %.0f" % (g, a["aasce_mae_mean"], a["upper_mae"],
                                                                 a["lower_mae"], a["shifted"], a["both_within10"]))
    sl = v["signed_largest"]
    parts.append("signed sev %s real %s" % (("%.2f" % sl["severe"]) if sl["severe"] is not None else "-",
                                           ("%.2f" % sl["real_severe"]) if sl["real_severe"] is not None else "-"))
    return " | ".join(parts)


def main_framing(args) -> int:
    torch = _torch()
    from torch.utils.data import DataLoader

    from cobbtrain.train.dataset import collate
    from cobbtrain.train.film_aug import FilmAug, LandmarkFilmDataset, assign_weights, build_items, validation_cases
    from cobbtrain.train.losses import LossAll

    if not args.cache:
        raise SystemExit("--recipe framing needs --cache <dir> (image cache, written on first use)")
    workers = min(args.workers, 2)
    torch.manual_seed(args.seed)
    out_dir = Path(args.out)
    run_dir = out_dir / "runs" / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    a_tr, a_va, f_tr, f_va = build_items(args.cache)
    if args.limit_val:
        a_va, f_va = a_va[:args.limit_val], f_va[:max(1, args.limit_val // 5)]
    print("aasce train %d val %d | films train %d val %d (film hold-out and AASCE test never loaded)"
          % (len(a_tr), len(a_va), len(f_tr), len(f_va)), flush=True)
    items = a_tr + f_tr
    probs = assign_weights(items)
    cases = validation_cases(a_va, f_va, torso_severe=args.torso_severe_val)
    print("validation cases: %s" % {g: sum(c[0] == g for c in cases) for g in GROUPS}, flush=True)

    history = {"args": vars(args), "init_val": {}, "epochs": []}
    cands = [upstream_weights(args.init)] + [p for p in (args.init_candidates or "").split(",") if p]
    best_init, best_v = None, None
    for path in cands:
        m = load_base(Path(path)).to(device)
        t0 = time.time()
        v = validate_framing(m, cases, device)
        history["init_val"][path] = v
        print("start candidate %s: %s [%.0fs]" % (path, fmt_framing(v), time.time() - t0), flush=True)
        if best_v is None or v["score"] < best_v["score"]:
            best_init, best_v = path, v
        del m
        empty_cache(device)
    print("starting from %s" % best_init, flush=True)
    history["init"] = best_init
    model = load_base(Path(best_init)).to(device)
    best_score, best_epoch = best_v["score"], 0
    if args.baseline_score is not None:
        best_score = args.baseline_score

    ds = LandmarkFilmDataset(items, probs, args.epoch_size, seed=args.seed + len(args.tag),
                             cfg=FilmAug(p_clean=args.p_clean, p_curve=args.p_curve, k_range=(1.2, args.k_max),
                                         curve_target=(65.0, args.curve_target_max),
                                         film_modes=tuple(float(x) for x in args.film_modes.split(",")),
                                         small_width=tuple(int(x) for x in args.small_width.split(",")),
                                         p_small=args.p_small, p_small_film=args.p_small_film))
    loader_kw = dict(batch_size=args.batch_size, shuffle=False, drop_last=True, collate_fn=collate,
                     num_workers=workers)
    if workers > 0:
        loader_kw["prefetch_factor"] = 2
    criterion = LossAll()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    iters_per_epoch = args.epoch_size // args.batch_size
    # schedule length estimated from the time budget after the first 25 iterations
    sched = {"total": args.max_iters or iters_per_epoch * args.max_epochs}

    def lr_at(it: int) -> float:
        return lr_schedule(args.lr, args.min_lr_frac, args.warmup_iters, sched["total"])(it)

    train_time = 0.0
    it = 0
    for epoch in range(1, args.max_epochs + 1):
        ds.set_epoch(epoch)
        loader = DataLoader(ds, **loader_kw)
        set_train_mode(model, args.bn)
        ep_t0 = time.time()
        sums = {"loss": 0.0, "hm": 0.0, "wh": 0.0, "off": 0.0}
        n = 0
        for batch in loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(it)
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(batch["input"])
            loss, parts = criterion(out, batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            li = float(loss.detach())
            if not math.isfinite(li):
                raise RuntimeError("non-finite loss at iter %d" % it)
            sums["loss"] += li
            for k in parts:
                sums[k] += parts[k]
            n += 1
            it += 1
            if it == 25 and not args.max_iters:
                per_it = (time.time() - ep_t0) / 25.0
                sched["total"] = int(min(iters_per_epoch * args.max_epochs, args.minutes * 60.0 / per_it))
                print("  %.2fs/it -> schedule %d iterations (~%d epochs)" % (
                    per_it, sched["total"], sched["total"] // iters_per_epoch), flush=True)
            if it % 50 == 0 or args.max_iters:
                print("  ep %d it %d/%d loss %.4f (hm %.3f wh %.3f off %.3f) lr %.2e  %.2fs/it" % (
                    epoch, it, sched["total"], sums["loss"] / n, sums["hm"] / n, sums["wh"] / n, sums["off"] / n,
                    lr_at(it), (time.time() - ep_t0) / n), flush=True)
            if args.max_iters and it >= args.max_iters:
                break
        ep_time = time.time() - ep_t0
        train_time += ep_time
        ckpt_path = run_dir / ("epoch_%02d.pth" % epoch)
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, str(ckpt_path))
        v_t0 = time.time()
        v = validate_framing(model, cases, device)
        rec = {"epoch": epoch, "iters": it, "train_loss": sums["loss"] / max(n, 1),
               "parts": {k: sums[k] / max(n, 1) for k in ("hm", "wh", "off")},
               "train_time_s": ep_time, "val_time_s": time.time() - v_t0, "val": v, "checkpoint": str(ckpt_path)}
        history["epochs"].append(rec)
        improved = v["score"] < best_score
        if improved:
            best_score, best_epoch = v["score"], epoch
        history["best_epoch"], history["best_score"] = best_epoch, best_score
        (run_dir / "history.json").write_text(json.dumps(history, indent=1))
        print("epoch %d loss %.4f [%.0fs] val: %s [%.0fs]%s" % (epoch, rec["train_loss"], ep_time, fmt_framing(v),
                                                                rec["val_time_s"], "  *best*" if improved else ""),
              flush=True)
        empty_cache(device)
        if args.max_iters or it >= sched["total"] or train_time + ep_time > args.minutes * 60.0:
            break

    print("best epoch %d score %.3f (epoch 0 = start checkpoint %s)" % (best_epoch, best_score, best_init),
          flush=True)
    sel = {"recipe": "framing", "init": best_init, "best_epoch": best_epoch, "best_score": best_score}
    if best_epoch > 0:
        src = run_dir / ("epoch_%02d.pth" % best_epoch)
        shutil.copyfile(str(src), str(out_dir / args.save_name))
        sel["source"] = str(src)
        print("wrote %s" % (out_dir / args.save_name), flush=True)
    (out_dir / "selection.json").write_text(json.dumps(sel, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", required=True, choices=["degrade", "framing"])
    ap.add_argument("--init", default=None,
                    help="start checkpoint (.pth state dict); default $COBB_UPSTREAM_WEIGHTS (the upstream model)")
    ap.add_argument("--data-root", default=None, help="data folder (default $SPINECOBB_DATA or ../cobb-angle-data)")
    ap.add_argument("--out", default=None, help="output folder (default <runs>/weights/<recipe>_<tag>)")
    ap.add_argument("--tag", default="main", help="sub-folder name under <out>/runs/")
    ap.add_argument("--save-name", default="model_ft.pth", help="file name of the selected checkpoint in --out")
    ap.add_argument("--device", default=None, help="cuda | mps | cpu (default: the fastest available)")
    ap.add_argument("--seed", type=int, default=None, help="default 317 (degrade) / 2026 (framing)")
    ap.add_argument("--lr", type=float, default=None, help="default 3e-5 (degrade) / 5e-5 (framing)")
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup-iters", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--bn", choices=["frozen", "train"], default="frozen")
    ap.add_argument("--max-iters", type=int, default=0, help="stop after this many iterations (smoke runs)")
    ap.add_argument("--limit-val", type=int, default=0, help="use only the first N validation images (smoke runs)")
    g = ap.add_argument_group("recipe degrade")
    g.add_argument("--epochs", type=int, default=8)
    g.add_argument("--time-budget-min", type=float, default=35.0,
                   help="stop before an epoch that would end past this many minutes")
    g.add_argument("--p-degrade", type=float, default=0.65)
    g.add_argument("--p-photo", type=float, default=0.0,
                   help="share of training samples run through the phone-photo augmentation instead")
    g.add_argument("--skip-baseline-val", action="store_true",
                   help="do not score the start weights (the first epoch is then kept even if worse)")
    g = ap.add_argument_group("recipe framing")
    g.add_argument("--cache", default=None, help="image cache folder (written on first use)")
    g.add_argument("--init-candidates", default=None,
                   help="comma list of more start checkpoints; the one with the best validation score is used")
    g.add_argument("--minutes", type=float, default=50.0, help="training-time budget (excluding validation)")
    g.add_argument("--max-epochs", type=int, default=20)
    g.add_argument("--epoch-size", type=int, default=500)
    g.add_argument("--p-clean", type=float, default=0.2, help="share of samples left unaugmented")
    g.add_argument("--p-curve", type=float, default=0.35)
    g.add_argument("--k-max", type=float, default=1.8)
    g.add_argument("--curve-target-max", type=float, default=110.0)
    g.add_argument("--film-modes", default="0.3,0.4,0.3", help="whole,torso,tight framing probabilities")
    g.add_argument("--small-width", default="250,400")
    g.add_argument("--p-small", type=float, default=0.3)
    g.add_argument("--p-small-film", type=float, default=0.5)
    g.add_argument("--torso-severe-val", action="store_true",
                   help="add the validation group torso framing, bent to 70-100 deg, 250-300 px, blur")
    g.add_argument("--baseline-score", type=float, default=None,
                   help="score to beat instead of the start checkpoint's (when resuming)")
    args = ap.parse_args(argv)
    set_data_root(args.data_root)
    if args.seed is None:
        args.seed = 317 if args.recipe == "degrade" else 2026
    if args.lr is None:
        args.lr = 3e-5 if args.recipe == "degrade" else 5e-5
    if args.device is None:
        args.device = default_device()
    if args.out is None:
        args.out = os.path.join(default_runs_root(), "weights", "%s_%s" % (args.recipe, args.tag))
    os.makedirs(args.out, exist_ok=True)
    print("output: %s" % rel_or_abs(args.out), flush=True)
    return main_degrade(args) if args.recipe == "degrade" else main_framing(args)


if __name__ == "__main__":
    sys.exit(main())
