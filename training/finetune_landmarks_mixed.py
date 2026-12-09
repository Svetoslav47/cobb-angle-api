#!/usr/bin/env python
"""Long mixed fine-tune of the corner (landmark) model: clean films, phone photos,
small web-quality images and bent curves in one run. weights/landmark_alt.onnx
was made with it (HANDOFF.md has the exact settings and chunk history).

Start: --init, the checkpoint of weights/landmark.onnx (made by
finetune_landmarks.py --recipe degrade). Data: AASCE train (good labels, the usual
~10% validation split held back) + the full-length films that are not in the
film hold-out (cobbtrain.train.film_aug.build_items; a few of them are
validation films). Never loaded: AASCE test, the 27 held-out films, and so no
source image of the photo, small or extreme benchmarks (all are built from those).

Per-sample mix (drawn from a per-sample rng, so a resumed run sees the same stream):
  clean  (p_clean, default 0.40): half as is, half framing / downscale / one
         degradation (blur, noise, JPEG, contrast, ...)
  photo  (p_photo, default 0.45): cobbtrain.photo_sim photo (severity 1/2/3 =
         0.25/0.35/0.40), cut out with the TRUE film outline plus corner jitter
         (sigma 0.6-2% of the photo size) and a small aspect error, grey, usually
         the rectifier's photometric clean-up; a small share left as the raw
         photo cut around the film (no outline found)
  bent   (rest, default 0.15): curve amplified so the largest curve is 40-80 deg,
         sometimes a light degradation
followed by the reference chain (photometric jitter, expand, mirror).

Resumable: <out>/runs/<tag>/last.pth holds model + optimiser + iteration; a
checkpoint (state dict) and a validation every --ckpt-every iterations; the run
stops cleanly after --chunk-minutes (resume by running the same command).

  python training/finetune_landmarks_mixed.py --init <model_ft.pth> --cache <dir> --data-root <data> \
      --out <dir> --total-iters 24000 --chunk-minutes 95 [--p-web 0.5] [--p-clean 0.475]

On macOS keep the machine awake with ``caffeinate -i`` in front of the command.
Smoke test: --total-iters 4 --ckpt-every 2 --limit-val 2.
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

import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from cobbtrain.augment_curve import amplify_curve, largest_curve, sample_k  # noqa: E402
from cobbtrain.degrade import KINDS, degrade  # noqa: E402
from cobbtrain.landmark_net import SpineNet  # noqa: E402
from cobbtrain.photo_sim import apply_h, simulate_photo  # noqa: E402
from cobbtrain.train.dataset import collate  # noqa: E402
from cobbtrain.train.film_aug import build_items, downscale, framing_crop, load_image  # noqa: E402
from cobbtrain.train.losses import LossAll  # noqa: E402
from cobbtrain.train.metrics import aggregate, image_metrics, predict_with_model, selection_score  # noqa: E402
from spinecobb.rectify import _clean_photometric  # noqa: E402


def _seed(*parts) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8"))


def load_state(path: Path) -> SpineNet:
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    st = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    m = SpineNet()
    m.load_state_dict(st, strict=True)
    return m


# ----------------------------------------------------------------------------- samples
def photo_sample(g: np.ndarray, lm: np.ndarray, rng: np.random.Generator, sev_p=(0.25, 0.35, 0.40),
                 jitter=(0.006, 0.02), p_raw: float = 0.1, p_clean: float = 0.8, sev: int = 0):
    sev = sev or int(rng.choice([1, 2, 3], p=list(sev_p)))
    res = None
    for _ in range(4):
        res = simulate_photo(g, np.asarray(lm, np.float64), sev, rng, out_long=int(rng.integers(1000, 1600)))
        if res is not None:
            break
    if res is None:
        return g, lm, "photo_failed"
    photo, lmp, meta = res
    fh, fw = g.shape
    q = apply_h(np.asarray(meta["H"], np.float64),
                np.array([[0, 0], [fw - 1, 0], [fw - 1, fh - 1], [0, fh - 1]], np.float64))
    ph, pw = photo.shape[:2]
    grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    if rng.random() < p_raw:
        m = rng.uniform(0.02, 0.12) * max(ph, pw)
        x0, y0 = max(0, int(q[:, 0].min() - m)), max(0, int(q[:, 1].min() - m))
        x1, y1 = min(pw, int(q[:, 0].max() + m)), min(ph, int(q[:, 1].max() + m))
        return (np.ascontiguousarray(grey[y0:y1, x0:x1]),
                (lmp - np.array([x0, y0])).astype(np.float32), "photo%d_raw" % sev)
    qn = q + rng.normal(0, rng.uniform(*jitter), size=(4, 2)) * max(ph, pw)
    side = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    oh = max(32, int(round(side)))
    ow = max(16, int(round(oh * fw / float(fh) * (1 + rng.normal(0, 0.03)))))
    dst = np.array([[0, 0], [ow - 1, 0], [ow - 1, oh - 1], [0, oh - 1]], np.float32)
    Hr = cv2.getPerspectiveTransform(qn.astype(np.float32), dst).astype(np.float64)
    out = cv2.warpPerspective(grey, Hr, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    tag = "photo%d_rect" % sev
    if rng.random() < p_clean:
        out, _ = _clean_photometric(out)
        tag += "_clean"
    return out, apply_h(Hr, lmp).astype(np.float32), tag


def bend(g, lm, rng, target=(40.0, 80.0), k_range=(1.1, 3.0)):
    big = largest_curve(lm)
    if big < 8.0:
        return None
    k = sample_k(big, rng, k_range=k_range, target=target)
    if k <= 1.02:
        return None
    img, l2, info = amplify_curve(g, lm, k)
    if info.k <= 1.0:
        return None
    return img, np.asarray(l2, np.float32)


def make_mixed(item, rng, p_clean: float, p_photo: float, p_web: float = 0.0):
    g = load_image(item)
    lm = item.lm.astype(np.float32).copy()
    r = rng.random()
    if r < p_clean:
        if p_web > 0 and rng.random() < p_web:
            from cobbtrain.web_sim import web_small
            g, lm, _ = web_small(g, lm, rng, is_film=item.source == "film")
            return g, lm, "web"
        if rng.random() < 0.5:
            return g, lm, "clean"
        tags = []
        if item.source == "film":
            mode = str(rng.choice(["whole", "torso", "tight"], p=[0.3, 0.4, 0.3]))
            g, lm = framing_crop(g, lm, rng, mode)
            tags.append(mode)
        if rng.random() < 0.15:
            g, lm = downscale(g, lm, rng, (300, 500))
            tags.append("small")
        if rng.random() < 0.7:
            kind = str(KINDS[int(rng.integers(len(KINDS)))])
            sev = int(rng.choice(np.arange(1, 6), p=[0.25, 0.3, 0.25, 0.15, 0.05]))
            g, lm = degrade(g, lm, kind, sev, seed=int(rng.integers(0, 2 ** 31 - 1)))
            tags.append("%s/%d" % (kind, sev))
        return g, np.asarray(lm, np.float32), "+".join(tags) or "plain"
    if r < p_clean + p_photo:
        if item.source == "film" and rng.random() < 0.5:
            g, lm = framing_crop(g, lm, rng, str(rng.choice(["torso", "tight"])))
        return photo_sample(g, lm, rng)
    b = bend(g, lm, rng)
    if b is None:
        return g, lm, "clean_nobend"
    g, lm = b
    if rng.random() < 0.3:
        kind = str(KINDS[int(rng.integers(len(KINDS)))])
        g, lm = degrade(g, lm, kind, int(rng.integers(1, 4)), seed=int(rng.integers(0, 2 ** 31 - 1)))
    return g, np.asarray(lm, np.float32), "bent"


class MixDataset(Dataset):
    """Sample i of the whole run uses rng([seed, i]); ``offset`` skips what is done."""

    def __init__(self, items, probs, n, offset, seed, p_clean, p_photo, p_web=0.0):
        self.items, self.probs, self.n, self.offset, self.seed = items, probs, n, offset, seed
        self.p_clean, self.p_photo, self.p_web = p_clean, p_photo, p_web

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        from cobbtrain.train.augment import AugConfig, augment_train
        from cobbtrain.train.targets import generate_ground_truth
        from spinecobb.model.codec import DOWN_RATIO, INPUT_H, INPUT_W

        rng = np.random.default_rng([self.seed, self.offset + i])
        it = self.items[int(rng.choice(len(self.items), p=self.probs))]
        g, lm, _ = make_mixed(it, rng, self.p_clean, self.p_photo, self.p_web)
        bgr = cv2.cvtColor(np.ascontiguousarray(g), cv2.COLOR_GRAY2BGR)
        x, pts, _ = augment_train(bgr, lm, rng, AugConfig(p_degrade=0.0), INPUT_H, INPUT_W)
        t = generate_ground_truth(pts / float(DOWN_RATIO), INPUT_H // DOWN_RATIO, INPUT_W // DOWN_RATIO)
        t["input"] = x
        return t


# ----------------------------------------------------------------------------- validation
def add_web_cases(cases, a_va, f_va):
    from cobbtrain.web_sim import web_small
    for it in list(a_va) + list(f_va):
        g = load_image(it)
        rng = np.random.default_rng(_seed("vweb", it.id))
        img, lm, _ = web_small(g, it.lm, rng, is_film=it.source == "film")
        cases.append(("web", it.id, img, lm))
    return cases


def build_val(a_va, f_va, path: Path):
    if path.exists():
        d = np.load(str(path), allow_pickle=True)
        cases = list(d["cases"])
        if not any(c[0] == "web" for c in cases):
            cases = add_web_cases(cases, a_va, f_va)
            np.savez_compressed(str(path), cases=np.array(cases, dtype=object))
        return cases
    cases = []
    for it in list(a_va) + list(f_va):
        g = load_image(it)
        cases.append(("clean", it.id, g, it.lm))
        for v in range(2):
            rng = np.random.default_rng(_seed("vphoto", it.id, v))
            sev = 1 + (_seed("sev", it.id, v) % 3)
            img, lm, _ = photo_sample(g, it.lm, rng, jitter=(0.008, 0.008), p_raw=0.0, p_clean=1.0, sev=sev)
            cases.append(("photo", it.id, img, lm))
        if it.source == "aasce" and it.largest >= 15:
            rng = np.random.default_rng(_seed("vbend", it.id))
            b = bend(g, it.lm, rng, target=(45.0, 80.0))
            if b is not None:
                cases.append(("bent", it.id, b[0], b[1]))
    cases = add_web_cases(cases, a_va, f_va)
    np.savez_compressed(str(path), cases=np.array(cases, dtype=object))
    return cases


def validate(model, cases, device):
    model.eval()
    rows = {}
    for grp, _sid, img, lm in cases:
        pred = predict_with_model(model, cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), device)
        rows.setdefault(grp, []).append(image_metrics(pred, np.asarray(lm), img.shape[0]))
    out = {}
    for grp, rs in rows.items():
        a = aggregate(rs)
        a["both_within10"] = float(np.mean([(r["upper_ae"] <= 10) and (r["lower_ae"] <= 10) for r in rs]) * 100)
        a["score"] = selection_score(a)
        out[grp] = a
    # clean counts double: it must not get worse
    gs = [g for g in ("photo", "bent", "web") if g in out]
    out["score"] = float((2 * out["clean"]["score"] + sum(out[g]["score"] for g in gs)) / (2.0 + len(gs)))
    return out


def fmt(v):
    return "score %.3f | " % v["score"] + " | ".join(
        "%s c10 %.1f b10 %.1f ang %.2f lm %.4f sh %d" % (g, v[g]["curves_within10"], v[g]["both_within10"],
                                                      v[g]["aasce_mae_mean"], v[g]["lm_err_mean_frac"],
                                                      v[g]["shifted"]) for g in ("clean", "photo", "bent", "web") if g in v)


def _empty_cache(dev):
    if dev == "mps":
        torch.mps.empty_cache()
    elif str(dev).startswith("cuda"):
        torch.cuda.empty_cache()


def set_train(model):
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="image cache folder (written on first use)")
    ap.add_argument("--init", required=True, help="start checkpoint: the .pth behind weights/landmark.onnx")
    ap.add_argument("--compare-with", default=None,
                    help="optional .pth scored once on the same validation cases as a second baseline "
                         "(we used the photo model's checkpoint)")
    ap.add_argument("--data-root", default=None, help="data folder (default $SPINECOBB_DATA or ../cobb-angle-data)")
    ap.add_argument("--out", default=None, help="output folder (default <runs>/weights/mixed)")
    ap.add_argument("--limit-val", type=int, default=0, help="first N validation images only (smoke runs)")
    ap.add_argument("--tag", default="r6")
    ap.add_argument("--total-iters", type=int, default=24000)
    ap.add_argument("--ckpt-every", type=int, default=2400)
    ap.add_argument("--chunk-minutes", type=float, default=95.0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup-iters", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--p-clean", type=float, default=0.40)
    ap.add_argument("--p-photo", type=float, default=0.45)
    ap.add_argument("--p-web", type=float, default=0.0,
                    help="share of the clean draws turned into small web-quality images (cobbtrain.web_sim)")
    ap.add_argument("--seed", type=int, default=6060)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                    ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--film-weight", type=float, default=2.0)
    ap.add_argument("--early-stop", type=int, default=2,
                    help="stop after this many checkpoints in a row without a better validation score (0 = never)")
    ap.add_argument("--save-name", default="model_mixed.pth", help="file name of the selected checkpoint in --out")
    a = ap.parse_args(argv)
    set_data_root(a.data_root)
    INIT = Path(a.init)
    OUT = Path(a.out or os.path.join(default_runs_root(), "weights", "mixed"))

    run = OUT / "runs" / a.tag
    run.mkdir(parents=True, exist_ok=True)
    hist_path = run / "history.json"
    hist = json.loads(hist_path.read_text()) if hist_path.exists() else {"checkpoints": [], "chunks": []}
    a_tr, a_va, f_tr, f_va = build_items(a.cache)
    if a.limit_val:
        a_va, f_va = a_va[:a.limit_val], f_va[:1]
    items = a_tr + f_tr
    w = np.array([a.film_weight if it.source == "film" else 1.0 for it in items])
    probs = w / w.sum()
    print("train: aasce %d films %d | val: aasce %d films %d" % (len(a_tr), len(f_tr), len(a_va), len(f_va)),
          flush=True)
    hist["data"] = {"aasce_train": len(a_tr), "films_train": len(f_tr), "aasce_val": len(a_va),
                    "films_val": len(f_va), "film_ids_train": sorted(it.id for it in f_tr)}
    cases = build_val(a_va, f_va, run / "val_cases.npz")
    print("validation cases:", {g: sum(c[0] == g for c in cases) for g in ("clean", "photo", "bent", "web")},
          flush=True)
    dev = a.device
    model = load_state(INIT).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    it = 0
    last = run / "last.pth"
    if last.exists():
        st = torch.load(str(last), map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        it = int(st["it"])
        print("resumed at iteration %d" % it, flush=True)
    if "baseline" in hist and "web" not in hist["baseline"]["start"]:
        # validation gained the web group: re-score the baselines and stored checkpoints
        hist["baseline"]["start"] = validate(load_state(INIT).to(dev), cases, dev)
        if "compare" in hist["baseline"] and a.compare_with:
            hist["baseline"]["compare"] = validate(load_state(Path(a.compare_with)).to(dev), cases, dev)
        for c in hist["checkpoints"]:
            c["val_before_web"] = c["val"]
            c["val"] = validate(load_state(Path(c["checkpoint"])).to(dev), cases, dev)
            print("re-scored %s: %s" % (c["checkpoint"], fmt(c["val"])), flush=True)
        for k, v in hist["baseline"].items():
            print("re-scored baseline %s: %s" % (k, fmt(v)), flush=True)
        hist_path.write_text(json.dumps(hist, indent=1))
    if "baseline" not in hist:
        t0 = time.time()
        hist["baseline"] = {"start": validate(model if it == 0 else load_state(INIT).to(dev), cases, dev)}
        print("baseline (start weights): %s [%.0fs]" % (fmt(hist["baseline"]["start"]), time.time() - t0), flush=True)
        if a.compare_with:
            hist["baseline"]["compare"] = validate(load_state(Path(a.compare_with)).to(dev), cases, dev)
            print("baseline (--compare-with): %s" % fmt(hist["baseline"]["compare"]), flush=True)
        hist_path.write_text(json.dumps(hist, indent=1))

    def lr_at(i):
        if i < a.warmup_iters:
            return a.lr * (i + 1) / a.warmup_iters
        p = (i - a.warmup_iters) / max(1, a.total_iters - a.warmup_iters)
        return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))

    crit = LossAll()
    t_start = time.time()
    hist["chunks"].append({"start_it": it, "p_clean": a.p_clean, "p_photo": a.p_photo, "p_web": a.p_web,
                           "started": time.strftime("%Y-%m-%d %H:%M:%S")})
    n_left = a.total_iters - it
    if n_left <= 0:
        print("done already")
        return 0
    ds = MixDataset(items, probs, n_left * a.batch_size, it * a.batch_size, a.seed, a.p_clean, a.p_photo, a.p_web)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, drop_last=True, collate_fn=collate,
                        num_workers=a.workers, persistent_workers=False,
                        **({"prefetch_factor": 4} if a.workers > 0 else {}))
    set_train(model)
    sums, n, t_win = 0.0, 0, time.time()

    def save_last():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "it": it}, str(last) + ".tmp")
        os.replace(str(last) + ".tmp", str(last))

    for batch in loader:
        for gr in opt.param_groups:
            gr["lr"] = lr_at(it)
        batch = {k: v.to(dev) for k, v in batch.items()}
        out = model(batch["input"])
        loss, _ = crit(out, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        li = float(loss.detach())
        if not math.isfinite(li):
            raise RuntimeError("non-finite loss at %d" % it)
        sums += li
        n += 1
        it += 1
        if it % 100 == 0:
            print("  it %d/%d loss %.4f lr %.2e %.2fs/it" % (it, a.total_iters, sums / n, lr_at(it),
                                                            (time.time() - t_win) / n), flush=True)
            sums, n, t_win = 0.0, 0, time.time()
        if it % a.ckpt_every == 0 or it >= a.total_iters:
            ck = run / ("it_%05d.pth" % it)
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, str(ck))
            save_last()
            t0 = time.time()
            v = validate(model, cases, dev)
            set_train(model)
            prev = [c["val"]["score"] for c in hist["checkpoints"]]
            best_prev = min(prev + [hist["baseline"]["start"]["score"]])
            rec = {"it": it, "checkpoint": str(ck), "val": v, "lr": lr_at(it),
                   "p_clean": a.p_clean, "p_photo": a.p_photo, "p_web": a.p_web, "improved": v["score"] < best_prev,
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            hist["checkpoints"].append(rec)
            hist_path.write_text(json.dumps(hist, indent=1))
            print("CKPT it %d: %s [%.0fs]%s" % (it, fmt(v), time.time() - t0, "  *best*" if rec["improved"] else ""),
                  flush=True)
            _empty_cache(dev)
            if a.early_stop and stale_checkpoints(hist) >= a.early_stop:
                print("early stop: %d checkpoints in a row did not improve" % a.early_stop, flush=True)
                break
        if it >= a.total_iters:
            break
        if (time.time() - t_start) / 60.0 > a.chunk_minutes:
            save_last()
            print("chunk time reached at iteration %d; resume with the same command" % it, flush=True)
            break
    hist["chunks"][-1]["end_it"] = it
    hist["chunks"][-1]["minutes"] = round((time.time() - t_start) / 60.0, 1)
    hist_path.write_text(json.dumps(hist, indent=1))
    write_selection(hist, OUT, a.save_name)
    return 0


def stale_checkpoints(hist) -> int:
    """Checkpoints since the best one (the start weights count as checkpoint 0)."""
    scores = [hist["baseline"]["start"]["score"]] + [c["val"]["score"] for c in hist["checkpoints"]]
    return len(scores) - 1 - int(np.argmin(scores))


def write_selection(hist, out: Path, save_name: str) -> None:
    """Copy the checkpoint with the lowest validation score to <out>/<save_name>
    (the rule used for weights/landmark_alt.onnx)."""
    import shutil
    if not hist["checkpoints"]:
        return
    best = min(hist["checkpoints"], key=lambda c: c["val"]["score"])
    if best["val"]["score"] >= hist["baseline"]["start"]["score"]:
        print("no checkpoint beat the start weights; nothing selected", flush=True)
        return
    shutil.copyfile(best["checkpoint"], str(out / save_name))
    sel = {"rule": "lowest validation score (2 x clean + photo + bent + web) / (2 + groups)",
           "best_it": best["it"], "best_score": best["val"]["score"], "source": best["checkpoint"],
           "checkpoints": [{"it": c["it"], "score": round(c["val"]["score"], 3),
                            **{g: {"curve10": round(c["val"][g]["curves_within10"], 1),
                                   "both10": round(c["val"][g]["both_within10"], 1)}
                               for g in ("clean", "photo", "bent", "web") if g in c["val"]}}
                           for c in hist["checkpoints"]]}
    (out / "selection.json").write_text(json.dumps(sel, indent=1))
    print("selected iteration %d -> %s" % (best["it"], out / save_name), flush=True)


if __name__ == "__main__":
    sys.exit(main())
