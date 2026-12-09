#!/usr/bin/env python
"""Export a PyTorch checkpoint to the ONNX file the service loads, and check it.

  python training/export_onnx.py --kind landmark --weights <model.pth> --out <landmark.onnx> [--image IMG ...]
  python training/export_onnx.py --kind centerline --weights <centerline_best.pth> --out <centerline.onnx>

Corner (landmark) model: opset 17, input "input" (1,3,1024,512), outputs
"hm", "wh", "reg" (the names spinecobb/model/detector.py reads). The decoded
corners of torch and ONNX Runtime are compared on the given images (or on one
random image); the released files agreed to 0.0002 px.

Centreline model: opset 17, input "image" (B,1,512,256), output "prob" (the
network with a sigmoid). The raw outputs of torch and ONNX Runtime are compared.

After a centreline export, re-run training/calibrate_crop.py: the crop framing
in spinecobb/crop_framing.json belongs to one centreline file.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cobbtrain.paths import setup_sys_path  # noqa: E402

setup_sys_path()

import numpy as np  # noqa: E402


def export_landmark(weights: str, out: str, opset: int, images) -> int:
    import cv2
    import onnx
    import onnxruntime as ort
    import torch

    from cobbtrain.landmark_net import INPUT_H, INPUT_W, load_spinenet
    from spinecobb.model import codec

    model = load_spinenet(weights, device="cpu")
    dummy = torch.zeros(1, 3, INPUT_H, INPUT_W, dtype=torch.float32)
    torch.onnx.export(model, dummy, out, input_names=["input"], output_names=["hm", "wh", "reg"],
                      opset_version=opset, do_constant_folding=True, dynamo=False)
    onnx.checker.check_model(onnx.load(out))
    print(f"wrote {out} ({Path(out).stat().st_size / 1e6:.1f} MB)")

    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    inputs = []
    for p in images:
        img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"skip unreadable {p}")
            continue
        inputs.append((p, *codec.preprocess(img)))
    if not inputs:
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, size=(1500, 700), dtype=np.uint8)
        inputs.append(("random", *codec.preprocess(img)))
    worst_raw = worst_pts = 0.0
    for name, x, hw in inputs:
        with torch.no_grad():
            t_out = [o.numpy() for o in model(torch.from_numpy(x))]
        o_out = sess.run(["hm", "wh", "reg"], {"input": x})
        diffs = [float(np.abs(a - b).max()) for a, b in zip(t_out, o_out)]
        lt, _, _ = codec.decode(*t_out, hw)
        lo, _, _ = codec.decode(*o_out, hw)
        dp = float(np.abs(lt - lo).max())
        worst_raw, worst_pts = max(worst_raw, max(diffs)), max(worst_pts, dp)
        print(f"{Path(name).name}: max|diff| hm={diffs[0]:.2e} wh={diffs[1]:.2e} reg={diffs[2]:.2e}"
              f"  decoded landmarks max|diff|={dp:.4f}px")
    print(f"WORST raw diff {worst_raw:.2e}, worst landmark diff {worst_pts:.4f}px")
    return 0


def export_centerline(weights: str, out: str, opset: int) -> int:
    import onnxruntime as ort
    import torch

    from cobbtrain.centerline_net import CenterlineExport, load_centerline_net
    from spinecobb.centerline import codec

    net = load_centerline_net(weights, device="cpu")
    wrap = CenterlineExport(net).eval()
    x = torch.randn(1, 1, codec.INPUT_H, codec.INPUT_W)
    torch.onnx.export(wrap, x, out, input_names=["image"], output_names=["prob"], opset_version=opset,
                      dynamic_axes={"image": {0: "batch"}, "prob": {0: "batch"}}, dynamo=False)
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = wrap(x).numpy()
    got = sess.run(None, {"image": x.numpy()})[0]
    print(f"wrote {out} ({Path(out).stat().st_size / 1e6:.1f} MB), max |onnx - torch| = "
          f"{np.abs(ref - got).max():.2e}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=["landmark", "centerline"])
    ap.add_argument("--weights", required=True, help=".pth checkpoint (state dict)")
    ap.add_argument("--out", required=True, help="ONNX file to write")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--image", nargs="*", default=[], help="landmark only: real images to compare on")
    a = ap.parse_args(argv)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.kind == "landmark":
        return export_landmark(a.weights, a.out, a.opset, a.image)
    return export_centerline(a.weights, a.out, a.opset)


if __name__ == "__main__":
    sys.exit(main())
