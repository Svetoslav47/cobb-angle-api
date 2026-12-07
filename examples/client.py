#!/usr/bin/env python
"""Minimal client: post one image and print the upper and lower angle and the review flag.

    python examples/client.py path/to/xray.jpg [--url http://localhost:8000]

Standard library only.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def measure(path: Path, base_url: str, timeout: float = 120.0) -> dict:
    boundary = uuid.uuid4().hex
    ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    body = b"".join([
        f"--{boundary}\r\n".encode(),
        # The service never logs the file name; a neutral one is sent anyway.
        f'Content-Disposition: form-data; name="file"; filename="image{path.suffix}"\r\n'.encode(),
        f"Content-Type: {ctype}\r\n\r\n".encode(),
        path.read_bytes(),
        f"\r\n--{boundary}--\r\n".encode(),
    ])
    req = urllib.request.Request(
        base_url.rstrip("/") + "/api/measure", data=body, method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def fmt(curve: dict | None) -> str:
    if not curve:
        return "none"
    return (f"{curve['angle_deg']:.1f} deg ({curve['upper_end_vertebra']}-{curve['lower_end_vertebra']}, "
            f"apex {curve['apex_vertebra']}, convex {curve['convex_side']})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image", type=Path)
    ap.add_argument("--url", default="http://localhost:8000")
    args = ap.parse_args()
    try:
        r = measure(args.image, args.url)
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')}", file=sys.stderr)
        return 1
    conf = r["confidence"]
    print(f"upper curve: {fmt(r['upper_curve'])}")
    print(f"lower curve: {fmt(r['lower_curve'])}")
    print(f"flagged for review: {'yes' if conf['flagged'] else 'no'} (score {conf['score']:.2f})")
    for reason in conf["reasons"]:
        print(f"  - {reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
