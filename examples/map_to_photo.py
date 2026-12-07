#!/usr/bin/env python
"""Map the points of a /api/measure response back onto the uploaded photo.

For a phone photo (``coordinate_space == "rectified"``) every returned point is
in pixels of the straightened film. ``rectification.H_inv`` takes such a point
back to the photo the user uploaded:

    [x', y', w'] = H_inv @ [x, y, 1];   photo point = (x' / w', y' / w')

    curl -sS -F "file=@photo.jpg" http://127.0.0.1:8000/api/measure > result.json
    python examples/map_to_photo.py result.json > on_photo.json

Prints the vertebra corners, the curves' endplate lines and the centreline in
uploaded-photo pixels. For a grey film (``coordinate_space == "uploaded"``) the
points are returned unchanged. Standard library only.
"""
from __future__ import annotations

import json
import sys


def map_point(H, p):
    x, y = float(p[0]), float(p[1])
    u = H[0][0] * x + H[0][1] * y + H[0][2]
    v = H[1][0] * x + H[1][1] * y + H[1][2]
    w = H[2][0] * x + H[2][1] * y + H[2][2]
    return [round(u / w, 1), round(v / w, 1)]


def to_uploaded(resp: dict) -> dict:
    rc = resp.get("rectification") or {}
    if resp.get("coordinate_space") != "rectified" or not rc.get("H_inv"):
        H = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    else:
        H = rc["H_inv"]

    def curve(c):
        if not c:
            return None
        return {"angle_deg": c["angle_deg"],
                "upper_line": [map_point(H, p) for p in c["upper_line"]],
                "lower_line": [map_point(H, p) for p in c["lower_line"]]}

    return {
        "coordinate_space": "uploaded",
        "vertebrae": [{"name": v["name"], "corners": [map_point(H, p) for p in v["corners"]]}
                      for v in resp.get("vertebrae", [])],
        "upper_curve": curve(resp.get("upper_curve")),
        "lower_curve": curve(resp.get("lower_curve")),
        "centerline": [map_point(H, p) for p in resp.get("centerline") or []],
    }


def main() -> int:
    src = open(sys.argv[1]) if len(sys.argv) > 1 else sys.stdin
    json.dump(to_uploaded(json.load(src)), sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
