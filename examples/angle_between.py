#!/usr/bin/env python
"""Cobb angle between two vertebrae of your choice, from a saved /api/measure response.

    curl -sS -F "file=@xray.jpg" http://127.0.0.1:8000/api/measure > result.json
    python examples/angle_between.py result.json T6 T11

The angle is measured between the superior (upper) endplate of the upper
vertebra and the inferior (lower) endplate of the lower vertebra:

    angle = | tilt_superior_deg(upper) - tilt_inferior_deg(lower) |

which is how the service computes ``upper_curve`` and ``lower_curve``. Standard
library only.
"""
from __future__ import annotations

import json
import sys


def angle_between(resp: dict, upper: str, lower: str) -> float:
    v = {x["name"].upper(): x for x in resp.get("vertebrae", [])}
    names = [x["name"].upper() for x in resp.get("vertebrae", [])]
    u, l = upper.upper(), lower.upper()
    for n in (u, l):
        if n not in v:
            raise KeyError("no vertebra %r in the response (have %s)" % (n, ", ".join(names)))
    if names.index(u) >= names.index(l):
        raise ValueError("the upper vertebra must be above the lower one")
    return abs(v[u]["tilt_superior_deg"] - v[l]["tilt_inferior_deg"])


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__.strip().splitlines()[0])
        print("usage: python examples/angle_between.py RESPONSE.json UPPER LOWER   (e.g. T6 T11)")
        return 2
    with open(sys.argv[1]) as f:
        resp = json.load(f)
    try:
        a = angle_between(resp, sys.argv[2], sys.argv[3])
    except (KeyError, ValueError) as e:
        print("error:", e.args[0])
        return 1
    print("%s-%s: %.1f deg" % (sys.argv[2].upper(), sys.argv[3].upper(), a))
    return 0


if __name__ == "__main__":
    sys.exit(main())
