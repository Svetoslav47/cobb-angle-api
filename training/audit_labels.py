#!/usr/bin/env python
"""Check the AASCE corner labels and write the lists the loaders use.

  python training/audit_labels.py audit [--data-root <data>]     # writes aasce/bad_labels.txt, angle_mismatch.txt
  python training/audit_labels.py summary [--data-root <data>]   # image counts per split, with and without bad labels

bad_labels.txt lists images whose corners fail the checks of
cobbtrain.datasets.label_problems (vertebrae out of order, swapped corners,
crossed quadrilaterals, size or spacing outliers); load_aasce(skip_bad=True),
used by every training and evaluation script, skips them. angle_mismatch.txt is
informational: images whose angles.csv differs by more than 1 deg from the
challenge formula recomputed from the corners. The lists are deterministic.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cobbtrain.paths import set_data_root, setup_sys_path  # noqa: E402

setup_sys_path()

from cobbtrain import datasets  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["audit", "summary"])
    ap.add_argument("--data-root", default=None, help="data folder (default $SPINECOBB_DATA or ../cobb-angle-data)")
    a = ap.parse_args(argv)
    root = set_data_root(a.data_root)
    return datasets._main([a.command, root])


if __name__ == "__main__":
    sys.exit(main())
