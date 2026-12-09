"""Where things are: the repository, the data, the run outputs, the starting weights.

Every script takes the same paths as arguments; these are only the defaults.

* Repository root: two levels above this file (``training/cobbtrain`` -> repo).
  ``spinecobb`` (the served package) is imported from there.
* Data root: ``--data-root`` > ``$SPINECOBB_DATA`` > ``../cobb-angle-data`` next
  to the repository. Kept outside the repository on purpose: the release test
  ``tests/test_release.py`` fails if any image file lies inside the tree, and
  no label or image may be committed.
* Run outputs (checkpoints, evaluation records, caches, fitted settings):
  ``--out`` / ``--out-root`` > ``$COBB_RUNS`` > ``../cobb-angle-runs`` next to the
  repository.
* Starting weights of the corner model (the upstream project's published
  checkpoint, see HANDOFF.md): ``--init`` > ``$COBB_UPSTREAM_WEIGHTS``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]
TRAINING = REPO / "training"


def setup_sys_path() -> None:
    """Make ``spinecobb`` (repo root) and ``cobbtrain`` (training/) importable."""
    for p in (str(REPO), str(TRAINING)):
        if p not in sys.path:
            sys.path.insert(0, p)


def default_data_root() -> str:
    env = os.environ.get("SPINECOBB_DATA")
    if env:
        return os.path.abspath(env)
    return str((REPO.parent / "cobb-angle-data").resolve())


def default_runs_root() -> str:
    env = os.environ.get("COBB_RUNS")
    if env:
        return os.path.abspath(env)
    return str((REPO.parent / "cobb-angle-runs").resolve())


def set_data_root(path: Optional[str]) -> str:
    """Apply a ``--data-root`` argument for every loader in this process."""
    if path:
        os.environ["SPINECOBB_DATA"] = os.path.abspath(path)
    return default_data_root()


def upstream_weights(arg: Optional[str]) -> str:
    """The upstream published corner checkpoint (``model_last.pth``)."""
    p = arg or os.environ.get("COBB_UPSTREAM_WEIGHTS")
    if not p:
        raise SystemExit("starting weights not given: pass --init <model_last.pth> or set COBB_UPSTREAM_WEIGHTS "
                         "(see HANDOFF.md, 'Starting weights')")
    if not os.path.isfile(p):
        raise SystemExit("starting weights not found: %s" % p)
    return p


def rel_or_abs(path: str, base: Path = REPO) -> str:
    """``path`` relative to ``base`` when it lies inside it, else absolute (for records)."""
    ap = os.path.abspath(path)
    try:
        return os.path.relpath(ap, str(base)) if Path(ap).is_relative_to(base) else ap
    except AttributeError:  # Python < 3.9
        return ap
