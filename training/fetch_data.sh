#!/usr/bin/env bash
# Fetch two of the public datasets used for training and testing into the data folder.
# Nothing from the downloads is executed. No credentials are used.
# The other sources (the 98 full-length films and their corner labels, the
# unlabelled sets) are fetched by hand; see HANDOFF.md, "Data".
#
#   training/fetch_data.sh            # AASCE (78 MB) + Spinal-AI2024 (~1 GB)
#   training/fetch_data.sh aasce      # only AASCE
#   training/fetch_data.sh spinal     # only Spinal-AI2024
#
# Data folder: $SPINECOBB_DATA, else ../cobb-angle-data next to the repository.
# Python: $PYTHON, else python3 (needs training/requirements.txt).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${SPINECOBB_DATA:-$(cd "$ROOT/.." && pwd)/cobb-angle-data}"
PY="${PYTHON:-python3}"
WHAT="${1:-all}"
GIT=(git -c core.hooksPath=/dev/null -c http.userAgent=git/generic)
export GIT_TERMINAL_PROMPT=0 GIT_LFS_SKIP_SMUDGE=1

AASCE_REPO=https://github.com/zlinzju/ke30_u7_AASCE2019
AASCE_COMMIT=09e5818554c3577e0e05e946c065db4222f109eb
SAI_REPO=https://github.com/Ernestchenchen/Spinal-AI2024

fetch_aasce() {
  if [ -d "$DATA/aasce/boostnet_labeldata/data/training" ]; then
    echo "AASCE already present in $DATA/aasce"; return
  fi
  local tmp; tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' RETURN
  "${GIT[@]}" clone --quiet --filter=blob:none --sparse --no-checkout "$AASCE_REPO" "$tmp/repo"
  "${GIT[@]}" -C "$tmp/repo" sparse-checkout set boostnet_labeldata
  "${GIT[@]}" -C "$tmp/repo" checkout --quiet "$AASCE_COMMIT"
  mkdir -p "$DATA/aasce"
  cp -R "$tmp/repo/boostnet_labeldata" "$DATA/aasce/"
  chmod -R a-x+X "$DATA/aasce/boostnet_labeldata"
  local ntr nte
  ntr=$(find "$DATA/aasce/boostnet_labeldata/data/training" -name '*.jpg' | wc -l | tr -d ' ')
  nte=$(find "$DATA/aasce/boostnet_labeldata/data/test" -name '*.jpg' | wc -l | tr -d ' ')
  echo "AASCE: $ntr train / $nte test images (expected 481 / 128)"
  [ "$ntr" = 481 ] && [ "$nte" = 128 ] || { echo "unexpected counts" >&2; exit 1; }
  # bad_labels.txt is regenerated from the labels (deterministic)
  "$PY" "$ROOT/training/audit_labels.py" audit --data-root "$DATA" >/dev/null
  echo "AASCE: label audit written to $DATA/aasce/bad_labels.txt"
}

fetch_spinal() {
  if [ -d "$DATA/spinal_ai2024/Spinal-AI2024-subset1" ]; then
    echo "Spinal-AI2024 already present"; return
  fi
  "${GIT[@]}" clone --depth 1 "$SAI_REPO" "$DATA/spinal_ai2024"
  # extract the COCO json (single-file zips) without trusting member paths
  "$PY" -I - "$DATA/spinal_ai2024" <<'EOF'
import os, sys, zipfile
d = sys.argv[1]
os.makedirs(os.path.join(d, "annotations"), exist_ok=True)
for z in ("Spinal_AI2024_train__annotation.zip", "Spinal_AI2024_test_annotation.zip"):
    with zipfile.ZipFile(os.path.join(d, z)) as zf:
        for n in zf.namelist():
            assert "/" not in n and "\\" not in n and ".." not in n, n
            zf.extract(n, os.path.join(d, "annotations"))
print("Spinal-AI2024 annotations extracted")
EOF
}

case "$WHAT" in
  all) fetch_aasce; fetch_spinal ;;
  aasce) fetch_aasce ;;
  spinal) fetch_spinal ;;
  *) echo "usage: $0 [all|aasce|spinal]" >&2; exit 2 ;;
esac
