# training/

Tools to retrain, export, evaluate and re-tune the models of this service. They
are not part of the service: the Docker image does not contain them
(`.dockerignore`), `pytest` does not collect them, and the service never imports
them. [HANDOFF.md](../HANDOFF.md) explains what was done with them, in which
order, and why; this file is the reference for each script.

## Setup

Python 3.9 or newer (we used 3.9.6 on an Apple M3 laptop; training ran on the
PyTorch MPS back end, evaluation mostly on ONNX Runtime on the CPU).

```sh
python3 -m venv .venv-train
. .venv-train/bin/activate
pip install -r training/requirements.txt
```

Run every script from the repository root as `python training/<script>.py`.
Each one puts the repository root (for `spinecobb`, the served package) and
`training/` (for `cobbtrain`, the training library) on `sys.path` itself.

## Paths

| What | Argument | Environment variable | Default |
|---|---|---|---|
| Data (datasets and derived benchmarks) | `--data-root` | `SPINECOBB_DATA` | `../cobb-angle-data` next to the repository |
| Outputs (checkpoints, evaluation records, caches) | `--out`, `--out-root` | `COBB_RUNS` | `../cobb-angle-runs` next to the repository |
| Starting corner checkpoint (upstream `model_last.pth`) | `--init` | `COBB_UPSTREAM_WEIGHTS` | none |

Data and outputs stay outside the repository by default: `tests/test_release.py`
fails if any image file lies inside the tree, and no image or label may be
committed. `.gitignore` also ignores `/data/` and `/training/runs/` in case you
keep them inside. Scripts that produce a settings file (`calibrate_crop.py`,
`tune_photo_gate.py`) never write into `spinecobb/`; you copy the result there
yourself.

No script imports the upstream Vertebra-Landmark-Detection code. Its checkout
is needed only to find the published checkpoint (see HANDOFF.md, "Starting
weights").

## Scripts

| Script | Does | Main inputs | Writes |
|---|---|---|---|
| `fetch_data.sh` | Downloads AASCE 2019 (dataset 16) and Spinal-AI2024; runs the label audit | network | data root |
| `audit_labels.py` | Lists AASCE images with broken corner labels (`aasce/bad_labels.txt`, skipped by every loader) | AASCE | data root |
| `finetune_landmarks.py` | Fine-tunes a corner model. `--recipe degrade` (with `--p-photo` for the photo model) or `--recipe framing` | `--init`, AASCE train (+ 71 films for `framing`) | checkpoints, `history.json`, `selection.json` |
| `finetune_landmarks_mixed.py` | Long, resumable mixed fine-tune (clean, photo, small web-style, bent curves); stops after `--early-stop` checkpoints without improvement | `--init`, AASCE train + 71 films | as above |
| `train_centerline.py` | Trains the centreline U-Net (`--recipe base` from ImageNet ResNet18 weights, or `--recipe framing` from a checkpoint) and exports it | AASCE train (+ films) | checkpoints, `train_log.json`, `centerline.onnx` |
| `export_onnx.py` | `.pth` to the ONNX file the service loads, with a torch/ONNX comparison | checkpoint | `.onnx` |
| `evaluate.py` | Runs the served pipeline over a labelled dataset or benchmark; `--committee` adds the three-model committee | data root, model files | `records.jsonl`, `run.json` |
| `summarize_runs.py` | Curves within 10 deg, both within 10 deg, strict, flag, silent failures, level shifts; by half or group | records | stdout, `--json` |
| `analyze_eval.py` | Error and review-flag analysis with charts; `--tune` searches review thresholds on the tune half | records | `summary.json`, PNG charts |
| `build_photo_bench.py` | Simulated phone photos of the test films (435 cases) | AASCE test + 27 held-out films | `photo_bench/` |
| `build_small_bench.py` | Small web-quality copies of the test films (290 cases); needs the photo benchmark for its halves | as above | `small_bench/` |
| `build_extreme_bench.py` | Test films bent to 60-100 deg upper curves, 250-300 px wide, blurred (300 cases) | as above | `extreme_bench/` |
| `calibrate_crop.py` | Crop framing for a centreline model (`spinecobb/crop_framing.json`) | centreline model, AASCE train | framing JSON |
| `tune_photo_gate.py` | Review-flag thresholds for photos (`spinecobb/photo_gate.json`), fitted on the photo dev half | photo benchmark records | gate JSON |
| `fit_committee_thresholds.py` | Confidence-level thresholds, the per-curve cap and the large-curve rule, fitted on dev halves, reported on held-out halves | committee records | stdout, `--json` |
| `measure_images.py` | Runs the served pipeline on your own images; scores against a CSV of clinician angles (and end vertebrae) | images, optional CSV | `records.jsonl`, `scores.json` |

Every script has `--help`. Smoke-test switches (`--max-iters`, `--max-steps`,
`--limit`, `--limit-val`, `--total-iters`) are listed in each script's help.

## Library (`training/cobbtrain/`)

| Module | Content |
|---|---|
| `paths.py` | Default locations (table above) |
| `datasets.py` | AASCE and Spinal-AI2024 loaders, label checks |
| `evaluation.py` | Test-set and benchmark loaders, conditions, halves, record helpers |
| `scoring.py` | The measures and the served committee rules, offline |
| `degrade.py` | Eleven image degradations at five severities |
| `photo_sim.py` | Phone-photo simulator (lightbox, window, monitor) |
| `web_sim.py` | Small web-quality image simulator |
| `augment_curve.py` | Curve amplification (bends a spine and its labels) |
| `landmark_net.py`, `centerline_net.py` | PyTorch networks |
| `torch_models.py` | The served detector and centreline estimator with a PyTorch network |
| `train/` | Corner-model augmentation, targets, losses, datasets, validation metrics, film framing data |
