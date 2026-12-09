# Changelog

All versions are research prototypes; none is cleared for clinical use.

## v3.2.2 (2026-12-09)

No change to the service or its results: the code under `spinecobb/` and
`api/`, the five model files, the settings and the Docker image are the same as
in v3.2.1. This is the last version from the original team; it adds what a team
needs to continue the work.

- **`HANDOFF.md`:** how each model file was made (starting weights, data,
  recipe, selection, export), the datasets and how the held-out sets are
  defined, the commands to retrain, evaluate and install a model, which
  settings to re-fit after a model changes, what clinician-measured angles can
  and cannot be used for, how decisions were taken, what was tried and did not
  help, where simulated benchmarks misled us, a table of every setting, and
  untested next steps.
- **`training/`:** the training, export, evaluation, benchmark-building and
  threshold-fitting scripts, adapted to this repository, with
  `training/requirements.txt` (PyTorch is needed here only) and
  `training/README.md`. New: `measure_images.py` scores the service against a
  CSV of clinician angles; `fit_committee_thresholds.py` re-fits the
  confidence levels and the large-curve rule.
- **Checkpoints:** the PyTorch checkpoints of `landmark.onnx`,
  `landmark_photo.onnx`, `landmark_alt.onnx` and `centerline.onnx` are attached
  to this version's GitHub release (not in the repository), so fine-tuning can
  continue from the released models. Names and SHA-256 are in `HANDOFF.md`.
- **README:** time per image with 1, 2, 4 and 8 threads.
- `THIRD_PARTY_NOTICES.md` lists the training files derived from
  Vertebra-Landmark-Detection. `.dockerignore` excludes `training/` and
  `HANDOFF.md`; `.gitignore` ignores `/data/` and `/training/runs/`.

## v3.2.1 (2026-12-08)

No change to the service or its results; documentation and a measurement only.

- **Timing on x86-64 with 1 and 2 vCPUs** is now measured and in the README
  ("On x86-64 with 1 or 2 vCPUs") and the report: about 8-16 s per image with
  2 vCPUs and 14-30 s with 1 vCPU in the default mode, depending on the
  processor; memory and start-up figures are there too.
- **With 1 vCPU, set `SPINECOBB_THREADS=1` and `OMP_NUM_THREADS=1`.**
- New workflow `.github/workflows/x86-timing.yml` (and `scripts/x86_timing.py`)
  repeats the measurement on GitHub's x86-64 machines for every version tag and
  on demand. It uses synthetic pictures and uploads numbers only.

## v3.2 (2026-12-08)

What changed:

- **Per-curve confidence level.** New `confidence.curve_level` `{upper, lower}`.
  `confidence.level` grades the whole image, so one disputed curve made both
  curves `low`. The per-curve level is `high` exactly when `confidence.level` is
  high; `medium` when that curve's own model spread is at most 8.53 degrees and
  the other curve's at most 12; otherwise `low`. On the held-out test sets it
  put 5 to 10 percentage points more curves at medium or high, with the share
  of those within 10 degrees unchanged or at most 0.8 points lower.
  `confidence.level` is unchanged.
- **Large-curve rule off on the photo path by default.** On a user's real
  photo-path images it helped as often as it hurt. Films keep it.
  `SPINECOBB_SEVERE_RULE` now takes `0` (off), `1` (default: films on, photo
  path off) or `all` (both paths).
- **Large-curve hint.** New `confidence.large_curve_suspected` `{upper, lower}`:
  the models disagree and the spine line shows a large curve, reported whether
  or not the rule replaced the angle. `confidence.severe_rule` still means "the
  rule replaced the angle".
- `/api/health`: `models.committee.severe_rule` shows `mode` and whether the
  rule is on per path; `levels_deg.curve_other_max` is the 12-degree limit.
- The web page shows each curve's own level, the range of the three readings
  when that curve is low, and "possibly a large curve" from the hint.

What to re-test:

- If your app shows the angle only at medium or high: switch it from
  `confidence.level` to `confidence.curve_level[curve]` and check that the
  angles it now shows (more of them than before) are right as often as before,
  especially on small, low-quality images.
- Photo-path results where v3.1's rule had replaced the angle: v3.2 reports
  the photo model's angle there (`member_angles_deg[...][0]`); where
  `large_curve_suspected` is true, compare with your labels.
- Films: unchanged (same angles, same rule).

## v3.1 (2026-12-08)

What changed:

- **Photo path reports the photo model's own angle again.** On a user's own
  real images sent through the photo path (phone photos, clean web images,
  small low-quality images), the photo model alone was within 10 degrees more
  often than the middle of the three models. Films keep the middle of three.
  The three models still all run: the confidence level, `model_spread_deg`,
  `member_angles_deg` and `members` are unchanged.
- **Choice of reported angle.** New query parameter `angle_source=primary|committee`
  and setting `SPINECOBB_ANGLE_SOURCE` (both paths). Defaults per path are in
  `spinecobb/committee.json` and shown under `models.angle_source` in
  `/api/health`. Any other value of the query parameter is a 422.
- **Large curves.** When the three models disagree by more than 5 degrees on a
  curve and the spine-centreline measurement shows a curve of at least 45 degrees
  there (50 on the photo path), the highest reading is reported, because most
  models read large curves too low. A line in `confidence.reasons` says so.
  `SPINECOBB_SEVERE_RULE=0` turns it off.
- **The response says where each reported curve comes from.**
  `upper_curve.source` / `lower_curve.source` (`member`, and `selection`:
  `primary`, `median` or `highest`), `confidence.reported_member`,
  `confidence.severe_rule`, and a top-level `reported_curves` object stating
  that `upper_curve` / `lower_curve` are authoritative while `all_curves`,
  `vertebrae` and the overlay come from the primary model.
- The web page shows the range of the three readings for a curve when they
  disagree (for example "Models read 41.0–58.5°") and marks a curve reported
  by the large-curve rule.
- The container was built and run (arm64): health, a film measured with each
  angle source and with `photo=always`, and a 422 for a bad `angle_source`; time
  and memory are as in v3.0 (see the README).

What to re-test:

- Photo-path results (phone photos and `photo=always`): the reported angle is now
  the photo model's (`member_angles_deg[...][0]`), unless the large-curve rule
  fired.
- Large curves on both paths: compare readings marked `selection: "highest"`
  against your labels, in both directions; the rule fixes many under-reads but
  can over-read.
- Clients that read `all_curves` as the reported result: use `upper_curve` /
  `lower_curve` (see `reported_curves`).
- One run can score every setting: `member_angles_deg[...][0]` is the primary
  model, the median of the three is the committee, and `confidence.severe_rule`
  marks where the rule replaced either.

## v3.0 (2026-12-08)

- Three differently trained vertebra-corner models measure every image (a
  committee). Each reported angle is the median of their three angles; the
  vertebrae, the review checks and the flag still come from the default model.
- New response fields: `confidence.level` (high, medium, low, from the spread
  between the models), `confidence.model_spread_deg`,
  `confidence.member_angles_deg`, `confidence.members`. `/api/health` lists the
  committee members that loaded and any that are missing.
- Two more model files: `weights/landmark_alt.onnx` and
  `weights/landmark_upstream.onnx`. A missing member file does not stop the
  service.
- `SPINECOBB_COMMITTEE=0` restores the single-model mode (about a third of the
  time per image); `SPINECOBB_COMMITTEE_WEIGHTS` and
  `SPINECOBB_COMMITTEE_PHOTO_WEIGHTS` set the member files.
- The container was built and run (arm64) and built for amd64; time and memory
  figures are in the README.

## v2.3 (2026-12-08)

- Each vertebra in the response carries the tilt of its upper and lower endplate
  (`tilt_superior_deg`, `tilt_inferior_deg`), so the Cobb angle can be measured
  between any two vertebrae.
- `examples/angle_between.py` and a README section explain how.

## v2.2 (2026-12-08)

- Grey images sent through the photo path (`photo=always`) skip the film-edge
  search and levelling and use the ordinary review thresholds; they are no longer
  flagged just because no film edge was found.
- Figures made of several pictures are detected and the first picture is
  measured; the first review reason says so.
- A review reason says when only part of the spine is visible and which image
  edge it runs off.

## v2.1 (2026-12-07)

- `photo=auto|always|never` query parameter, default from `SPINECOBB_PHOTO_MODE`.
- `rectification` object (with the matrix from the uploaded image to the
  straightened film and its inverse) and `coordinate_space` in the response;
  `examples/map_to_photo.py` maps the points back onto the uploaded photo.
- The film finder retries on sideways and strongly tilted photos.
- Released under the MIT licence (`LICENSE`).

## v2.0 (2026-12-07)

- Phone photos of a film: the film is located, straightened, converted to grey and
  its lighting evened out before measuring, and a corner model trained with photo
  effects (`weights/landmark_photo.onnx`) measures it. Grey X-ray images take the
  same path as before.
- Photos use review-flag thresholds tuned for photos; `SPINECOBB_PHOTO_GATE=0`
  selects the standard ones. `SPINECOBB_RECTIFY` and `SPINECOBB_PHOTO_WEIGHTS`
  configure the photo path.

## v1.0 (2026-12-07)

- First release: a self-hosted FastAPI service that measures the upper and lower
  Cobb angles on a frontal spine X-ray with two bundled ONNX models (vertebra
  corners and spine centreline), geometry code, a second-method cross-check and a
  review flag.
- Docker files, an optional web page, tests, examples and a report on what to
  expect.
