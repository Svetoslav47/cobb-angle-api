# Hand-over: how the models were made and how to continue

Version 3.2.2, 9 December 2026. This is the last version from the original team.

[README.md](README.md) says how to run the service and what it returns.
[REPORT.md](REPORT.md) says how accurate it is. This document adds what neither
says: how each model file was made and from what data, how to retrain one and
put it into the service, what your labels must look like, how results were
measured and decisions taken, what was tried and did not help, where every
setting lives, and what we would try next. The scripts it refers to are in
[training/](training/README.md).

Conventions used below:

- **Curves within 10°**: share of labelled curves (upper and lower counted
  separately) whose reported angle is within 10° of the label. A curve the label
  has and the result does not counts as 0°.
- **Both within 10°**: share of images whose upper and lower angles are both
  within 10°.
- **Strict**: a curve counts only if its angle is within 10° and its two end
  vertebrae are within two levels in total of the labelled ones.
- **Silent failure**: a result without the review flag whose worse angle is
  more than 10° off.
- **Dev / held-out**: every test set is split in two halves; settings were
  fitted on the dev half only and reported on the held-out half (section 5).
- Numbers are copied from our decision records and training logs. Where a
  detail was not recorded, the text says "not recorded". Our guesses are marked
  as such.

## 1. The five model files

All four corner models have the network of the open-source project
Vertebra-Landmark-Detection (Yi et al., ISBI 2020; ResNet34 encoder, heads for a
centre heatmap and corner offsets, input 1024×512). One is that project's
published checkpoint; the other three descend from it by fine-tuning. The
centreline model is our own U-Net.

During development the files had other names; our decision records use them.

| Released file | Name in development | Made from | Recipe |
|---|---|---|---|
| `weights/landmark_upstream.onnx` | `vld` | The upstream published checkpoint `model_last.pth`, unchanged | Export only |
| `weights/landmark.onnx` | `vld_ft` | `model_last.pth` | `degrade`, 3 epochs, 24 min |
| `weights/landmark_photo.onnx` | `vld_ft5` (checkpoint `model_ft5b`) | the checkpoint of `landmark.onnx` | `degrade` with photo augmentation, two runs, about 83 min of training |
| `weights/landmark_alt.onnx` | `vld_ft6` | the checkpoint of `landmark.onnx` | mixed, 16,800 iterations selected of 21,600 run, 5 h 36 min |
| `weights/centerline.onnx` | centreline v2 | torchvision ImageNet ResNet18 weights | `base`, 40 epochs, 22 min |

Not released: `vld_ft2` and `vld_ft3` (two corner fine-tunes with the `framing`
recipe) and centreline v1 and v3. Section 6 says why.

The repository ships ONNX files only. The PyTorch checkpoints behind four of
them are attached to the GitHub release of tag `v3.2.2`, so fine-tuning can
continue from the released models (section 3.2):

| Checkpoint | Exported to | SHA-256 |
|---|---|---|
| `landmark.pth` | `weights/landmark.onnx` | `184f003950ad2a84c22185172b87fc221a3973e8d43d3af3f1a53e4ffae6f222` |
| `landmark_photo.pth` | `weights/landmark_photo.onnx` | `f962b3b96c14da7670181390d00c10d4081bca2c15a3b5b9d4fcd572f649c11a` |
| `landmark_alt.pth` | `weights/landmark_alt.onnx` | `b3b8c6e28285b98d079ada5f75e4e09ad7e6c9dcca5bb0e1c64d9e801861ea92` |
| `centerline.pth` | `weights/centerline.onnx` | `212631227cfbf71e60731a950a42f013a9e7845b167ee5dfe236a3a27f91313f` |

- The three corner checkpoints are plain state dicts. `centerline.pth` holds
  the state dict under `model`, plus the epoch and its validation numbers.
- All four load with `torch.load(..., weights_only=True)`; the scripts load
  them that way.
- Checked at hand-over: on the same random input, each checkpoint's raw outputs
  differ from its ONNX file's by at most 0.0002.
- The upstream checkpoint is not attached; it comes from the upstream project
  (section 3.1).

Hardware for all training: one Apple M3 laptop, PyTorch MPS back end, batch
size 2 (corner models) or 8 (centreline). Package versions are in
`training/requirements.txt`; they are the versions installed at hand-over, and
the versions at training time were not recorded separately.

### 1.1 `landmark_upstream.onnx`

- **Source:** `model_last.pth` from the Google Drive folder linked in the upstream
  project's README (see "Starting weights" in section 3.1). Our copy has
  SHA-256 `6a779e01b9a41601334e0a9541278fc557a95bd650c6c8de311204821509d19b`.
  How and when it was downloaded is not recorded; its file date (12 August 2020)
  and its name match the upstream link. Medium confidence.
- **Training:** none by us. The authors pooled the AASCE 2019 data and split it
  their own way, so our clean 118 test images were very probably in their
  training data, and this model's numbers on those images are optimistic.
- **Export:** `training/export_onnx.py` at opset 17. The export command for this
  file was not recorded; the script's defaults at the time pointed at this checkpoint.
- **Role:** third committee member for films.

### 1.2 `landmark.onnx` (default model for films)

Recipe `degrade` (`training/finetune_landmarks.py --recipe degrade`):

| Setting | Value |
|---|---|
| Start | `model_last.pth` (upstream) |
| Data | AASCE 2019 training split, 449 images with good labels, of which 404 train and 45 validation (`md5(id) % 10 == 0`) |
| Augmentation | 65% of samples through one of 11 degradations at severity 1-5 (probabilities 0.20, 0.30, 0.25, 0.20, 0.05); then the upstream chain: brightness ±32, contrast 0.5-1.5, channel shuffle, random expand up to 1.5×, horizontal mirror (0.5) |
| Loss | Focal loss on the centre heatmap + L1 on the centre offset + L1 on the four corner offsets (upstream loss) |
| Optimiser | Adam, learning rate 3e-5, 100 warm-up iterations, cosine decay to 3e-6 |
| BatchNorm | frozen (the checkpoint's running statistics) |
| Batch, seed, workers | 2, 317, 2 |
| Run | `--epochs 4 --time-budget-min 28`: stopped by the time budget after 3 epochs (606 iterations), 24 min including validation |
| Selection | lowest validation score; epochs 1-3 scored 16.08, 14.75, 14.55, so epoch 3. The start weights were not scored in this run (`--skip-baseline-val`) |
| Validation score | mean of two scores, clean and degraded (each validation image once clean and twice degraded, severities 2 and 4, kinds cycling); each score = mean AASCE-formula angle error in degrees + 1000 × mean corner error as a fraction of image height |

**Why this model is the default.** Before the comparison, a rule was fixed: the
candidate with the higher pooled share of both angles within 10° on the clean
118 test images, 660 degraded versions of them and the 98 full-length films
wins, and within one point the fine-tuned one wins. It scored 83.2% against
78.0% for the upstream model. On the full-length films alone it was worse
(79.6% against 85.7%), and it was worse within 5°.

**Reconstruction warning.** The augmentation module was changed later (the
photo option was added). The run's history records every argument above, but
not the module's code at that time. We believe the degradation and upstream
chain were unchanged; medium confidence.

### 1.3 `landmark_photo.onnx` (default model for the photo path)

Two runs of recipe `degrade` with `--p-photo`: a share of training samples is
photographed by the phone-photo simulator, then cut out with the true film
outline plus corner noise (0.6% of the photo size), a small aspect error, turned
grey and, 75% of the time, cleaned with the service's own photometric step;
20% of photo samples are the raw photo cut around the film. The remaining
samples get the degradations as in 1.2.

| Setting | Run 1 | Run 2 (released) |
|---|---|---|
| Start | checkpoint of `landmark.onnx` | checkpoint of run 1 |
| `--p-photo` | 0.5 | 0.75 |
| Learning rate, warm-up | 3e-5, 100 | 2e-5, 50 |
| Epochs, iterations | 10, 2,020 | 9, 1,818 |
| Time budget, elapsed | 62 min, 43.5 min | 42 min, 39 min |
| Workers | 4 | 4 |
| Start-weights score | 21.49 | not scored |
| Best epoch, score | 10, 16.73 | 9, 15.95 |

The decision record gives the run times as "about 58 min" and "about 38 min";
the run histories say 43.5 and 39 min. Other settings as in 1.2. The validation
score here also averages a photo score (two simulated photos per validation
image). Data: AASCE training split only.

Results on the phone-photo benchmark (section 2.3), held-out half, whole photo
path against the previous system: curves within 10° 47.6% → 74.5%. As the only
model for every image it was worse on clean films (both within 10° 88.1% →
85.6%, silent failures 6 → 8), so it is used on the photo path only. The ONNX
export matched the checkpoint to 0.0002 px.

### 1.4 `landmark_alt.onnx` (second committee member)

Recipe "mixed" (`training/finetune_landmarks_mixed.py`), one long run in chunks
of 95 minutes, resumed with the same command:

| Setting | Value |
|---|---|
| Start | checkpoint of `landmark.onnx` |
| Data | AASCE training split (404 train, 45 validation) + 71 full-length films that are not held out (65 train, 6 validation); films drawn more often by `--film-weight` (value not recorded, see below) |
| Mix per sample | clean (40%: half unchanged; the other half with framing for films, downscaling in 15% and one degradation in 70% of cases); photo (45%: simulator severity 1/2/3 with probabilities 0.25/0.35/0.40, true outline with 0.6-2% corner noise, 10% raw); bent (15%: curve amplified so the largest curve is 40-80°, sometimes a light degradation); then the upstream chain |
| Changes during the run | iterations 0-6,455 as above; 6,455-14,400: half of the clean samples replaced by small web-quality images (`--p-web 0.5`); 14,400-21,600: bent share cut to 7.5% (clean 47.5%) after the clean validation group fell at 14,400 (curves within 10° 94.1 → 87.3) |
| Optimiser | Adam, 3e-5, warm-up 200, cosine to 3e-6 over a 24,000-iteration plan; BatchNorm frozen; batch 2 |
| Run | 21,600 iterations, about 5 h 36 min including validation |
| Selection | lowest validation score; stopped after two checkpoints (19,200 and 21,600) did not beat 16,800 |
| Validation score | (2 × clean + photo + bent + web) / 5, each a score as in 1.2; groups of 51 clean, 102 photo, 39 bent and 51 web cases from the validation images |
| Not recorded | seed, film weight and workers: the run history holds no arguments; the script defaults are 6060, 2.0 and 3 |

Validation by checkpoint (curves within 10° / both within 10°, %):

| Iteration | Score | Clean | Photo | Bent | Web |
|---|---|---|---|---|---|
| start weights | 20.40 | 84.3 / 76.5 | 66.2 / 47.1 | 73.1 / 56.4 | 84.3 / 74.5 |
| 7,200 | 12.61 | 95.1 / 90.2 | 87.7 / 79.4 | 84.6 / 71.8 | 96.1 / 92.2 |
| 14,400 | 11.36 | 87.3 / 78.4 | 87.3 / 78.4 | 84.6 / 74.4 | 88.2 / 80.4 |
| 16,800 (released) | 10.70 | 93.1 / 88.2 | 86.8 / 78.4 | 92.3 / 84.6 | 96.1 / 94.1 |
| 21,600 | 11.19 | 91.2 / 84.3 | 86.8 / 77.5 | 89.7 / 79.5 | 92.2 / 86.3 |

The early stop rule was applied by hand during the run; the script now does it
with `--early-stop 2` and writes `selection.json`. As a single model it was
rejected (section 6); it is used as a committee member.

### 1.5 `centerline.onnx` (method 2: crop and cross-check)

Recipe `base` (`training/train_centerline.py --recipe base`):

| Setting | Value |
|---|---|
| Network | U-Net, ResNet18 encoder (ImageNet weights, first layer summed to one grey channel), two outputs: spine region and a centreline tube (Gaussian, sigma 2.5 px at 512×256) |
| Data | AASCE training split, 449 images with good labels, cached at 1024 px height; validation = `crc32(id) % 10 == 0` (42 images) |
| Augmentation | a degradation (70%, severities with probabilities 0.25, 0.32, 0.25, 0.13, 0.05), a crop that keeps the spine (50%), padding (30%), mirror (50%), gamma 0.7-1.4 (15%) |
| Loss | BCE + Dice on the region, 2 × BCE (positive weight 4) on the line |
| Optimiser | AdamW, 6e-4, weight decay 1e-4, one-cycle schedule (8% warm-up), batch 8 |
| Run | 40 epochs, 22.2 min; the log validates every third epoch and at the last |
| Selection | lowest mean error of the upper and lower angle against the corner labels, on the validation images clean and with three degradations at severity 3: epoch 40, 4.16° |
| Not recorded | the command line. The validation pattern fits `--epochs 40` with the default 28-minute budget (inferred). What changed between v1 (19 epochs, best 4.92°) and v2 was not recorded |

The crop framing in `spinecobb/crop_framing.json` was calibrated for this file
(`training/calibrate_crop.py`, AASCE training split, 6 December 2026; the JSON
records the file's SHA-256).

## 2. Data

### 2.1 Sources

Each provider sets its own terms; read them at the source before you use the
data.

| Dataset | Where we got it | Labels | Used for |
|---|---|---|---|
| AASCE 2019 / SpineWeb dataset 16 (609 frontal X-rays: 481 training, 128 test) | The original host (spineweb.digitalimaginggroup.ca) no longer resolved on 6 December 2026. We used a GitHub mirror, `github.com/zlinzju/ke30_u7_AASCE2019` at commit `09e58185`, folder `boostnet_labeldata` (`training/fetch_data.sh aasce`) | Four corners per vertebra, T1-L5 (68 points, `.mat`, pixels), and three angles per image (`angles.csv`) | Training split: training and validation of every model. Test split: clean test set (118 with good labels), degraded conditions, and the source of all derived benchmarks |
| AASCE 2019 challenge test set (98 full-length films) | Images: the challenge's `Archive.zip`, a public link (`https://www.dropbox.com/s/6pb78r29yl4s3j6/Archive.zip?dl=1`, SHA-256 `dd8f3ef227530e3880b390d91df00d08b91c5adad8c8a8d2830c311691b8a465`). Corner labels: `github.com/sudaoer/AASCE2019-test98-annotations` at commit `08b3c9cd` | Four corners per vertebra (`.pts`, original pixels), made from the RouterNet authors' labels on a 704-px canvas, so quantised to about 3-9 px. No official angles | 27 held out for testing; 71 for training the `framing` and mixed recipes |
| Spinal-AI2024 (20,000 synthetic 512×512 images) | `github.com/Ernestchenchen/Spinal-AI2024`, we used commit `693acc5a` (`fetch_data.sh spinal` takes the latest) | One four-corner box per vertebra, 11-21 per image, vertebra names not given; three angles per image | Test subset (4,000) as a stress test; samples of 1,000 and 200 for checks. Never trained on by a released model |
| KAUH Jordan scoliosis set (Mendeley Data `xkt857dsxk`, version 1) | Mendeley public download | Class only (scoliosis, spondylolisthesis, normal) | 40 scoliosis images of about 400×1000 px: unlabelled checks (shares of levels and flags, visual review) |
| Wikimedia Commons scoliosis X-rays | Commons category "X-rays of scoliosis" and searches; licence per file | Some captions state an angle | 41 images: unlabelled checks |

The AASCE provider asks that work using the data cite Wu et al. 2017
(see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

Label conventions used everywhere (`training/cobbtrain/datasets.py`):
17 vertebrae T1 to L5, top to bottom; per vertebra four corners in the order
top-left, top-right, bottom-left, bottom-right; `(x, y)` in pixels of the
original image. The ground-truth angles are always recomputed from the corners
with the service's own geometry (`spinecobb.geometry.measure_curves`), never
taken from `angles.csv`, so labels and results are measured the same way.

`training/audit_labels.py audit` writes `aasce/bad_labels.txt`: 42 AASCE images
(32 training, 10 test) whose corners fail basic checks (vertebrae out of order,
swapped corners, crossed outlines, size or spacing outliers). Every loader skips
them. Two of the 98 films have a swapped corner pair; the training and
benchmark code puts the corners back in order (`fix_corners`).

### 2.2 Splits and what was never trained on

| Set | Rule | Size |
|---|---|---|
| AASCE training / validation (corner models) | validation if `md5(id) % 10 == 0` | 404 / 45 |
| AASCE training / validation (centreline) | validation if `crc32(id) % 10 == 0` | 407 / 42 |
| Full-length films held out | `crc32(id) % 10 < 3` (`aasce_test98/holdout_ids.txt`) | 27 |
| Full-length films for training / validation | the rest; validation if `crc32("val:" + id) % 10 == 0` | 65 / 6 |
| Clean 118 test images, halves | `sha1("half:" + id)` even = tune (dev), odd = validate (held-out) | 47 / 71 |
| Derived benchmarks, halves | by source film, see 2.3 | about half each |

No model was trained on the AASCE test split or on the 27 held-out films, and so
on no source image of the derived benchmarks. Two caveats:

- All 98 films, the 27 included, were used once, at the start, in the pooled
  rule that chose `landmark.onnx` over the upstream model (1.2).
- The upstream model very probably saw the 118 clean test images in its own
  training (1.1).

Keep the same discipline when you add data: decide the split by a hash of the
image id before you look at results, fit settings on the dev half, and report
the held-out half.

### 2.3 Derived benchmarks

All three are built from the 118 clean test images and the 27 held-out films
only, with fixed seeds, so they can be rebuilt byte for byte (we checked this
for some cases of the photo and extreme benchmarks). Commands are in section 3.

| Benchmark | How a case is made | Cases | Halves |
|---|---|---|---|
| Phone photos (`photo_bench`) | `cobbtrain/photo_sim.py` places the film in a 3-D scene (lightbox 35%, window 25%, monitor 40%) and photographs it: tilt up to about 25°, roll up to about 20° and sometimes a quarter turn, glare, reflections, colour casts, vignetting, defocus and shake, noise, sharpening, JPEG. Severity 1, 2 and 3 per source film. Labels are the film-plane angles | 435 | 219 dev / 216 held-out, by `crc32("photo-split-20261207|" + source)` alternating within each source type |
| Small web-quality (`small_bench`) | `cobbtrain/web_sim.py`: framing (films: whole, torso or tight), downscale to about 350-500 px wide (aspect kept), mild contrast, gamma and brightness changes, sometimes sharpening, blur or burned-in letters, JPEG quality 35-80. Two variants per source | 290 | 146 / 144, the same film halves as the photo benchmark |
| Extreme curves (`extreme_bench`) | Films framed neck to pelvis; the spine bent with `cobbtrain/augment_curve.py` until the upper Cobb angle is 60-100°; resized to 250-300 px wide; defocus blur severity 1-3 and, for half the cases, extra blur over T5-T10 | 300 (180 from AASCE images, 120 from films) | 150 / 150, by `crc32("round3-split-20261207|" + source)` alternating within type |
| Degraded conditions | 11 kinds (defocus, motion blur, low contrast, under- and overexposure, noise, low resolution, JPEG, rotation, phone photo of a screen, combined) at severities 2 and 4 on a fixed hashed subset of 30 of the clean 118 (`evaluate.py --conditions all --degraded-subset 30`) | 660 | by image, as the clean 118 |

The photo simulator does not simulate lens distortion, rolling shutter,
demosaicing, multi-frame processing, curled film or photos of a paper print.

## 3. Continuing the training

### 3.1 Set-up

```sh
python3 -m venv .venv-train && . .venv-train/bin/activate
pip install -r training/requirements.txt
export SPINECOBB_DATA=$PWD/../cobb-angle-data      # data, outside the repository
export COBB_RUNS=$PWD/../cobb-angle-runs           # outputs, outside the repository
```

**Starting weights.** Clone the upstream project at the commit we used:

```sh
git clone https://github.com/yijingru/Vertebra-Landmark-Detection
git -C Vertebra-Landmark-Detection checkout b9fc05c215ea2b006564a3feb509634183a63f82
```

Its README links a Google Drive folder with the published weights. Download
`model_last.pth`, check its SHA-256 against 1.1, and pass it with `--init` or set
`COBB_UPSTREAM_WEIGHTS`. Our scripts do not import the upstream code; their ports
of it are listed in THIRD_PARTY_NOTICES.md.

**Data.** `training/fetch_data.sh` fetches AASCE and Spinal-AI2024 and runs the
label audit. The 98 films need two manual steps: unzip the 98 `.jpg` files of
the challenge's `Archive.zip` into `$SPINECOBB_DATA/aasce_test98/images/`, and
clone the label repository into `$SPINECOBB_DATA/aasce_test98/annotations_repo/repo/`
at commit `08b3c9cd799ac787ec6a537aace6560afcaa6d0e`. Then write the 27 held-out
ids (the rule in 2.2) to `$SPINECOBB_DATA/aasce_test98/holdout_ids.txt`; the
benchmark builders read that file. This reproduces our list exactly:

```sh
cd "$SPINECOBB_DATA/aasce_test98" && python3 -c "import os, zlib; \
ids = sorted(f[:-4] for f in os.listdir('images') if f.endswith('.jpg')); \
print('\n'.join(i for i in ids if zlib.crc32(i.encode()) % 10 < 3))" > holdout_ids.txt
```

The unlabelled sets are optional.

### 3.2 Reproduce or replace a corner model

The ONNX files cannot be fine-tuned directly, because the export folds BatchNorm
into the convolutions. Training starts from a checkpoint.

**To continue from a released model,** download its checkpoint from the `v3.2.2`
release (section 1) and pass it with `--init`. For example, more photo training
on top of the released photo model:

```sh
python training/finetune_landmarks.py --recipe degrade --init landmark_photo.pth \
    --p-photo 0.75 --out $COBB_RUNS/weights/photo_next
```

Checked at hand-over with two iterations: the start weights scored 15.97 on the
validation set, against 15.95 recorded for the released photo model.

**To rebuild the released models from the upstream checkpoint,** run these in
order (times on our M3 laptop):

```sh
# landmark.onnx: about 24 min
python training/finetune_landmarks.py --recipe degrade --init $COBB_UPSTREAM_WEIGHTS \
    --out $COBB_RUNS/weights/film --epochs 4 --time-budget-min 28 --skip-baseline-val

# landmark_photo.onnx: two runs, about 45 + 40 min
python training/finetune_landmarks.py --recipe degrade --init $COBB_RUNS/weights/film/model_ft.pth \
    --p-photo 0.5 --epochs 10 --time-budget-min 62 --workers 4 --out $COBB_RUNS/weights/photo --tag r1 --save-name model_r1.pth
python training/finetune_landmarks.py --recipe degrade --init $COBB_RUNS/weights/photo/model_r1.pth \
    --p-photo 0.75 --epochs 9 --lr 2e-5 --warmup-iters 50 --time-budget-min 42 --workers 4 \
    --skip-baseline-val --out $COBB_RUNS/weights/photo --tag r2 --save-name model_r2.pth

# landmark_alt.onnx: about 5.5 h in chunks; repeat the same command until it stops
python training/finetune_landmarks_mixed.py --init $COBB_RUNS/weights/film/model_ft.pth \
    --cache $COBB_RUNS/cache --out $COBB_RUNS/weights/mixed --total-iters 24000 --chunk-minutes 95 --p-web 0.5
```

The mixed run above uses the web share from the start; ours added it at
iteration 6,455 and cut the bent share at 14,400 (1.4). To repeat that exactly,
start without `--p-web`, stop at 6,455, and resume with `--p-web 0.5`, then with
`--p-clean 0.475` from 14,400.

Expect the same kind of model, not the same bytes: data loading order on other
hardware and library versions differs. Re-evaluate before you replace anything.

Speeds from our logs: about 0.9-1.0 s per iteration (batch 2) for the corner
recipes, 0.8-0.95 s for the mixed run, 50-80 s per validation of the `degrade`
recipe, and about 0.55 min per centreline epoch. A CUDA GPU should be faster;
not measured.

### 3.3 Centreline model

```sh
python training/train_centerline.py --recipe base --out $COBB_RUNS/weights/centerline --epochs 40
```

It writes `centerline_best.pth` and `centerline.onnx`. Then re-calibrate the crop
(below); the framing describes this model's own output, so an old framing with
a new model frames the corner model wrongly.

### 3.4 Export

```sh
python training/export_onnx.py --kind landmark --weights <model.pth> --out <name>.onnx --image <a test image>
python training/export_onnx.py --kind centerline --weights <centerline_best.pth> --out centerline.onnx
```

The released corner exports matched their checkpoints to 0.0002 px of decoded
corners; expect the same.

### 3.5 Evaluate

```sh
# single model (as SPINECOBB_COMMITTEE=0), clean 118
python training/evaluate.py --name new_clean --dataset aasce_test --weights new.onnx
# served committee, 27 held-out films, phone photos, small images, extreme curves
python training/evaluate.py --name new_films27 --dataset test98 --ids @$SPINECOBB_DATA/aasce_test98/holdout_ids.txt --weights new.onnx --committee
python training/evaluate.py --name new_photo --dataset photo_bench --photo-weights new_photo.onnx --committee
python training/evaluate.py --name new_small --dataset small_bench --committee
python training/evaluate.py --name new_small_photo --dataset small_bench --committee --force-photo
python training/evaluate.py --name new_extreme --dataset extreme_bench --committee
python training/summarize_runs.py new_clean new_films27 --half heldout --large
```

`evaluate.py` runs the served pipeline with the files you name (an `.onnx` on
ONNX Runtime, a `.pth` on PyTorch with `--device`), so its numbers are the
service's numbers. Runs resume where they stopped. With the committee and six
augmented passes, expect about 18 s per image on two CPU threads (development
report); a `.pth` on a GPU is faster.

### 3.6 Put a new model into the service

1. Copy the ONNX file into `weights/` under the released name, or point the
   service at it: `SPINECOBB_WEIGHTS` (film model), `SPINECOBB_PHOTO_WEIGHTS`
   (photo model), `SPINECOBB_COMMITTEE_WEIGHTS` and
   `SPINECOBB_COMMITTEE_PHOTO_WEIGHTS` (extra members, comma-separated),
   `SPINECOBB_CENTERLINE_WEIGHTS`. In Docker the same files come in through the
   build arguments `MODEL_PATH`, `PHOTO_MODEL_PATH`, `ALT_MODEL_PATH`,
   `UPSTREAM_MODEL_PATH`, `CENTERLINE_MODEL_PATH` (`Dockerfile`).
2. The committee member names in every response (`confidence.members`,
   `*.source.member`, `/api/health`) are the file names without `.onnx`. Keep the
   names if apps read them.
3. Re-fit what depends on the model (3.7), update README and REPORT numbers, and
   run `python -m pytest` and `python scripts/smoke.py`.

### 3.7 What to re-fit after a model changes

| Changed | Re-fit | Script | File to update |
|---|---|---|---|
| Centreline model | Crop framing | `calibrate_crop.py --centerline-weights new.onnx --out f.json` | `spinecobb/crop_framing.json` |
| Centreline model | Large-curve rule (it reads the centreline angle) | `fit_committee_thresholds.py` | `spinecobb/committee.json` |
| Any committee member | Level thresholds, per-curve cap, large-curve rule | `evaluate.py --committee` on the dev halves of clean 118, photo, small, extreme; then `fit_committee_thresholds.py` | `spinecobb/pipeline.py` (`COMMITTEE_HIGH_DEG`, `COMMITTEE_LOW_DEG`, `COMMITTEE_OTHER_CURVE_MAX_DEG`), `spinecobb/committee.json` |
| Photo model or photo path | Photo review thresholds | `evaluate.py --dataset photo_bench`, then `tune_photo_gate.py --target 95 --margin 3 --require-outline` | `spinecobb/photo_gate.json` |
| Film model | Standard review thresholds | `analyze_eval.py --tune` (not adopted last time; section 6) | `spinecobb/confidence.py` `ConfidenceConfig` |

Check of the tooling: refitting the photo thresholds from our stored
evaluation records with the command above reproduces the served
`photo_gate.json` exactly.

The level thresholds depend on the mix of the dev pool. Ours pooled the dev
halves of the clean 118, photo, small and extreme sets (412 images for the
levels, 708 images and 1,368 curves for the per-curve cap). A pool of mostly
hard images lowers the "low" threshold sharply.

## 4. Using your own images

**The corner models train on four corner points for each of the 17 vertebrae
T1-L5.** The target generator (`cobbtrain/train/targets.py`) builds a heatmap
peak at each vertebra's centre and four offsets to its corners, and needs all 17
in order. The centreline model's targets are also built from those corners.
Clinician angles alone, with or without end vertebrae, cannot train either
model with these scripts.

What clinician angles can do, with `training/measure_images.py`:

| Use | Needs | How |
|---|---|---|
| Measure accuracy on your images | angles | curves within 10°, both within 10°, per path |
| Choose between models, paths and angle sources | angles | the records hold all three member angles, so one run scores primary, median and each with or without the large-curve rule; run with `--photo always` and `--photo auto` to compare paths |
| Re-fit the confidence-level thresholds and the per-curve cap | angles | `fit_committee_thresholds.py --set own=<out>` on the dev half (`--split hash` assigns halves by file name) |
| Switch the large-curve rule on or off per path, or re-fit it | angles | as above; this is how it was switched off on the photo path |
| Strict measure, and whether errors come from end vertebrae or from the endplate tilts | angles and end vertebrae | the CSV's `*_from`, `*_to` columns; the README's tilt formula gives our angle between your end vertebrae |
| Re-fit the review flag | angles | the records keep the raw check values (`confidence.details`), but `tune_photo_gate.py` reads `evaluate.py` records; adapting it is untested |

Label CSV for `measure_images.py`: `image,upper_deg,lower_deg` and optionally
`upper_from,upper_to,lower_from,lower_to` (T1-L5). An empty angle means no curve.

What needs corner labels: any training or fine-tuning of the corner models,
training the centreline model, and building simulated benchmarks from your
images (the simulators move the corners with the image). The loaders read the
AASCE `.mat` layout and the 98-film `.pts` layout (68 lines `x y` in the order
above); for your own corners, add a loader that returns
`cobbtrain.datasets.Sample` objects and include them in `build_items`
(`cobbtrain/train/film_aug.py`).

Routes to corner labels that we did not try:

- Annotation by hand, for example by pre-filling the service's 68 points and
  correcting them in a tool; 17 × 4 points per image.
- Synthetic X-rays rendered from public CT scans with vertebra segmentations,
  with the corners taken from the projected vertebral bodies.
- The 16,000 Spinal-AI2024 training images: four-corner boxes exist, but
  vertebra names do not, and 42% of images have exactly 17 boxes. The loader
  (`load_spinal_ai2024`) is there; no corner model was trained on them.
- Our guess, untested: a loss on the Cobb angle computed from the predicted
  corners, so angle-only labels could steer a fine-tune.

## 5. How we evaluated and decided

- **Engine.** Every test number here and in REPORT.md comes from the served
  pipeline run by `evaluate.py` (or an earlier version of it) over a labelled
  set, one record per image, or from offline tables computed from those records
  (for example the committee before it was built in). PyTorch on MPS and
  ONNX Runtime agreed to 0.0002 px; four clean images re-run with the released
  ONNX files through `training/evaluate.py` gave the stored member angles and
  reported angles to three decimals.
- **Sets reported for every decision.** Clean 118 (held-out half for fitted
  settings), the 27 held-out films, the held-out halves of the photo, small and
  extreme benchmarks, and, as an independent stress test, Spinal-AI2024 test
  images. Real web images without labels were run for shares of levels and flags
  only.
- **Fitted settings.** Always fitted on dev halves only, then reported once on
  held-out halves. Exception: the photo held-out half was looked at several
  times while the photo-path angle source and rule were chosen, so it is no
  longer a first look.
- **Acceptance.** After the first model choice (the pooled rule in 1.2), a
  change was adopted only if, on clean 118, the 27 held-out films and (once the
  photo path existed) the held-out photos, neither curves within 10° nor both
  within 10° dropped by more than 0.5 points, and silent failures did not
  increase. Model candidates were also checked for an ONNX export that decodes to
  within 0.0002 px of PyTorch. The straightening step additionally had to hold on
  Spinal-AI2024 (at most 0.5 points lower), and failed there.
- **Statistics.** McNemar tests on paired curves were used once (the alternative
  single model, section 6); one-sided 95% upper bounds (Clopper-Pearson) for
  silent-failure rates.
- **Real images over simulated ones.** When a user's labelled real images and
  our simulated benchmarks disagreed, we followed the real images (section 7).
- **Decision records.** Each decision was written up with the runs behind it;
  those records are not in this repository, and their content is summarised
  here and in REPORT.md.

## 6. Tried and did not help

Numbers are on data not used for the choice (held-out halves, the 27 films,
or the whole clean 118 when two models were compared) unless stated.

### More training on simulated variations of the same films

| Attempt | Result | Why not adopted |
|---|---|---|
| `framing` recipe, about 1,000 iterations (`vld_ft2`) | Own validation: overall score 28.4 → 23.4, but clean angle error 3.51° → 4.45°, level shifts 4 → 7 of 45, largest-curve bias on bent cases −0.4° → −2.8° | Worse on clean images and on large curves |
| `framing` recipe for large curves, 67 min, 3,500 iterations, curves bent to 65-100° in small blurred whole-torso frames (`vld_ft3`) | Extreme held-out both within 10° 29.3% → 42.0%; clean 118 88.1% → 83.9%; 27 films 92.6% → 88.9%; silent failures 6 → 8 | Clean films lost more than 0.5 points |
| Mixed recipe as the only model (`landmark_alt.onnx`) | Photos 79.8% → 82.4% curves within 10° (p = 0.16); extreme 51.3% → 70.5%; Spinal-AI2024 (1,000-image sample) 87.4% → 92.4%; but clean 118 93.8% → 91.6% curves, 88.1% → 85.6% both, silent 6 → 10; 27 films 94.3% → 90.6%; clean curves of 60°+ 81% → 69% within 10° | Same trade as `vld_ft3`: gains on simulated material, losses on real films. Kept as a committee member |
| Photo model as the only model | Clean 118 both within 10° 88.1% → 85.6%, silent 6 → 8; 27 films 92.6% → 96.3% | Clean films lost; photo path only |
| Centreline v3 (`framing` recipe, 25 min, films added) | 27 films tied at 92.6%; its 118-image run could not finish (the laptop ran out of memory) and was not better on the 77 records that did | Not shown better |

### Severe curves

- **Straightening** (`SPINECOBB_STRAIGHTEN=1`, off): resample the image along the
  centreline, detect on the straight spine, map back. Extreme benchmark both
  within 10° 27.3% → 71.0% (held-out half 29.3% → 67.3%), clean 118 88.1% →
  91.5%. On 4,000 Spinal-AI2024 images, not used for any choice, 77.3% → 36.2%,
  with 7 of 14 accepted results wrong: the centreline model misreads that image
  style and the step fires on mild curves. A second straightening pass was worse
  (held-out 67.3% → 63.3%).
- **Rules that put the centreline angle into the reported number** lost 14-43
  curves on a 1,000-image Spinal-AI2024 sample. The adopted rule only chooses
  among corner-model readings.
- **Large-curve rule on the photo path:** see section 7.
- **Two-way large-curve rule** (report the member closest to the centreline
  angle, up or down, instead of the highest): photo held-out 79.8% → 81.2%
  curves within 10° (highest: 81.0%), both within 10° 68.5% → 67.6%; small images
  through the photo path 90.7% → 92.1%; extreme 51.3% → 57.4% (highest: 62.4%).
  A few curves on simulated sets only; not adopted.

### Review flag and confidence

- **Re-fitted standard thresholds** (first version): cut clean silent failures 5
  → 3 but raised degraded ones 1 → 4. **A flag on any curve above 45°:** clean
  silent 5 → 3, but clean coverage 55% → 35%.
- **Learned review flag** (logistic regression on the check values, fitted on dev
  halves): photo silent failures 7 → 3 but 88% of photos flagged instead of 75%;
  clean 118 flagged 45.8% → 25.4% but silent 6 → 7. Refitted later with small
  images: at thresholds that keep 90%+ of unflagged results right, 80-98% of
  real web images are still flagged.
- **Flag from model disagreement alone** (spread above 3.7°): more right among
  unflagged results, but it flags more (clean 70% against 45%, photos 88%
  against 75%) and still 95% of real images.
- **Alternative per-curve level definitions** (photo held-out, share of curves
  at medium or high / share of those within 10°; image level 56.2% / 90.7%,
  adopted 64.3% / 90.0%): the curve's own spread only, 70.7% / 88.2%; "another
  member agrees within 5°", 88.1% / 83.5%; a cap of 15° instead of 12°, 67.9% /
  88.8%; a per-curve "high", high-level accuracy 98.0% → 94.4% on photos and
  88.9% → 72.1% on extreme curves; definitions using the centreline cut coverage
  on Spinal-AI2024 from 65% to 13-25%.

### Photo path and web images

- **Photometric clean-up when no film outline is found:** one more curve right of
  the held-out photos (0.2 points).
- **Routing small grey images to the photo path** (all images: clean 118 +0.9 /
  +1.7 points, but 27 films −1.8 / −3.7 and small held-out −0.4 / −0.7 with 4
  more silent failures; longest side below 1,200 px: on the 5 of 27 films it
  touched, curves within 10° 9/10 → 8/10). Offered as `photo=always` instead.
- **Inverting bone-dark images:** would have inverted 2 of 216 normal photos.
- **Trimming the neck from the crop:** prototype only; numbers not recorded.

### Vertebra numbering

- **Chain repair** (drop implausible vertebrae, refill from other heatmap
  candidates): better on the 71 development films, but on the 27 held-out films
  strict 73.6% → 69.8% and one-level-high shifts 1 → 6.
- **Three other ways of finding T1:** a classifier on numbering diagnostics
  (clean 118: 16 results moved right, 15 wrong), a patch classifier at the
  shoulders and pelvis (27 films: 5 right, 9 wrong), a learned choice among the
  possible 17-vertebra runs (27 films: 15 → 12-15 correctly numbered).

## 7. Simulated images against real ones

Three decisions that looked right on our simulated benchmarks did not hold on a
user's real images:

| Decision | Simulated benchmark said | Real images showed |
|---|---|---|
| Median of three models on the photo path (v3.0) | Held-out simulated photos: 79.8% → 82.1% curves within 10° | The photo model alone was within 10° clearly more often on phone photos, clean web images and small low-quality images (a user's test against clinician-measured angles); v3.1 went back to it |
| Large-curve rule on the photo path (v3.1) | 79.8% → 81.0%; 26 curves better, 12 worse | Fired 36 times, made the angle worse about as often as better (a 64° curve read 97°); off on the photo path since v3.2 |
| Per-curve level (v3.2) | 5-10 points more curves at medium or high, with their accuracy unchanged within about one point | A user's re-test found 45 of 48 curves right at medium or high, against 38 of 39 with the image level. Three of the curves it added were wrong, all of them large curves read too low |

What did carry over: the image-level confidence level. At medium or high a
user found 38 of 39 curves right on real images, in line with 91-97% on our
held-out sets other than the extreme cases (71%).

Related observations:

- Our small benchmark (shrunk copies of good films) scores 94.3% on the standard
  path and 90.7% with `photo=always`; a user's test on small real images found the
  opposite order. Image size alone is not what makes small real images hard.
- The photo simulator's difficulty alone moved the estimate a lot: an earlier,
  milder simulation scored the previous system at 83% curves within 10°, the
  rebuilt one at 48%.
- Training on simulated variations of the same few hundred films stopped paying
  off on real films (section 6).

Our reading, a guess: the simulators reproduce what we thought of (blur,
compression, perspective, glare) on top of well-framed research films; real
small images differ in source, framing (head to pelvis, the count starting in
the neck), implants, burned-in marks and in the curves themselves. Treat a
simulated gain of a few points as a hypothesis to check on labelled real images.

## 8. Where the settings are

| File | Constant or key | Value | Controls | How it was set |
|---|---|---|---|---|
| `spinecobb/pipeline.py` | `COMMITTEE_HIGH_DEG` | 3.71 | Level `high` when the largest member spread is at most this | Loosest spread with ≥95% of dev images both within 10° (412 dev images: clean tune, photo, small, extreme dev; median angle) |
| `spinecobb/pipeline.py` | `COMMITTEE_LOW_DEG` | 8.53 | Level `low` above this | Smallest spread above which ≤60% of dev images were right, same pool |
| `spinecobb/pipeline.py` | `COMMITTEE_OTHER_CURVE_MAX_DEG` | 12.0 | Per-curve `medium` needs the other curve's spread at most this | Largest of 10, 12, 15, 20, 25, 30, 40 keeping precision at medium or high within about one point on every dev set (12 lost 1.3 on photo dev, 15 lost 1.4 on extreme dev) |
| `spinecobb/pipeline.py` | `COMMITTEE_EXTRA`, `COMMITTEE_PHOTO_EXTRA` | `landmark_alt`, `landmark_upstream` / `landmark_alt`, `landmark` | Extra committee members per path | Three different training histories per path; on the clean tune half no three-member combination beat the default model, on photo and small dev halves it did |
| `spinecobb/pipeline.py` | `DEFAULT_COMMITTEE`, `DEFAULT_SEVERE_RULE`, `DEFAULT_RECTIFY`, `DEFAULT_PHOTO_GATE`, `DEFAULT_PHOTO_MODE`, `DEFAULT_STRAIGHTEN` | True, True, True, True, `auto`, False | Defaults behind the environment variables in the README | Decisions above |
| `spinecobb/pipeline.py` | `TTA_PASSES` | 6 passes (identity, mirror, two gammas, CLAHE, shrink and pad) | Augmented passes per corner model | Not recorded |
| `spinecobb/committee.json` | `angle_source.standard` / `.photo` | `committee` / `primary` | Which member's curve is reported | Films: median adopted with the committee; photo path: a user's real images (section 7) |
| `spinecobb/committee.json` | `severe_rule.min_spread_deg`, `min_centreline_deg`, `enabled` | 5.0, 45.0, true | Large-curve rule on films | Grid search on pooled dev halves (clean tune 47, small dev 146, photo dev 219, extreme dev 150), median as base: most curves within 10° gained |
| `spinecobb/committee.json` | `severe_rule.photo.*` | 5.0, 50.0, enabled false | Photo-path rule and the `large_curve_suspected` hint there | Photo dev only, primary as base, both within 10° not lower; switched off from real images |
| `spinecobb/photo_gate.json` | `config` | see file | Review thresholds for colour photos; `flag_without_outline` flags photos without a found film outline | `tune_photo_gate.py`, photo dev half (219), target 95% right among unflagged + 3 points margin; held-out reached 86.8% |
| `spinecobb/crop_framing.json` | `params` | see file | Crop margins around the centreline and plausibility limits | `calibrate_crop.py` on the AASCE training split: top margin at the 50th percentile, bottom at the 95th (75th first; it cut at or above L5), sides at the 75th, 95% of training images left uncropped |
| `spinecobb/confidence.py` | `ConfidenceConfig` defaults | see file | Standard review checks | Plausibility limits at about the 99.5th percentile of 567 clean AASCE label sets (code comment); method disagreement 10°; a re-fit was not adopted |
| `spinecobb/rectify.py` | `PHOTO_CHROMA` | 1.0 | Colour above this (grey levels) means a photo | Not recorded beyond the code comment |
| `spinecobb/rectify.py` | `SPINE_ROTATIONS`, `QUAD_FALLBACK`, `NOFOUND_CLEAN`, `FORCED_GREY_NO_OUTLINE`, `FORCED_GREY_NO_DESKEW` | True, True, False, True, True | Film-finder retries; behaviour of grey images under `photo=always` | Adopted or rejected by the acceptance rule (sections 5, 6) |
| `spinecobb/geometry.py` | `_THORACIC_REL_LIMIT`, `_END_TIE_TOL_DEG` | 10.5/16, 0.5 | Upper / lower curve split; tie-breaking of end vertebrae | Not recorded |
| `spinecobb/cropping.py` | `PARTIAL_EDGE_FRAC` | 0.05 | "Only part of the spine visible" reason | Not recorded |
| Environment | `SPINECOBB_*` | README, "Configuration" | Model files, threads, switches | |

## 9. Open problems and what we would try next

All of these are untested ideas.

1. **Large curves read too low on small, low-quality real images.** None of our
   sets reproduces it, so it cannot be measured without labelled real images of
   that kind. What we know: on small simulated films with curves of 60° or more,
   the photo path read 4 of 5 within 10° against 0 of 5 on the standard path
   (mean error −8.7° against −13.9°; 40 held-out cases), and a user's test on
   small real images also favoured the photo path (REPORT.md). First steps:
   run `measure_images.py` with `--photo always` and `--photo auto` on your
   labelled small images, compare primary, median and highest member per
   curve, and decide routing and angle source per image type from that.
2. **Corner labels for 100-200 images of the kind users send**, including the
   extreme, blurry and low-resolution ones, then fine-tune with the `degrade`
   recipe plus these images, and evaluate on a held-out part of them.
3. **End vertebrae.** Offline, taking the vertebra chain from `landmark_alt` and
   redrawing the curve lines from it raised strict on the 27 films 77.4% → 81.1%;
   voting the end vertebrae across members raised strict on photos 58.3% → 62.4%.
   Both need the curve lines redrawn from other vertebrae; not built.
4. **Train the centreline model on small and photographed images.** It decides
   the crop and therefore where the count starts.
5. **Reject uploads that are not X-rays**, and say so.
6. **Sensitivity to how the image was shrunk.** A user reported that the same
   picture, reduced to 1024 px on the long side by two different resizers, gave
   main angles up to 9.5° apart and a different confidence level on 2 of 6
   images. We did not measure this. The level does not capture it, because it
   compares the three models on one copy. Things to try:
   - make the copy in one place and one way, for example on the server;
   - score your labelled images with copies made exactly as your app makes them;
   - measure two differently made copies and treat a large difference between
     them as low confidence.
7. **int8 quantisation** for speed; not tried.
