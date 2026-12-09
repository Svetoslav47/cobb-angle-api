# Cobb angle API

> **Research prototype. Not a medical device.** The numbers this service returns
> have not been cleared for clinical use. Every result must be reviewed by a
> qualified clinician before it informs any decision.

**Continuing the work:** [HANDOFF.md](HANDOFF.md) explains how each model was
made, how to retrain, evaluate and install one, and where every setting lives.
The scripts are in [training/](training/README.md); they are not part of the
service or the Docker image.

A self-hosted HTTP service that measures the upper (thoracic) and lower (lumbar)
Cobb angles on a frontal (PA/AP) spine X-ray. One image goes in as a file upload;
the JSON response carries both angles, the end and apex vertebrae, the corners and
endplate tilts of the 17 vertebrae T1-L5, a confidence level (high, medium, low), a
"flagged for review" flag, and a second, independent measurement used as a
cross-check. Three differently trained vertebra-corner models measure every image
(a committee); the spread between them gives the confidence level. For films the
reported angle is, by default, the median of the three; for phone photos and
other images on the photo path it is the photo model's own angle (see
[Which model's angle is reported](#which-models-angle-is-reported)). Inference runs on the CPU through
ONNX Runtime with five bundled models; PyTorch is not needed:

| File | Role |
|---|---|
| `weights/landmark.onnx` | Vertebra corners: the default model for films (first committee member) and the third member for photos. |
| `weights/landmark_photo.onnx` | Vertebra corners on phone photos of a film: the default model for photos. |
| `weights/landmark_alt.onnx` | Vertebra corners, trained differently: second committee member on both paths. |
| `weights/landmark_upstream.onnx` | Vertebra corners, the upstream project's published model: third member for films. |
| `weights/centerline.onnx` | Spine centreline (crop and cross-check). |

Phone photos of a film are accepted (see [Phone photos](#phone-photos)).

Contents: `api/` (FastAPI app and the optional page), `spinecobb/` (inference,
geometry, confidence checks, committee, phone-photo film finder), `weights/` (the
five models), `tests/`, `scripts/smoke.py`, `examples/`, `CHANGELOG.md`,
`REPORT.md` (measured accuracy), `HANDOFF.md` and `training/` (how the models
were made; retraining and evaluation tools), `LICENSE`, `THIRD_PARTY_NOTICES.md`.

## Quick start

### Docker Compose

```sh
docker compose up -d --build
curl http://127.0.0.1:8000/api/health
```

The compose file builds for `linux/amd64` (remove the `platform:` line to build
for another architecture), publishes the port on `127.0.0.1:8000` only, and runs the
container read-only with all capabilities dropped (see
[Security and privacy](#security-and-privacy)).

Building for `linux/amd64` on an Apple Silicon Mac: use Docker's BuildKit builder
(`docker buildx build --platform linux/amd64 ...`, which `docker compose` uses
when buildx is installed). The legacy builder (`docker build` without buildx) was
seen to take the arm64 variant of the base image despite `--platform linux/amd64`
and then fail; on an x86-64 server a plain `docker build` builds natively.

### Plain Docker

```sh
docker build -t cobb-angle-api .
docker run -d --name cobb-angle-api \
  -p 127.0.0.1:8000:8000 \
  --read-only --tmpfs /tmp:size=64m \
  --cap-drop ALL --security-opt no-new-privileges:true \
  cobb-angle-api
```

The image has a `HEALTHCHECK` that calls `/api/health` and fails until the
models are loaded.

### Without Docker

Python 3.9 or newer.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
SPINECOBB_THREADS=2 uvicorn api.app:app --host 127.0.0.1 --port 8000 --workers 1
```

The models are found in `weights/` relative to the repository unless
`SPINECOBB_WEIGHTS` / `SPINECOBB_PHOTO_WEIGHTS` / `SPINECOBB_CENTERLINE_WEIGHTS` /
`SPINECOBB_COMMITTEE_WEIGHTS` / `SPINECOBB_COMMITTEE_PHOTO_WEIGHTS` say otherwise
(see [Configuration](#configuration)). Keep `--workers 1`: each worker loads all
the models (see [Resources and timing](#resources-and-timing)).

Checks:

```sh
pip install -r requirements-dev.txt
python -m pytest          # unit tests; synthetic data only, no image files needed
python scripts/smoke.py   # the five models load; a synthetic film and a synthetic photo go through
```

## API reference

There is no OpenAPI/Swagger page (it is disabled because it loads assets from
public CDNs). Every response carries `Cache-Control: no-store`,
`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy:
no-referrer` and a same-origin `Content-Security-Policy`.

### `GET /api/health`

```json
{
  "status": "ok",
  "model_loaded": true,
  "models": {
    "landmark":       {"loaded": true, "weights": "landmark.onnx"},
    "photo_landmark": {"enabled": true, "loaded": true, "weights": "landmark_photo.onnx"},
    "centerline":     {"enabled": true, "loaded": true, "weights": "centerline.onnx"},
    "committee": {
      "enabled": true,
      "members": ["landmark", "landmark_alt", "landmark_upstream"],
      "photo_members": ["landmark_photo", "landmark_alt", "landmark"],
      "missing": [],
      "levels_deg": {"high_max": 3.71, "low_above": 8.53, "curve_other_max": 12.0},
      "severe_rule": {
        "enabled": true,
        "mode": "default",
        "standard": {"enabled": true, "min_spread_deg": 5.0, "min_centreline_deg": 45.0},
        "photo":    {"enabled": false, "min_spread_deg": 5.0, "min_centreline_deg": 50.0}
      }
    },
    "angle_source": {"standard": "committee", "photo": "primary"}
  },
  "crop_enabled": true
}
```

| Field | Meaning |
|---|---|
| `status` | Always `"ok"` when the process answers. |
| `model_loaded` | `false` if the pipeline failed to load at start-up; `/api/measure` then returns 503. Use this field for readiness checks. |
| `models.landmark` | The corner-detection model (method 1, produces the reported angles). `weights` is the file name only. |
| `models.photo_landmark` | The corner model used for phone photos. `enabled` follows `SPINECOBB_RECTIFY`. If the file is missing or cannot be loaded, the service still starts, photos are measured with the ordinary corner model, and this shows `loaded: false` (the reason goes to the server log). |
| `models.centerline` | The centreline model (method 2, the cross-check). If it fails to load, the service keeps measuring with method 1 alone and shows `loaded: false` here. |
| `models.committee` | The corner-model committee. `enabled: false` when `SPINECOBB_COMMITTEE=0`. `members` / `photo_members`: the models that actually loaded for films and for photos, default first. `missing`: member files that were missing or failed to load; the service still starts and measures with the members it has (with only the default model left there is no confidence level). `levels_deg`: the spread thresholds of the confidence level (`curve_other_max`: see [Per-curve level](#per-curve-level)). `severe_rule`: whether the [large-curve rule](#large-curves) is on for films (`standard`) and for the photo path (`photo`), with its thresholds; `mode` is `"default"` (the per-path setting; photo path off), `"all"` or `"off"` (`SPINECOBB_SEVERE_RULE`). |
| `models.angle_source` | The default source of the reported angle for films (`standard`) and for the photo path (`photo`): `"committee"` (median of the three models) or `"primary"` (the path's default model). Both `"primary"` when the committee is off. A request can override it with `angle_source`. |
| `crop_enabled` | Whether method 1 runs on a crop around the spine found by method 2. |

### `POST /api/measure`

Request:

- Body: `multipart/form-data` with the image in a field named **`file`**. Other
  fields are ignored. The file name is not used except as a hint for DICOM detection.
- Formats: JPEG, PNG, BMP, TIFF, WebP, DICOM (detected from the file content or a
  `.dcm`/`.dicom`/`.dic` extension). Colour images are accepted; alpha is flattened.
- Size: at most 25 MB per upload (`SPINECOBB_MAX_UPLOAD_MB`); each side between
  64 and 12000 pixels.
- Query parameter `tta` (boolean, default `true`): test-time augmentation. `true`
  runs the corner model on six variants of the image and fuses them; `false` runs
  one pass (faster, and the pass-agreement checks of the confidence gate have
  nothing to compare).
- Query parameter `photo` (`auto`, `always` or `never`; default
  `SPINECOBB_PHOTO_MODE`, which defaults to `auto`): which uploads take the
  [phone-photo path](#phone-photos). `auto` decides from the colour of the image;
  `always` sends every image through it, grey films included (for a grey image:
  lighting correction and the photo corner model, but no film-edge search, no
  levelling and the ordinary review thresholds; see
  [Phone photos](#phone-photos)); `never` measures every image as a film. Any
  other value is a 422.
- Query parameter `angle_source` (`primary` or `committee`; default
  `SPINECOBB_ANGLE_SOURCE`, and without it films `committee`, photo path
  `primary`): which model's angle is reported for this request (see
  [Which model's angle is reported](#which-models-angle-is-reported)). The
  confidence level and the member angles are the same either way. Any other
  value is a 422.

```sh
curl -sS -F "file=@xray.jpg" http://127.0.0.1:8000/api/measure
curl -sS -F "file=@xray.jpg" "http://127.0.0.1:8000/api/measure?tta=false"
curl -sS -F "file=@photo.jpg" "http://127.0.0.1:8000/api/measure?photo=always"
curl -sS -F "file=@xray.jpg" "http://127.0.0.1:8000/api/measure?angle_source=primary"
```

See `examples/measure.sh`, `examples/client.py` (standard-library Python client),
`examples/map_to_photo.py` (maps the returned points back onto an uploaded
phone photo) and `examples/angle_between.py` (the angle between two vertebrae you
choose).

Response `200` (a real response for a clean film, default settings, trimmed: one
of 17 vertebrae, one of 3 curves, two of 60 centreline points, base64 strings
shortened):

```json
{
  "upper_curve": {
    "angle_deg": 23.4,
    "upper_end_vertebra": "T6",
    "lower_end_vertebra": "T11",
    "apex_vertebra": "T8",
    "convex_side": "left",
    "region": "thoracic",
    "upper_line": [[205.6, 392.5], [299.9, 409.4]],
    "lower_line": [[202.9, 842.8], [309.9, 817.7]],
    "source": {"member": "landmark_upstream", "selection": "median"}
  },
  "lower_curve": {
    "angle_deg": 20.2,
    "upper_end_vertebra": "T11",
    "lower_end_vertebra": "L3",
    "apex_vertebra": "L1",
    "convex_side": "right",
    "region": "lumbar",
    "upper_line": [[181.5, 778.1], [296.7, 757.2]],
    "lower_line": [[205.3, 1201.8], [334.8, 1224.5]],
    "source": {"member": "landmark_alt", "selection": "median"}
  },
  "all_curves": [{"angle_deg": 13.2, "...": "same shape as upper_curve"}],
  "confidence": {
    "score": 0.67,
    "flagged": false,
    "reasons": [],
    "level": "medium",
    "model_spread_deg": {"upper": 4.6, "lower": 3.0},
    "member_angles_deg": {"upper": [24.9, 20.3, 23.4], "lower": [22.8, 20.2, 19.8]},
    "members": ["landmark", "landmark_alt", "landmark_upstream"],
    "reported_member": {"upper": "landmark_upstream", "lower": "landmark_alt"},
    "severe_rule": {"upper": false, "lower": false},
    "curve_level": {"upper": "medium", "lower": "medium"},
    "large_curve_suspected": {"upper": false, "lower": false}
  },
  "vertebrae": [
    {"name": "T1", "corners": [[220.6, 75.3], [321.5, 71.1], [224.8, 113.9], [322.1, 110.5]], "score": 0.51,
     "tilt_superior_deg": -2.3, "tilt_inferior_deg": -2.0}
  ],
  "image": {"width": 594, "height": 1616},
  "timings_ms": {"total": 16437.9, "inference": 16428.8},
  "model": {"name": "vld-resnet34", "tta_passes": 6},
  "second_opinion": {"upper_angle_deg": 23.2, "lower_angle_deg": 22.1, "max_difference_deg": 1.7, "agrees": true},
  "centerline": [[270.3, 76.8], [274.0, 102.1]],
  "crop_box": null,
  "coordinate_space": "uploaded",
  "rectification": {"applied": false, "mode": "auto", "H": null, "H_inv": null, "rectified_size": null},
  "rectified": null,
  "reported_curves": {
    "authoritative": ["upper_curve", "lower_curve"],
    "all_curves_from": "landmark",
    "angle_source": "committee",
    "from_other_model": {"upper": true, "lower": true},
    "note": "upper_curve and lower_curve are the reported results. all_curves and vertebrae come from the primary model (landmark, drawn on the overlay); both reported curves come from other models, so they differ from all_curves."
  },
  "display_jpeg_base64": "/9j/4AAQ...",
  "overlay_png_base64": "iVBORw0K...",
  "overlay_scale": 0.98989898989899,
  "request_id": "fe84ae47dedd"
}
```

All coordinates are `[x, y]` in pixels, origin top-left, in the space named by
`coordinate_space`: `"uploaded"` = pixels of the uploaded image (every image that
did not take the photo path); `"rectified"` = pixels of the straightened film
(a phone photo, or any image sent with `photo=always`). This applies to the
vertebra corners, the curve lines, the centreline, the crop box and the `image`
size; `display_jpeg_base64` and the overlay then show the straightened film, so
the points line up with them. To draw on the user's original photo, map the
points with `rectification.H_inv` (see [Phone photos](#phone-photos)).

| Field | Meaning |
|---|---|
| `upper_curve` | Largest curve whose apex is in T1-T11 (`region: "thoracic"`), or `null` if there is none. |
| `lower_curve` | Largest curve whose apex is in T12-L5 (`region: "lumbar"`), or `null`. |
| `*.angle_deg` | Cobb angle in degrees, one decimal. |
| `*.upper_end_vertebra`, `*.lower_end_vertebra` | End vertebrae; the angle is measured between the superior endplate of the upper one and the inferior endplate of the lower one. |
| `*.apex_vertebra` | Vertebra furthest from the line joining the end vertebrae. |
| `*.convex_side` | `"left"` or `"right"` **of the image** (not of the patient). |
| `*.upper_line`, `*.lower_line` | The two endplate lines the angle is measured between, two points each. The whole curve (angle, end vertebrae, apex and lines) comes from one model, named in `source`; when that is not the primary model, the lines can differ slightly from the corners in `vertebrae`. |
| `upper_curve.source`, `lower_curve.source` | Where this curve comes from: `member` is the model that measured it (a name from `confidence.members`) and `selection` how it was chosen: `"primary"` (the path's default model), `"median"` (the model with the middle angle of the three) or `"highest"` (the [large-curve rule](#large-curves) chose the highest reading). |
| `all_curves` | Every curve of at least 5 degrees found on the spine by the **primary** model, top to bottom, same shape as above (without `source`). The reported `upper_curve` / `lower_curve` can come from another model and then differ from the matching entry here; they are the authoritative result (see `reported_curves`). |
| `confidence.score` | 0-1. Unflagged results are in 0.5-1, flagged ones in 0-0.49. |
| `confidence.flagged` | `true` = the result needs review before use (see [Reading the result](#reading-the-result)). |
| `confidence.reasons` | Human-readable reasons for the flag; can also note that the large-curve rule reported the highest reading. Usually empty when not flagged. |
| `confidence.level` | `"high"`, `"medium"` or `"low"`: how well the three corner models agree (see [Confidence level](#confidence-level)). `null` when the committee is off or fewer than two members loaded. |
| `confidence.model_spread_deg` | `{upper, lower}`: largest minus smallest of the members' angles for each curve, in degrees. The level uses the larger of the two. `null` without a committee. |
| `confidence.member_angles_deg` | `{upper: [...], lower: [...]}`: each member's angle for that curve, in the order of `members`; `0` means that member found no such curve. The first value is always the primary model's angle. Which value is reported depends on the angle source and the large-curve rule (`*.source`). `null` without a committee. |
| `confidence.members` | Names of the corner models that measured this image, default (primary) model first (`landmark_photo` first for a photo). `null` without a committee. |
| `confidence.reported_member` | `{upper, lower}`: the member whose curve is reported (the same as `*.source.member`). `null` without a committee. |
| `confidence.severe_rule` | `{upper, lower}`: `true` where the large-curve rule replaced the angle source's choice with the highest reading; one line in `confidence.reasons` then says so. `null` without a committee. |
| `confidence.curve_level` | `{upper, lower}`: `"high"`, `"medium"` or `"low"` for each curve on its own (see [Per-curve level](#per-curve-level)); `null` for a curve that is not reported, and both `null` without a committee. Use this to decide per curve whether to show the angle. |
| `confidence.large_curve_suspected` | `{upper, lower}`: `true` where the models disagree by more than 5 degrees and the spine-centreline measurement shows a large curve (at least 45 degrees on films, 50 on the photo path), whether or not the large-curve rule replaced the angle. A hint ("possibly a large curve"), not a measurement. `null` without a committee. |
| `vertebrae` | T1..L5: `corners` in the order top-left, top-right, bottom-left, bottom-right; `score` is the detector's confidence for that vertebra. Always from the default (first) corner model, as are the review checks and the flag. |
| `vertebrae[].tilt_superior_deg`, `vertebrae[].tilt_inferior_deg` | Signed tilt, in degrees (one decimal), of the vertebra's upper (top-left to top-right corner) and lower (bottom-left to bottom-right corner) endplate against the image horizontal, in the same pixel space as the corners. Range -90 to 90; positive when the image-right end of the endplate is lower in the image. See [Measuring between vertebrae you choose](#measuring-between-vertebrae-you-choose). |
| `image` | Size of the image the coordinates refer to: the decoded upload, or the straightened film when `coordinate_space` is `"rectified"`. |
| `timings_ms` | Server-side processing time; `inference` is the model time. |
| `model` | Name of the corner-model architecture and number of augmented passes used (by each committee member). |
| `second_opinion` | Angles from method 2 (centreline) and `max_difference_deg` between the two methods over the upper and lower curve; `agrees` is `true` when it is at most 10 degrees. `null` if method 2 is disabled or did not load. |
| `centerline` | Up to 60 points of method 2's spine centreline, top to bottom; `[]` if unavailable. |
| `crop_box` | `[x0, y0, x1, y1]` of the crop method 1 ran on, or `null` when the whole image was used. |
| `display_jpeg_base64` | The decoded image (for a photo: the straightened grey film) as JPEG, longest side at most 1600 px (`SPINECOBB_OVERLAY_MAX_SIDE`). Used by the page; drop it if you do not need it. |
| `overlay_png_base64` | The same image with the measurement drawn on it, PNG, or `null` if drawing failed. |
| `overlay_scale` | Factor from coordinate pixels (see `coordinate_space`) to the returned images' pixels. |
| `request_id` | Also sent as the `X-Request-ID` header and written to the server log. |
| `rectified` | `null` for a grey image. For a phone photo: `applied: true`, a `note`, `film_outline_found` (whether the edges of the film were found and perspective removed) and `quarter_turns` (how often the film was turned by 90 degrees to stand upright). Absent when `SPINECOBB_RECTIFY=0`. |
| `coordinate_space` | `"uploaded"` or `"rectified"`: the pixel space of every coordinate in the response (see above). |
| `rectification` | Always present. `applied`: whether the image took the photo path. `mode`: the `photo` mode used. `H`: 3x3 matrix (row-major) from uploaded-image pixels to straightened-film pixels, including any quarter or half turn; `H_inv`: its inverse (straightened film to uploaded image). Apply as `[x', y', w'] = H [x, y, 1]`, point = `(x'/w', y'/w')`. `rectified_size`: `{width, height}` of the straightened film. `H`, `H_inv` and `rectified_size` are `null` when `applied` is `false`. |
| `straightened` | Present only when `SPINECOBB_STRAIGHTEN=1`: `null`, or an object noting that the experimental straightening path produced the result. |
| `reported_curves` | Which entries are authoritative: `upper_curve` and `lower_curve`. `all_curves_from`: the primary model, which also gives `vertebrae`, the review checks and the overlay. `angle_source`: `"committee"` or `"primary"` for this request. `from_other_model`: `{upper, lower}`, `true` where the reported curve comes from a model other than the primary, so it differs from `all_curves`. `note`: the same in words. |

The two base64 images make the response large (about 1.5 MB for the example above).

Errors: JSON `{"detail": "<message for the user>", "request_id": "<id>"}`.

| Status | When |
|---|---|
| 400 | Malformed multipart body, or invalid `Content-Length`. |
| 413 | Upload larger than the limit (25 MB by default). |
| 415 | Body is not `multipart/form-data`; or the file is empty, not a supported image format, or an unreadable DICOM. |
| 422 | No field named `file`; image too small/large in pixels, damaged or truncated, without contrast, or a DICOM without pixel data. |
| 500 | Internal error during measurement. The message is generic; details go to the server log only. |
| 503 | The models are not loaded, or the server is busy (more than `SPINECOBB_MAX_CONCURRENCY` + `SPINECOBB_MAX_QUEUE` requests in flight). Retry later. |

Real examples:

```
415 {"detail":"Unsupported or unreadable file. Please upload a JPEG, PNG, BMP, TIFF, WebP or DICOM image.","request_id":"1b7c34ecf99b"}
422 {"detail":"No file received. Please attach the image in a field named 'file'.","request_id":"7520dd5d9431"}
```

### `GET /`

The optional web page (see [Optional web page](#optional-web-page)). Not present
when `SPINECOBB_UI=0`.

## Reading the result

- **Upper and lower curve.** The service finds every curve on the spine from the
  tilt of the vertebral endplates, then reports the largest curve with its apex in
  T1-T11 as `upper_curve` and the largest with its apex in T12-L5 as `lower_curve`.
  A curve of less than 5 degrees is not reported, so `null` means "no curve of at
  least 5 degrees in that region", not "not measured". The reported numbers come
  from the vertebra-corner models (method 1): each of the three committee members
  measures the image on the same crop, and for each curve the service reports the
  curve of one member, chosen as described in
  [Which model's angle is reported](#which-models-angle-is-reported); that
  member is named in `upper_curve.source` / `lower_curve.source`. The vertebrae,
  `all_curves`, the review checks, the flag and the overlay come from the first
  (default, "primary") member. With `SPINECOBB_COMMITTEE=0` only the default model
  runs.
- **Flagged for review.** `confidence.flagged` is set when any check fails. The
  checks cover: the number and order of the vertebrae found (17 expected),
  implausible spacing, width or height jumps, overlapping vertebrae or a gap that
  suggests a missed one, corners outside the image or crossed outlines, low
  detector scores, disagreement between the augmented passes (angle spread,
  unstable corners, a curve present in some passes only), and disagreement between
  the two methods. Each failed check adds one line to `confidence.reasons`, for
  example `"the two measurement methods disagree by 14 degrees on the lower curve"`
  or `"found 16 vertebrae, expected 17"`. An unflagged result is not a validated
  one; it only passed these checks.
- **Only part of the spine visible.** When the spine traced by method 2 is too
  short for its width (a lumbar-only film, a close-up, a cut-off image), the
  result is flagged and the first reason says so, naming the image edge the spine
  runs off, for example `"only part of the spine is visible: it runs off the top
  edge of the image, so a curve may be missing or its vertebrae misnamed"`. If it
  does not reach an edge, the reason says the spine could be traced over a short
  stretch only.
- **Figures of several pictures.** A grey image made of several pictures side by
  side or stacked, separated by plain white or black bands (before / after, in and
  out of a brace, an X-ray next to an MRI), is measured on its first picture only
  (left-most, then top-most). The result is flagged and the first reason says so,
  for example `"the image holds 2 pictures side by side or stacked; only the first
  (left / top) one was measured"`. Coordinates still refer to the uploaded figure
  (`coordinate_space: "uploaded"`), so they line up with the first picture in it;
  with `photo=always` they refer to the straightened first picture and
  `rectification.H` includes its offset in the figure. There is no separate
  response field for this case.
- **Second-method cross-check.** Method 2 traces the spine's centreline with a
  separate model and measures the curves from its bends. Its angle definition
  differs from the endplate-based Cobb angle, so the two typically differ by a few
  degrees even when both are right. `second_opinion.max_difference_deg` above 10
  degrees sets `agrees: false` and flags the result. Method 2 also chooses the crop
  that method 1 runs on (`crop_box`).

### Which model's angle is reported

Each image is measured by three corner models; the first is the primary model
of its path (`landmark` for films, `landmark_photo` for the photo path). For
each curve the service then reports the whole curve (angle, end vertebrae, apex
and lines) of one of them:

- **Films (standard path), default `committee`:** the model whose angle is the
  middle of the three (a model that finds no such curve counts as 0 degrees; if
  the middle value is 0 the curve is not reported). On the test films this was
  more accurate than any single model.
- **Photo path (phone photos, and any image sent with `photo=always`), default
  `primary`:** the photo model's own curve, exactly as with
  `SPINECOBB_COMMITTEE=0`. On a user's own real images on this path (phone
  photos, clean web images, small low-quality images; a therapist's labels) the
  photo model alone was within 10 degrees more often than the middle of three,
  so v3.1 reports it there.
- `angle_source=primary|committee` (query parameter) or `SPINECOBB_ANGLE_SOURCE`
  (for both paths) changes this. The confidence level, `model_spread_deg`,
  `member_angles_deg` and `members` are computed from all three models either way.

#### Large curves

Most of the models read large curves too low, and the middle of three then
throws away the one model that read the curve right. So, for films (standard
path), when for one curve the three models disagree by more than 5 degrees and
the independent spine-centreline measurement (`second_opinion`) shows a curve
of at least 45 degrees there, the service reports the **highest** of the three
readings for that curve. `upper_curve.source.selection` is then `"highest"`,
`confidence.severe_rule` says which curve, and `confidence.reasons` gets the
line "the models disagree and the spine line suggests a large curve; the
highest model reading is reported". The thresholds were fitted on development
data only. On the test films this fixed many under-read large curves; it also
produces some over-reads (a reading more than 10 degrees above the true angle),
so a curve reported this way deserves a look.

**Photo path: off by default (since v3.2).** On a user's own real images sent
through the photo path, the rule (with a 50-degree centreline threshold) fired
36 times and made the angle worse about as often as better (for example a
44-degree curve read 31 became 36, but a 64-degree curve became 97 and a
37-degree curve 58). The photo model's own angle is therefore reported there.

**The hint is always given.** Whether or not the rule replaces the angle,
`confidence.large_curve_suspected` says where its condition holds (on the photo
path with the 50-degree threshold), so an app can show "possibly a large curve"
without trusting the number.

`SPINECOBB_SEVERE_RULE`: `0` turns the rule off everywhere, `1` (default)
follows the per-path setting in `spinecobb/committee.json` (films on, photo
path off), `all` turns it on for both paths.

#### Comparing settings from one run

One response holds enough to score both angle sources: `member_angles_deg.upper[0]`
(and `lower[0]`) is always the primary model's angle, and `upper_curve.angle_deg`
is what the service reported under the angle source of the request. Where
`confidence.severe_rule.upper` is `true`, the large-curve rule replaced the
choice with the highest value of `member_angles_deg.upper`; the median of the
three values is the committee's choice without the rule, and
`confidence.large_curve_suspected.upper` says where the rule's condition held
(so "rule on" can be scored on the photo path too, where it is off by default:
take the highest value there). So one test run can be scored as "primary",
"committee", and each with or without the rule.

### Confidence level

`confidence.level` says how well the three corner models agree on the angles:
the largest spread between their angles, on either curve
(`confidence.model_spread_deg`).

- **high**: spread at most 3.71 degrees. The models agree; where this level
  occurred on the test sets, the results were nearly always right (both angles
  within 10 degrees). Few results reach it, very few on real web images.
- **medium**: spread above 3.71 and at most 8.53 degrees. The usual case on good
  films; most results are right, some are not.
- **low**: spread above 8.53 degrees. The models disagree; on phone photos and
  small or heavily compressed images this is a real warning. On good films it
  does not separate right from wrong results.
- `null`: the committee is off (`SPINECOBB_COMMITTEE=0`) or only the default model
  loaded.

#### Per-curve level

`confidence.level` grades the whole image: one curve on which the models
disagree makes the level `low` for both curves. `confidence.curve_level`
(since v3.2) grades each curve on its own, for apps that show an angle only
when it is reliable:

- **high**: exactly as `confidence.level` high (both curves' spreads at most
  3.71 degrees).
- **medium**: this curve's own spread at most 8.53 degrees, and the other
  curve's spread at most 12 degrees (`levels_deg.curve_other_max`). A badly
  disputed other curve still lowers this one, because it often means a poor
  image or a misplaced vertebra chain.
- **low**: otherwise.

On the held-out test sets this put 5 to 10 percentage points more curves at
medium or high than `confidence.level` did, with the share of those within 10
degrees of the label unchanged or at most 0.8 points lower (the threshold was
fitted on development data only). An app that
shows the angle only at medium or high should read `curve_level[curve]` and,
at low, ask the user to measure by hand; `confidence.level` is kept unchanged
for clients that already use it.

The level and the review flag are separate signals. The flag is raised by the
plausibility checks and is cautious: on small web images it is raised on almost
every result, so for those the level is the more useful signal. Neither signal
makes a result safe to use unreviewed. The measured share and accuracy of each
level per test set are in [REPORT.md](REPORT.md).

### Measuring between vertebrae you choose

The reported end vertebrae are the most tilted ones on each side of a curve.
A clinician may pick a vertebra one or two levels away, and the angle can then
differ by several degrees (see the example below), so every vertebra carries the
tilt of its two endplates. The Cobb angle between an upper vertebra U and a lower
vertebra L is the angle between U's upper endplate and L's lower endplate:

    angle(U, L) = | tilt_superior_deg(U) - tilt_inferior_deg(L) |

The tilts belong to the default (first, primary) corner model, whose corners are
in `vertebrae`. Each model computes its curves with this formula, so for the
primary model's end vertebrae it gives the first value of
`confidence.member_angles_deg` (to within 0.1 degree, from the rounded tilts).
When the reported curve comes from another member (`upper_curve.source.member`
is not the first entry of `confidence.members`), its `angle_deg` can differ;
when it comes from the primary model (always with `SPINECOBB_COMMITTEE=0`, and by
default on the photo path unless the large-curve rule fired) the formula
reproduces `angle_deg` itself. Example from a real response for a clean film:
the default model measured the upper curve from T6 to T11 at 24.9 degrees
(`member_angles_deg.upper[0]`; the committee reported 23.4 from another member):

| Vertebra | `tilt_superior_deg` | `tilt_inferior_deg` |
|---|---|---|
| T5 | 8.6 | 9.6 |
| T6 | 11.4 | 11.0 |
| T11 | -12.7 | -13.5 |
| T12 | -9.4 | -7.6 |

- T6 to T11: |11.4 - (-13.5)| = 24.9 degrees (the default model's curve).
- T5 to T12: |8.6 - (-7.6)| = 16.2 degrees.

`examples/angle_between.py` does this on a saved response:

```sh
curl -sS -F "file=@xray.jpg" http://127.0.0.1:8000/api/measure > result.json
python examples/angle_between.py result.json T5 T12    # T5-T12: 16.2 deg
```

### Phone photos

A photo of a film taken with a phone (on a light box, against a window, or of a
screen) is handled before the measurement:

1. The service finds the film in the photo, removes the perspective and any
   rotation, and turns the film upright (a landscape result is turned by a quarter,
   and the spine model picks which way up).
2. It converts the film to grey and evens out the lighting: haze, reflections and
   uneven backlight are removed and small glare spots are filled in.
3. The vertebra corners are found with the photo corner model
   (`weights/landmark_photo.onnx`), which was trained with photo effects. It is
   the first member of the photo committee, with `landmark_alt.onnx` and
   `landmark.onnx`. By default the photo model's own angle is reported (the
   other two give the confidence level; the large-curve rule is off on this
   path by default; see [Which model's angle is reported](#which-models-angle-is-reported));
   the centreline cross-check works as for any other image.

All coordinates in the response, and the two returned images, then refer to the
straightened film, not to the uploaded photo (`coordinate_space: "rectified"`).
`rectification.H_inv` maps them back onto the uploaded photo;
`examples/map_to_photo.py` shows how. A real example:

```json
"coordinate_space": "rectified",
"rectification": {
  "applied": true, "mode": "auto",
  "H":     [[1.0245, 0.0248, -474.1987], [-0.0311, 1.0653, -173.3032], [-1.1e-05, 2.9e-05, 1.0]],
  "H_inv": [[0.9799, -0.0352, 458.5495], [0.0302, 0.9333, 176.0517], [1e-05, -2.7e-05, 0.9999]],
  "rectified_size": {"width": 1017, "height": 2280}
}
```

The response also has a `rectified` object (see the field table);
`film_outline_found: false` means the edges of the film were not found, so
perspective could not be removed and the angles can be off by more than usual.
If no outline is found at first, the service tries again assuming the photo was
taken sideways or upside down, and then without requiring the spine to lie inside
the outline.

How the service decides an upload is a photo (with `photo=auto`, the default): it measures the colour in the
decoded image (on every fourth pixel in each direction, the mean absolute
difference between each colour channel and the mean of the three channels). Above
1.0 grey level (on a 0-255 scale) the upload is treated as a photo; at or below
it (any grey image, including a grey image saved as RGB, and a grey DICOM) it takes
exactly the ordinary path. Clients must therefore send the original colour photo
from the phone; a photo converted to grey before upload is measured as if it were
a film, without the film finder or the photo model (unless sent with
`photo=always`).

`photo=always` sends every image through this path, grey films included. It can
help on small or heavily compressed images (for example web-quality copies of a
film), while the standard path is more accurate on high-resolution films, so it
is not the default. A grey image on this path is treated as the film itself: the
service does not look for film edges, does not level the spine, and judges the
result with the ordinary review thresholds, so it is not flagged just because no
film edge was found. `photo=never` measures every image as a film.

Colour photos are judged by review-flag thresholds tuned for photos
(`spinecobb/photo_gate.json`); a colour photo whose film edges were not found is
always flagged. On simulated photos about 87% of the unflagged results were within 10
degrees (the target was 95%), so an unflagged photo result still needs a look.
`SPINECOBB_PHOTO_GATE=0` switches photos to the standard thresholds, which did
worse on the same photos (about 79%). Expect photos to be flagged more often than
films.

## Configuration

Environment variables read by the service:

| Variable | Default | Meaning |
|---|---|---|
| `SPINECOBB_WEIGHTS` | `weights/landmark.onnx` (Docker: `/app/weights/landmark.onnx`) | Path to the corner-detection model. |
| `SPINECOBB_PHOTO_WEIGHTS` | `weights/landmark_photo.onnx` (Docker: `/app/weights/landmark_photo.onnx`) | Path to the corner model used for phone photos. `none` (or `0`, `off`) uses the ordinary corner model for photos. If the file is missing or cannot be loaded, the service starts anyway and photos use the ordinary corner model. |
| `SPINECOBB_CENTERLINE_WEIGHTS` | `weights/centerline.onnx` (Docker: `/app/weights/centerline.onnx`) | Path to the centreline model. The crop calibration in `spinecobb/crop_framing.json` belongs to the bundled file. |
| `SPINECOBB_THREADS` | unset (Docker: `2`) | CPU threads per ONNX Runtime session. Falls back to `OMP_NUM_THREADS`; if neither is set, ONNX Runtime picks its own default. Set to the number of vCPUs. |
| `OMP_NUM_THREADS` | unset (Docker: `2`) | Fallback for the above; also read by OpenCV/NumPy. |
| `SPINECOBB_MAX_CONCURRENCY` | `1` | Measurements run at the same time inside the process. |
| `SPINECOBB_MAX_QUEUE` | `8` | Requests allowed to wait; beyond this, 503. |
| `SPINECOBB_MAX_UPLOAD_MB` | `25` | Upload size limit in MB (413 above it). |
| `SPINECOBB_OVERLAY_MAX_SIDE` | `1600` | Longest side, in pixels, of the two images returned in the response. |
| `SPINECOBB_CENTERLINE` | `1` | `0` disables method 2: no crop, no cross-check, `second_opinion: null`. |
| `SPINECOBB_CROP` | `1` | `0` runs method 1 on the whole image; method 2 still cross-checks. |
| `SPINECOBB_STRAIGHTEN` | `0` | **Experimental, off by default.** `1`: for severe curves (method 2 sees a curve of at least 50 degrees), method 1 also runs on the image resampled along the centreline, and that result is reported; the response then has a `straightened` key. |
| `SPINECOBB_RECTIFY` | `1` | Phone-photo handling (see [Phone photos](#phone-photos)). `0` treats every upload as a film unless a request asks for `photo=always`, and removes the `rectified` key (`rectification` stays). Grey images are not affected either way. |
| `SPINECOBB_PHOTO_MODE` | `auto` | Default of the `photo` query parameter: `auto`, `always` or `never`. With `SPINECOBB_RECTIFY=0` and this unset, the default is `never`. An invalid value is logged at start-up and ignored. |
| `SPINECOBB_PHOTO_GATE` | `1` | Review-flag thresholds for colour photos (grey images sent with `photo=always` always use the standard thresholds). `1`: thresholds tuned for photos (`spinecobb/photo_gate.json`; photos whose film edges were not found are always flagged). On simulated photos about 87% of the unflagged results were within 10 degrees (target 95%), so an unflagged photo result still needs a look. `0`: the standard thresholds, which did worse on the same photos (about 79%). Films always use the standard thresholds. |
| `SPINECOBB_COMMITTEE` | `1` | `1`: three corner models measure each image, with a confidence level; the reported angle follows `SPINECOBB_ANGLE_SOURCE` and the large-curve rule. `0`: only the default corner model of each path runs and its angle is reported (about a third of the time per image and less memory; `confidence.level` and the other committee fields are `null`, the large-curve rule never applies). |
| `SPINECOBB_ANGLE_SOURCE` | unset (films `committee`, photo path `primary`, from `spinecobb/committee.json`) | `committee`: the model with the middle angle of the three; `primary`: the path's default model. Applies to both paths; the `angle_source` query parameter overrides it per request. An invalid value is logged at start-up and ignored. See [Which model's angle is reported](#which-models-angle-is-reported). |
| `SPINECOBB_SEVERE_RULE` | `1` | The [large-curve rule](#large-curves): report the highest of the three readings when they disagree by more than 5 degrees and the spine-centreline measurement shows a large curve. `1`: the per-path setting in `spinecobb/committee.json` (films on, photo path off). `0`: off everywhere (then the angle source alone decides). `all`: on for both paths. `confidence.large_curve_suspected` is reported in every case. |
| `SPINECOBB_COMMITTEE_WEIGHTS` | `weights/landmark_alt.onnx,weights/landmark_upstream.onnx` (Docker: the same under `/app/`) | Comma-separated paths of the extra committee members for films (the default model `SPINECOBB_WEIGHTS` is always the first member). `none` leaves only the default model. A missing or unreadable file is logged and skipped; `/api/health` lists it under `models.committee.missing`. |
| `SPINECOBB_COMMITTEE_PHOTO_WEIGHTS` | `weights/landmark_alt.onnx,weights/landmark.onnx` (Docker: the same under `/app/`) | The same for photos (the photo model `SPINECOBB_PHOTO_WEIGHTS` is the first member). |
| `SPINECOBB_UI` | `1` | `0` removes the web page (`/` and `/static/`); the API is unchanged. |
| `SPINECOBB_LOG_LEVEL` | `INFO` | Python log level. |

Boolean switches treat `0`, `false`, `no`, `off` (any case) as off and anything
else as on; empty means the default. Numeric values are read once at start-up.

## Resources and timing

Measured in the release's own container (`linux/arm64` image, built and run on an
Apple Silicon Mac with Docker Desktop: 4 CPUs and 8 GB for Docker, the documented
hardening flags, `SPINECOBB_THREADS=2`, default six augmented passes, one request
at a time; two runs each, nearly identical):

| Mode | Clean film (594x1616) | Phone photo (1948x2598) | Memory idle / after requests |
|---|---|---|---|
| Default (committee of three corner models) | 16.7-16.9 s | 17.6-17.9 s | 585 MiB / 892 MiB |
| `SPINECOBB_COMMITTEE=0` (one corner model) | 5.7 s | 6.3 s | 380 MiB / 574 MiB |

Memory is `docker stats` after start-up and after four requests. For v3.1 the
default row's film time and the memory were measured again (two runs of the
film; the four requests were two default requests, one `photo=always` and one
`angle_source=primary`); the phone-photo time and the `SPINECOBB_COMMITTEE=0` row
are from v3.0. v3.1 runs the same models and does the same work per image; the
angle source and the large-curve rule only choose among readings already made.

- Outside Docker on the same Mac (2 threads) the times were the same within a few
  tenths of a second.
- More threads help up to the number of fast cores: outside Docker on the same
  Mac, one 420x1024 image in the default mode took 32.6 s with the models on
  1 thread, 16.8 s on 2, 10.4 s on 4 and 11.5 s on 8 (four of its eight cores
  are slower). The Docker image sets 2 threads; on a server with more vCPUs,
  raise `SPINECOBB_THREADS` and `OMP_NUM_THREADS` and time it.
- `?tta=false` runs one pass per model instead of six; it is faster but drops the
  pass-agreement checks.
- Requests are queued inside the process (`SPINECOBB_MAX_CONCURRENCY`,
  `SPINECOBB_MAX_QUEUE`). To use more CPUs, raise `SPINECOBB_THREADS` first; more
  concurrency or more workers multiplies memory (each worker loads all the models).
- Clients should allow a long timeout (the example client uses 120 s).

### On x86-64 with 1 or 2 vCPUs

Measured on GitHub-hosted x86-64 machines with the container capped by
`docker run --cpus` (v3.1 image; v3.2 does the same work per image). Three runs,
each of which landed on a different processor. Each figure is the median of five
requests after one warm-up, in seconds, fastest run first. The test pictures are
synthetic.

| CPUs | Mode | Seconds per request (three runs) |
|---|---|---|
| 2 | Default (film) | 7.6 / 8.7 / 15.3 |
| 2 | `photo=always&angle_source=primary` (photo path) | 7.9 / 9.1 / 16.1 |
| 2 | `SPINECOBB_COMMITTEE=0` | 2.6 / 3.0 / 5.2 |
| 1 | Default (film) | 14.1 / 16.4 / 29.8 |
| 1 | `photo=always&angle_source=primary` (photo path) | 14.7 / 17.1 / 30.5 |
| 1 | `SPINECOBB_COMMITTEE=0` | 4.8 / 5.6 / 10.0 |

Processors, in the same order: AMD EPYC 9V45, Intel Xeon 6975P-C, AMD EPYC 9V74.
The 1-CPU rows use one thread.

- **The processor matters as much as the CPU count.** The slowest run took twice
  as long as the fastest. The work is entirely CPU-bound, so halving the CPUs
  doubles the time.
- **With 1 vCPU, set `SPINECOBB_THREADS=1` and `OMP_NUM_THREADS=1`.** The
  container default of 2 threads was 4-8% slower there and was throttled almost
  continuously.
- **Memory:** peak 0.93-1.10 GiB in the default mode and 0.56-0.69 GiB with
  `SPINECOBB_COMMITTEE=0`, as `docker stats` counts it; 1.4-1.6 GiB and
  0.9-1.0 GiB when the file cache of the model files is counted too. Give the
  container at least 2 GiB in the default mode and 1 GiB with one corner model.
- **Start-up:** 2-4.5 s from container start until the models are loaded, with
  the model files read from disk (one run took 8.4 s). This excludes pulling
  the image (1.17 GB), which a platform that starts containers on demand adds
  to its first request.
- **Not measured on any managed platform** (for example Google Cloud Run). Its
  processors may be slower than these; measure there before sizing.

The workflow `.github/workflows/x86-timing.yml` repeats this measurement for
every version tag and on demand (Actions tab, "x86 timing"); the processor it
ran on is in each run's summary.

## Security and privacy

- **Images stay in memory.** The upload is read and parsed in memory (the app does
  not use the multipart form parser that spools large files to disk), decoded from
  memory, and discarded after the response. Nothing is written to disk.
- **Nothing identifying is logged.** Per request the app logs a request id, image
  width and height, duration, status and outcome. The file name (which may contain
  a patient name) and image content are never logged. Uvicorn's access log adds
  client address, method and path.
- **DICOM metadata** (patient name, ids) is not returned; only the pixel data is used.
- **No authentication.** Anyone who can reach the port can use the service. Run it
  on a private network or behind your own gateway/reverse proxy that handles
  authentication and TLS. The compose file binds to `127.0.0.1` for that reason.
- **Container hardening:** runs as an unprivileged user (uid 10001); read-only root
  filesystem with a small `/tmp` tmpfs; all Linux capabilities dropped;
  `no-new-privileges`; Python files are byte-compiled at build time so nothing is
  written at run time; the image contains the code and the five model files only
  (`.dockerignore` keeps tests, images and caches out of the build context).
- **Browser side:** the page loads nothing from third parties; a
  Content-Security-Policy restricts it to its own origin; API docs pages are disabled.

## Optional web page

`GET /` serves a single-file page (`api/static/index.html`) for trying the service
by hand: upload an image, see the two angles, the flag and its reasons, and the
measurement lines drawn on the image. It uses the same `/api/measure` endpoint and
needs no build step. Set `SPINECOBB_UI=0` to turn it off in production.

## Limits

- Built for frontal (PA/AP) radiographs that show T1 to L5. Lateral views,
  films that cut off the top or bottom of the spine are not supported; full-length
  films are cropped to the spine automatically, and that crop can miss.
- Exactly 17 vertebrae (T1-L5) are labelled; the labelling can be shifted by one
  level, so end-vertebra names should be checked.
- Figures of several pictures are measured on the first picture only, and only
  when the pictures are separated by plain bands.
- The three corner models were trained on similar material, so they can agree and
  still be wrong; a high level is not a guarantee. If a member file is missing,
  the service measures with the members it has, and a two-model committee gives a
  less reliable level (see `/api/health`).
- Severe curves tend to be under-measured. On films the large-curve rule reports
  the highest of the three readings when they disagree and the centreline shows
  a large curve; it fixes many under-reads but not all (when all three models
  read low together it does not fire), and it can over-read. On the photo path
  it is off by default; `confidence.large_curve_suspected` flags the same
  situation as a hint. On small, low-quality images large curves were seen
  wrong in both directions by 10-30 degrees. The
  experimental `SPINECOBB_STRAIGHTEN` path also targets severe curves and is off
  by default.
- Phone photos are less accurate than films and are flagged more often. The photo
  path was developed on simulated photos; a first check by a user on a small set
of real images (11 phone photos, 11 clean web images, 30 small low-quality
images) is what moved the photo path to the photo model's own angle in v3.1.
  The flag is less reliable on photos than on films: an unflagged photo result
  is wrong more often than an unflagged film result. A photo must show the whole
  film flat and in focus; a photo converted to grey, a cropped screenshot or a
  photo where the film's edges are hidden loses part of the correction.
- Accuracy figures, error analysis and the evidence behind these points are in
  [REPORT.md](REPORT.md).

## Licence and third-party notices

The code and the bundled model files in this repository are released under the
MIT licence (see [LICENSE](LICENSE)). Third-party components keep their own
licences: parts of the code and the four corner models are derived from another
MIT-licensed project, and the run-time dependencies have their own licences; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
