# Cobb angle API

> **Research prototype. Not a medical device.** The numbers this service returns
> have not been cleared for clinical use. Every result must be reviewed by a
> qualified clinician before it informs any decision.

A self-hosted HTTP service that measures the upper (thoracic) and lower (lumbar)
Cobb angles on a frontal (PA/AP) spine X-ray. One image goes in as a file upload;
the JSON response carries both angles, the end and apex vertebrae, the corners of
the 17 vertebrae T1-L5, a confidence score with a "flagged for review" flag, and a
second, independent measurement used as a cross-check. Inference runs on the CPU
through ONNX Runtime with two bundled models (`weights/landmark.onnx`, vertebra
corners; `weights/centerline.onnx`, spine centreline); PyTorch is not needed.

Contents: `api/` (FastAPI app and the optional page), `spinecobb/` (inference,
geometry, confidence checks), `weights/` (the two models), `tests/`,
`scripts/smoke.py`, `examples/`.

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

The models are found at `weights/landmark.onnx` and `weights/centerline.onnx`
relative to the repository unless `SPINECOBB_WEIGHTS` /
`SPINECOBB_CENTERLINE_WEIGHTS` say otherwise. Keep `--workers 1`: each worker loads
both models (see [Resources and timing](#resources-and-timing)).

Checks:

```sh
pip install -r requirements-dev.txt
python -m pytest          # unit tests; synthetic data only, no image files needed
python scripts/smoke.py   # both models load, one synthetic image goes through the pipeline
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
    "landmark":   {"loaded": true, "weights": "landmark.onnx"},
    "centerline": {"enabled": true, "loaded": true, "weights": "centerline.onnx"}
  },
  "crop_enabled": true
}
```

| Field | Meaning |
|---|---|
| `status` | Always `"ok"` when the process answers. |
| `model_loaded` | `false` if the pipeline failed to load at start-up; `/api/measure` then returns 503. Use this field for readiness checks. |
| `models.landmark` | The corner-detection model (method 1, produces the reported angles). `weights` is the file name only. |
| `models.centerline` | The centreline model (method 2, the cross-check). If it fails to load, the service keeps measuring with method 1 alone and shows `loaded: false` here. |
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

```sh
curl -sS -F "file=@xray.jpg" http://127.0.0.1:8000/api/measure
curl -sS -F "file=@xray.jpg" "http://127.0.0.1:8000/api/measure?tta=false"
```

See `examples/measure.sh` and `examples/client.py` (standard-library Python client).

Response `200` (a real response, trimmed: one of 17 vertebrae, one of 3 curves, two
of 60 centreline points, base64 strings shortened):

```json
{
  "upper_curve": {
    "angle_deg": 24.1,
    "upper_end_vertebra": "T2",
    "lower_end_vertebra": "T10",
    "apex_vertebra": "T8",
    "convex_side": "right",
    "region": "thoracic",
    "upper_line": [[474.1, 215.4], [599.8, 196.9]],
    "lower_line": [[391.1, 1247.1], [547.0, 1291.1]]
  },
  "lower_curve": {
    "angle_deg": 35.7,
    "upper_end_vertebra": "T10",
    "lower_end_vertebra": "L3",
    "apex_vertebra": "L1",
    "convex_side": "left",
    "region": "lumbar",
    "upper_line": [[427.4, 1150.9], [577.7, 1192.9]],
    "lower_line": [[470.5, 2091.8], [649.2, 2026.3]]
  },
  "all_curves": [ { "angle_deg": 24.1, "...": "same shape as upper_curve" } ],
  "confidence": {"score": 0.57, "flagged": false, "reasons": []},
  "vertebrae": [
    {"name": "T1", "corners": [[456.0, 122.4], [590.9, 115.2], [463.3, 187.1], [594.5, 177.4]], "score": 0.58}
  ],
  "image": {"width": 1115, "height": 2526},
  "timings_ms": {"total": 10769.7, "inference": 10749.9},
  "model": {"name": "vld-resnet34", "tta_passes": 6},
  "second_opinion": {"upper_angle_deg": 20.4, "lower_angle_deg": 32.0, "max_difference_deg": 3.7, "agrees": true},
  "centerline": [[520.1, 115.4], [524.2, 154.9]],
  "crop_box": null,
  "display_jpeg_base64": "/9j/4AAQ...",
  "overlay_png_base64": "iVBORw0K...",
  "overlay_scale": 0.6331838565022422,
  "request_id": "9799aedafe66"
}
```

All coordinates are `[x, y]` in pixels of the uploaded image (origin top-left).

| Field | Meaning |
|---|---|
| `upper_curve` | Largest curve whose apex is in T1-T11 (`region: "thoracic"`), or `null` if there is none. |
| `lower_curve` | Largest curve whose apex is in T12-L5 (`region: "lumbar"`), or `null`. |
| `*.angle_deg` | Cobb angle in degrees, one decimal. |
| `*.upper_end_vertebra`, `*.lower_end_vertebra` | End vertebrae; the angle is measured between the superior endplate of the upper one and the inferior endplate of the lower one. |
| `*.apex_vertebra` | Vertebra furthest from the line joining the end vertebrae. |
| `*.convex_side` | `"left"` or `"right"` **of the image** (not of the patient). |
| `*.upper_line`, `*.lower_line` | The two endplate lines the angle is measured between, two points each. |
| `all_curves` | Every curve of at least 5 degrees found on the spine, top to bottom, same shape as above. |
| `confidence.score` | 0-1. Unflagged results are in 0.5-1, flagged ones in 0-0.49. |
| `confidence.flagged` | `true` = the result needs review before use (see [Reading the result](#reading-the-result)). |
| `confidence.reasons` | Human-readable reasons for the flag; empty when not flagged. |
| `vertebrae` | T1..L5: `corners` in the order top-left, top-right, bottom-left, bottom-right; `score` is the detector's confidence for that vertebra. |
| `image` | Size of the decoded image. |
| `timings_ms` | Server-side processing time; `inference` is the model time. |
| `model` | Name of the corner model and number of augmented passes used. |
| `second_opinion` | Angles from method 2 (centreline) and `max_difference_deg` between the two methods over the upper and lower curve; `agrees` is `true` when it is at most 10 degrees. `null` if method 2 is disabled or did not load. |
| `centerline` | Up to 60 points of method 2's spine centreline, top to bottom; `[]` if unavailable. |
| `crop_box` | `[x0, y0, x1, y1]` of the crop method 1 ran on, or `null` when the whole image was used. |
| `display_jpeg_base64` | The decoded image as JPEG, longest side at most 1600 px (`SPINECOBB_OVERLAY_MAX_SIDE`). Used by the page; drop it if you do not need it. |
| `overlay_png_base64` | The same image with the measurement drawn on it, PNG, or `null` if drawing failed. |
| `overlay_scale` | Factor from original-image pixels to the returned images' pixels. |
| `request_id` | Also sent as the `X-Request-ID` header and written to the server log. |
| `straightened` | Present only when `SPINECOBB_STRAIGHTEN=1`: `null`, or an object noting that the experimental straightening path produced the result. |

The two base64 images make the response large (about 1.6 MB for the example above).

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
  least 5 degrees in that region", not "not measured". The reported numbers always
  come from the vertebra-corner model (method 1).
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
- **Second-method cross-check.** Method 2 traces the spine's centreline with a
  separate model and measures the curves from its bends. Its angle definition
  differs from the endplate-based Cobb angle, so the two typically differ by a few
  degrees even when both are right. `second_opinion.max_difference_deg` above 10
  degrees sets `agrees: false` and flags the result. Method 2 also chooses the crop
  that method 1 runs on (`crop_box`).

## Configuration

Environment variables read by the service:

| Variable | Default | Meaning |
|---|---|---|
| `SPINECOBB_WEIGHTS` | `weights/landmark.onnx` (Docker: `/app/weights/landmark.onnx`) | Path to the corner-detection model. |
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
| `SPINECOBB_UI` | `1` | `0` removes the web page (`/` and `/static/`); the API is unchanged. |
| `SPINECOBB_LOG_LEVEL` | `INFO` | Python log level. |

Boolean switches treat `0`, `false`, `no`, `off` (any case) as off and anything
else as on; empty means the default. Numeric values are read once at start-up.

## Resources and timing

- One image takes about 13-15 seconds with 2 CPU threads in an ARM (Apple Silicon)
  Linux container, with the default six augmented passes. `?tta=false` is faster
  but drops the pass-agreement checks.
- Memory: about 465 MB for the container in the same set-up (both models loaded).
- An x86-64 server has not been measured yet. Measure on the target before sizing.
- Requests are queued inside the process (`SPINECOBB_MAX_CONCURRENCY`,
  `SPINECOBB_MAX_QUEUE`). To use more CPUs, raise `SPINECOBB_THREADS` first; more
  concurrency or more workers multiplies memory (each worker loads both models).
- Clients should allow a long timeout (the example client uses 120 s).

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
  written at run time; the image contains the code and the two model files only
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
- Severe curves tend to be under-measured; the experimental `SPINECOBB_STRAIGHTEN`
  path targets them and is off by default.
- Accuracy figures, error analysis and the evidence behind these points are in
  [REPORT.md](REPORT.md).

## Licence and third-party notices

No licence has been chosen for the code in this repository yet; until one is
added, no rights are granted beyond what the law allows. Parts of the code and the
landmark model are derived from an MIT-licensed project; its notice, and the
licences of the run-time dependencies, are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
