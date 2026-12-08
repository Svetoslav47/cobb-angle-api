# Cobb angle API

> **Research prototype. Not a medical device.** The numbers this service returns
> have not been cleared for clinical use. Every result must be reviewed by a
> qualified clinician before it informs any decision.

A self-hosted HTTP service that measures the upper (thoracic) and lower (lumbar)
Cobb angles on a frontal (PA/AP) spine X-ray. One image goes in as a file upload;
the JSON response carries both angles, the end and apex vertebrae, the corners of
the 17 vertebrae T1-L5, a confidence score with a "flagged for review" flag, and a
second, independent measurement used as a cross-check. Inference runs on the CPU
through ONNX Runtime with three bundled models (`weights/landmark.onnx`, vertebra
corners; `weights/landmark_photo.onnx`, vertebra corners on phone photos of a film;
`weights/centerline.onnx`, spine centreline); PyTorch is not needed. Phone photos of
a film are accepted (see [Phone photos](#phone-photos)).

Contents: `api/` (FastAPI app and the optional page), `spinecobb/` (inference,
geometry, confidence checks, phone-photo film finder), `weights/` (the three
models), `tests/`,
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

The models are found at `weights/landmark.onnx`, `weights/landmark_photo.onnx` and
`weights/centerline.onnx` relative to the repository unless `SPINECOBB_WEIGHTS` /
`SPINECOBB_PHOTO_WEIGHTS` / `SPINECOBB_CENTERLINE_WEIGHTS` say otherwise. Keep
`--workers 1`: each worker loads all the models (see
[Resources and timing](#resources-and-timing)).

Checks:

```sh
pip install -r requirements-dev.txt
python -m pytest          # unit tests; synthetic data only, no image files needed
python scripts/smoke.py   # the three models load; a synthetic film and a synthetic photo go through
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
    "centerline":     {"enabled": true, "loaded": true, "weights": "centerline.onnx"}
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

```sh
curl -sS -F "file=@xray.jpg" http://127.0.0.1:8000/api/measure
curl -sS -F "file=@xray.jpg" "http://127.0.0.1:8000/api/measure?tta=false"
curl -sS -F "file=@photo.jpg" "http://127.0.0.1:8000/api/measure?photo=always"
```

See `examples/measure.sh`, `examples/client.py` (standard-library Python client),
`examples/map_to_photo.py` (maps the returned points back onto an uploaded
phone photo) and `examples/angle_between.py` (the angle between two vertebrae you
choose).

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
    {"name": "T1", "corners": [[456.0, 122.4], [590.9, 115.2], [463.3, 187.1], [594.5, 177.4]], "score": 0.58,
     "tilt_superior_deg": -3.1, "tilt_inferior_deg": -4.2}
  ],
  "image": {"width": 1115, "height": 2526},
  "timings_ms": {"total": 10769.7, "inference": 10749.9},
  "model": {"name": "vld-resnet34", "tta_passes": 6},
  "second_opinion": {"upper_angle_deg": 20.4, "lower_angle_deg": 32.0, "max_difference_deg": 3.7, "agrees": true},
  "centerline": [[520.1, 115.4], [524.2, 154.9]],
  "crop_box": null,
  "rectified": null,
  "coordinate_space": "uploaded",
  "rectification": {"applied": false, "mode": "auto", "H": null, "H_inv": null, "rectified_size": null},
  "display_jpeg_base64": "/9j/4AAQ...",
  "overlay_png_base64": "iVBORw0K...",
  "overlay_scale": 0.6331838565022422,
  "request_id": "9799aedafe66"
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
| `*.upper_line`, `*.lower_line` | The two endplate lines the angle is measured between, two points each. |
| `all_curves` | Every curve of at least 5 degrees found on the spine, top to bottom, same shape as above. |
| `confidence.score` | 0-1. Unflagged results are in 0.5-1, flagged ones in 0-0.49. |
| `confidence.flagged` | `true` = the result needs review before use (see [Reading the result](#reading-the-result)). |
| `confidence.reasons` | Human-readable reasons for the flag; empty when not flagged. |
| `vertebrae` | T1..L5: `corners` in the order top-left, top-right, bottom-left, bottom-right; `score` is the detector's confidence for that vertebra. |
| `vertebrae[].tilt_superior_deg`, `vertebrae[].tilt_inferior_deg` | Signed tilt, in degrees (one decimal), of the vertebra's upper (top-left to top-right corner) and lower (bottom-left to bottom-right corner) endplate against the image horizontal, in the same pixel space as the corners. Range -90 to 90; positive when the image-right end of the endplate is lower in the image. See [Measuring between vertebrae you choose](#measuring-between-vertebrae-you-choose). |
| `image` | Size of the image the coordinates refer to: the decoded upload, or the straightened film when `coordinate_space` is `"rectified"`. |
| `timings_ms` | Server-side processing time; `inference` is the model time. |
| `model` | Name of the corner model and number of augmented passes used. |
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

### Measuring between vertebrae you choose

The reported end vertebrae are the most tilted ones on each side of a curve.
A clinician may pick a vertebra one or two levels away, and the angle can then
differ by several degrees (see the example below), so every vertebra carries the
tilt of its two endplates. The Cobb angle between an upper vertebra U and a lower
vertebra L is the angle between U's upper endplate and L's lower endplate:

    angle(U, L) = | tilt_superior_deg(U) - tilt_inferior_deg(L) |

This is exactly how `upper_curve`, `lower_curve` and `all_curves` are computed;
from the rounded tilts in the response the result can differ from the reported
`angle_deg` by 0.1 degree. Example from a real response for a clean film, whose
`upper_curve` runs from T6 to T11 with `angle_deg` 24.9:

| Vertebra | `tilt_superior_deg` | `tilt_inferior_deg` |
|---|---|---|
| T5 | 8.6 | 9.6 |
| T6 | 11.4 | 11.0 |
| T11 | -12.7 | -13.5 |
| T12 | -9.4 | -7.6 |

- T6 to T11: |11.4 - (-13.5)| = 24.9 degrees (the reported curve).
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
   (`weights/landmark_photo.onnx`), which was trained with photo effects; the
   centreline cross-check and the angles work as for any other image.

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
| `SPINECOBB_UI` | `1` | `0` removes the web page (`/` and `/static/`); the API is unchanged. |
| `SPINECOBB_LOG_LEVEL` | `INFO` | Python log level. |

Boolean switches treat `0`, `false`, `no`, `off` (any case) as off and anything
else as on; empty means the default. Numeric values are read once at start-up.

## Resources and timing

- One image takes about 13-15 seconds with 2 CPU threads in an ARM (Apple Silicon)
  Linux container, with the default six augmented passes. `?tta=false` is faster
  but drops the pass-agreement checks.
- A phone photo takes about 6 seconds with 2 CPU threads (measured outside Docker,
  on Apple Silicon).
- Memory: about 465 MB for the container in the same set-up with two models
  loaded; the photo model adds to this and the container has not been re-measured
  with it.
- An x86-64 server has not been measured yet. Measure on the target before sizing.
- Requests are queued inside the process (`SPINECOBB_MAX_CONCURRENCY`,
  `SPINECOBB_MAX_QUEUE`). To use more CPUs, raise `SPINECOBB_THREADS` first; more
  concurrency or more workers multiplies memory (each worker loads all the models).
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
  written at run time; the image contains the code and the three model files only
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
- Severe curves tend to be under-measured; the experimental `SPINECOBB_STRAIGHTEN`
  path targets them and is off by default.
- Phone photos are less accurate than films and are flagged more often. The photo
  path has been tested on simulated photos only, not yet on real phone photos.
  The flag is less reliable on photos than on films: an unflagged photo result
  is wrong more often than an unflagged film result. A photo must show the whole
  film flat and in focus; a photo converted to grey, a cropped screenshot or a
  photo where the film's edges are hidden loses part of the correction.
- Accuracy figures, error analysis and the evidence behind these points are in
  [REPORT.md](REPORT.md).

## Licence and third-party notices

The code and the bundled model files in this repository are released under the
MIT licence (see [LICENSE](LICENSE)). Third-party components keep their own
licences: parts of the code and the two corner models are derived from another
MIT-licensed project, and the run-time dependencies have their own licences; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
