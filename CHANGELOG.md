# Changelog

All versions are research prototypes; none is cleared for clinical use.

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
