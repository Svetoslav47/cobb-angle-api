"""Figures of several pictures (spinecobb.webprep) -- synthetic arrays only."""
import numpy as np
import pytest

from spinecobb.webprep import find_panel
from tests.test_photo_mode import _film, _pipe


def _busy_film(h=600, w=260):
    """_film with film grain, so no column of it is one flat grey level (as on a real X-ray)."""
    rng = np.random.default_rng(1)
    f = _film(h, w).astype(np.int16) + rng.integers(-40, 40, (h, w))
    return np.clip(f, 0, 255).astype(np.uint8)


def _collage(sep=255, n=2, gap=12, margin=10):
    f = _busy_film()
    h, w = f.shape
    W = margin * 2 + n * w + (n - 1) * gap
    out = np.full((h + 2 * margin, W), sep, np.uint8)
    for k in range(n):
        x = margin + k * (w + gap)
        out[margin:margin + h, x:x + w] = f
    return out, (margin, margin, margin + w, margin + h)


@pytest.mark.parametrize("sep", [255, 0])
def test_two_panels_found_first_one_chosen(sep):
    img, (x0, y0, x1, y1) = _collage(sep=sep)
    box, info = find_panel(img)
    assert info["panels"] == 2
    assert abs(box[0] - x0) <= 3 and abs(box[2] - x1) <= 3 and abs(box[1] - y0) <= 3 and abs(box[3] - y1) <= 3


def test_single_film_and_burnt_out_band_are_not_panels():
    assert find_panel(_film()) is None
    f = _film(900, 400)
    f[400:420, :] = 177          # a flat grey band across the image (over-exposure), not a separator
    assert find_panel(f) is None


def test_colour_upload_left_alone():
    img, _ = _collage()
    col = np.dstack([img, img, img]).astype(np.int16)
    col[..., 0] += 20
    assert find_panel(np.clip(col, 0, 255).astype(np.uint8)) is None


def test_pipeline_maps_panel_result_back_to_upload():
    img, (x0, y0, x1, y1) = _collage()
    p, _ = _pipe(rectify=False)
    res = p.measure(img)
    lm = np.asarray(res.landmarks.landmarks).reshape(-1, 2)
    assert lm[:, 0].min() >= x0 - 1 and lm[:, 0].max() <= x1 + 1      # inside the first panel, upload pixels
    assert lm[:, 1].min() >= y0 - 1 and lm[:, 1].max() <= y1 + 1
    assert res.image_shape == img.shape[:2]
    assert res.confidence.flagged and "pictures side by side" in res.confidence.reasons[0]
    assert res.rectify["panel"]["panels"] == 2
    js = p.to_json(res)
    assert js["coordinate_space"] == "uploaded" and js["image"] == {"width": img.shape[1], "height": img.shape[0]}


def test_forced_grey_outline_and_deskew_options(monkeypatch):
    """photo=always on a grey image: with FORCED_GREY_NO_OUTLINE no film outline is
    accepted (the frame is the film); colour photos keep their outline."""
    import cv2

    import spinecobb.rectify as R
    from tests.test_photo_mode import _photo

    img, _ = _photo()
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    monkeypatch.setattr(R, "FORCED_GREY_NO_OUTLINE", False)
    assert R.rectify_photo(g, force=True).info.get("quad_rejected") is None
    monkeypatch.setattr(R, "FORCED_GREY_NO_OUTLINE", True)
    r = R.rectify_photo(g, force=True)
    assert r.applied and r.info["quad_rejected"] == "grey image forced through the photo path"
    assert r.image.shape == g.shape                     # no perspective warp
    rc = R.rectify_photo(img, force=True)
    assert rc.info.get("quad_found") and rc.info.get("quad_rejected") is None
    # auto mode on a grey image is untouched by either option
    monkeypatch.setattr(R, "FORCED_GREY_NO_DESKEW", True)
    assert not R.rectify_photo(g).applied
