from __future__ import annotations

import io

import cv2
import numpy as np
import pytest
from PIL import Image

from spinecobb.io import ImageDecodeError, UnsupportedFormatError, load_image


# --------------------------------------------------------------------------- #
# fixtures / builders
# --------------------------------------------------------------------------- #
def _gradient(h=200, w=120, dtype=np.uint8, maxval=255):
    y = np.linspace(0, maxval, h, dtype=np.float64)[:, None]
    x = np.linspace(0, maxval * 0.3, w, dtype=np.float64)[None, :]
    return np.clip(y * 0.7 + x, 0, maxval).astype(dtype)


def _pil_bytes(im: Image.Image, fmt: str, **kw) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format=fmt, **kw)
    return buf.getvalue()


def _make_dicom(pixels: np.ndarray, bits_stored: int, photometric="MONOCHROME2", window=None,
                slope=None, intercept=None, frames=1, preamble=True, signed=False) -> bytes:
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.1"  # Digital X-Ray
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "DX"
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    if frames > 1:
        ds.NumberOfFrames = frames
        h, w = pixels.shape[1:]
    else:
        h, w = pixels.shape
    ds.Rows, ds.Columns = h, w
    ds.BitsAllocated = 16
    ds.BitsStored = bits_stored
    ds.HighBit = bits_stored - 1
    ds.PixelRepresentation = 1 if signed else 0
    if window is not None:
        ds.WindowCenter, ds.WindowWidth = window
    if slope is not None:
        ds.RescaleSlope = slope
        ds.RescaleIntercept = intercept or 0
    arr = pixels.astype(np.int16 if signed else np.uint16)
    ds.PixelData = arr.tobytes()
    buf = io.BytesIO()
    ds.save_as(buf, write_like_original=False)
    data = buf.getvalue()
    if not preamble:
        data = data[132:]  # strip the 128-byte preamble and the "DICM" magic
    return data


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.corrcoef(a, b)[0, 1])


# --------------------------------------------------------------------------- #
# raster formats
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fmt,ext", [("PNG", "png"), ("BMP", "bmp"), ("TIFF", "tif"), ("WEBP", "webp"), ("JPEG", "jpg")])
def test_grayscale_formats(fmt, ext):
    g = _gradient()
    kw = {"lossless": True} if fmt == "WEBP" else {}
    data = _pil_bytes(Image.fromarray(g), fmt, **kw)
    img = load_image(data, f"x.{ext}")
    assert img.dtype == np.uint8
    assert img.shape[:2] == g.shape
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    assert np.abs(gray.astype(int) - g.astype(int)).mean() < 3


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP", "TIFF", "BMP"])
def test_color_is_bgr(fmt):
    rgb = np.zeros((100, 80, 3), np.uint8)
    rgb[..., 0] = 220  # red in RGB
    rgb[40:60, :, 1] = 100
    data = _pil_bytes(Image.fromarray(rgb), fmt)
    img = load_image(data)
    assert img.shape == (100, 80, 3)
    # BGR: red ends up in channel 2
    assert img[5, 5, 2] > 200 and img[5, 5, 0] < 30


def test_16bit_png_percentile_window():
    g = (_gradient(dtype=np.float64, maxval=1.0) * 3000 + 1000).astype(np.uint16)
    g[0, 0] = 65535  # a hot pixel must not compress the whole range
    data = _pil_bytes(Image.fromarray(g), "PNG")
    img = load_image(data, "a.png")
    assert img.dtype == np.uint8 and img.ndim == 2
    assert img.max() == 255 and img.min() == 0
    assert img[100, 60] > 50  # mid-range pixel is not crushed to black
    assert _corr(img[1:], g[1:]) > 0.98


def test_16bit_tiff_via_cv2_encoder():
    g = (_gradient(dtype=np.float64, maxval=1.0) * 40000).astype(np.uint16)
    ok, enc = cv2.imencode(".tiff", g)
    assert ok
    img = load_image(enc.tobytes(), "a.tiff")
    assert img.dtype == np.uint8 and img.shape == g.shape
    assert _corr(img, g) > 0.98


def test_alpha_flattened_onto_black():
    rgba = np.zeros((100, 100, 4), np.uint8)
    rgba[..., :3] = 200
    rgba[:, :50, 3] = 255
    rgba[:, 50:, 3] = 0
    data = _pil_bytes(Image.fromarray(rgba), "PNG")
    img = load_image(data)
    assert img.shape == (100, 100, 3)
    assert img[10, 10].min() == 200
    assert img[10, 90].max() == 0


def test_gray_alpha_flattened():
    la = np.zeros((80, 80, 2), np.uint8)
    la[..., 0] = 180
    la[:40, :, 1] = 255
    data = _pil_bytes(Image.fromarray(la), "PNG")
    img = load_image(data)
    assert img.ndim == 2
    assert img[10, 10] == 180 and img[70, 10] == 0


def test_jpeg_exif_rotation_is_applied():
    # Stored image is landscape 200x100 with a bright left band. EXIF orientation 6
    # means "rotate 90 CW to display", so the displayed image is portrait 100x200
    # and the bright band ends up at the top.
    stored = np.full((100, 200), 30, np.uint8)
    stored[:, :40] = 230
    im = Image.fromarray(stored)
    exif = Image.Exif()
    exif[0x0112] = 6
    data = _pil_bytes(im, "JPEG", exif=exif.tobytes(), quality=95)
    img = load_image(data, "phone.jpg")
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    assert gray.shape == (200, 100)
    assert gray[10, 50] > 200  # top is bright
    assert gray[190, 50] < 60


# --------------------------------------------------------------------------- #
# DICOM
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bits", [12, 16])
def test_dicom_monochrome2(bits):
    maxval = 2 ** bits - 1
    g = (_gradient(dtype=np.float64, maxval=1.0) * maxval).astype(np.uint16)
    data = _make_dicom(g, bits)
    assert data[128:132] == b"DICM"
    img = load_image(data, "upload.bin")  # detected by magic, not extension
    assert img.dtype == np.uint8 and img.shape == g.shape
    assert _corr(img, g) > 0.98  # bright stays bright


@pytest.mark.parametrize("bits", [12, 16])
def test_dicom_monochrome1_is_inverted(bits):
    maxval = 2 ** bits - 1
    g = (_gradient(dtype=np.float64, maxval=1.0) * maxval).astype(np.uint16)
    data = _make_dicom(g, bits, photometric="MONOCHROME1")
    img = load_image(data)
    assert _corr(img, g) < -0.98


def test_dicom_window_center_width_applied():
    g = (_gradient(dtype=np.float64, maxval=1.0) * 4095).astype(np.uint16)
    data = _make_dicom(g, 12, window=(1000, 400))  # window 800..1200
    img = load_image(data)
    assert img[g < 700].max() == 0
    assert img[g > 1300].min() == 255
    mid = img[(g > 950) & (g < 1050)]
    assert 80 < mid.mean() < 180


def test_dicom_rescale_slope_intercept_with_window():
    # stored values s; real values v = 2*s - 1000; window centred on v=0 (s=500)
    g = (_gradient(dtype=np.float64, maxval=1.0) * 1000).astype(np.uint16)
    data = _make_dicom(g, 12, window=(0, 200), slope=2, intercept=-1000)
    img = load_image(data)
    assert img[g < 400].max() == 0
    assert img[g > 600].min() == 255


def test_dicom_multiframe_takes_first_frame():
    g = (_gradient(dtype=np.float64, maxval=1.0) * 4095).astype(np.uint16)
    frames = np.stack([g, 4095 - g, g // 2])
    data = _make_dicom(frames, 12, frames=3)
    img = load_image(data)
    assert img.shape == g.shape
    assert _corr(img, g) > 0.98


def test_dicom_without_preamble_by_extension():
    g = (_gradient(dtype=np.float64, maxval=1.0) * 4095).astype(np.uint16)
    data = _make_dicom(g, 12, preamble=False)
    img = load_image(data, "scan.DCM")
    assert img.shape == g.shape


def test_dicom_too_small_rejected():
    g = (_gradient(h=40, w=40, dtype=np.float64, maxval=1.0) * 4095).astype(np.uint16)
    with pytest.raises(ImageDecodeError, match="too small"):
        load_image(_make_dicom(g, 12))


# --------------------------------------------------------------------------- #
# rejection
# --------------------------------------------------------------------------- #
def test_garbage_bytes_unsupported():
    with pytest.raises(UnsupportedFormatError):
        load_image(b"this is definitely not an image" * 100, "x.png")


def test_empty_bytes():
    with pytest.raises(UnsupportedFormatError):
        load_image(b"")


def test_truncated_png_is_decode_error():
    data = _pil_bytes(Image.fromarray(_gradient()), "PNG")
    with pytest.raises(ImageDecodeError):
        load_image(data[: len(data) // 2])


def test_too_small():
    data = _pil_bytes(Image.fromarray(_gradient(h=50, w=200)), "PNG")
    with pytest.raises(ImageDecodeError, match="too small"):
        load_image(data)


def test_too_large_checked_from_header():
    # 12001 x 64 is cheap to encode but over the side limit.
    big = np.zeros((64, 12001), np.uint8)
    big[:, ::2] = 255
    data = _pil_bytes(Image.fromarray(big), "PNG")
    with pytest.raises(ImageDecodeError, match="too large"):
        load_image(data)


def test_zero_variance():
    data = _pil_bytes(Image.fromarray(np.full((128, 128), 77, np.uint8)), "PNG")
    with pytest.raises(ImageDecodeError, match="uniform"):
        load_image(data)


def test_error_hierarchy():
    assert issubclass(UnsupportedFormatError, ImageDecodeError)
    assert issubclass(ImageDecodeError, ValueError)
