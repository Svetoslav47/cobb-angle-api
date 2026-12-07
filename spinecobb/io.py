"""Image decoding for the Cobb-angle service.

``load_image(data, filename)`` turns uploaded bytes into a cv2-style uint8 array:
(H, W) grayscale or (H, W, 3) BGR. Everything happens in memory; nothing is
written to disk.

Supported: JPEG, PNG, BMP, TIFF, WebP (via Pillow, cv2 as a fallback) and DICOM
(via pydicom, detected by magic bytes or by extension).
"""
from __future__ import annotations

import io
import warnings
from typing import Optional, Tuple

import numpy as np

MIN_SIDE = 64
MAX_SIDE = 12000
PERCENTILE_WINDOW = (0.5, 99.5)

_DICOM_EXTENSIONS = (".dcm", ".dicom", ".dic")


class ImageDecodeError(ValueError):
    """The upload could not be turned into a usable image.

    The message is written for humans and is safe to show to the end user.
    """


class UnsupportedFormatError(ImageDecodeError):
    """The bytes are not in any format we recognise."""


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _percentile_to_uint8(arr: np.ndarray, lo_hi: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """Map an arbitrary numeric array to uint8 with a robust percentile window."""
    a = np.asarray(arr, dtype=np.float32)
    if lo_hi is None:
        finite = a[np.isfinite(a)]
        if finite.size == 0:
            raise ImageDecodeError("The image contains no valid pixel values.")
        # Subsample large images for speed; percentiles are stable.
        step = max(1, int(np.sqrt(finite.size / 1_000_000)))
        sample = finite[::step * step] if step > 1 else finite
        lo, hi = np.percentile(sample, PERCENTILE_WINDOW)
        if hi <= lo:
            lo, hi = float(finite.min()), float(finite.max())
    else:
        lo, hi = lo_hi
    if not hi > lo:
        raise ImageDecodeError("The image is completely uniform (no contrast); it cannot be an X-ray.")
    a = np.nan_to_num(a, nan=lo, posinf=hi, neginf=lo)
    out = (a - lo) * (255.0 / (hi - lo))
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def _validate(img: np.ndarray) -> np.ndarray:
    if img.ndim not in (2, 3) or (img.ndim == 3 and img.shape[2] != 3):
        raise ImageDecodeError("Unexpected image layout after decoding.")
    h, w = img.shape[:2]
    _check_dims(w, h)
    if img.dtype != np.uint8:
        raise ImageDecodeError("Internal error: decoded image is not 8-bit.")
    if int(img.max()) == int(img.min()):
        raise ImageDecodeError("The image is completely uniform (no contrast); it cannot be an X-ray.")
    return np.ascontiguousarray(img)


def _check_dims(w: int, h: int) -> None:
    if w < MIN_SIDE or h < MIN_SIDE:
        raise ImageDecodeError(
            f"The image is too small ({w}x{h} px). Each side must be at least {MIN_SIDE} px."
        )
    if w > MAX_SIDE or h > MAX_SIDE:
        raise ImageDecodeError(
            f"The image is too large ({w}x{h} px). Each side must be at most {MAX_SIDE} px."
        )


def _is_dicom(data: bytes, filename: Optional[str]) -> bool:
    if len(data) >= 132 and data[128:132] == b"DICM":
        return True
    if filename and filename.lower().endswith(_DICOM_EXTENSIONS):
        return True
    return False


# --------------------------------------------------------------------------- #
# DICOM
# --------------------------------------------------------------------------- #
def _first_value(v):
    try:
        from pydicom.multival import MultiValue

        if isinstance(v, (MultiValue, list, tuple)):
            return v[0] if len(v) else None
    except Exception:  # pragma: no cover
        pass
    return v


def _decode_dicom(data: bytes) -> np.ndarray:
    try:
        import pydicom
        from pydicom.pixel_data_handlers.util import apply_modality_lut, apply_voi_lut
    except Exception as exc:  # pragma: no cover - dependency missing
        raise UnsupportedFormatError("DICOM support is not available on this server.") from exc

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds = pydicom.dcmread(io.BytesIO(data), force=True)
    except Exception as exc:
        raise UnsupportedFormatError("The file looks like DICOM but could not be read.") from exc

    if "PixelData" not in ds:
        raise ImageDecodeError("The DICOM file contains no image (no pixel data).")

    rows = int(getattr(ds, "Rows", 0) or 0)
    cols = int(getattr(ds, "Columns", 0) or 0)
    _check_dims(cols, rows)  # before allocating pixel memory

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            arr = ds.pixel_array
    except Exception as exc:
        tsuid = getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", None)
        name = getattr(tsuid, "name", None) or str(tsuid or "unknown")
        raise ImageDecodeError(
            f"The DICOM pixel data could not be decoded (transfer syntax: {name}). "
            "Please export the image as uncompressed DICOM, PNG or JPEG."
        ) from exc

    frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
    samples = int(getattr(ds, "SamplesPerPixel", 1) or 1)
    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper()

    if frames > 1 and arr.ndim >= 3 and arr.shape[0] == frames:
        arr = arr[0]

    if samples == 3 or (arr.ndim == 3 and arr.shape[-1] == 3):
        # Colour DICOM (rare for X-ray, e.g. secondary captures).
        if photometric.startswith("YBR"):
            try:
                from pydicom.pixel_data_handlers.util import convert_color_space

                arr = convert_color_space(arr, photometric, "RGB")
            except Exception:
                pass
        if arr.dtype != np.uint8:
            arr = _percentile_to_uint8(arr)
        return np.ascontiguousarray(arr[..., ::-1])  # RGB -> BGR

    if arr.ndim != 2:
        raise ImageDecodeError("Unsupported DICOM pixel layout.")

    # Modality LUT: RescaleSlope / RescaleIntercept (or a Modality LUT Sequence).
    try:
        values = apply_modality_lut(arr, ds).astype(np.float32)
    except Exception:
        slope = float(getattr(ds, "RescaleSlope", 1) or 1)
        intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
        values = arr.astype(np.float32) * slope + intercept

    out = None
    wc = _first_value(getattr(ds, "WindowCenter", None))
    ww = _first_value(getattr(ds, "WindowWidth", None))
    try:
        wc = float(wc) if wc is not None else None
        ww = float(ww) if ww is not None else None
    except (TypeError, ValueError):
        wc = ww = None

    if wc is not None and ww is not None and ww > 1:
        lo = wc - 0.5 - (ww - 1) / 2.0  # DICOM PS3.3 C.11.2.1.2 linear window
        hi = wc - 0.5 + (ww - 1) / 2.0
        if hi > lo:
            win = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
            out = (win * 255.0 + 0.5).astype(np.uint8)
            if int(out.max()) == int(out.min()):
                out = None  # useless window, fall back to percentiles
    elif "VOILUTSequence" in ds:
        try:
            voi = apply_voi_lut(arr, ds, index=0).astype(np.float32)
            out = _percentile_to_uint8(voi, (float(voi.min()), float(voi.max())))
        except Exception:
            out = None

    if out is None:
        out = _percentile_to_uint8(values)

    if photometric == "MONOCHROME1":
        out = 255 - out
    return out


# --------------------------------------------------------------------------- #
# Raster formats
# --------------------------------------------------------------------------- #
def _flatten_alpha(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = alpha.astype(np.float32) / 255.0
    if rgb.ndim == 3:
        a = a[..., None]
    return (rgb.astype(np.float32) * a + 0.5).astype(np.uint8)  # onto black


def _decode_pillow(data: bytes) -> np.ndarray:
    from PIL import Image, ImageOps

    Image.MAX_IMAGE_PIXELS = MAX_SIDE * MAX_SIDE  # our own limit applies below
    try:
        im = Image.open(io.BytesIO(data))
    except Exception as exc:
        raise UnsupportedFormatError(
            "Unsupported or unreadable file. Please upload a JPEG, PNG, BMP, TIFF, WebP or DICOM image."
        ) from exc

    # Check the header size before decoding pixels (cheap protection against bombs).
    w, h = im.size
    _check_dims(w, h)

    try:
        im.seek(0)
        im.load()
        im = ImageOps.exif_transpose(im)  # phone photos carry EXIF orientation
    except Exception as exc:
        raise ImageDecodeError("The image file is damaged or truncated and could not be decoded.") from exc

    mode = im.mode
    if mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
        return _percentile_to_uint8(np.asarray(im))
    if mode == "1":
        im = im.convert("L")
        mode = "L"
    if mode == "L":
        return np.asarray(im, dtype=np.uint8).copy()
    if mode == "LA" or mode == "La":
        a = np.asarray(im.convert("LA"))
        return _flatten_alpha(a[..., 0], a[..., 1])
    if mode == "P":
        has_alpha = "transparency" in im.info
        im = im.convert("RGBA" if has_alpha else "RGB")
        mode = im.mode
    if mode in ("RGBA", "RGBa", "PA"):
        a = np.asarray(im.convert("RGBA"))
        rgb = _flatten_alpha(a[..., :3], a[..., 3])
        return np.ascontiguousarray(rgb[..., ::-1])
    if mode != "RGB":
        im = im.convert("RGB")
    rgb = np.asarray(im, dtype=np.uint8)
    return np.ascontiguousarray(rgb[..., ::-1])


def _decode_cv2(data: bytes) -> Optional[np.ndarray]:
    import cv2

    buf = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    h, w = img.shape[:2]
    _check_dims(w, h)
    if img.ndim == 3 and img.shape[2] == 4:
        bgr = img[..., :3]
        alpha = img[..., 3]
        if img.dtype != np.uint8:
            bgr = _percentile_to_uint8(bgr)
            alpha = _percentile_to_uint8(alpha, (0.0, float(np.iinfo(img.dtype).max)))
        img = _flatten_alpha(bgr, alpha)
    elif img.dtype != np.uint8:
        img = _percentile_to_uint8(img)
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[..., 0]
    return img


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def load_image(data: bytes, filename: Optional[str] = None) -> np.ndarray:
    """Decode uploaded bytes to a cv2-style uint8 image ((H,W) gray or (H,W,3) BGR).

    Raises ``UnsupportedFormatError`` (a subclass of ``ImageDecodeError``) if the
    bytes are in no format we recognise, and ``ImageDecodeError`` for damaged or
    absurd images (too small, too large, uniform).
    """
    if not data:
        raise UnsupportedFormatError("The uploaded file is empty.")

    if _is_dicom(data, filename):
        return _validate(_decode_dicom(bytes(data)))

    try:
        img = _decode_pillow(bytes(data))
    except UnsupportedFormatError:
        img = _decode_cv2(bytes(data))
        if img is None:
            # Last chance: a DICOM without preamble / wrong extension.
            try:
                img = _decode_dicom(bytes(data))
            except ImageDecodeError:
                img = None
            if img is None:
                raise UnsupportedFormatError(
                    "Unsupported or unreadable file. Please upload a JPEG, PNG, BMP, TIFF, WebP "
                    "or DICOM image."
                )
    return _validate(img)


__all__ = ["load_image", "ImageDecodeError", "UnsupportedFormatError", "MIN_SIDE", "MAX_SIDE"]
