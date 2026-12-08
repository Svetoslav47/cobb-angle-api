"""HTTP API and demo page for the Cobb-angle service.

Start with:  uvicorn api.app:app --host 0.0.0.0 --port 8000

Privacy by construction:
  * uploads are read into memory and parsed in memory (we do NOT use Starlette's
    form parser, which spools files larger than 1 MB to a temporary file);
  * images are never written to disk and never logged; the log carries only a
    request id, image dimensions, duration and outcome (never the file name,
    which can contain a patient name);
  * the page makes no third-party requests; a Content-Security-Policy restricts
    the browser to this origin;
  * every response carries ``Cache-Control: no-store``.

SPINECOBB_UI=0 removes the demo page (``/`` and ``/static``); the API is unchanged.
"""
from __future__ import annotations

import asyncio
import base64
import inspect
import logging
import math
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from spinecobb.io import ImageDecodeError, UnsupportedFormatError, load_image

log = logging.getLogger("spinecobb.api")

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = int(os.environ.get("SPINECOBB_MAX_UPLOAD_MB", "25")) * 1024 * 1024
MULTIPART_OVERHEAD = 64 * 1024
OVERLAY_MAX_SIDE = int(os.environ.get("SPINECOBB_OVERLAY_MAX_SIDE", "1600"))
MAX_CONCURRENCY = max(1, int(os.environ.get("SPINECOBB_MAX_CONCURRENCY", "1")))
MAX_QUEUE = max(0, int(os.environ.get("SPINECOBB_MAX_QUEUE", "8")))

CSP = (
    "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
    "script-src 'self' 'unsafe-inline'; connect-src 'self'; font-src 'self'; "
    "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
)


class _HTTPError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _jsonable(obj: Any) -> Any:
    """Convert numpy scalars/arrays, tuples and non-finite floats to plain JSON."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return _jsonable(obj.item())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def _resize_for_transfer(img: np.ndarray, max_side: int) -> Tuple[np.ndarray, float]:
    import cv2

    h, w = img.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale >= 1.0:
        return img, 1.0
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA), nw / float(w)


def _encode_b64(img: np.ndarray, ext: str, params: Optional[list] = None) -> str:
    import cv2

    ok, buf = cv2.imencode(ext, img, params or [])
    if not ok:
        raise RuntimeError(f"could not encode {ext}")
    return base64.b64encode(buf.tobytes()).decode("ascii")


async def _read_body_capped(request: Request, cap: int) -> bytes:
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > cap:
                raise _HTTPError(413, _too_large_msg())
        except ValueError:
            raise _HTTPError(400, "Invalid Content-Length header.")
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > cap:
            raise _HTTPError(413, _too_large_msg())
    return bytes(body)


def _too_large_msg() -> str:
    return f"The file is too large. The maximum upload size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."


def _parse_multipart_file(body: bytes, content_type: str, field: str = "file") -> Tuple[bytes, Optional[str]]:
    """Parse a multipart/form-data body entirely in memory and return (bytes, filename)."""
    from python_multipart.multipart import MultipartParser, parse_options_header

    ctype, params = parse_options_header(content_type)
    if ctype != b"multipart/form-data" or b"boundary" not in params:
        raise _HTTPError(415, "Please upload the image as multipart/form-data in a field named 'file'.")

    parts = []
    cur: Dict[str, Any] = {}
    hdr_field = bytearray()
    hdr_value = bytearray()

    def on_part_begin():
        cur.clear()
        cur["headers"] = {}
        cur["data"] = bytearray()

    def on_header_field(data, start, end):
        hdr_field.extend(data[start:end])

    def on_header_value(data, start, end):
        hdr_value.extend(data[start:end])

    def on_header_end():
        cur["headers"][bytes(hdr_field).lower()] = bytes(hdr_value)
        hdr_field.clear()
        hdr_value.clear()

    def on_part_data(data, start, end):
        cur["data"].extend(data[start:end])

    def on_part_end():
        parts.append(dict(cur))

    parser = MultipartParser(
        params[b"boundary"],
        {
            "on_part_begin": on_part_begin,
            "on_part_data": on_part_data,
            "on_part_end": on_part_end,
            "on_header_field": on_header_field,
            "on_header_value": on_header_value,
            "on_header_end": on_header_end,
        },
    )
    try:
        parser.write(body)
        parser.finalize()
    except Exception:
        raise _HTTPError(400, "The upload could not be read (malformed multipart body).")

    for p in parts:
        disp, dparams = parse_options_header(p["headers"].get(b"content-disposition", b""))
        name = dparams.get(b"name", b"").decode("utf-8", "replace")
        if name != field:
            continue
        fname = dparams.get(b"filename")
        data = bytes(p["data"])
        if len(data) > MAX_UPLOAD_BYTES:
            raise _HTTPError(413, _too_large_msg())
        return data, (fname.decode("utf-8", "replace") if fname else None)
    raise _HTTPError(422, "No file received. Please attach the image in a field named 'file'.")


def _env_flag(name: str, default: bool = True) -> bool:
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return default
    return v.strip().lower() not in ("0", "false", "no", "off")


def _build_real_pipeline(CobbPipeline: Any) -> Any:
    """Construct the real pipeline and load BOTH models now, not on the first request.

    ONNX Runtime ignores OMP_NUM_THREADS, so when SPINECOBB_THREADS (or
    OMP_NUM_THREADS) is set we build the models ourselves with that thread count.
    Weights: $SPINECOBB_WEIGHTS (landmarks) and $SPINECOBB_CENTERLINE_WEIGHTS
    (centreline), read by the model classes. SPINECOBB_CENTERLINE=0 disables
    the second method (and the crop); SPINECOBB_CROP=0 disables only the crop.
    SPINECOBB_STRAIGHTEN=1/0 switches straighten-then-detect for severe curves
    on/off (default: spinecobb.pipeline.DEFAULT_STRAIGHTEN); when it was used,
    the JSON carries a "straightened" note. SPINECOBB_RECTIFY=1/0 switches the
    phone-photo film finder / rectifier on/off (default:
    spinecobb.pipeline.DEFAULT_RECTIFY); when it was applied, the JSON carries
    a "rectified" note and the display/overlay show the rectified film.
    Rectified photos use $SPINECOBB_PHOTO_WEIGHTS (default
    spinecobb.pipeline.DEFAULT_PHOTO_LANDMARK_WEIGHTS; the ordinary landmark
    model when it is missing or cannot be loaded) and the photo review-flag
    thresholds in spinecobb/photo_gate.json; SPINECOBB_PHOTO_GATE=0 switches
    photos to the standard thresholds (default: spinecobb.pipeline.DEFAULT_PHOTO_GATE).
    SPINECOBB_PHOTO_MODE=auto|always|never is the default of the ``photo`` query
    parameter (which uploads take the photo path; default "auto", or "never"
    when SPINECOBB_RECTIFY=0). An invalid value is logged and ignored.
    SPINECOBB_COMMITTEE=0 measures with the single default corner model per
    path instead of the committee (default on: spinecobb.pipeline.DEFAULT_COMMITTEE);
    SPINECOBB_COMMITTEE_WEIGHTS / SPINECOBB_COMMITTEE_PHOTO_WEIGHTS override the
    extra member files (comma-separated). A missing member is logged and skipped.
    SPINECOBB_ANGLE_SOURCE=primary|committee sets the source of the reported
    angle on both paths (default per path in spinecobb/committee.json: films
    committee, photos primary); the ``angle_source`` query parameter overrides
    it per request. SPINECOBB_SEVERE_RULE: 0 = large-curve rule off, 1 or unset
    = the per-path flags in spinecobb/committee.json (films on, photo path off),
    all = on for both paths.

    If the centreline model cannot be loaded the service still measures with
    the landmark model alone (no crop, no cross-check); /api/health shows it.
    """
    detector = None
    centerline = None
    threads = os.environ.get("SPINECOBB_THREADS") or os.environ.get("OMP_NUM_THREADS")
    n_threads = int(threads) if threads and threads.isdigit() and int(threads) > 0 else None
    if n_threads:
        try:
            from spinecobb.model import LandmarkDetector
            from spinecobb.pipeline import default_landmark_weights

            detector = LandmarkDetector(weights=default_landmark_weights(), num_threads=n_threads)
        except TypeError:
            detector = None
    use_cl = _env_flag("SPINECOBB_CENTERLINE", True)
    kw: Dict[str, Any] = {}
    try:
        if "straighten" in inspect.signature(CobbPipeline).parameters:
            from spinecobb.pipeline import DEFAULT_STRAIGHTEN

            kw["straighten"] = _env_flag("SPINECOBB_STRAIGHTEN", DEFAULT_STRAIGHTEN)
        if "rectify" in inspect.signature(CobbPipeline).parameters:
            from spinecobb.pipeline import DEFAULT_RECTIFY

            kw["rectify"] = _env_flag("SPINECOBB_RECTIFY", DEFAULT_RECTIFY)
        pm = os.environ.get("SPINECOBB_PHOTO_MODE", "").strip().lower()
        if pm and "photo_mode" in inspect.signature(CobbPipeline).parameters:
            if pm in PHOTO_MODES:
                kw["photo_mode"] = pm
            else:
                log.error("SPINECOBB_PHOTO_MODE=%r is not one of %s; using the default", pm, ", ".join(PHOTO_MODES))
        if "photo_gate" in inspect.signature(CobbPipeline).parameters:
            from spinecobb.pipeline import DEFAULT_PHOTO_GATE

            kw["photo_gate"] = _env_flag("SPINECOBB_PHOTO_GATE", DEFAULT_PHOTO_GATE)
        if "committee" in inspect.signature(CobbPipeline).parameters:
            from spinecobb.pipeline import DEFAULT_COMMITTEE

            kw["committee"] = _env_flag("SPINECOBB_COMMITTEE", DEFAULT_COMMITTEE)
        if "severe_rule" in inspect.signature(CobbPipeline).parameters:
            from spinecobb.pipeline import DEFAULT_SEVERE_RULE

            sr = os.environ.get("SPINECOBB_SEVERE_RULE", "").strip().lower()
            kw["severe_rule"] = "all" if sr == "all" else _env_flag("SPINECOBB_SEVERE_RULE", DEFAULT_SEVERE_RULE)
        asrc = os.environ.get("SPINECOBB_ANGLE_SOURCE", "").strip().lower()
        if asrc and "angle_source" in inspect.signature(CobbPipeline).parameters:
            if asrc in ANGLE_SOURCES:
                kw["angle_source"] = asrc
            else:
                log.error("SPINECOBB_ANGLE_SOURCE=%r is not one of %s; using the defaults",
                          asrc, ", ".join(ANGLE_SOURCES))
    except (TypeError, ValueError, ImportError):
        kw = {}
    pl = CobbPipeline(detector=detector, tta=True, use_centerline=use_cl, crop=_env_flag("SPINECOBB_CROP", True),
                      **kw)
    # CobbPipeline loads its models lazily; touch them so a missing/broken model
    # file is reported at startup (health) instead of per request.
    getattr(pl, "detector", None)
    if getattr(pl, "rectify", False):
        getattr(pl, "photo_detector", None)   # falls back to the ordinary model (logged) when missing
    if getattr(pl, "committee", False) and hasattr(pl, "committee_members"):
        # extra corner models of the committee; a missing or broken member is
        # logged and skipped, down to the single default model
        try:
            pl.committee_members(False)
            if getattr(pl, "rectify", False):
                pl.committee_members(True)
        except Exception:
            log.exception("committee members could not be loaded; continuing with the default model")
            pl.committee = False
    pl.centerline_error = None
    if use_cl:
        try:
            if n_threads:
                from spinecobb.centerline import CenterlineEstimator

                pl._centerline = CenterlineEstimator(num_threads=n_threads)
            getattr(pl, "centerline", None)
            if pl.crop:
                getattr(pl, "framing", None)   # the packaged crop_framing.json must be readable
        except Exception as exc:
            log.exception("failed to load the centreline model; continuing with the landmark model only")
            pl.centerline_error = f"{type(exc).__name__}: {exc}"
            pl._centerline = None
            pl.use_centerline = False
    return pl


def _model_status(pl: Any) -> Dict[str, Any]:
    """Per-model status for /api/health (file names only, never full paths or errors)."""
    def wname(obj: Any) -> Optional[str]:
        p = getattr(obj, "weights_path", None)
        return Path(str(p)).name if p else None

    det = getattr(pl, "_detector", None) if pl is not None else None
    cl = getattr(pl, "_centerline", None) if pl is not None else None
    use_cl = bool(getattr(pl, "use_centerline", False)) if pl is not None else False
    rect = bool(getattr(pl, "rectify", False)) if pl is not None else False
    pdet = getattr(pl, "_photo_detector", None) if rect else None
    return {
        "landmark": {"loaded": pl is not None, "weights": wname(det)},
        "photo_landmark": {"enabled": rect, "loaded": pdet is not None, "weights": wname(pdet)},
        "centerline": {"enabled": use_cl or getattr(pl, "centerline_error", None) is not None,
                       "loaded": bool(use_cl and cl is not None), "weights": wname(cl)},
        "crop": bool(pl is not None and use_cl and cl is not None and getattr(pl, "crop", False)),
        "committee": (pl.committee_status() if pl is not None and hasattr(pl, "committee_status")
                      else {"enabled": False}),
        "angle_source": (pl.angle_source_status() if pl is not None and hasattr(pl, "angle_source_status")
                         else {"standard": "primary", "photo": "primary"}),
    }


PHOTO_MODES = ("auto", "always", "never")
ANGLE_SOURCES = ("primary", "committee")


def _measure_supports(pipeline: Any, name: str) -> bool:
    try:
        return name in inspect.signature(pipeline.measure).parameters
    except (TypeError, ValueError):
        return False


def _measure_supports_tta(pipeline: Any) -> bool:
    try:
        return "tta" in inspect.signature(pipeline.measure).parameters
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------- #
# app factory
# --------------------------------------------------------------------------- #
def create_app(
    pipeline: Any = None,
    overlay_fn: Optional[Callable[[np.ndarray, Any], np.ndarray]] = None,
    ui: Optional[bool] = None,
) -> FastAPI:
    """Build the FastAPI app.

    ``pipeline`` / ``overlay_fn`` are injected for tests. ``None`` means: import and
    construct the real ``spinecobb.pipeline.CobbPipeline`` and
    ``spinecobb.overlay.draw_overlay`` once, at startup.
    ``ui``: serve the demo page at ``/``; ``None`` reads $SPINECOBB_UI (default on).
    """
    if ui is None:
        ui = _env_flag("SPINECOBB_UI", True)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        st = app.state
        st.pipeline = pipeline
        st.overlay_fn = overlay_fn
        st.load_error = None
        if st.pipeline is None:
            try:
                from spinecobb.pipeline import CobbPipeline  # noqa: WPS433

                t0 = time.perf_counter()
                st.pipeline = await run_in_threadpool(_build_real_pipeline, CobbPipeline)
                log.info("pipeline loaded in %.0f ms", (time.perf_counter() - t0) * 1000)
            except Exception as exc:  # keep serving the page; /api/measure returns 503
                st.pipeline = None
                st.load_error = f"{type(exc).__name__}: {exc}"
                log.exception("failed to load the measurement pipeline")
        if st.overlay_fn is None:
            try:
                from spinecobb.overlay import draw_overlay  # noqa: WPS433

                st.overlay_fn = draw_overlay
            except Exception:
                st.overlay_fn = None
                log.exception("failed to import draw_overlay; responses will have no overlay image")
        st.tta_kwarg = _measure_supports_tta(st.pipeline) if st.pipeline is not None else False
        st.sema = asyncio.Semaphore(MAX_CONCURRENCY)
        st.waiting = 0
        st.attr_lock = threading.Lock()
        yield

    app = FastAPI(
        title="SpineCobb POC",
        lifespan=lifespan,
        docs_url=None,  # Swagger/ReDoc load assets from public CDNs; disabled on purpose
        redoc_url=None,
        openapi_url=None,
    )

    @app.middleware("http")
    async def _headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Pragma"] = "no-cache"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Frame-Options"] = "DENY"
        return response

    def _error(status: int, message: str, rid: str) -> JSONResponse:
        return JSONResponse({"detail": message, "request_id": rid}, status_code=status,
                            headers={"X-Request-ID": rid})

    @app.get("/api/health")
    async def health(request: Request):
        pl = getattr(request.app.state, "pipeline", None)
        st = _model_status(pl)
        return {"status": "ok", "model_loaded": pl is not None,
                "models": {"landmark": st["landmark"], "photo_landmark": st["photo_landmark"],
                           "centerline": st["centerline"], "committee": st["committee"],
                           "angle_source": st["angle_source"]},
                "crop_enabled": st["crop"]}

    @app.post("/api/measure")
    async def measure(request: Request, tta: bool = True, photo: Optional[str] = None,
                      angle_source: Optional[str] = None):
        rid = uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        st = request.app.state
        dims = "-"

        def done(outcome: str, status: int) -> None:
            log.info("request=%s image=%s duration_ms=%.0f status=%d outcome=%s",
                     rid, dims, (time.perf_counter() - t0) * 1000, status, outcome)

        if st.pipeline is None:
            done("model_not_loaded", 503)
            return _error(503, "The measurement model is not loaded on this server. Please contact the administrator.", rid)

        photo_mode = None if photo is None else photo.strip().lower()
        if photo_mode is not None and photo_mode not in PHOTO_MODES:
            done("bad_photo_mode", 422)
            return _error(422, "Invalid value for 'photo': use auto, always or never.", rid)
        mkw: Dict[str, Any] = ({"photo_mode": photo_mode}
                               if photo_mode is not None and _measure_supports(st.pipeline, "photo_mode") else {})
        asrc = None if angle_source is None else angle_source.strip().lower()
        if asrc is not None and asrc not in ANGLE_SOURCES:
            done("bad_angle_source", 422)
            return _error(422, "Invalid value for 'angle_source': use primary or committee.", rid)
        if asrc is not None and _measure_supports(st.pipeline, "angle_source"):
            mkw["angle_source"] = asrc

        try:
            body = await _read_body_capped(request, MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD)
            data, filename = _parse_multipart_file(body, request.headers.get("content-type", ""))
            del body
        except _HTTPError as e:
            done("bad_upload", e.status)
            return _error(e.status, e.message, rid)

        if st.waiting >= MAX_QUEUE + MAX_CONCURRENCY:
            done("busy", 503)
            return _error(503, "The server is busy with other measurements. Please try again in a minute.", rid)

        def work() -> Dict[str, Any]:
            nonlocal dims
            import cv2

            image = load_image(data, filename)
            h, w = image.shape[:2]
            dims = f"{w}x{h}"
            pl = st.pipeline
            if st.tta_kwarg:
                result = pl.measure(image, tta=tta, **mkw)
            elif hasattr(pl, "tta"):
                with st.attr_lock:
                    old = pl.tta
                    pl.tta = bool(tta)
                    try:
                        result = pl.measure(image, **mkw)
                    finally:
                        pl.tta = old
            else:
                result = pl.measure(image, **mkw)
            payload = _jsonable(pl.to_json(result))
            # a rectified phone photo: every coordinate refers to the rectified film
            rimg = getattr(result, "display_image", None)
            if isinstance(rimg, np.ndarray):
                image = rimg

            # Clean display image for the page's own canvas drawing.
            disp, scale = _resize_for_transfer(image, OVERLAY_MAX_SIDE)
            payload["display_jpeg_base64"] = _encode_b64(disp, ".jpg", [cv2.IMWRITE_JPEG_QUALITY, 90])
            payload["overlay_png_base64"] = None
            payload["overlay_scale"] = scale
            if st.overlay_fn is not None:
                try:
                    ov = st.overlay_fn(image, result)
                    ov_small, ov_scale = _resize_for_transfer(np.asarray(ov), OVERLAY_MAX_SIDE)
                    payload["overlay_png_base64"] = _encode_b64(ov_small, ".png")
                    payload["overlay_scale"] = ov_scale
                except Exception:
                    log.exception("request=%s overlay rendering failed", rid)
            payload["request_id"] = rid
            return payload

        st.waiting += 1
        try:
            async with st.sema:
                payload = await run_in_threadpool(work)
        except UnsupportedFormatError as e:
            done("unsupported_format", 415)
            return _error(415, str(e), rid)
        except ImageDecodeError as e:
            done("decode_error", 422)
            return _error(422, str(e), rid)
        except Exception:
            log.exception("request=%s pipeline failure", rid)
            done("pipeline_error", 500)
            return _error(500, "The measurement failed because of an internal error. "
                               "The image was not stored. Please try again or use a different image.", rid)
        finally:
            st.waiting -= 1
        done("ok", 200)
        return JSONResponse(payload, headers={"X-Request-ID": rid})

    if ui:
        @app.get("/", include_in_schema=False)
        async def index():
            return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

        if STATIC_DIR.is_dir():
            app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    return app


logging.basicConfig(level=os.environ.get("SPINECOBB_LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")

app = create_app()
