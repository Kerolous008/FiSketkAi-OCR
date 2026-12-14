"""
server.py — FastAPI service for Egyptian National ID OCR with model preloading.

Preloads YOLO + EasyOCR models once on startup so every request runs warm.
Run:
    uvicorn server:app --host 0.0.0.0 --port 8000
"""

import base64
import io
import re
import threading
import time
from contextlib import asynccontextmanager
from typing import Optional

import cv2
import face_recognition
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, ImageOps
from pydantic import BaseModel

from idcard.fields import _get_objects_model, extract_fields
from idcard.ocr import _get_digit_model, _get_reader
from idcard.rectify import _get_orientation_model, rectify


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Preload and warm up all core models at server startup."""
    t0 = time.perf_counter()
    _get_orientation_model()
    _get_objects_model()
    _get_digit_model()
    _get_reader()
    # Quick dummy warmup pass for YOLO + EasyOCR
    dummy = np.zeros((630, 1000, 3), dtype=np.uint8)
    _get_orientation_model()(dummy, verbose=False)
    _get_objects_model()(dummy, conf=0.18, verbose=False)
    _get_digit_model()(dummy, conf=0.10, verbose=False)
    print(f"[server] Models preloaded & warmed up in {time.perf_counter() - t0:.2f}s", flush=True)
    yield


app = FastAPI(
    title="Egyptian National ID OCR API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": True}


@app.post("/ocr")
async def ocr_card(
    file: UploadFile = File(...),
    already_rectified: bool = Form(False),
    include_address: bool = Form(False),
):
    """Extract National ID fields + KYC face crop from an uploaded ID card image."""
    t_start = time.perf_counter()

    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Invalid or unreadable image file.")

    t_rect0 = time.perf_counter()
    rect = rectify(bgr, already_rectified=already_rectified)
    t_rect = time.perf_counter() - t_rect0

    if rect["failed"]:
        raise HTTPException(status_code=422, detail=rect["failure_reason"] or "Rectification failed.")

    t_ext0 = time.perf_counter()
    fields = extract_fields(rect["image"], include_address=include_address)
    t_ext = time.perf_counter() - t_ext0

    photo_b64 = None
    photo_crop = fields.get("photo_crop")
    if photo_crop is not None and len(photo_crop) > 0:
        ok, buf = cv2.imencode(".jpg", photo_crop)
        if ok:
            photo_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    t_total = time.perf_counter() - t_start

    return {
        "ocr_extracted_name": fields["ocr_extracted_name"],
        "ocr_extracted_id_number": fields["ocr_extracted_id_number"],
        "id_valid": fields["id_valid"],
        "strategy_used": fields.get("strategy_used", "A"),
        "face_photo_base64": photo_b64,
        "execution_time_seconds": round(t_total, 3),
        "timings": {
            "rectify_seconds": round(t_rect, 3),
            "extract_fields_seconds": round(t_ext, 3),
            "rectify_breakdown": {k: round(v, 3) for k, v in rect["timings"].items()},
        },
    }


# ── Face Verification (/verify) ───────────────────────────────────────────────

_VERIFY_THRESHOLD = 0.5
_VERIFY_JITTERS = 1
_TARGET_W, _TARGET_H = 1000, 630
_MIN_FACE_PX = 60
_FACE_PADDING = 0.25
_SHARP_GOOD = 50.0
_BRIGHT_RANGE = (70, 190)
_TARGET_BRIGHT = 125
_CONTRAST_MIN = 35
_MAX_SIDE = 1280
_MAX_UPLOAD_BYTES = 10 * 1024 * 1024
_verify_lock = threading.Lock()
_DIGIT_MAP = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


class VerificationError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


class VerifyResponse(BaseModel):
    matched: bool
    status: str
    distance: float
    threshold: float
    national_id: Optional[str] = None
    national_id_format_valid: bool = False
    id_valid: Optional[bool] = None
    live_quality: str
    id_face_source: str
    execution_time_seconds: float


def _clean_national_id(raw) -> Optional[str]:
    if raw is None:
        return None
    digits = re.sub(r"\D", "", str(raw).translate(_DIGIT_MAP))
    return digits or None


def _load_bgr_bytes(data: bytes, label: str) -> np.ndarray:
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise VerificationError("INVALID_IMAGE", f"{label} is not a readable image.")
    img.thumbnail((2400, 2400))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _sharpness(rgb: np.ndarray) -> float:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (200, 200), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def _luminance_stats(rgb: np.ndarray) -> tuple[float, float]:
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 0]
    return float(L.mean()), float(L.std())


def _extract_id_face_and_nid(card_bgr: np.ndarray) -> tuple[np.ndarray, dict]:
    rectified, fields, mode_used = None, None, None
    for label, already in [("auto-detect card", False), ("already flat card", True)]:
        try:
            rect = rectify(card_bgr, already_rectified=already)
            if rect["failed"] or rect["image"] is None or rect["image"].size == 0:
                continue
            img = rect["image"]
            if img.shape[:2] != (_TARGET_H, _TARGET_W):
                img = cv2.resize(img, (_TARGET_W, _TARGET_H), interpolation=cv2.INTER_AREA)
            rectified = img
            fields = extract_fields(img, include_address=False, include_name=False)
            mode_used = label
            break
        except Exception as e:
            print(f"[verify] {label} failed: {type(e).__name__}: {e}", flush=True)
            fields = None

    national_id = _clean_national_id(fields.get("ocr_extracted_id_number")) if fields else None
    photo_crop = fields.get("photo_crop") if fields else None
    if photo_crop is not None and len(photo_crop) > 0:
        face_bgr, source = photo_crop, f"teammate_photo_crop ({mode_used})"
    else:
        base = rectified if rectified is not None else card_bgr
        rgb = np.ascontiguousarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
        locs = face_recognition.face_locations(rgb, number_of_times_to_upsample=1, model="hog")
        if not locs:
            locs = face_recognition.face_locations(rgb, number_of_times_to_upsample=2, model="hog")
        if not locs:
            raise VerificationError(
                "ID_FACE_NOT_FOUND",
                "No face found on the ID card. Use a flat, well-lit photo of the full card.",
            )
        top, right, bottom, left = max(locs, key=lambda l: (l[2] - l[0]) * (l[1] - l[3]))
        h, w = base.shape[:2]
        py, px = int((bottom - top) * 0.25), int((right - left) * 0.25)
        face_bgr = base[max(0, top - py):min(h, bottom + py), max(0, left - px):min(w, right + px)]
        source = "dlib_fallback"

    id_info = {
        "national_id": national_id,
        "national_id_format_valid": bool(national_id) and len(national_id) == 14 and national_id[0] in "23",
        "id_valid": fields.get("id_valid") if fields else None,
        "id_face_source": source,
    }
    return np.ascontiguousarray(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)), id_info


def _preprocess_live(live_bgr: np.ndarray) -> tuple[np.ndarray, str]:
    live_rgb = cv2.cvtColor(live_bgr, cv2.COLOR_BGR2RGB)
    h0, w0 = live_rgb.shape[:2]
    scale = _MAX_SIDE / max(h0, w0)
    if scale < 1:
        live_rgb = cv2.resize(live_rgb, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)

    locs = face_recognition.face_locations(live_rgb, number_of_times_to_upsample=1, model="hog")
    if not locs:
        locs = face_recognition.face_locations(live_rgb, number_of_times_to_upsample=2, model="hog")
    if not locs:
        raise VerificationError(
            "LIVE_FACE_NOT_FOUND",
            "No face detected in the live photo. Face the camera in decent light.",
        )
    top, right, bottom, left = max(locs, key=lambda l: (l[2] - l[0]) * (l[1] - l[3]))
    face_w, face_h = right - left, bottom - top
    if min(face_w, face_h) < _MIN_FACE_PX:
        raise VerificationError(
            "LIVE_FACE_TOO_SMALL",
            f"Face too small ({face_w}x{face_h}px). Move closer to the camera.",
        )

    H, W = live_rgb.shape[:2]
    py, px = int(face_h * _FACE_PADDING), int(face_w * _FACE_PADDING)
    crop = live_rgb[max(0, top - py):min(H, bottom + py), max(0, left - px):min(W, right + px)].copy()

    sharp_before = _sharpness(crop)
    mean_L, std_L = _luminance_stats(crop)
    quality_flag = "GOOD" if sharp_before >= _SHARP_GOOD else ("LOW" if sharp_before >= 25 else "VERY_LOW")

    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0].astype(np.float32)

    if not (_BRIGHT_RANGE[0] <= mean_L <= _BRIGHT_RANGE[1]):
        gamma = np.log(_TARGET_BRIGHT / 255) / np.log(max(mean_L, 1) / 255)
        L = 255.0 * (L / 255.0) ** float(np.clip(gamma, 0.5, 2.0))
    if std_L < _CONTRAST_MIN:
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4))
        L = clahe.apply(np.clip(L, 0, 255).astype(np.uint8)).astype(np.float32)
    if sharp_before < _SHARP_GOOD:
        blur_level = 1.0 - sharp_before / _SHARP_GOOD
        sigma = max(1.0, face_w / 120.0)
        blurred = cv2.GaussianBlur(L, (0, 0), sigma)
        L = cv2.addWeighted(L, 1.0 + (0.5 + 1.0 * blur_level), blurred, -(0.5 + 1.0 * blur_level), 0)

    lab[:, :, 0] = np.clip(L, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)), quality_flag


def _get_face_embedding(rgb: np.ndarray) -> np.ndarray:
    locs = face_recognition.face_locations(rgb, number_of_times_to_upsample=1, model="hog")
    if locs:
        loc = max(locs, key=lambda l: (l[2] - l[0]) * (l[1] - l[3]))
    else:
        h, w = rgb.shape[:2]
        loc = (0, w, h, 0)
    return face_recognition.face_encodings(
        rgb, known_face_locations=[loc], num_jitters=_VERIFY_JITTERS, model="large"
    )[0]


def _verify_faces(id_bytes: bytes, live_bytes: bytes) -> dict:
    t_start = time.perf_counter()
    id_face_rgb, id_info = _extract_id_face_and_nid(_load_bgr_bytes(id_bytes, "ID card"))
    live_face_rgb, quality = _preprocess_live(_load_bgr_bytes(live_bytes, "Live photo"))
    id_emb, live_emb = _get_face_embedding(id_face_rgb), _get_face_embedding(live_face_rgb)
    distance = float(np.linalg.norm(id_emb - live_emb))
    matched = distance <= _VERIFY_THRESHOLD
    return {
        "matched": bool(matched),
        "status": "AUTHENTICATED" if matched else "UNKNOWN",
        "distance": round(distance, 4),
        "threshold": _VERIFY_THRESHOLD,
        "national_id": id_info["national_id"],
        "national_id_format_valid": id_info["national_id_format_valid"],
        "id_valid": id_info["id_valid"],
        "live_quality": quality,
        "id_face_source": id_info["id_face_source"],
        "execution_time_seconds": round(time.perf_counter() - t_start, 3),
    }


@app.post("/verify", response_model=VerifyResponse)
def verify(
    id_card: UploadFile = File(..., description="Photo/scan of the ID card"),
    live_photo: UploadFile = File(..., description="Live photo of the person"),
):
    """Verify whether live_photo matches the ID card face, and extract National ID."""
    id_bytes = id_card.file.read()
    live_bytes = live_photo.file.read()
    for label, data in (("id_card", id_bytes), ("live_photo", live_bytes)):
        if not data:
            raise HTTPException(status_code=400, detail={"code": "EMPTY_FILE", "message": f"{label} is empty."})
        if len(data) > _MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail={"code": "FILE_TOO_LARGE", "message": f"{label} exceeds 10 MB."})

    try:
        with _verify_lock:
            return _verify_faces(id_bytes, live_bytes)
    except VerificationError as e:
        raise HTTPException(status_code=422, detail={"code": e.code, "message": e.message})
    except Exception as e:
        print(f"[verify] unexpected error: {type(e).__name__}: {e}", flush=True)
        raise HTTPException(status_code=500, detail={"code": "INTERNAL_ERROR", "message": "Verification failed unexpectedly."})
