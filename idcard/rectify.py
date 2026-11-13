"""
rectify.py — Card detection, perspective warp, and orientation fix.
"""

import time
import cv2
import numpy as np

from .config import TARGET_W, TARGET_H, DETECT_ID_CARD_MODEL_PATH, CARD_FINDER_SEG_PATH


# ── lazy YOLO loaders ────────────────────────────────────────────────────────
_orientation_model = None
_finder_model = None


def _get_orientation_model():
    global _orientation_model
    if _orientation_model is None:
        from ultralytics import YOLO
        _orientation_model = YOLO(DETECT_ID_CARD_MODEL_PATH)
    return _orientation_model


def _get_finder_model():
    global _finder_model
    if _finder_model is None:
        from ultralytics import YOLO
        _finder_model = YOLO(CARD_FINDER_SEG_PATH)
    return _finder_model


# ── card-quad detection (ported from rectify_dataset.py) ───────────────────

def _find_card_quad(bgr: np.ndarray):
    """
    Find the quadrilateral of the ID card in the image.
    Returns an array of 4 corner points (sorted TL,TR,BR,BL) or None.
    """
    h, w = bgr.shape[:2]

    # Sample background colour from corners (top-left 10px square)
    corner_patch = bgr[:10, :10]
    bg_color = corner_patch.mean(axis=(0, 1))

    # Absolute difference from background
    diff = cv2.absdiff(bgr, np.uint8(bg_color))
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray_diff, 6, 255, cv2.THRESH_BINARY)

    # Morphological closing to fill gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    for _ in range(3):
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(contour, True)

    # Try multiple epsilon values
    for eps_factor in [0.02, 0.03, 0.05, 0.08]:
        approx = cv2.approxPolyDP(contour, eps_factor * peri, True)
        if len(approx) == 4:
            pts = approx.reshape(4, 2).astype(np.float32)
            return _sort_quad(pts)

    # Fallback to YOLO card finder segmentation (ideal for live camera captures)
    try:
        model = _get_finder_model()
        res = model(bgr, verbose=False)
        if res and res[0].masks is not None and len(res[0].masks.xy) > 0:
            poly = res[0].masks.xy[0].astype(np.int32)
            rect = cv2.minAreaRect(poly)
            box = cv2.boxPoints(rect).astype(np.float32)
            return _sort_quad(box)
    except Exception:
        pass

    return None


def _sort_quad(pts: np.ndarray) -> np.ndarray:
    """Sort 4 points as [TL, TR, BR, BL]."""
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _warp_perspective(bgr: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Warp the quadrilateral to TARGET_W × TARGET_H."""
    dst = np.array([
        [0, 0],
        [TARGET_W - 1, 0],
        [TARGET_W - 1, TARGET_H - 1],
        [0, TARGET_H - 1],
    ], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(bgr, M, (TARGET_W, TARGET_H))


def _fix_orientation(bgr: np.ndarray) -> np.ndarray:
    """
    Use detect_id_card.pt to detect orientation.
    If 'front-bottom' (upside-down) → rotate 180°.
    """
    model = _get_orientation_model()
    results = model(bgr, verbose=False)
    if not results or not results[0].boxes:
        return bgr

    # Find highest-confidence box
    boxes = results[0].boxes
    best_idx = int(boxes.conf.argmax())
    cls_id = int(boxes.cls[best_idx])
    cls_name = model.names[cls_id].lower()

    if "bottom" in cls_name or "front-bottom" in cls_name:
        bgr = cv2.rotate(bgr, cv2.ROTATE_180)

    return bgr


# ── public API ──────────────────────────────────────────────────────────────

def rectify(image_bgr: np.ndarray, already_rectified: bool = False) -> dict:
    """
    Full card rectification pipeline.

    Parameters
    ----------
    image_bgr         : BGR image (any resolution / camera frame).
    already_rectified : If True, skip detection and warp stages.

    Returns
    -------
    dict with keys:
        image           : np.ndarray  — rectified 1000×630 BGR image of the card
        timings         : dict[str, float]  — per-stage seconds
        failed          : bool
        failure_reason  : str | None
    """
    timings = {}
    result = {"image": None, "timings": timings, "failed": False, "failure_reason": None}

    if not already_rectified:
        t0 = time.perf_counter()
        warped = None

        # ── Step 1: Detect card via YOLO (robust for real camera / webcam / complex scenes) ──
        try:
            model = _get_orientation_model()
            det_res = model(image_bgr, verbose=False)
            if det_res and det_res[0].boxes and len(det_res[0].boxes) > 0:
                boxes = det_res[0].boxes
                best_idx = int(boxes.conf.argmax())
                conf = float(boxes.conf[best_idx])
                if conf > 0.35:
                    cls_id = int(boxes.cls[best_idx])
                    cls_name = model.names[cls_id].lower()
                    x1, y1, x2, y2 = [int(v) for v in boxes.xyxy[best_idx].tolist()]
                    
                    # Add 2% padding
                    h, w = image_bgr.shape[:2]
                    pad_x = int(0.02 * (x2 - x1))
                    pad_y = int(0.02 * (y2 - y1))
                    x1 = max(0, x1 - pad_x)
                    y1 = max(0, y1 - pad_y)
                    x2 = min(w, x2 + pad_x)
                    y2 = min(h, y2 + pad_y)
                    
                    card_crop = image_bgr[y1:y2, x1:x2]
                    
                    # Fix 180° rotation if upside down
                    if "bottom" in cls_name or "front-bottom" in cls_name:
                        card_crop = cv2.rotate(card_crop, cv2.ROTATE_180)
                        
                    warped = cv2.resize(card_crop, (TARGET_W, TARGET_H))
                    timings["yolo_card_detect"] = time.perf_counter() - t0
        except Exception:
            pass

        # ── Step 2: Fallback to OpenCV contour quad (for synthetic dataset cards with solid borders) ──
        if warped is None:
            t_quad = time.perf_counter()
            quad = _find_card_quad(image_bgr)
            timings["find_quad"] = time.perf_counter() - t_quad
            if quad is not None:
                warped = _warp_perspective(image_bgr, quad)
                warped = _fix_orientation(warped)
            else:
                # Last resort fallback: resize directly
                warped = cv2.resize(image_bgr, (TARGET_W, TARGET_H))
                warped = _fix_orientation(warped)
    else:
        warped = image_bgr
        if warped.shape[:2] != (TARGET_H, TARGET_W):
            warped = cv2.resize(warped, (TARGET_W, TARGET_H))
        warped = _fix_orientation(warped)
        timings["find_quad"] = 0.0
        timings["warp"] = 0.0

    # Denoise
    t_bi = time.perf_counter()
    denoised = cv2.bilateralFilter(warped, 9, 75, 75)
    timings["bilateral"] = time.perf_counter() - t_bi

    result["image"] = denoised
    return result
