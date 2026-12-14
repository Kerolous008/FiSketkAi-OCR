"""
ocr.py — EasyOCR-based text extraction for Egyptian National ID fields.

Key design decisions:
  - Singleton reader (load once, reuse across calls)
  - ID number: upscale 3×, Arabic-Indic allowlist, L→R box sort, RTL word fix
  - Name: cluster detections by y-band, sort lines top→bottom
  - Address: simple OCR on cropped region
"""

import re
import cv2
import numpy as np

from .config import FIELD_ROIS, AR_TO_EN_DIGITS, DETECT_ID_MODEL_PATH
from .validators import repair_arabic_name

# ── singleton readers & models ───────────────────────────────────────────────
_reader = None
_digit_model = None


def _get_reader():
    global _reader
    if _reader is None:
        import easyocr
        import torch
        use_gpu = torch.cuda.is_available()
        _reader = easyocr.Reader(["ar"], gpu=use_gpu, verbose=False)
    return _reader


def _get_digit_model():
    global _digit_model
    if _digit_model is None:
        from ultralytics import YOLO
        _digit_model = YOLO(DETECT_ID_MODEL_PATH)
    return _digit_model


# ── helpers & image preprocessing ────────────────────────────────────────────

def _preprocess_crop(img_bgr: np.ndarray, enhance_contrast: bool = True) -> np.ndarray:
    """
    Apply advanced multi-stage preprocessing to handle webcam noise, low contrast,
    faint ink, and background watermark patterns on real cards:
      1. Grayscale conversion
      2. Dynamic range contrast stretching (2nd to 98th percentile)
      3. CLAHE local adaptive histogram equalization (brings out faint text strokes)
      4. Bilateral filtering for sensor noise & watermark suppression
      5. High-pass unsharp mask (sharpens Arabic dots: نقط)
    """
    if len(img_bgr.shape) == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr.copy()

    # Contrast stretch (2nd to 98th percentile)
    p2, p98 = np.percentile(gray, (2, 98))
    if p98 > p2:
        stretched = np.clip((gray - p2) * 255.0 / (p98 - p2), 0, 255).astype(np.uint8)
    else:
        stretched = gray

    # Adaptive histogram equalization (CLAHE)
    if enhance_contrast:
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        stretched = clahe.apply(stretched)

    # Bilateral filter: smooths camera sensor noise while keeping ink edges crisp
    denoised = cv2.bilateralFilter(stretched, 5, 30, 30)

    # Unsharp mask: sharpens Arabic dots (نقط) to distinguish ب/ت/ث vs ي/ن etc.
    gaussian = cv2.GaussianBlur(denoised, (0, 0), 1.2)
    sharpened = cv2.addWeighted(denoised, 1.5, gaussian, -0.5, 0)

    return sharpened


# ── helpers ──────────────────────────────────────────────────────────────────

def _crop(img: np.ndarray, roi: dict) -> np.ndarray:
    return img[roi["ymin"]:roi["ymax"], roi["xmin"]:roi["xmax"]]


def _upscale(img: np.ndarray, scale: int = 3) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)


def _to_gray(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _box_xmin(det) -> float:
    """Return leftmost x of an EasyOCR detection box."""
    bbox = det[0]  # 4 corner points [[x,y],...]
    return min(pt[0] for pt in bbox)


def _box_ymin(det) -> float:
    bbox = det[0]
    return min(pt[1] for pt in bbox)


# ── public extraction functions ──────────────────────────────────────────────

def extract_id(img_1000x630: np.ndarray) -> str:
    """
    Extract the 14-digit National ID from the card image.

    Strategy:
      1. First attempt: Direct YOLO digit detection on the full rectified card (1000x630)
         filtered to the NID coordinate window (x in [350, 1000], y in [420, 620]).
         Preserving the 1.58:1 aspect ratio prevents horizontal digit distortion
         that confounds digit '2' with '3'.
      2. Second attempt: YOLO digit detection on cropped ROI.
      3. Third attempt: Advanced preprocessing + EasyOCR with smart chunk reversal.
    """
    # ── Attempt 1: YOLO digit detection on full card (preserves aspect ratio!) ──
    try:
        yolo_full = _extract_id_yolo(img_1000x630, conf_thresh=0.10, region=(350, 420, 1000, 620))
        if len(yolo_full) == 14 and yolo_full[0] in "23":
            return yolo_full
    except Exception:
        pass

    roi = FIELD_ROIS["national_id"]
    crop = _crop(img_1000x630, roi)

    # ── Attempt 2: YOLO on crop ──
    try:
        yolo_digits = _extract_id_yolo(crop, conf_thresh=0.10)
        if len(yolo_digits) == 14 and yolo_digits[0] in "23":
            return yolo_digits
    except Exception:
        pass

    # ── Attempt 3: EasyOCR with Preprocessing ──
    up = _upscale(crop, scale=3)
    preproc = _preprocess_crop(up, enhance_contrast=True)

    reader = _get_reader()
    detections = reader.readtext(
        preproc,
        allowlist="٠١٢٣٤٥٦٧٨٩ ",
        min_size=2,
        text_threshold=0.20,
        low_text=0.20,
        paragraph=False,
    )

    if not detections:
        return ""

    # Sort boxes by their left edge (left-to-right physical order)
    detections = sorted(detections, key=_box_xmin)

    import re as _re

    def _build_nid(reverse_words: bool) -> str:
        chunks = []
        for det in detections:
            text = det[1].strip()
            if not text:
                continue
            words = text.split()
            if reverse_words:
                words = list(reversed(words))
            chunks.extend(words)
        return "".join(chunks).translate(AR_TO_EN_DIGITS)

    def _looks_like_nid(s: str) -> bool:
        return bool(_re.fullmatch(r"[23]\d{13}", s))

    candidate_rev = _build_nid(reverse_words=True)
    candidate_keep = _build_nid(reverse_words=False)

    valid_rev = _looks_like_nid(candidate_rev)
    valid_keep = _looks_like_nid(candidate_keep)

    if valid_rev and not valid_keep:
        return candidate_rev
    if valid_keep and not valid_rev:
        return candidate_keep
    return candidate_rev


def _extract_id_yolo(img_bgr: np.ndarray, conf_thresh: float = 0.10, region: tuple = None) -> str:
    """
    Run detect_id.pt to detect and assemble digits left-to-right.
    Applies horizontal overlap deduplication so duplicate class predictions
    at the same physical digit location keep only the highest-confidence digit.
    If region=(xmin, ymin, xmax, ymax) is provided, filters boxes by center coordinate.
    """
    model = _get_digit_model()
    res = model(img_bgr, conf=conf_thresh, verbose=False)[0]
    boxes = res.boxes
    if not boxes or len(boxes) == 0:
        return ""

    items = []
    for i in range(len(boxes)):
        bx1 = float(boxes.xyxy[i][0])
        by1 = float(boxes.xyxy[i][1])
        bx2 = float(boxes.xyxy[i][2])
        by2 = float(boxes.xyxy[i][3])
        if region is not None:
            r_xmin, r_ymin, r_xmax, r_ymax = region
            cx = (bx1 + bx2) / 2.0
            cy = (by1 + by2) / 2.0
            if not (r_xmin <= cx <= r_xmax and r_ymin <= cy <= r_ymax):
                continue
        items.append((
            bx1,
            bx2,
            model.names[int(boxes.cls[i])],
            float(boxes.conf[i])
        ))

    items.sort(key=lambda x: x[0])
    dedup = []
    for it in items:
        if not dedup:
            dedup.append(it)
        else:
            prev = dedup[-1]
            overlap = min(it[1], prev[1]) - max(it[0], prev[0])
            width = min(it[1] - it[0], prev[1] - prev[0])
            if width > 0 and (overlap > 0.35 * width):
                if it[3] > prev[3]:
                    dedup[-1] = it
            else:
                dedup.append(it)

    return "".join(item[2] for item in dedup)


def extract_name(img_1000x630: np.ndarray, roi: dict = None) -> str:
    """
    Extract the full name from the card image.

    Pipeline:
      1. Crop wide name region [ymin:ymax, xmin:xmax] (or custom YOLO ROI)
      2. Upscale 2.5× Lanczos
      3. Advanced bilateral, contrast stretching & unsharp mask preprocessing
      4. EasyOCR with tuned detection thresholds
      5. Cluster detections into lines by y-band (±35px tolerance)
      6. Sort lines top→bottom, words RTL
      7. Filter out non-Arabic noise symbols (colons, dashes, etc.)
      8. Repair common OCR dot confusions and lexicon matching
    """
    reader = _get_reader()
    target_roi = roi or FIELD_ROIS["name"]
    crop = _crop(img_1000x630, target_roi)
    up = _upscale(crop, scale=2)

    # Multi-pass OCR: try with CLAHE and without, pick the richer result
    # CLAHE recovers faint ink (e.g. امير on Amir's card)
    best_name = ""
    for use_clahe in [True, False]:
        preproc = _preprocess_crop(up, enhance_contrast=use_clahe)

        detections = reader.readtext(
            preproc,
            detail=1,
            paragraph=False,
            text_threshold=0.18,
            low_text=0.18,
            link_threshold=0.20,
            contrast_ths=0.08,
            adjust_contrast=0.6,
        )

        if not detections:
            continue

        # Filter out empty or single-character noise touching top boundary
        valid_dets = []
        for det in detections:
            txt = det[1].strip()
            conf = float(det[2]) if len(det) > 2 else 0.5
            y = _box_ymin(det)
            if len(txt) <= 1 and (y < 20 or conf < 0.20):
                continue
            if conf < 0.15:
                continue
            valid_dets.append(det)

        if not valid_dets:
            continue

        # Cluster by y-center into lines
        Y_TOL = 35
        clines: list[list] = []
        for det in sorted(valid_dets, key=_box_ymin):
            y = _box_ymin(det)
            placed = False
            for cline in clines:
                line_y = _box_ymin(cline[0])
                if abs(y - line_y) <= Y_TOL:
                    cline.append(det)
                    placed = True
                    break
            if not placed:
                clines.append([det])

        clines.sort(key=lambda ln: _box_ymin(ln[0]))
        text_lines = []
        for cline in clines:
            line_sorted = sorted(cline, key=_box_xmin, reverse=True)
            words = []
            for det in line_sorted:
                txt = det[1].strip()
                txt = re.sub(r"[:_\-=\*\.,/\\\\|]+", "", txt).strip()
                if txt:
                    words.append(txt)
            if words:
                text_lines.append(" ".join(words))

        candidate = " ".join(t for t in text_lines if t)
        candidate = re.sub(r"بطاق[ةه]\s+تحقيق\s+ال[شس][خح][صس]ي[ةه]", "", candidate)
        candidate = re.sub(r"جمهوري[ةه]\s+مصر\s+العربي[ةه]", "", candidate)
        candidate = re.sub(r"\s+", " ", candidate).strip()
        candidate = repair_arabic_name(candidate)

        if len(candidate.split()) > len(best_name.split()):
            best_name = candidate

        # Fast path: if first pass already extracted >= 3 words, skip second OCR pass
        if len(best_name.split()) >= 3:
            break

    return best_name


def extract_address(img_1000x630: np.ndarray, roi: dict = None) -> str:
    """
    Extract the address field from the card image.
    Returns raw joined text; caller may clean further.
    """
    reader = _get_reader()
    target_roi = roi or FIELD_ROIS["address"]
    crop = _crop(img_1000x630, target_roi)
    up = _upscale(crop, scale=2)
    preproc = _preprocess_crop(up, enhance_contrast=True)

    detections = reader.readtext(
        preproc,
        detail=1,
        paragraph=False,
        text_threshold=0.22,
        low_text=0.22,
        link_threshold=0.25,
        contrast_ths=0.10,
        adjust_contrast=0.5,
    )

    if not detections:
        return ""

    # Sort top→bottom, then RTL within each line
    Y_TOL = 30
    lines: list[list] = []
    for det in sorted(detections, key=_box_ymin):
        y = _box_ymin(det)
        placed = False
        for line in lines:
            if abs(y - _box_ymin(line[0])) <= Y_TOL:
                line.append(det)
                placed = True
                break
        if not placed:
            lines.append([det])

    lines.sort(key=lambda ln: _box_ymin(ln[0]))
    text_lines = []
    for line in lines:
        line_sorted = sorted(line, key=_box_xmin, reverse=True)
        words = []
        for det in line_sorted:
            txt = det[1].strip()
            txt = re.sub(r"[:_\-=\*\.,/\\\|]+", "", txt).strip()
            if txt:
                words.append(txt)
        if words:
            text_lines.append(" ".join(words))

    full_addr = " ".join(t for t in text_lines if t)
    full_addr = re.sub(r"بطاق[ةه]\s+تحقيق\s+ال[شس][خح][صس]ي[ةه]", "", full_addr)
    return re.sub(r"\s+", " ", full_addr).strip()


def extract_photo(img_1000x630: np.ndarray, roi: dict = None) -> np.ndarray:
    """
    Extract the cardholder photo portrait from the card image.
    Returns cropped BGR image.
    """
    target_roi = roi or FIELD_ROIS["photo"]
    return _crop(img_1000x630, target_roi)
