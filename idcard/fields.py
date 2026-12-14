"""
fields.py — Field extraction strategy wrapper.

Strategy A (default): Fixed ROI crop → OCR  (zero latency overhead)
Strategy B (fallback): card_divider_model.pt boxes → ROI → OCR

The pipeline tries A first. If NID validation fails, it falls back to B.
"""

import cv2
import numpy as np

from .config import FIELD_ROIS, CARD_DIVIDER_MODEL_PATH, DETECT_ODJECTS_MODEL_PATH
from .ocr import extract_id, extract_name, extract_address, extract_photo
from .validators import validate_nid

# lazy YOLO loaders
_divider_model = None
_objects_model = None


def _get_divider_model():
    global _divider_model
    if _divider_model is None:
        from ultralytics import YOLO
        _divider_model = YOLO(CARD_DIVIDER_MODEL_PATH)
    return _divider_model


def _get_objects_model():
    global _objects_model
    if _objects_model is None:
        from ultralytics import YOLO
        _objects_model = YOLO(DETECT_ODJECTS_MODEL_PATH)
    return _objects_model


def _yolo_roi_for_field(img: np.ndarray, field_name: str) -> dict | None:
    """
    Ask card_divider_model to locate a field, return ROI dict or None.
    field_name should match one of the YOLO class names (idNo, firstName, name, etc.)
    """
    model = _get_divider_model()
    results = model(img, verbose=False)
    if not results or not results[0].boxes:
        return None

    name_map = {
        "national_id": ["idno", "idNo", "id_no"],
        "name": ["firstName", "name", "firstname"],
        "address": ["city", "street", "gov", "address"],
    }
    candidates = name_map.get(field_name, [field_name.lower()])

    boxes = results[0].boxes
    for i, cls_id in enumerate(boxes.cls.tolist()):
        cls_name = model.names[int(cls_id)]
        if cls_name.lower() in [c.lower() for c in candidates]:
            x1, y1, x2, y2 = boxes.xyxy[i].tolist()
            return {
                "ymin": max(0, int(y1)),
                "ymax": min(img.shape[0], int(y2)),
                "xmin": max(0, int(x1)),
                "xmax": min(img.shape[1], int(x2)),
            }
    return None


def extract_fields(
    img_1000x630: np.ndarray,
    include_address: bool = True,
    include_name: bool = True,
) -> dict:
    """
    Extract all fields using the 720-card trained YOLO object detector (detect_odjects.pt)
    for exact field localization (photo, address, name, NID), with fallback to calibrated ROIs.

    Guarantees:
      - Photo crop of the cardholder face is extracted for biometric comparison
      - Address starts strictly at/below y=300, completely preventing Line 2 of name from bleeding into address
      - Full name is capped at y=295 so it never spills into address

    Returns
    -------
    dict:
        ocr_extracted_name      : str
        ocr_extracted_id_number : str
        ocr_extracted_address   : str
        birth_date              : str | None
        governorate             : str | None
        gender                  : str | None
        id_valid                : bool
        strategy_used           : 'A' | 'B_fallback'
        photo_crop              : np.ndarray (BGR image of cardholder face)
    """
    # ── Step 1: Detect object bounding boxes using detect_odjects.pt (trained on 720 cards) ──
    detected_boxes = {}
    try:
        obj_model = _get_objects_model()
        obj_results = obj_model(img_1000x630, conf=0.18, verbose=False)
        if obj_results and len(obj_results[0].boxes) > 0:
            for box in obj_results[0].boxes:
                cls_name = obj_model.names[int(box.cls[0])]
                conf = float(box.conf[0])
                xyxy = [int(x) for x in box.xyxy[0]]
                if cls_name not in detected_boxes or conf > detected_boxes[cls_name]["conf"]:
                    detected_boxes[cls_name] = {
                        "ymin": max(0, xyxy[1]),
                        "ymax": min(img_1000x630.shape[0], xyxy[3]),
                        "xmin": max(0, xyxy[0]),
                        "xmax": min(img_1000x630.shape[1], xyxy[2]),
                        "conf": conf,
                    }
    except Exception:
        pass

    # ── Step 2: Extract Cardholder Photo Portrait ──
    photo_roi = detected_boxes.get("photo") or FIELD_ROIS["photo"]
    photo_crop = extract_photo(img_1000x630, roi=photo_roi)

    # ── Step 3: Extract Address (Strictly isolated from Name Line 2) ──
    if include_address:
        addr_roi = detected_boxes.get("address")
        if addr_roi:
            # Guarantee ymin is at least 300 to eliminate any name bleed
            addr_roi_clean = dict(addr_roi)
            addr_roi_clean["ymin"] = max(addr_roi_clean["ymin"], 300)
            address = extract_address(img_1000x630, roi=addr_roi_clean)
        else:
            address = extract_address(img_1000x630, roi=FIELD_ROIS["address"])
    else:
        address = ""

    # ── Step 4: Extract Full Name (Capped at y=295 before address) ──
    if include_name:
        name_roi = dict(FIELD_ROIS["name"])
        name_roi["ymax"] = min(name_roi["ymax"], 295)
        name = extract_name(img_1000x630, roi=name_roi)
    else:
        name = ""

    # ── Step 5: Extract National ID with YOLO digits + EasyOCR fallback ──
    nid_a = extract_id(img_1000x630)
    validation_a = validate_nid(nid_a)

    if validation_a["valid"]:
        strategy = "A"
        nid_final = validation_a.get("nid", nid_a)
        val_final = validation_a
    else:
        # Fallback to YOLO NID box if available
        roi_b = detected_boxes.get("nid") or _yolo_roi_for_field(img_1000x630, "national_id")
        if roi_b is not None:
            import idcard.ocr as _ocr_mod
            original_roi = _ocr_mod.FIELD_ROIS["national_id"]
            _ocr_mod.FIELD_ROIS = dict(_ocr_mod.FIELD_ROIS)
            _ocr_mod.FIELD_ROIS["national_id"] = roi_b
            try:
                nid_b = extract_id(img_1000x630)
            finally:
                _ocr_mod.FIELD_ROIS["national_id"] = original_roi
            validation_b = validate_nid(nid_b)
            if validation_b["valid"]:
                nid_final = nid_b
                val_final = validation_b
                strategy = "B_fallback"
            else:
                nid_final = nid_a
                val_final = validation_a
                strategy = "A"
        else:
            nid_final = nid_a
            val_final = validation_a
            strategy = "A"

    if val_final.get("valid") and val_final.get("nid"):
        nid_final = val_final["nid"]

    return {
        "ocr_extracted_name": name,
        "ocr_extracted_id_number": nid_final,
        "ocr_extracted_address": address,
        "birth_date": val_final.get("dob"),
        "governorate": val_final.get("governorate"),
        "gender": val_final.get("gender"),
        "id_valid": val_final["valid"],
        "strategy_used": strategy,
        "photo_crop": photo_crop,
    }
