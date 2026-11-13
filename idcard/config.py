"""
Configuration & Field Geometry for Egyptian National ID Card (Jira FS-34)
==========================================================================
Standard ISO/IEC 7810 ID-1 canvas dimensions and calibrated field ROIs.
"""

import os

# Standard rectified canvas size
TARGET_W = 1000
TARGET_H = 630

# Relative ROI definitions on the 1000x630 rectified canvas
# Calibrated on synthetic dataset geometry
FIELD_ROIS = {
    # Full Name ROI: covers 1-line and 2-line names (y: 78 to 290, x: 380 to 1000)
    "name": {
        "ymin": 78,
        "ymax": 290,
        "xmin": 380,
        "xmax": 1000,
    },
    # First name only (line 1)
    "first_name": {
        "ymin": 125,
        "ymax": 205,
        "xmin": 750,
        "xmax": 970,
    },
    # Father / Family name (line 2)
    "family_name": {
        "ymin": 195,
        "ymax": 290,
        "xmin": 430,
        "xmax": 970,
    },
    # 14-digit National ID in Arabic-Indic digits (y: 440 to 585, x: 380 to 1000)
    "national_id": {
        "ymin": 440,
        "ymax": 585,
        "xmin": 380,
        "xmax": 1000,
    },
    # Date of birth in Arabic-Indic digits (y: 440 to 550, x: 50 to 360)
    "dob": {
        "ymin": 440,
        "ymax": 550,
        "xmin": 50,
        "xmax": 360,
    },
    # Address field (y: 300 to 435, x: 380 to 1000)
    "address": {
        "ymin": 300,
        "ymax": 435,
        "xmin": 380,
        "xmax": 1000,
    },
    # Cardholder photo portrait (y: 35 to 385, x: 15 to 275)
    "photo": {
        "ymin": 35,
        "ymax": 385,
        "xmin": 15,
        "xmax": 275,
    }
}

# Arabic-Indic to Western digits translation table
AR_TO_EN_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
EN_TO_AR_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")

# Egyptian Governorate codes (Civil Status Organization)
GOVERNORATE_CODES = {
    "01": "القاهرة",
    "02": "الإسكندرية",
    "03": "بورسعيد",
    "04": "السويس",
    "11": "دمياط",
    "12": "الدقهلية",
    "13": "الشرقية",
    "14": "القليوبية",
    "15": "كفر الشيخ",
    "16": "الغربية",
    "17": "المنوفية",
    "18": "البحيرة",
    "19": "الإسماعيلية",
    "21": "الجيزة",
    "22": "بني سويف",
    "23": "الفيوم",
    "24": "المنيا",
    "25": "أسيوط",
    "26": "سوهاج",
    "27": "قنا",
    "28": "أسوان",
    "29": "الأقصر",
    "31": "البحر الأحمر",
    "32": "الوادي الجديد",
    "33": "مطروح",
    "34": "شمال سيناء",
    "35": "جنوب سيناء",
    "88": "خارج الجمهورية",
}

# Project root directory and models folder
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")


def _find_model(filename: str, fallback_path: str) -> str:
    local_path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(local_path):
        return local_path
    if os.path.exists(fallback_path):
        return fallback_path
    return local_path


# Model paths (auto-detected from local models/ folder or fallback)
DETECT_ID_CARD_MODEL_PATH = _find_model(
    "detect_id_card.pt",
    r"D:\Projects\OCR_Project\1_Models\detect_id_card.pt",
)
CARD_DIVIDER_MODEL_PATH = _find_model(
    "card_divider_model.pt",
    r"D:\Projects\OCR_Project\National_ID_Reader\National-ID-Reader-main\card_divider_model.pt",
)
CARD_FINDER_SEG_PATH = _find_model(
    "card_finder_seg.pt",
    r"D:\Projects\OCR_Project\National_ID_Reader\National-ID-Reader-main\card_finder_seg.pt",
)
DETECT_ID_MODEL_PATH = _find_model(
    "detect_id.pt",
    r"D:\Projects\OCR_Project\1_Models\detect_id.pt",
)
DETECT_ODJECTS_MODEL_PATH = _find_model(
    "detect_odjects.pt",
    r"D:\Projects\OCR_Project\1_Models\detect_odjects.pt",
)
