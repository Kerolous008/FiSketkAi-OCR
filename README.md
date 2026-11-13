# Kero OCR Build — Egyptian National ID OCR (Jira FS-34)

Extracts `ocr_extracted_name` and `ocr_extracted_id_number` from the **front** of Egyptian National ID card images. Fully local, CPU-only, no API keys.

## Output JSON Schema

```json
{
  "image": "path/to/card.jpg",
  "ocr_extracted_name": "محمد علي حسين",
  "ocr_extracted_id_number": "29801012345678",
  "birth_date": "1998-01-01",
  "governorate": "القاهرة",
  "gender": "M",
  "ocr_extracted_address": "شارع الجمهورية",
  "id_valid": true,
  "execution_time_seconds": 10.5
}
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run Live Web UI (Streamlit - Webcam / Upload)
streamlit run app.py

# 3. CLI single image test
python run_one.py path/to/card.jpg

# 4. Already-rectified (1000×630) image — skip warp
python run_one.py path/to/card.jpg --already-rectified
```

## Features

- **Local CPU-Only Pipeline:** Optimized for fast CPU inference (no GPU or external cloud APIs required).
- **Dual-Engine Extraction:** YOLO digit detection (`detect_id.pt`) + Adaptive Multi-Pass EasyOCR with CLAHE and Unsharp Masking.
- **Biometric Face Crop:** Automatically crops the cardholder portrait for KYC facial verification.
- **RTL & Word Ordering:** Physical coordinate clustering to guarantee right-to-left Arabic line assembly.
- **Name Lexicon & Confusions Repair:** Fixes common Arabic OCR edge cases (e.g. `ب/ي` dot ambiguities, dropped alif, and composite name joining).
- **NID & Civil Status Validation:** Validates checksum, century digit, birth date, governorate code, and gender.

## Project Structure

```
Kero OCR Bulid/
├── idcard/
│   ├── config.py       # ROI definitions, gov codes, model paths
│   ├── validators.py   # Arabic normalization, NID parsing
│   ├── rectify.py      # Card detection, warp, orientation fix
│   ├── ocr.py          # EasyOCR extraction (NID, name, address)
│   └── fields.py       # Strategy A/B field extraction wrapper
├── tools/
│   ├── label_review.py         # Web UI for label review (port 8080)
│   ├── generate_suggestions.py # OCR-based label suggestions
│   └── update_labels_precision.py
├── data/
│   ├── labels.csv              # 200 rows, all verified
│   ├── dev_labels.csv          # 123 rows (seed=42)
│   ├── test_labels.csv         # 30 rows (locked)
│   └── selected_200_fronts.json
├── results/                    # Evaluation outputs (gitignored)
├── reports/
│   ├── 00_discovery.md
│   └── test_lock.txt           # SHA256 of test_labels.csv
├── run_one.py                  # Single-image CLI
├── evaluate.py                 # Batch evaluation
└── requirements.txt
```

## Pipeline Stages

1. **Rectify** (`idcard/rectify.py`): quad-detect → perspective warp → orientation fix (YOLO `detect_id_card.pt`) → bilateral filter
2. **Extract** (`idcard/fields.py`): Strategy A (fixed ROI) → EasyOCR → NID validation; Strategy B (card_divider_model.pt) fallback if A fails
3. **Validate** (`idcard/validators.py`): 14-digit check, century, DOB, gov code, gender

## Key OCR Notes

- **NID**: crop `y[465:560, 520:980]`, upscale 3×, Arabic-Indic allowlist, smart RTL fix
- **Name**: crop `y[135:275, 480:960]`, upscale 2×, cluster by y-band ±35px
- **Address**: crop `y[270:420, 500:960]`, upscale 2×

## Hardware Requirements

- CPU-only (Intel i7-13700H tested)
- ~15 GB RAM
- Python 3.11+

## Success Criteria (Jira FS-34)

| Metric | Target |
|--------|--------|
| NID exact match | 100% |
| Name exact match (normalized) | 100% |
| p95 latency | ≤ 5s (CPU) |
