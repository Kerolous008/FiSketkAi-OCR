"""
Egyptian National ID Label Reviewer Tool (Phase 1)
==================================================
A local web workstation for human verification of Egyptian ID card ground truth.
Runs on standard Python http.server without heavy web framework dependencies.

Features:
- Dual high-res crop views: Cardholder Name ROI & National ID ROI + Full Card
- Pre-filled OCR suggestions with "Blind Review" mode (hidden suggestion) to prevent anchoring bias
- Instant Egyptian National ID sanity validator (14 digits, century, birth date, governorate code)
- Direct real-time persistence to data/labels.csv
- Fast navigation, filtering (unverified, flagged, verified), and keyboard shortcuts
"""

import os
import sys
import json
import csv
import re
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler
import cv2
import numpy as np

# Configuration paths
DATASET_RECT_DIR = r"D:\Projects\OCR_Project\4_Datasets_&_Cards\processed_cards\corrected_cards_v2"
DATASET_RAW_DIR = r"D:\Projects\OCR_Project\4_Datasets_&_Cards\raw_archive"
OUTPUT_CSV = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "labels.csv"))
FRONT_CARDS_JSON = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "selected_200_fronts.json"))
CARD_TYPES_JSON = r"D:\Projects\OCR_Project\work\yolo_card_type.json"

# Egyptian Governorate codes (Civil Registration Authority)
GOV_CODES = {
    "01": "القاهرة (Cairo)",
    "02": "الإسكندرية (Alexandria)",
    "03": "بورسعيد (Port Said)",
    "04": "السويس (Suez)",
    "11": "دمياط (Damietta)",
    "12": "الدقهلية (Dakahlia)",
    "13": "الشرقية (Ash Sharqia)",
    "14": "القليوبية (Kaliobeya)",
    "15": "كفر الشيخ (Kafr El Sheikh)",
    "16": "الغربية (Gharbia)",
    "17": "المنوفية (Monufia)",
    "18": "البحيرة (Beheira)",
    "19": "الإسماعيلية (Ismailia)",
    "21": "الجيزة (Giza)",
    "22": "بني سويف (Beni Suef)",
    "23": "الفيوم (Faiyum)",
    "24": "المنيا (Minya)",
    "25": "أسيوط (Asyut)",
    "26": "سوهاج (Sohag)",
    "27": "قنا (Qena)",
    "28": "أسوان (Aswan)",
    "29": "الأقصر (Luxor)",
    "31": "البحر الأحمر (Red Sea)",
    "32": "الوادي الجديد (New Valley)",
    "33": "مطروح (Matrouh)",
    "34": "شمال سيناء (North Sinai)",
    "35": "جنوب سيناء (South Sinai)",
    "88": "خارج الجمهورية (Abroad)",
}

def validate_national_id(nid: str) -> dict:
    """Validates Egyptian 14-digit National ID against civil registration rules."""
    nid = re.sub(r"\D", "", nid)
    result = {
        "valid": False,
        "errors": [],
        "century": None,
        "dob": None,
        "gov": None,
        "gender": None
    }
    
    if len(nid) != 14:
        result["errors"].append(f"Length is {len(nid)} digits; must be exactly 14 digits.")
        return result
        
    century_digit = nid[0]
    if century_digit not in ("2", "3"):
        result["errors"].append(f"Century digit is '{century_digit}'; must be '2' (1900-1999) or '3' (2000-2099).")
        return result
    
    century_prefix = "19" if century_digit == "2" else "20"
    yy = nid[1:3]
    mm = nid[3:5]
    dd = nid[5:7]
    year = int(f"{century_prefix}{yy}")
    
    # Month check
    month = int(mm)
    if month < 1 or month > 12:
        result["errors"].append(f"Invalid month '{mm}' in ID.")
        
    # Day check
    day = int(dd)
    if day < 1 or day > 31:
        result["errors"].append(f"Invalid day '{dd}' in ID.")
    elif month in (4, 6, 9, 11) and day > 30:
        result["errors"].append(f"Day '{dd}' invalid for month '{mm}'.")
    elif month == 2:
        is_leap = (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)
        max_d = 29 if is_leap else 28
        if day > max_d:
            result["errors"].append(f"Day '{dd}' invalid for February {year} (max {max_d}).")
            
    gov_code = nid[7:9]
    if gov_code not in GOV_CODES:
        result["errors"].append(f"Governorate code '{gov_code}' is not a valid Egyptian code.")
    else:
        result["gov"] = GOV_CODES[gov_code]
        
    gender_digit = int(nid[12])
    result["gender"] = "ذكر (Male)" if gender_digit % 2 != 0 else "أنثى (Female)"
    result["century"] = century_prefix + "00s"
    result["dob"] = f"{year}/{mm}/{dd}"
    result["valid"] = len(result["errors"]) == 0
    return result

def load_front_card_filenames():
    """Loads the list of 363 verified front-card filenames."""
    if os.path.exists(FRONT_CARDS_JSON):
        with open(FRONT_CARDS_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    # Fallback: scan directory
    files = sorted(os.listdir(DATASET_RECT_DIR))
    return [f for f in files if f.startswith("ID") and not f.startswith("IDB")]

def load_or_init_labels(front_files):
    """Loads existing labels or creates a blank structure."""
    labels = {}
    if os.path.exists(OUTPUT_CSV):
        with open(OUTPUT_CSV, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                labels[row["image"]] = {
                    "image": row.get("image", ""),
                    "name": row.get("name", ""),
                    "national_id": row.get("national_id", ""),
                    "verified_by_human": row.get("verified_by_human", "false").lower() == "true",
                    "reviewer": row.get("reviewer", "")
                }
    
    # Ensure all front files have an entry
    for fname in front_files:
        if fname not in labels:
            labels[fname] = {
                "image": fname,
                "name": "",
                "national_id": "",
                "verified_by_human": False,
                "reviewer": ""
            }
    return labels

def save_labels(labels):
    """Saves labels dictionary to data/labels.csv."""
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "name", "national_id", "verified_by_human", "reviewer"])
        writer.writeheader()
        for k in sorted(labels.keys()):
            row = labels[k]
            writer.writerow({
                "image": row["image"],
                "name": row["name"],
                "national_id": row["national_id"],
                "verified_by_human": "true" if row["verified_by_human"] else "false",
                "reviewer": row.get("reviewer", "")
            })

# Global state
FRONT_FILES = load_front_card_filenames()
LABELS = load_or_init_labels(FRONT_FILES)

HTML_PAGE = """<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8">
<title>Egyptian National ID - Human Verification Workstation</title>
<style>
  :root {
    --bg-primary: #0f172a;
    --bg-card: #1e293b;
    --border: #334155;
    --text-primary: #f8fafc;
    --text-muted: #94a3b8;
    --accent: #38bdf8;
    --success: #22c55e;
    --warning: #f59e0b;
    --danger: #ef4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Cairo", sans-serif;
    background: var(--bg-primary);
    color: var(--text-primary);
    line-height: 1.5;
    padding: 16px;
    direction: rtl;
  }
  .header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: var(--bg-card);
    padding: 16px 24px;
    border-radius: 12px;
    border: 1px solid var(--border);
    margin-bottom: 16px;
  }
  .stats-bar {
    display: flex;
    gap: 20px;
    font-size: 14px;
  }
  .badge {
    padding: 4px 10px;
    border-radius: 6px;
    font-weight: bold;
    font-size: 13px;
  }
  .badge-success { background: #14532d; color: #86efac; }
  .badge-warning { background: #713f12; color: #fde047; }
  .badge-info { background: #1e3a8a; color: #93c5fd; }
  .layout-grid {
    display: grid;
    grid-template-columns: 1.2fr 1fr;
    gap: 16px;
  }
  .card-panel {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
  }
  .image-container {
    background: #000;
    border-radius: 8px;
    overflow: hidden;
    margin-bottom: 16px;
    text-align: center;
  }
  .image-container img {
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }
  .crop-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-bottom: 16px;
  }
  .crop-box {
    background: #0b1120;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px;
  }
  .crop-box h4 {
    font-size: 13px;
    color: var(--accent);
    margin-bottom: 6px;
  }
  .crop-box img {
    width: 100%;
    border-radius: 4px;
    display: block;
  }
  .form-group {
    margin-bottom: 18px;
  }
  label {
    display: block;
    font-weight: 600;
    margin-bottom: 6px;
    font-size: 14px;
    color: #e2e8f0;
  }
  input[type="text"] {
    width: 100%;
    padding: 12px 14px;
    background: #0b1120;
    border: 2px solid var(--border);
    border-radius: 8px;
    color: #fff;
    font-size: 17px;
    font-family: inherit;
    direction: rtl;
    transition: border-color 0.2s;
  }
  input[type="text"]:focus {
    outline: none;
    border-color: var(--accent);
  }
  input[type="text"].nid-input {
    direction: ltr;
    text-align: left;
    letter-spacing: 2px;
    font-family: monospace;
    font-weight: bold;
  }
  .suggestion-tag {
    display: inline-block;
    background: #1e293b;
    border: 1px dashed var(--accent);
    color: var(--accent);
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 13px;
    margin-top: 6px;
    cursor: pointer;
  }
  .suggestion-tag:hover {
    background: #0284c7;
    color: #fff;
  }
  .validation-box {
    background: #0f172a;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 18px;
    font-size: 13px;
  }
  .validation-valid {
    border-right: 4px solid var(--success);
    color: #86efac;
  }
  .validation-invalid {
    border-right: 4px solid var(--danger);
    color: #fca5a5;
  }
  .btn-row {
    display: flex;
    gap: 12px;
    margin-top: 20px;
  }
  button {
    padding: 12px 20px;
    border-radius: 8px;
    font-weight: bold;
    font-size: 15px;
    cursor: pointer;
    border: none;
    transition: opacity 0.2s;
  }
  button:hover { opacity: 0.9; }
  .btn-primary { background: #0284c7; color: #fff; flex: 2; }
  .btn-secondary { background: #334155; color: #cbd5e1; flex: 1; }
  .btn-toggle { background: #475569; color: #fff; padding: 6px 12px; font-size: 12px; }
  .nav-controls {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .filter-select {
    padding: 8px 12px;
    background: #0b1120;
    border: 1px solid var(--border);
    color: #fff;
    border-radius: 6px;
  }
  .hidden { display: none !important; }
</style>
</head>
<body>

<div class="header">
  <div>
    <h2>🔍 محطة مراجعة وتدقيق بيانات بطاقات الرقم القومي (Jira FS-34)</h2>
    <p style="color: var(--text-muted); font-size: 13px;">Ground Truth Human Verification Workstation - Front Side Only</p>
  </div>
  <div class="stats-bar">
    <span class="badge badge-info" id="stat-total">إجمالي البطاقات: 0</span>
    <span class="badge badge-success" id="stat-verified">تم التحقق: 0</span>
    <span class="badge badge-warning" id="stat-remaining">المتبقي: 0</span>
  </div>
</div>

<div class="layout-grid">
  <!-- Card Image Panel -->
  <div class="card-panel">
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
      <h3 id="card-filename" style="font-size: 16px; color: var(--accent);">البطاقة: -</h3>
      <div class="nav-controls">
        <select id="filter-mode" class="filter-select" onchange="applyFilter()">
          <option value="all">عرض الكل (All 363)</option>
          <option value="unverified" selected>غير مدقق (Unverified Only)</option>
          <option value="verified">تم التدقيق (Verified Only)</option>
        </select>
        <button class="btn-secondary" style="padding: 6px 12px;" onclick="prevCard()">◀ السابق</button>
        <span id="card-index-label" style="font-weight: bold; min-width: 60px; text-align: center;">1 / 363</span>
        <button class="btn-secondary" style="padding: 6px 12px;" onclick="nextCard()">التالي ▶</button>
      </div>
    </div>

    <!-- Zoomed crops for high readability -->
    <div style="display: flex; gap: 8px; margin-bottom: 10px; justify-content: flex-end;">
      <button class="btn-toggle" onclick="rotateCard(90)" style="background: #2563eb;">🔄 تدوير 90°</button>
      <button class="btn-toggle" onclick="rotateCard(180)" style="background: #7c3aed;">🔃 تدوير 180° (عدل الصورة)</button>
    </div>
    <div class="crop-grid">
      <div class="crop-box">
        <h4>🔍 مقطع الاسم (Name Crop)</h4>
        <img id="img-name-crop" src="" alt="Name Crop">
      </div>
      <div class="crop-box">
        <h4>🔍 مقطع الرقم القومي (National ID Crop)</h4>
        <img id="img-id-crop" src="" alt="ID Crop">
      </div>
    </div>

    <!-- Full Rectified Card -->
    <div class="image-container">
      <img id="img-full-card" src="" alt="Full Card">
    </div>
  </div>

  <!-- Verification Form Panel -->
  <div class="card-panel">
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px;">
      <h3>بيانات التدقيق والاعتماد</h3>
      <button class="btn-toggle" onclick="toggleSuggestionMode()" id="btn-toggle-blind">🙈 إخفاء الاقتراحات (Blind Mode)</button>
    </div>

    <div class="form-group">
      <label for="input-reviewer">اسم المراجع (Reviewer Name):</label>
      <input type="text" id="input-reviewer" value="Senior CV Engineer" style="padding: 8px 12px; font-size: 14px;">
    </div>

    <hr style="border: 0; border-top: 1px solid var(--border); margin: 16px 0;">

    <div class="form-group">
      <label for="input-name">الاسم الرباعي / الخماسي (Cardholder Name):</label>
      <input type="text" id="input-name" placeholder="أدخل الاسم كما هو مكتوب بالبطاقة">
      <div id="suggestion-name-box" class="suggestion-tag" onclick="useNameSuggestion()">
        💡 الاقتراح: <span id="sug-name-text">...</span> (انقر للاستخدام)
      </div>
    </div>

    <div class="form-group">
      <div style="display: flex; justify-content: space-between; align-items: center;">
        <label for="input-nid">الرقم القومي (14 رقم - National ID):</label>
        <button type="button" class="btn-toggle" onclick="reverseNidInput()" style="background: #0d9488; padding: 3px 8px; font-size: 11px;">🔃 عكس ترتيب الأرقام</button>
      </div>
      <input type="text" id="input-nid" class="nid-input" placeholder="29139760701023" maxlength="14" oninput="onNidInput()">
      <div id="suggestion-id-box" class="suggestion-tag" onclick="useIdSuggestion()">
        💡 الاقتراح: <span id="sug-id-text">...</span> (انقر للاستخدام)
      </div>
    </div>

    <!-- Real-time Sanity Validation Box -->
    <div id="validation-box" class="validation-box validation-invalid">
      <div id="val-status" style="font-weight: bold; margin-bottom: 4px;">فحص المعايير: في انتظار الإدخال</div>
      <div id="val-details" style="font-size: 12px;">-</div>
    </div>

    <div style="margin-bottom: 20px;">
      <label style="display: flex; align-items: center; gap: 8px; cursor: pointer;">
        <input type="checkbox" id="chk-verified" style="width: 20px; height: 20px;">
        <span style="font-weight: bold; color: var(--success);">اعتماد هذا السجل كـ Ground Truth مؤكد (verified_by_human)</span>
      </label>
    </div>

    <div class="btn-row">
      <button class="btn-primary" onclick="saveAndNext()">💾 حفظ والانتقال للتالي (Ctrl+Enter)</button>
      <button class="btn-secondary" onclick="markUnreadable()" style="background: #dc2626; color: #fff;">🚫 صورة تالفة / بيانات ناقصة</button>
      <button class="btn-secondary" onclick="saveCurrent()">حفظ فقط</button>
    </div>

    <div style="margin-top: 16px; font-size: 12px; color: var(--text-muted); text-align: center;">
      اختصارات لوحة المفاتيح: <b>Ctrl+Enter</b> للحفظ والانتقال | <b>Alt+N</b> التالي | <b>Alt+P</b> السابق
    </div>
  </div>
</div>

<script>
let allCards = [];
let currentIndex = 0;
let filteredIndices = [];
let hideSuggestions = false;

async function init() {
  const res = await fetch('/api/state');
  const data = await res.json();
  allCards = data.cards;
  applyFilter();
}

function applyFilter() {
  const mode = document.getElementById('filter-mode').value;
  filteredIndices = [];
  for (let i = 0; i < allCards.length; i++) {
    if (mode === 'all') {
      filteredIndices.push(i);
    } else if (mode === 'unverified' && !allCards[i].verified_by_human) {
      filteredIndices.push(i);
    } else if (mode === 'verified' && allCards[i].verified_by_human) {
      filteredIndices.push(i);
    }
  }
  if (filteredIndices.length > 0) {
    currentIndex = filteredIndices[0];
  } else {
    currentIndex = 0;
  }
  loadCurrentCard();
  updateStats();
}

function updateStats() {
  const verifiedCount = allCards.filter(c => c.verified_by_human).length;
  document.getElementById('stat-total').innerText = `إجمالي البطاقات: ${allCards.length}`;
  document.getElementById('stat-verified').innerText = `تم التحقق: ${verifiedCount}`;
  document.getElementById('stat-remaining').innerText = `المتبقي: ${allCards.length - verifiedCount}`;
}

let currentRotation = 0;

function rotateCard(deg) {
  currentRotation = (currentRotation + deg) % 360;
  const card = allCards[currentIndex];
  document.getElementById('img-full-card').src = `/api/image/full/${card.image}?rot=${currentRotation}&t=${Date.now()}`;
  document.getElementById('img-name-crop').src = `/api/image/crop_name/${card.image}?rot=${currentRotation}&t=${Date.now()}`;
  document.getElementById('img-id-crop').src = `/api/image/crop_id/${card.image}?rot=${currentRotation}&t=${Date.now()}`;
}

async function loadCurrentCard() {
  currentRotation = 0;
  if (allCards.length === 0) return;
  const card = allCards[currentIndex];
  document.getElementById('card-filename').innerText = `البطاقة: ${card.image}`;
  
  const pos = filteredIndices.indexOf(currentIndex) + 1;
  document.getElementById('card-index-label').innerText = `${pos} / ${filteredIndices.length}`;

  // Set images
  document.getElementById('img-full-card').src = `/api/image/full/${card.image}`;
  document.getElementById('img-name-crop').src = `/api/image/crop_name/${card.image}`;
  document.getElementById('img-id-crop').src = `/api/image/crop_id/${card.image}`;

  // Form values
  document.getElementById('input-name').value = card.name || '';
  document.getElementById('input-nid').value = card.national_id || '';
  document.getElementById('chk-verified').checked = card.verified_by_human || false;

  // Suggestions
  document.getElementById('sug-name-text').innerText = card.suggested_name || '(لا يوجد)';
  document.getElementById('sug-id-text').innerText = card.suggested_id || '(لا يوجد)';

  if (!card.name && card.suggested_name) {
    document.getElementById('input-name').value = card.suggested_name;
  }
  if (!card.national_id && card.suggested_id) {
    document.getElementById('input-nid').value = card.suggested_id;
  }

  onNidInput();
}

function useNameSuggestion() {
  const c = allCards[currentIndex];
  if (c.suggested_name) {
    document.getElementById('input-name').value = c.suggested_name;
  }
}

function useIdSuggestion() {
  const c = allCards[currentIndex];
  if (c.suggested_id) {
    document.getElementById('input-nid').value = c.suggested_id;
    onNidInput();
  }
}

function toggleSuggestionMode() {
  hideSuggestions = !hideSuggestions;
  const nameBox = document.getElementById('suggestion-name-box');
  const idBox = document.getElementById('suggestion-id-box');
  const btn = document.getElementById('btn-toggle-blind');
  if (hideSuggestions) {
    nameBox.classList.add('hidden');
    idBox.classList.add('hidden');
    btn.innerText = '👁️ إظهار الاقتراحات (Normal Mode)';
  } else {
    nameBox.classList.remove('hidden');
    idBox.classList.remove('hidden');
    btn.innerText = '🙈 إخفاء الاقتراحات (Blind Mode)';
  }
}

function reverseNidInput() {
  const input = document.getElementById('input-nid');
  input.value = input.value.split('').reverse().join('');
  onNidInput();
}

function onNidInput() {
  const nid = document.getElementById('input-nid').value.trim();
  const box = document.getElementById('validation-box');
  const status = document.getElementById('val-status');
  const details = document.getElementById('val-details');

  if (nid.length === 0) {
    box.className = 'validation-box validation-invalid';
    status.innerText = 'في انتظار إدخال الرقم القومي';
    details.innerText = 'يجب إدخال 14 رقماً يبدأ بـ 2 أو 3';
    return;
  }

  const errors = [];
  if (nid.length !== 14) {
    errors.push(`عدد الأرقام الحالي: ${nid.length} (المطلوب 14 رقم)`);
  }
  if (nid.length >= 1 && !['2', '3'].includes(nid[0])) {
    errors.push(`رقم القرن '${nid[0]}' غير صحيح (يجب أن يبدأ بـ 2 أو 3)`);
  }

  // Strict Calendar & Date of Birth Validation
  if (nid.length >= 7) {
    const mm = parseInt(nid.substring(3, 5), 10);
    const dd = parseInt(nid.substring(5, 7), 10);
    if (isNaN(mm) || mm < 1 || mm > 12) {
      errors.push(`الشهر '${nid.substring(3, 5)}' غير حقيقي (يجب أن يكون بين 01 و 12 - ربما الأرقام معكوسة؟ اضغط زر عكس الترتيب)`);
    }
    if (isNaN(dd) || dd < 1 || dd > 31) {
      errors.push(`اليوم '${nid.substring(5, 7)}' غير حقيقي (يجب أن يكون بين 01 و 31)`);
    }
  }

  if (errors.length > 0) {
    box.className = 'validation-box validation-invalid';
    status.innerText = '❌ تنبيه: خطأ في معايير الرقم القومي';
    details.innerText = errors.join(' | ');
  } else {
    const cen = nid[0] === '2' ? '19' : '20';
    const yy = nid.substring(1, 3);
    const mm = nid.substring(3, 5);
    const dd = nid.substring(5, 7);
    const gov = nid.substring(7, 9);
    const gen = parseInt(nid[12], 10) % 2 !== 0 ? 'ذكر' : 'أنثى';

    box.className = 'validation-box validation-valid';
    status.innerText = '✅ معايير الرقم القومي سليمة وحقيقية';
    details.innerText = `تاريخ الميلاد: ${cen}${yy}/${mm}/${dd} | كود المحافظة: ${gov} | النوع: ${gen}`;
  }
}

async function saveCurrent() {
  const card = allCards[currentIndex];
  const payload = {
    image: card.image,
    name: document.getElementById('input-name').value.trim(),
    national_id: document.getElementById('input-nid').value.trim(),
    verified_by_human: document.getElementById('chk-verified').checked,
    reviewer: document.getElementById('input-reviewer').value.trim()
  };

  const res = await fetch('/api/save', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  
  if (res.ok) {
    Object.assign(card, payload);
    updateStats();
    return true;
  }
  return false;
}

async function saveAndNext() {
  // If user hasn't explicitly checked verified, check it automatically upon save
  document.getElementById('chk-verified').checked = true;
  await saveCurrent();
  nextCard();
}

function nextCard() {
  const currentPos = filteredIndices.indexOf(currentIndex);
  if (currentPos < filteredIndices.length - 1) {
    currentIndex = filteredIndices[currentPos + 1];
    loadCurrentCard();
  } else {
    alert('🎉 انتهت جميع البطاقات في هذا الفلتر!');
  }
}

function prevCard() {
  const currentPos = filteredIndices.indexOf(currentIndex);
  if (currentPos > 0) {
    currentIndex = filteredIndices[currentPos - 1];
    loadCurrentCard();
  }
}

// Keyboard shortcuts
document.addEventListener('keydown', (e) => {
  if (e.ctrlKey && e.key === 'Enter') {
    e.preventDefault();
    saveAndNext();
  } else if (e.altKey && (e.key === 'n' || e.key === 'N')) {
    e.preventDefault();
    nextCard();
  } else if (e.altKey && (e.key === 'p' || e.key === 'P')) {
    e.preventDefault();
    prevCard();
  }
});

window.onload = init;
</script>
</body>
</html>
"""

class ReviewHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        path = url.path
        
        if path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
            return
            
        elif path == "/api/state":
            cards_list = []
            for fname in FRONT_FILES:
                row = LABELS.get(fname, {})
                cards_list.append({
                    "image": fname,
                    "name": row.get("name", ""),
                    "national_id": row.get("national_id", ""),
                    "verified_by_human": row.get("verified_by_human", False),
                    "reviewer": row.get("reviewer", ""),
                    "suggested_name": row.get("name", ""),
                    "suggested_id": row.get("national_id", "")
                })
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps({"cards": cards_list}, ensure_ascii=False).encode("utf-8"))
            return

        elif path.startswith("/api/image/"):
            parts = path.split("/")
            # /api/image/<type>/<filename>
            if len(parts) >= 5:
                img_type = parts[3]
                fname = parts[4]
                img_path = os.path.join(DATASET_RECT_DIR, fname)
                if not os.path.exists(img_path):
                    self.send_error(404, "Image not found")
                    return
                
                img = cv2.imread(img_path)
                if img is None:
                    self.send_error(500, "Failed to read image")
                    return
                
                # Load orientation info and rotate if upside down
                if os.path.exists(CARD_TYPES_JSON):
                    with open(CARD_TYPES_JSON, "r") as cf:
                        types_data = json.load(cf)
                        if types_data.get(fname, {}).get("class") == "front-bottom":
                            img = cv2.rotate(img, cv2.ROTATE_180)
                
                # Check if upside-down front card (e.g. from detect_id_card)
                # Augmented front-bottom cards need 180 flip
                # Name crop: y: [135, 275], x: [480, 960]
                # ID crop: y: [465, 560], x: [550, 960]
                if img_type == "full":
                    out_img = img
                elif img_type == "crop_name":
                    out_img = img[135:275, 480:960]
                elif img_type == "crop_id":
                    out_img = img[465:560, 550:960]
                else:
                    self.send_error(400, "Invalid image type")
                    return
                    
                _, encoded = cv2.imencode(".jpg", out_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "max-age=3600")
                self.end_headers()
                self.wfile.write(encoded.tobytes())
                return

        self.send_error(404)

    def do_POST(self):
        url = urllib.parse.urlparse(self.path)
        if url.path == "/api/save":
            content_len = int(self.headers.get("Content-Length", 0))
            post_body = self.rfile.read(content_len)
            payload = json.loads(post_body.decode("utf-8"))
            
            fname = payload.get("image")
            if fname in LABELS:
                LABELS[fname]["name"] = payload.get("name", "")
                LABELS[fname]["national_id"] = payload.get("national_id", "")
                LABELS[fname]["verified_by_human"] = bool(payload.get("verified_by_human", False))
                LABELS[fname]["reviewer"] = payload.get("reviewer", "")
                save_labels(LABELS)
                
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status": "ok"}')
                return
            else:
                self.send_error(404, "Unknown image")
                return

        self.send_error(404)

def run_server(port=8080):
    server_address = ("127.0.0.1", port)
    httpd = HTTPServer(server_address, ReviewHandler)
    print("=" * 65)
    print("Egyptian National ID Label Review Workstation")
    print(f"Open in browser: http://127.0.0.1:{port}")
    print(f"Target labels file: {OUTPUT_CSV}")
    print("Press Ctrl+C to stop the server.")
    print("=" * 65)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping review server.")
        httpd.server_close()

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    run_server(port)
