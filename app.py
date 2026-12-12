"""
app.py — Egyptian National ID OCR Live Web Application (Streamlit)
Supports:
  1. Live Camera capture via st.camera_input
  2. Local File Upload
  3. Pre-loaded Dataset Samples
"""

import time
import os
import json
import cv2
import numpy as np
import streamlit as st
from PIL import Image

# Pipeline imports
from idcard.rectify import rectify, _get_orientation_model
from idcard.fields import extract_fields, _get_objects_model
from idcard.ocr import _get_digit_model, _get_reader


@st.cache_resource(show_spinner="⏳ جاري تحميل الموديلات لأول مرة...")
def preload_models():
    _get_orientation_model()
    _get_objects_model()
    _get_digit_model()
    _get_reader()
    return True


preload_models()

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Egyptian National ID OCR — قارئ البطاقة القومية",
    page_icon="🪪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom RTL & Modern Arabic Styling
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&display=swap');
    
    html, body, [class*="css"], div, span, p, h1, h2, h3, h4, label {
        font-family: 'Cairo', sans-serif !important;
        direction: rtl;
        text-align: right;
    }
    .metric-card {
        background: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 12px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }
    .card-title {
        font-size: 14px;
        color: #6c757d;
        margin-bottom: 4px;
        font-weight: 600;
    }
    .card-value {
        font-size: 20px;
        color: #212529;
        font-weight: 700;
    }
    .badge-valid {
        background-color: #d4edda;
        color: #155724;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    .badge-invalid {
        background-color: #f8d7da;
        color: #721c24;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Header ───────────────────────────────────────────────────────────────────
st.title("🪪 منظومة التعرف وقراءة بطاقة الرقم القومي المصري")
st.markdown("استخراج فوري للرقم القومي، الاسم، تاريخ الميلاد، المحافظة، والنوع محلياً بالكامل (CPU Only).")
st.divider()

# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ خيارات الإدخال")
input_mode = st.sidebar.radio(
    "اختر طريقة الإدخال:",
    ["📷 كاميرا حية (Webcam)", "📁 رفع صورة من الجهاز", "🧪 بطاقات تجريبية جاهزة"],
)

st.sidebar.markdown("---")
include_address = st.sidebar.checkbox("📍 استخراج العنوان", value=True)
st.sidebar.markdown(
    """
    **المواصفات:**
    - ⚡ المعالجة: محلية بالكامل (Local CPU)
    - 🔒 الخصوصية: لا يتم رفع أي بيانات للإنترنت
    - 🎯 الدقة: استخراج 14 رقم وتصحيح الترتيب (RTL) تلقائياً
    """
)

# ── Image Acquisition ────────────────────────────────────────────────────────
img_bgr = None
source_name = ""

if input_mode == "📷 كاميرا حية (Webcam)":
    st.subheader("📷 الكاميرا الحية")
    st.info("وجّه وجه البطاقة (الوجه الأمامي) نحو الكاميرا بحيث تكون واضحة ومفرودة ثم اضغط على زر الالتقاط:")
    cam_file = st.camera_input("التقط صورة للبطاقة")
    if cam_file is not None:
        pil_img = Image.open(cam_file)
        img_rgb = np.array(pil_img)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        source_name = "Live Camera Capture"

elif input_mode == "📁 رفع صورة من الجهاز":
    st.subheader("📁 رفع صورة بطاقة")
    uploaded_file = st.file_uploader("اختر صورة البطاقة (JPG, PNG, JPEG):", type=["jpg", "png", "jpeg"])
    if uploaded_file is not None:
        pil_img = Image.open(uploaded_file)
        img_rgb = np.array(pil_img)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        source_name = uploaded_file.name

elif input_mode == "🧪 بطاقات تجريبية جاهزة":
    st.subheader("🧪 عينات جاهزة من مجموعة الاختبار")
    sample_dir = r"D:\Projects\OCR_Project\4_Datasets_&_Cards\processed_cards\corrected_cards_v2"
    if os.path.exists(sample_dir):
        sample_files = [f for f in os.listdir(sample_dir) if f.startswith("ID") and f.endswith(".jpg")][:15]
        selected_sample = st.selectbox("اختر عينة بطاقة:", sample_files)
        if selected_sample:
            sample_path = os.path.join(sample_dir, selected_sample)
            img_bgr = cv2.imread(sample_path)
            source_name = selected_sample
    else:
        st.warning("مجلد العينات غير متوفر.")

# ── Processing & Results ─────────────────────────────────────────────────────
if img_bgr is not None:
    with st.spinner("⏳ جاري كشف البطاقة واقتصاصها واستخراج النصوص والوجه..."):
        t_start = time.perf_counter()
        
        # Check if image is already 1000x630
        h, w = img_bgr.shape[:2]
        already_rectified = (w == 1000 and h == 630)
        
        # 1. Rectification (YOLO card detection + perspective warp + orientation)
        rect = rectify(img_bgr, already_rectified=already_rectified)
        rect_img = rect["image"]
        
        # 2. Extract Fields using 720-card YOLO division + multi-stage preprocessing
        fields = extract_fields(rect_img, include_address=include_address)
        t_total = time.perf_counter() - t_start

    col_img, col_results = st.columns([1, 1.2])

    with col_img:
        st.markdown("### 🖼️ الصورة الملتقطة")
        img_disp_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        st.image(img_disp_rgb, use_container_width=True, caption=f"المصدر: {source_name}")

        # Display Cropped Face Photo
        photo_crop = fields.get("photo_crop")
        if photo_crop is not None and len(photo_crop) > 0:
            st.markdown("---")
            st.markdown("### 👤 صورة صاحب البطاقة (للمطابقة البيومترية)")
            photo_disp = cv2.cvtColor(photo_crop, cv2.COLOR_BGR2RGB)
            st.image(photo_disp, width=220, caption="صورة الوجه المقتصة تلقائياً من البطاقة")
            
            # Save for facial verification comparison
            os.makedirs("results", exist_ok=True)
            face_path = "results/extracted_face.jpg"
            cv2.imwrite(face_path, photo_crop)
            
            # Download button for cropped face
            _, face_encoded = cv2.imencode(".jpg", photo_crop)
            st.download_button(
                label="📥 تحميل صورة الوجه",
                data=face_encoded.tobytes(),
                file_name="cardholder_face.jpg",
                mime="image/jpeg",
            )

    with col_results:
        st.markdown("### 🔍 نتائج الاستخراج والتحقق")

        # Display Rectified Preview directly in the results column
        st.markdown("#### 🪪 البطاقة بعد الاقتصاص والضبط (1000×630)")
        st.image(cv2.cvtColor(rect_img, cv2.COLOR_BGR2RGB), use_container_width=True)

        # Status Badge
        is_valid = fields.get("id_valid", False)
        if is_valid:
            st.markdown('<div class="badge-valid">✅ بطاقة صالحة ومطابقة لقواعد السجل المدني</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="badge-invalid">⚠️ لم يتم تأكيد صحة الرقم بالكامل</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # KYC Metrics Cards
        nid = fields.get("ocr_extracted_id_number", "—")
        name = fields.get("ocr_extracted_name", "—")
        dob = fields.get("birth_date", "—")
        gov = fields.get("governorate", "—")
        gender_raw = fields.get("gender", "—")
        gender_ar = "ذكر" if gender_raw == "M" else ("أنثى" if gender_raw == "F" else "—")
        address = fields.get("ocr_extracted_address", "—")

        # Row 1
        r1_c1, r1_c2 = st.columns(2)
        with r1_c1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="card-title">🆔 الرقم القومي (14 رقم)</div>
                    <div class="card-value" style="letter-spacing: 2px; direction: ltr; text-align: right;">{nid}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r1_c2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="card-title">👤 الاسم الكامل</div>
                    <div class="card-value">{name}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Row 2
        r2_c1, r2_c2, r2_c3 = st.columns(3)
        with r2_c1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="card-title">📅 تاريخ الميلاد</div>
                    <div class="card-value" style="direction: ltr; text-align: right;">{dob}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r2_c2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="card-title">🏛️ المحافظة</div>
                    <div class="card-value">{gov}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r2_c3:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="card-title">⚧️ النوع</div>
                    <div class="card-value">{gender_ar}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Row 3
        if address and address != "—":
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="card-title">📍 العنوان المستخرج</div>
                    <div class="card-value" style="font-size: 16px;">{address}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Performance summary
        st.caption(f"⏱️ زمن المعالجة الإجمالي: {t_total:.2f} ثانية | الاستراتيجية: {fields.get('strategy_used', 'A')}")

        # JSON Download Button
        res_json = {
            "source": source_name,
            "ocr_extracted_name": name,
            "ocr_extracted_id_number": nid,
            "birth_date": dob,
            "governorate": gov,
            "gender": gender_raw,
            "ocr_extracted_address": address,
            "id_valid": is_valid,
            "execution_time_seconds": round(t_total, 3),
        }
        st.download_button(
            label="📥 تحميل النتائج بصيغة JSON",
            data=json.dumps(res_json, ensure_ascii=False, indent=2),
            file_name=f"id_extracted_{int(time.time())}.json",
            mime="application/json",
        )
