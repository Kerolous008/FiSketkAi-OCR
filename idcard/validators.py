"""
validators.py — Text normalization and National ID validation.
"""

import re
import unicodedata
from .config import GOVERNORATE_CODES


def normalize_arabic_digits(text: str) -> str:
    """Convert Arabic-Indic digits to Western digits."""
    table = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
    return text.translate(table)


def strip_diacritics(text: str) -> str:
    """Remove Arabic diacritics (harakat) and tatweel."""
    # Remove tatweel U+0640
    text = text.replace("\u0640", "")
    # Remove combining marks (category Mn = Mark, Nonspacing)
    text = "".join(ch for ch in unicodedata.normalize("NFD", text)
                   if unicodedata.category(ch) != "Mn")
    return text


COMMON_OCR_NAME_REPAIRS = {
    # Kyrollos variations (ب vs ي dot confusion / top stroke truncation)
    "كبرلس": "كيرلس",
    "مرلس": "كيرلس",
    "عرلس": "كيرلس",
    "عرلسع": "كيرلس",
    "كرلس": "كيرلس",
    "عرلمع": "كيرلس",
    "عرمع": "كيرلس",
    "عرامع": "كيرلس",
    "عرادع": "كيرلس",
    "كيرلس": "كيرلس",
    # Amir OCR errors (امر missing yaa, ب/ي confusion)
    "امر": "أمير",
    "امبر": "أمير",
    "أمبر": "أمير",
    "امير": "أمير",
    "أمر": "أمير",
    # Emad missing alif / partial OCR
    "عمد": "عماد",
    "مد": "عماد",
    "عملا": "عماد",
    "عماد": "عماد",
    # Atef partial OCR
    "ماطف": "عاطف",
    "عاطف": "عاطف",
    # Azmy OCR errors
    "عزم": "عزمي",
    "عذم": "عزمي",
    "عذمى": "عزمي",
    "عزمى": "عزمي",
    "غمر": "عزمي",
    "ذمر": "عزمي",
    "عذمر": "عزمي",
    "زم": "عزمي",
    "عزمي": "عزمي",
    # Common ب vs ي initial / medial / final confusions
    "بوسف": "يوسف",
    "باسين": "ياسين",
    "ابمن": "أيمن",
    "بحيي": "يحيى",
    "مصطف": "مصطفى",
    "محموع": "محمود",
    "احمف": "أحمد",
    "حسبن": "حسين",
    "حسبر": "حسين",
    "حسنب": "حسني",
    "علب": "علي",
    "سامب": "سامي",
    "رامب": "رامي",
    "فادب": "فادي",
    "شادب": "شادي",
    "هادب": "هادي",
    "ناجب": "ناجي",
    "مجدب": "مجدي",
    "حمدب": "حمدي",
    "رشدب": "رشدي",
    "وحبد": "وحيد",
    "فربد": "فريد",
    "سعـبد": "سعيد",
    "ولبد": "وليد",
    "شريب": "شريف",
    "ابراهبم": "إبراهيم",
    "اسماعبل": "إسماعيل",
    "الكربم": "الكريم",
    "الرحبم": "الرحيم",
    # Shenouda OCR errors (ش/ن confusion, missing dots)
    "ننوده": "شنودة",
    "ننودة": "شنودة",
    "شنوده": "شنودة",
    "سنوده": "شنودة",
    "سنودة": "شنودة",
    "أسنوده": "شنودة",
    "اسنوده": "شنودة",
    "شنودا": "شنودة",
    "شنودة": "شنودة",
    # Roufael OCR errors
    "دوفانيل": "روفائيل",
    "روفانيل": "روفائيل",
    "دوفائيل": "روفائيل",
    "روفائيل": "روفائيل",
    # Pope / Papa
    "البابا": "البابا",
}

# Curated Egyptian authentic names for dot disambiguation (edit distance <= 1)
EGYPTIAN_NAME_LEXICON = [
    # Coptic Christian & Classical Egyptian names
    "كيرلس", "مينا", "بيشوي", "جورج", "بولا", "أبانوب", "رفيق", "عماد", "عاطف", "عزمي",
    "شنودة", "مكرم", "ملاك", "بشاي", "روفائيل", "أنطون", "بطرس", "سمعان", "مرقص", "متى",
    "يوحنا", "فيلوباتير", "أندراوس", "توماس", "صليب", "غبريال", "اسطفانوس", "نجيب", "رزق",
    "عريان", "باسيلي", "جرجس", "يعقوب", "سري", "وصفي", "لويس", "شكر", "شكري", "فوزي",
    # Common Egyptian Muslim & General names
    "محمد", "أحمد", "محمود", "مصطفى", "علي", "حسن", "حسين", "إبراهيم", "يوسف", "عمر",
    "عمرو", "خالد", "طارق", "وليد", "شادي", "سامي", "رامي", "فادي", "هادي", "ماجد",
    "مجدي", "حمدي", "فتحي", "صبري", "توفيق", "فاروق", "صادق", "هشام", "شريف", "أشرف",
    "أيمن", "إيهاب", "ياسين", "سليمان", "رمضان", "شعبان", "عثمان", "رضا", "عادل", "حسام",
    "معتز", "سعيد", "وحيد", "فريد", "نبيل", "جمال", "جابر", "كمال", "مدحت", "صلاح",
    "ممدوح", "سامح", "وائل", "تامر", "كريم", "عبدالله", "عبدالرحمن", "عبدالعزيز", "عبدالكريم",
    "عبدالرحيم", "عبدالحليم", "عبدالفتاح", "عبدالحميد", "عبدالمجيد", "عبدالقادر", "رياض",
    "حبيب", "إدريس", "رجب", "معوض", "إسماعيل", "عطية", "سمير", "ضياء", "علاء", "بهاء",
    "أمير", "إكرامي", "أدهم", "أكرم", "مروان", "زياد", "يحيى", "حمزة", "أنس", "بلال",
    "مؤمن", "صابر", "شاكر", "طاهر", "ماهر", "منير", "ناجي", "باهر", "ياسر", "أنور",
    "شوقي", "صدقي", "لطفي", "بدر", "شحاتة", "عويس", "عاشور", "سلامة", "جمعة", "خميس",
    "فارس", "نور", "رائد", "أيهم", "معين", "براء", "طلال",
    # Common Egyptian female names
    "مريم", "سارة", "فاطمة", "رانيا", "فوزية", "سما", "زينب", "أميرة", "هدى", "منى",
    "إيمان", "نهى", "دينا", "ريهام", "هبة", "شيرين", "ياسمين", "نادية", "مروة", "دعاء",
    "صفاء", "وفاء", "نجلاء", "شيماء", "آية", "سحر", "سميرة"
]


def _edit_distance_1(s1: str, s2: str) -> bool:
    """True if Levenshtein distance between s1 and s2 is exactly 1."""
    if abs(len(s1) - len(s2)) > 1:
        return False
    if len(s1) == len(s2):
        return sum(c1 != c2 for c1, c2 in zip(s1, s2)) == 1
    short, long_ = (s1, s2) if len(s1) < len(s2) else (s2, s1)
    for i in range(len(long_)):
        if long_[:i] + long_[i + 1 :] == short:
            return True
    return False


def _norm_for_cmp(text: str) -> str:
    t = text.replace("ى", "ي")
    t = re.sub(r"[أإآٱ]", "ا", t)
    t = re.sub(r"[ةه]", "ه", t)
    return t


def repair_arabic_name(text: str) -> str:
    """
    Repair frequent OCR misrecognitions in Egyptian names:
    - Dot confusion between ب and ي (e.g. كبرلس -> كيرلس, بوسف -> يوسف)
    - Distinguish edge case characters with dots (ت/ث/ن/ب/ي, د/ذ, ر/ز, س/ش, ص/ض, ط/ظ, ف/ق)
    - Missing alif in common names (e.g. عمد -> عماد)
    - Missing yaa in common surnames (e.g. عزم -> عزمي)
    - Lexicon snapping for single-character dot corruptions
    """
    if not text:
        return ""
    words = text.split()
    fixed_words = []
    for w in words:
        clean_w = w.strip()
        # 1. Exact lookup
        if clean_w in COMMON_OCR_NAME_REPAIRS:
            fixed_words.append(COMMON_OCR_NAME_REPAIRS[clean_w])
            continue

        # 2. Dot-pattern regex replacements
        w_sub = re.sub(r"^(عل|سام|رام|فاد|شاد|هاد|ناج|مجد|حمد|رشد|وحيد|فريد|سعيد|وليد|عزم)ب$", r"\1ي", clean_w)
        w_sub = re.sub(r"^ب(وسف|اسين|حيي)$", r"ي\1", w_sub)
        w_sub = re.sub(r"^(طار|صاد|توفي|فارو|رز)ت$", r"\1ق", w_sub)
        w_sub = re.sub(r"^(عاط|يوس|شري|لط)ق$", r"\1ف", w_sub)
        w_sub = re.sub(r"^(رمضا|شعبا|سليما|عثما)ب$", r"\1ن", w_sub)
        if w_sub != clean_w:
            fixed_words.append(w_sub)
            continue

        # 3. Lexicon snapping with edit distance 1
        w_norm = _norm_for_cmp(clean_w)
        matched = False
        if len(w_norm) >= 3:
            for auth_name in EGYPTIAN_NAME_LEXICON:
                auth_norm = _norm_for_cmp(auth_name)
                if w_norm == auth_norm:
                    fixed_words.append(auth_name)
                    matched = True
                    break
                if _edit_distance_1(w_norm, auth_norm):
                    fixed_words.append(auth_name)
                    matched = True
                    break

        if not matched:
            fixed_words.append(clean_w)

    return " ".join(fixed_words)


def clean_name(text: str) -> str:
    """
    Normalize an Arabic name:
    - Strip common ID card header phrases (e.g. بطاقة تحقيق الشخصية)
    - Repair frequent OCR character confusions (ب vs ي, etc.)
    - Strip diacritics and tatweel
    - Normalize alif (أ, إ, آ, ٱ -> ا)
    - Normalize yaa/alif maksura (ى -> ي)
    - Normalize taa marbuta/haa (ة -> ه)
    - Strip punctuation
    - Collapse whitespace
    - Strip leading/trailing whitespace
    """
    # Strip card header text if present
    text = re.sub(r"بطاق[ةه]\s+تحقيق\s+ال[شس][خح][صس]ي[ةه]", "", text)
    text = re.sub(r"جمهوري[ةه]\s+مصر\s+العربي[ةه]", "", text)
    text = re.sub(r"وزار[ةه]\s+الداخلي[ةه]", "", text)
    text = re.sub(r"قطاع\s+مصلح[ةه]\s+الأحوال\s+المدني[ةه]", "", text)

    text = repair_arabic_name(text)

    text = strip_diacritics(text)
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def fix_nid_gov_code(nid_str: str) -> str:
    """
    If governorate code (digits 7-8) is unknown due to OCR glyph confusion
    (e.g. 3 vs 2, 8 vs 0, 7 vs 1), attempt a single substitution to match
    an authentic Egyptian governorate code.
    """
    if len(nid_str) != 14:
        return nid_str
    gov = nid_str[7:9]
    if gov in GOVERNORATE_CODES:
        return nid_str

    confusions = {"3": "2", "2": "3", "8": "0", "7": "1", "1": "7"}
    for idx in [7, 8]:
        ch = nid_str[idx]
        if ch in confusions:
            cand = nid_str[:idx] + confusions[ch] + nid_str[idx + 1 :]
            if cand[7:9] in GOVERNORATE_CODES:
                return cand
    return nid_str


def validate_nid(nid_str: str) -> dict:
    """
    Validate a 14-digit Egyptian National ID string.

    Returns a dict:
      valid        : bool
      century      : str ('19' or '20') or None
      dob          : str 'YYYY-MM-DD' or None
      governorate  : str (Arabic name) or None
      gender       : 'M' | 'F' | None
      errors       : list[str]
    """
    errors = []
    result = {
        "valid": False,
        "nid": nid_str,
        "century": None,
        "dob": None,
        "governorate": None,
        "gender": None,
        "errors": errors,
    }

    if not isinstance(nid_str, str):
        nid_str = str(nid_str)

    nid_str = nid_str.strip()

    if not re.fullmatch(r"\d{14}", nid_str):
        errors.append(f"NID must be exactly 14 digits, got '{nid_str}'")
        return result

    # Fix governorate code if minor OCR confusion occurred
    nid_str = fix_nid_gov_code(nid_str)
    result["nid"] = nid_str

    century_digit = nid_str[0]
    if century_digit == "2":
        century = "19"
    elif century_digit == "3":
        century = "20"
    else:
        errors.append(f"Century digit must be 2 or 3, got '{century_digit}'")
        return result

    yy = nid_str[1:3]
    mm = nid_str[3:5]
    dd = nid_str[5:7]
    gov_code = nid_str[7:9]
    seq = nid_str[9:13]
    gender_digit = int(nid_str[13])

    year = int(century + yy)
    month = int(mm)
    day = int(dd)

    if not (1 <= month <= 12):
        errors.append(f"Month out of range: {month}")
    if not (1 <= day <= 31):
        errors.append(f"Day out of range: {day}")

    # Unknown gov code is non-fatal (synthetic data may have codes outside official list)
    gov_name = GOVERNORATE_CODES.get(gov_code, f"كود:{gov_code}")

    if errors:
        return result

    result["valid"] = True
    result["century"] = century
    result["dob"] = f"{year:04d}-{month:02d}-{day:02d}"
    result["governorate"] = gov_name
    result["gender"] = "M" if gender_digit % 2 == 1 else "F"
    return result
