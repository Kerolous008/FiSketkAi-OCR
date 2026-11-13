"""
Update Labels with High-Precision 3x Upscaled OCR
=================================================
Fixes zero dot detection by upscaling 3x (Cubic) and preserves
strict Left-to-Right token ordering for 14-digit National IDs.
"""

import os
import sys
import json
import csv
import cv2
import easyocr

DATASET_RECT_DIR = r"D:\Projects\OCR_Project\4_Datasets_&_Cards\processed_cards\corrected_cards_v2"
SELECTED_JSON = r"data\selected_200_fronts.json"
CARD_TYPES_JSON = r"D:\Projects\OCR_Project\work\yolo_card_type.json"
OUTPUT_CSV = r"data\labels.csv"

AR_TO_EN = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

def main():
    with open(SELECTED_JSON, "r") as f:
        selected_files = json.load(f)

    with open(CARD_TYPES_JSON, "r") as f:
        card_types = json.load(f)

    # Load existing labels if human already verified some
    existing = {}
    if os.path.exists(OUTPUT_CSV):
        with open(OUTPUT_CSV, "r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                existing[r["image"]] = r

    reader = easyocr.Reader(["ar", "en"], gpu=False)

    updated_rows = []
    print(f"Re-extracting high-precision IDs for {len(selected_files)} cards...")

    for i, fname in enumerate(selected_files):
        row = existing.get(fname, {"image": fname, "name": "", "national_id": "", "verified_by_human": "false", "reviewer": ""})

        # If already verified by human, keep the human-verified value!
        if row.get("verified_by_human", "false").lower() == "true":
            updated_rows.append(row)
            continue

        img_path = os.path.join(DATASET_RECT_DIR, fname)
        img = cv2.imread(img_path)
        if img is None:
            updated_rows.append(row)
            continue

        if card_types.get(fname, {}).get("class") == "front-bottom":
            img = cv2.rotate(img, cv2.ROTATE_180)

        # 1. High-precision ID crop: y: [465, 560], x: [520, 980]
        id_crop = img[465:560, 520:980]
        h, w = id_crop.shape[:2]
        up = cv2.resize(id_crop, (w * 3, h * 3), interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)

        res = reader.readtext(gray, allowlist="٠١٢٣٤٥٦٧٨٩ ", min_size=3, text_threshold=0.25, low_text=0.2)

        sorted_boxes = sorted(res, key=lambda r: r[0][0][0])
        ordered_chunks = []
        for box in sorted_boxes:
            words = box[1].strip().split()
            # Invert RTL within box to LTR
            ordered_chunks.extend(words[::-1])

        clean_id = "".join(ordered_chunks).translate(AR_TO_EN)
        row["national_id"] = clean_id

        # 2. Name check: if name is missing, extract it
        if not row.get("name"):
            name_crop = img[135:275, 480:960]
            name_res = reader.readtext(name_crop)
            tokens = []
            for box, text, conf in name_res:
                t = text.strip()
                if any("\u0600" <= c <= "\u06FF" for c in t) and not any(c.isdigit() for c in t):
                    y_c = (box[0][1] + box[2][1]) / 2.0
                    x_c = (box[0][0] + box[1][0]) / 2.0
                    tokens.append((y_c, x_c, t))
            if tokens:
                tokens.sort(key=lambda x: x[0])
                lines = []
                for t in tokens:
                    placed = False
                    for l in lines:
                        if abs(l[0][0] - t[0]) < 35:
                            l.append(t)
                            placed = True
                            break
                    if not placed:
                        lines.append([t])
                ordered = []
                for l in lines:
                    l_sorted = sorted(l, key=lambda x: x[1], reverse=True)
                    ordered.extend([x[2] for x in l_sorted])
                row["name"] = " ".join(ordered).strip()

        updated_rows.append(row)

        if (i + 1) % 25 == 0 or (i + 1) == len(selected_files):
            print(f"  Processed [{i + 1}/{len(selected_files)}]")

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "name", "national_id", "verified_by_human", "reviewer"])
        writer.writeheader()
        writer.writerows(updated_rows)

    print(f"Successfully updated {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
