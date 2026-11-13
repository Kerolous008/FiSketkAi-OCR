"""
Pre-fill OCR Suggestions for Human Verification (Phase 1)
========================================================
Runs high-precision crop OCR to generate initial candidate guesses
for the 200 stratified front-side cards.
"""

import os
import sys
import json
import csv
import re
import cv2
import easyocr
import numpy as np

DATASET_RECT_DIR = r"D:\Projects\OCR_Project\4_Datasets_&_Cards\processed_cards\corrected_cards_v2"
SELECTED_JSON = r"data\selected_200_fronts.json"
OUTPUT_CSV = r"data\labels.csv"

# Conversion table for Arabic-Indic digits
AR_TO_EN = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

def main():
    with open(SELECTED_JSON, "r") as f:
        selected_files = json.load(f)

    # Initialize EasyOCR
    reader = easyocr.Reader(["ar", "en"], gpu=False)

    # Load orientation cache if available
    with open(r"D:\Projects\OCR_Project\work\yolo_card_type.json", "r") as f:
        card_types = json.load(f)

    results = []
    print(f"Generating OCR suggestions for {len(selected_files)} cards...")

    for i, fname in enumerate(selected_files):
        img_path = os.path.join(DATASET_RECT_DIR, fname)
        img = cv2.imread(img_path)
        if img is None:
            continue

        # Check orientation: if front-bottom, rotate 180
        info = card_types.get(fname, {})
        cls_name = info.get("class", "")
        if cls_name == "front-bottom":
            img = cv2.rotate(img, cv2.ROTATE_180)

        # 1. Crop Name: y: [135, 275], x: [480, 960]
        name_crop = img[135:275, 480:960]
        # 2. Crop ID: y: [465, 560], x: [550, 960]
        id_crop = img[465:560, 550:960]

        # Name OCR
        name_ocr = reader.readtext(name_crop)
        # Cluster into lines by y-coordinate
        lines = []
        name_tokens = []
        for box, text, conf in name_ocr:
            text = text.strip()
            # Must contain Arabic characters
            if re.search(r"[\u0600-\u06FF]", text) and not re.search(r"\d", text):
                y_center = (box[0][1] + box[2][1]) / 2.0
                x_center = (box[0][0] + box[1][0]) / 2.0
                name_tokens.append((y_center, x_center, text))

        if name_tokens:
            name_tokens.sort(key=lambda t: t[0])
            # Group into lines if delta y < 35
            line_groups = []
            for t in name_tokens:
                placed = False
                for group in line_groups:
                    if abs(group[0][0] - t[0]) < 35:
                        group.append(t)
                        placed = True
                        break
                if not placed:
                    line_groups.append([t])

            # For each line, sort RTL (descending x)
            ordered_words = []
            for group in line_groups:
                group_sorted = sorted(group, key=lambda t: t[1], reverse=True)
                ordered_words.extend([t[2] for t in group_sorted])
            suggested_name = " ".join(ordered_words).strip()
        else:
            suggested_name = ""

        # ID OCR (allowlist numbers and spaces)
        id_ocr = reader.readtext(id_crop, allowlist="0123456789٠١٢٣٤٥٦٧٨٩ ")
        # Sort tokens left-to-right on card
        id_tokens = sorted(id_ocr, key=lambda t: t[0][0][0])
        raw_digits = "".join([t[1].strip() for t in id_tokens])
        norm_digits = re.sub(r"\D", "", raw_digits.translate(AR_TO_EN))

        suggested_id = norm_digits
        # If digits are reversed (e.g. ends with 2/3 and length is 14)
        if len(norm_digits) == 14:
            if norm_digits[0] not in ("2", "3") and norm_digits[-1] in ("2", "3"):
                suggested_id = norm_digits[::-1]

        results.append({
            "image": fname,
            "name": suggested_name,
            "national_id": suggested_id,
            "verified_by_human": "false",
            "reviewer": ""
        })

        if (i + 1) % 25 == 0 or (i + 1) == len(selected_files):
            print(f"  Processed [{i + 1}/{len(selected_files)}]")

    # Save to data/labels.csv
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "name", "national_id", "verified_by_human", "reviewer"])
        writer.writeheader()
        writer.writerows(results)

    print(f"Successfully generated pre-filled labels template at {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
