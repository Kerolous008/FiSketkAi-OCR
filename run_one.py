"""
run_one.py — Run the full pipeline on a single card image.

Usage:
    python run_one.py <image_path> [--already-rectified]

Output:
    JSON printed to stdout.
"""

import argparse
import json
import sys
import time
import cv2

from idcard.rectify import rectify
from idcard.fields import extract_fields


def main():
    parser = argparse.ArgumentParser(description="Egyptian National ID OCR — single image")
    parser.add_argument("image_path", help="Path to the card image")
    parser.add_argument(
        "--already-rectified",
        action="store_true",
        help="Skip quad-detect/warp stages (image is already 1000×630)",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()

    # Load image
    bgr = cv2.imread(args.image_path)
    if bgr is None:
        print(json.dumps({"error": f"Cannot read image: {args.image_path}"}))
        sys.exit(1)

    # Rectify
    rect = rectify(bgr, already_rectified=args.already_rectified)
    if rect["failed"]:
        print(json.dumps({"error": rect["failure_reason"]}))
        sys.exit(1)

    img = rect["image"]

    # Extract fields
    fields = extract_fields(img)

    t_total = time.perf_counter() - t_start

    output = {
        "image": args.image_path,
        "ocr_extracted_name": fields["ocr_extracted_name"],
        "ocr_extracted_id_number": fields["ocr_extracted_id_number"],
        "birth_date": fields["birth_date"],
        "governorate": fields["governorate"],
        "gender": fields["gender"],
        "ocr_extracted_address": fields["ocr_extracted_address"],
        "id_valid": fields["id_valid"],
        "execution_time_seconds": round(t_total, 3),
        "_strategy": fields.get("strategy_used", "A"),
        "_timings": rect["timings"],
    }

    # Save cropped cardholder face photo if extracted
    photo_crop = fields.get("photo_crop")
    if photo_crop is not None and len(photo_crop) > 0:
        import os
        os.makedirs("results", exist_ok=True)
        face_path = "results/extracted_face.jpg"
        cv2.imwrite(face_path, photo_crop)
        output["face_photo_path"] = face_path

    # Ensure UTF-8 output for Arabic text in Windows terminal
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
