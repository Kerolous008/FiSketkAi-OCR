"""
evaluate.py — Batch evaluation on DEV or TEST split.

Usage:
    python evaluate.py --split dev  --mode rectified
    python evaluate.py --split test --mode rectified

Output:
    results/report.json
    results/report.csv
    results/failures/   (up to 20 worst NID crops)

Flags:
    --split  dev | test
    --mode   raw | rectified   (rectified = already 1000×630, skip warp)
    --limit  N                 (optional: process only first N rows)
"""

import argparse
import json
import os
import sys
import time
import unicodedata
import hashlib
import csv

import cv2
import numpy as np
import pandas as pd

# ── ensure UTF-8 output ──────────────────────────────────────────────────────
sys.stdout.reconfigure(encoding="utf-8")

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(WORK_DIR, "results")
FAILURES_DIR = os.path.join(RESULTS_DIR, "failures")
os.makedirs(FAILURES_DIR, exist_ok=True)

RECTIFIED_DIR = r"D:\Projects\OCR_Project\4_Datasets_&_Cards\processed_cards\corrected_cards_v2"
RAW_DIR = r"D:\Projects\OCR_Project\4_Datasets_&_Cards\raw_archive"


# ── text normalisation (mirrors validators.py) ───────────────────────────────

def _strip_diacritics(text: str) -> str:
    text = text.replace("\u0640", "")
    return "".join(ch for ch in unicodedata.normalize("NFD", text)
                   if unicodedata.category(ch) != "Mn")


from idcard.validators import clean_name as _clean_name


def _cer(ref: str, hyp: str) -> float:
    """Character Error Rate (Levenshtein / len(ref))."""
    if not ref:
        return 0.0 if not hyp else 1.0
    import difflib
    s = difflib.SequenceMatcher(None, ref, hyp)
    edit_dist = len(ref) + len(hyp) - 2 * sum(t.size for t in s.get_matching_blocks())
    return edit_dist / max(len(ref), 1)


def _find_image(stem: str, mode: str):
    """
    Locate the image file for a given stem.
    stem may already include an extension (e.g. 'ID103.jpg') or not.
    """
    # Strip known extensions to get bare stem
    base = stem
    for ext in [".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"]:
        if base.endswith(ext):
            base = base[: -len(ext)]
            break

    search_dir = RECTIFIED_DIR if mode == "rectified" else RAW_DIR
    for ext in [".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"]:
        p = os.path.join(search_dir, base + ext)
        if os.path.exists(p):
            return p
        # Also try original stem with extension as-is
        p2 = os.path.join(search_dir, stem)
        if os.path.exists(p2):
            return p2
    return None


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--mode", choices=["raw", "rectified"], default="rectified")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    split_file = os.path.join(WORK_DIR, "data", f"{args.split}_labels.csv")
    if not os.path.exists(split_file):
        print(f"[ERROR] Split file not found: {split_file}")
        sys.exit(1)

    df = pd.read_csv(split_file)

    # Safety check: all rows must be verified
    if "verified_by_human" in df.columns:
        unverified = (~df["verified_by_human"].astype(bool)).sum()
        if unverified > 0:
            print(f"[WARN] {unverified} rows not verified — results may be unreliable")

    # Exclude rows with missing labels
    excluded = df[df.get("excluded", pd.Series([False] * len(df))).astype(bool)] if "excluded" in df.columns else pd.DataFrame()
    df_eval = df[~df.get("excluded", pd.Series([False] * len(df))).astype(bool)]

    if args.limit:
        df_eval = df_eval.head(args.limit)

    print(f"[INFO] Evaluating {len(df_eval)} rows from '{args.split}' split, mode='{args.mode}'")

    # Lazy import pipeline
    from idcard.rectify import rectify
    from idcard.fields import extract_fields
    from idcard.validators import clean_name

    rows = []
    nid_exact = 0
    name_exact_strict = 0
    name_exact_relaxed = 0
    name_cer_sum = 0.0
    latencies = []
    failures = []
    pred_valid_nid_count = 0

    for idx, row in df_eval.iterrows():
        stem = str(row["image"])
        label_nid = str(row.get("national_id", "")).strip()
        label_name = str(row.get("name", "")).strip()

        img_path = _find_image(stem, args.mode)
        if img_path is None:
            print(f"  [SKIP] Image not found: {stem}")
            rows.append({
                "image": stem, "label_nid": label_nid, "label_name": label_name,
                "pred_nid": "", "pred_name": "", "nid_ok": False, "name_ok": False,
                "cer": 1.0, "latency": 0.0, "error": "image_not_found"
            })
            continue

        bgr = cv2.imread(img_path)
        if bgr is None:
            rows.append({
                "image": stem, "label_nid": label_nid, "label_name": label_name,
                "pred_nid": "", "pred_name": "", "nid_ok": False, "name_ok": False,
                "cer": 1.0, "latency": 0.0, "error": "cv2_read_failed"
            })
            continue

        t0 = time.perf_counter()
        rect = rectify(bgr, already_rectified=(args.mode == "rectified"))
        fields = extract_fields(rect["image"])
        latency = time.perf_counter() - t0

        pred_nid = fields["ocr_extracted_id_number"]
        pred_name = fields["ocr_extracted_name"]

        nid_ok = (pred_nid == label_nid) and bool(label_nid)
        name_strict_ok = (pred_name == label_name) and bool(label_name)
        name_relaxed_ok = (clean_name(pred_name) == clean_name(label_name)) and bool(label_name)
        cer = _cer(clean_name(label_name), clean_name(pred_name)) if label_name else 0.0

        if nid_ok:
            nid_exact += 1
        if name_strict_ok:
            name_exact_strict += 1
        if name_relaxed_ok:
            name_exact_relaxed += 1
        name_cer_sum += cer
        latencies.append(latency)

        if fields["id_valid"]:
            pred_valid_nid_count += 1

        if not nid_ok:
            failures.append((stem, bgr, rect["image"], label_nid, pred_nid, latency))

        rows.append({
            "image": stem,
            "label_nid": label_nid,
            "label_name": label_name,
            "pred_nid": pred_nid,
            "pred_name": pred_name,
            "nid_ok": nid_ok,
            "name_ok_relaxed": name_relaxed_ok,
            "cer": round(cer, 4),
            "latency": round(latency, 3),
            "id_valid": fields["id_valid"],
            "strategy": fields.get("strategy_used", "A"),
            "error": "",
        })

        status = "✓" if nid_ok else "✗"
        print(f"  [{status}] {stem}: pred={pred_nid!r}  label={label_nid!r}  t={latency:.2f}s")

    n = len(rows)
    n_lat = len(latencies)
    latencies_sorted = sorted(latencies)
    p95_latency = latencies_sorted[int(0.95 * n_lat)] if latencies_sorted else 0.0
    mean_latency = sum(latencies) / n_lat if latencies else 0.0

    metrics = {
        "split": args.split,
        "mode": args.mode,
        "n_total": n,
        "n_excluded": len(excluded),
        "nid_exact_match_pct": round(100 * nid_exact / n, 2) if n else 0,
        "pred_valid_nid_pct": round(100 * pred_valid_nid_count / n, 2) if n else 0,
        "name_exact_match_strict_pct": round(100 * name_exact_strict / n, 2) if n else 0,
        "name_exact_match_relaxed_pct": round(100 * name_exact_relaxed / n, 2) if n else 0,
        "mean_name_cer": round(name_cer_sum / n, 4) if n else 0,
        "mean_latency_s": round(mean_latency, 3),
        "p95_latency_s": round(p95_latency, 3),
    }

    print("\n=== METRICS ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # Save results
    report_json = os.path.join(RESULTS_DIR, f"report_{args.split}_{args.mode}.json")
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "rows": rows}, f, ensure_ascii=False, indent=2)

    report_csv = os.path.join(RESULTS_DIR, f"report_{args.split}_{args.mode}.csv")
    if rows:
        keys = list(rows[0].keys())
        with open(report_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)

    # Save worst failure crops (up to 20)
    failures.sort(key=lambda x: x[5], reverse=True)  # sort by latency desc (or could sort by error type)
    for i, (stem, raw_bgr, rect_img, lbl, pred, lat) in enumerate(failures[:20]):
        roi = rect_img[465:560, 520:980]
        out_path = os.path.join(FAILURES_DIR, f"fail_{args.split}_{i:02d}_{stem}.jpg")
        cv2.imwrite(out_path, roi)

    print(f"\n[INFO] Report saved to {report_json}")
    print(f"[INFO] CSV saved to {report_csv}")
    print(f"[INFO] {min(len(failures), 20)} failure crops saved to {FAILURES_DIR}")


if __name__ == "__main__":
    main()
