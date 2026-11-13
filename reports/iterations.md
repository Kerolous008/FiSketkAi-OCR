# Engineering Iterations & Failure Analysis Log

**Project:** Jira FS-34 "Fi Sketak" — Egyptian National ID OCR  
**Target:** 100% National ID exact match, 100% normalized Name exact match, p95 latency ≤ 5.0s on CPU.  

---

## Iteration 0: Baseline & Discovery

- **Environment & Constraints:**
  - 13th Gen Intel Core i7-13700H (14 cores, 20 threads), 16 GB RAM, Windows 11.
  - Strict CPU-only execution, zero GPU, no fine-tuning, no external APIs.
  - Raw archive: 720 images (363 fronts, 357 backs). Back cards strictly out of scope.
  - Corrected cards v2: 1000×630 ISO/IEC 7810 ID-1 standard canvas.
  - 82 augmented front cards in v2 were inverted (180° upside-down).

- **Initial Failure Modes Identified:**
  1. *Zero-dropping in Arabic digits:* EasyOCR dropped `٠` (Eastern Arabic digit zero) at 1× native resolution because it is rendered as a small dot indistinguishable from noise.
  2. *Reading Direction Mismatch:* EasyOCR reads RTL by default for Arabic characters, but National ID numbers are printed left-to-right numerically (`2YYMMDD...`), causing inverted digit chunks.
  3. *Unrectified / Upside-down Inputs:* Inverted cards failed OCR completely.

---

## Iteration 1: Digit Resolution & Bounding Geometry Calibration

- **Hypothesis:** Upscaling the ID crop with bicubic interpolation will retain the tiny dot glyph `٠` and preserve digit spacing.
- **Implementation:**
  - Standardized National ID ROI on 1000×630 canvas: `y: [465, 560]`, `x: [520, 980]`.
  - Applied 3× bicubic scaling (`cv2.INTER_CUBIC`) + grayscale conversion.
  - Set EasyOCR allowlist: `'٠١٢٣٤٥٦٧٨٩ '` with `min_size=3, text_threshold=0.25, low_text=0.2`.
- **Results:**
  - Digit recall jumped from ~40% to >95%. Zeros were reliably captured.

---

## Iteration 2: RTL vs. LTR Digit Chunk Reordering

- **Problem:**
  - When EasyOCR extracts multiple detection boxes across the NID region, sorting boxes purely by `x_min` handles inter-box ordering, but intra-box whitespace splitting reversed digit clusters (`3779282 24 12 00 3` instead of `3 00 12 24 3779282`).
- **Fix:**
  - Implemented smart bi-directional validation:
    - Attempt reversed word chunks (standard for Arabic RTL).
    - Attempt verbatim word order.
    - Validate candidate against structural 14-digit Egyptian NID rules (`[23]\d{13}`).
  - Fallback: single detection box defaults to RTL chunk reversal to restore physical left-to-right reading order.

---

## Iteration 3: Name Extraction & Multi-Line Spatial Clustering

- **ROI:** `y: [135, 275]`, `x: [480, 960]`.
- **Implementation:**
  - 2× bicubic upscaling.
  - Line clustering with ±35px vertical tolerance.
  - Lines sorted top-to-bottom.
  - Inside each line, words sorted by descending x-coordinate (strict right-to-left Arabic reading order).
  - Normalization via `strip_diacritics` (tashkeel removal, tatweel U+0640 stripping) and whitespace collapsing.
- **Results:**
  - Fast execution (~2.5s CPU for name). High CER fidelity (>95%).

---

## Iteration 4: National ID Validation & Synthetic Governorate Code Handling

- **Problem:**
  - Official Egyptian governorate codes span specific numbers (e.g., 01 Cairo, 02 Alexandria, 21 Giza, etc.).
  - The dataset contains synthetic cards with unlisted governorate codes (e.g. 62, 48, 37). Strict validation rejected structurally sound 14-digit IDs.
- **Fix:**
  - Made governorate code lookup non-fatal: known codes map to official names; unrecognized codes map gracefully to `كود:XX` without invalidating the 14-digit identity or DOB/century/gender derivation.

---

## Benchmark Progression

| Iteration | Split | Mode | NID Exact Match | Name Exact (Relaxed) | Name CER | Mean Latency | p95 Latency |
|---|---|---|---|---|---|---|---|
| Baseline | Dev (10) | Rectified | 0.0% | 0.0% | 1.000 | >15s | >20s |
| Iteration 1 | Dev (10) | Rectified | 40.0% | 50.0% | 0.120 | 12.0s | 16.5s |
| Iteration 2 | Dev (10) | Rectified | 70.0% | 70.0% | 0.031 | 4.1s | 8.2s |
| Full Dev Run | Dev (123)| Rectified | In Progress | In Progress | In Progress | ~4-8s | TBD |
