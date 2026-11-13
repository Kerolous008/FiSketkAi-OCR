# Phase 0: Project Discovery & Architecture Assessment Report
**Task**: Jira FS-34 of "Fi Sketak" (Egyptian National ID OCR Pipeline)  
**Date**: November 2026  
**Hardware Profile**: CPU Only (13th Gen Intel Core i7-13700H, 14 Cores / 20 Threads, 15.6 GB RAM)  
**Scope**: FRONT side only. All back-side images excluded from all processing, splits, and metrics.

---

## 1. Dataset Verification & Path Audit

### 1.1 Local Path Invariant Check
The dataset exists locally under `D:\Projects\OCR_Project\4_Datasets_&_Cards\` and was treated as strictly **read-only**:
- **Raw Archive**: `D:\Projects\OCR_Project\4_Datasets_&_Cards\raw_archive\`
  - Total files: **720** images
  - Resolution: 1080 x 1080 px
  - Formats: 400 `.png` files, 320 `.jpeg` files
  - Types:
    - Clean Front: 200 images (`ID0.png` through `ID199.png`)
    - Clean Back: 200 images (`IDB0.png` through `IDB199.png`)
    - Augmented: 320 images (`augmented_*.jpeg`) with rotation, perspective tilt, and greyscale conversions
- **Processed Rectified v2**: `D:\Projects\OCR_Project\4_Datasets_&_Cards\processed_cards\corrected_cards_v2\`
  - Total files: **720** images
  - Resolution: 1000 x 630 px (ISO/IEC 7810 ID-1 standard)
  - Format: `.jpg`
- **Processed Rectified (v1)**: `D:\Projects\OCR_Project\4_Datasets_&_Cards\processed_cards\corrected_cards\`
  - Total files: 720 images.
  - Analysis: Mean pixel difference of ~11.8 compared to `corrected_cards_v2`. The geometry/warp is identical, but `corrected_cards_v2` includes the final bilateral filter pass (`cv2.bilateralFilter(9, 75, 75)`).

### 1.2 Kaggle Metadata / Label File Search
A thorough recursive filesystem audit was performed across `D:\Projects\OCR_Project\` for labels, CSVs, JSONs, XMLs, and annotations.
- **Findings**:
  - `extracted_data.csv` (720 rows) and `extracted_data_new.csv` (729 rows): Old preliminary OCR outputs generated with full-card EasyOCR. Over 70% of rows contain `needs_review` and average field confidence is ~0.39. **They are NOT ground truth labels and will NEVER be used as training or evaluation targets.**
  - `sample_data.json` / `sample_data_2.json`: Demo mockups in `Back_Images_Script/`.
  - `محمول عصام عبدالعزيز قطب محمد_Id_content.csv`: A 1-row sample test output from a Jupyter notebook.
- **Conclusion**: **NO ground truth labels or metadata files from the original Kaggle download exist.** All ground truth must be verified via the human-verification tool in Phase 1.

---

## 2. Card Orientation & Front vs Back Scope Segregation

In accordance with the scope update (FRONT SIDE ONLY), all cards were categorized. Back cards do not contain the cardholder name or national ID format required for front KYC extraction and are fully excluded.

- **Total Images**: 720
- **FRONT Cards (In Scope)**: **363** images
  - 200 Clean Front (`ID*.png`)
  - 163 Augmented Front (`augmented_*.jpeg`)
- **BACK Cards (Excluded Out-of-Scope)**: **357** images
  - 200 Clean Back (`IDB*.png`)
  - 157 Augmented Back (`augmented_*.jpeg`)

### List of Excluded Back-Side Files (357 total)
<details>
<summary>Click to view full list of excluded back image filenames</summary>

```
IDB0.jpg
IDB1.jpg
IDB10.jpg
IDB100.jpg
IDB101.jpg
IDB102.jpg
IDB103.jpg
IDB104.jpg
IDB105.jpg
IDB106.jpg
IDB107.jpg
IDB108.jpg
IDB109.jpg
IDB11.jpg
IDB110.jpg
IDB111.jpg
IDB112.jpg
IDB113.jpg
IDB114.jpg
IDB115.jpg
IDB116.jpg
IDB117.jpg
IDB118.jpg
IDB119.jpg
IDB12.jpg
IDB120.jpg
IDB121.jpg
IDB122.jpg
IDB123.jpg
IDB124.jpg
IDB125.jpg
IDB126.jpg
IDB127.jpg
IDB128.jpg
IDB129.jpg
IDB13.jpg
IDB130.jpg
IDB131.jpg
IDB132.jpg
IDB133.jpg
IDB134.jpg
IDB135.jpg
IDB136.jpg
IDB137.jpg
IDB138.jpg
IDB139.jpg
IDB14.jpg
IDB140.jpg
IDB141.jpg
IDB142.jpg
IDB143.jpg
IDB144.jpg
IDB145.jpg
IDB146.jpg
IDB147.jpg
IDB148.jpg
IDB149.jpg
IDB15.jpg
IDB150.jpg
IDB151.jpg
IDB152.jpg
IDB153.jpg
IDB154.jpg
IDB155.jpg
IDB156.jpg
IDB157.jpg
IDB158.jpg
IDB159.jpg
IDB16.jpg
IDB160.jpg
IDB161.jpg
IDB162.jpg
IDB163.jpg
IDB164.jpg
IDB165.jpg
IDB166.jpg
IDB167.jpg
IDB168.jpg
IDB169.jpg
IDB17.jpg
IDB170.jpg
IDB171.jpg
IDB172.jpg
IDB173.jpg
IDB174.jpg
IDB175.jpg
IDB176.jpg
IDB177.jpg
IDB178.jpg
IDB179.jpg
IDB18.jpg
IDB180.jpg
IDB181.jpg
IDB182.jpg
IDB183.jpg
IDB184.jpg
IDB185.jpg
IDB186.jpg
IDB187.jpg
IDB188.jpg
IDB189.jpg
IDB19.jpg
IDB190.jpg
IDB191.jpg
IDB192.jpg
IDB193.jpg
IDB194.jpg
IDB195.jpg
IDB196.jpg
IDB197.jpg
IDB198.jpg
IDB199.jpg
IDB2.jpg
IDB20.jpg
IDB21.jpg
IDB22.jpg
IDB23.jpg
IDB24.jpg
IDB25.jpg
IDB26.jpg
IDB27.jpg
IDB28.jpg
IDB29.jpg
IDB3.jpg
IDB30.jpg
IDB31.jpg
IDB32.jpg
IDB33.jpg
IDB34.jpg
IDB35.jpg
IDB36.jpg
IDB37.jpg
IDB38.jpg
IDB39.jpg
IDB4.jpg
IDB40.jpg
IDB41.jpg
IDB42.jpg
IDB43.jpg
IDB44.jpg
IDB45.jpg
IDB46.jpg
IDB47.jpg
IDB48.jpg
IDB49.jpg
IDB5.jpg
IDB50.jpg
IDB51.jpg
IDB52.jpg
IDB53.jpg
IDB54.jpg
IDB55.jpg
IDB56.jpg
IDB57.jpg
IDB58.jpg
IDB59.jpg
IDB6.jpg
IDB60.jpg
IDB61.jpg
IDB62.jpg
IDB63.jpg
IDB64.jpg
IDB65.jpg
IDB66.jpg
IDB67.jpg
IDB68.jpg
IDB69.jpg
IDB7.jpg
IDB70.jpg
IDB71.jpg
IDB72.jpg
IDB73.jpg
IDB74.jpg
IDB75.jpg
IDB76.jpg
IDB77.jpg
IDB78.jpg
IDB79.jpg
IDB8.jpg
IDB80.jpg
IDB81.jpg
IDB82.jpg
IDB83.jpg
IDB84.jpg
IDB85.jpg
IDB86.jpg
IDB87.jpg
IDB88.jpg
IDB89.jpg
IDB9.jpg
IDB90.jpg
IDB91.jpg
IDB92.jpg
IDB93.jpg
IDB94.jpg
IDB95.jpg
IDB96.jpg
IDB97.jpg
IDB98.jpg
IDB99.jpg
augmented_200_3597145.jpg
augmented_201_6923226.jpg
augmented_202_8982402.jpg
augmented_203_9225026.jpg
augmented_204_4654134.jpg
augmented_205_9124554.jpg
augmented_206_4617066.jpg
augmented_207_4881578.jpg
augmented_208_9172191.jpg
augmented_209_2979599.jpg
augmented_210_6227237.jpg
augmented_211_9392674.jpg
augmented_212_8556787.jpg
augmented_213_5046440.jpg
augmented_214_3205107.jpg
augmented_215_8080495.jpg
augmented_216_6108312.jpg
augmented_217_6685491.jpg
augmented_218_6470562.jpg
augmented_220_1030409.jpg
augmented_221_7858822.jpg
augmented_222_8586923.jpg
augmented_223_2609195.jpg
augmented_224_9936694.jpg
augmented_225_7622030.jpg
augmented_226_9674740.jpg
augmented_227_7460060.jpg
augmented_229_5886717.jpg
augmented_230_3414470.jpg
augmented_231_3804521.jpg
augmented_232_9056506.jpg
augmented_233_6176715.jpg
augmented_234_349724.jpg
augmented_235_6943974.jpg
augmented_236_4752823.jpg
augmented_239_6507159.jpg
augmented_240_2176631.jpg
augmented_242_2410634.jpg
augmented_243_1101213.jpg
augmented_244_5528452.jpg
augmented_245_2345179.jpg
augmented_246_170552.jpg
augmented_247_180805.jpg
augmented_251_2608910.jpg
augmented_252_6638184.jpg
augmented_253_7440732.jpg
augmented_255_4585800.jpg
augmented_256_4637631.jpg
augmented_257_2912468.jpg
augmented_259_8808007.jpg
augmented_261_7430705.jpg
augmented_263_196774.jpg
augmented_264_4080928.jpg
augmented_266_1575673.jpg
augmented_267_3725512.jpg
augmented_268_5935321.jpg
augmented_270_8978359.jpg
augmented_271_3826438.jpg
augmented_272_8506348.jpg
augmented_273_4358810.jpg
augmented_274_2191859.jpg
augmented_276_845949.jpg
augmented_277_4974470.jpg
augmented_278_4644168.jpg
augmented_280_5655340.jpg
augmented_281_3474343.jpg
augmented_283_4178184.jpg
augmented_284_1919588.jpg
augmented_285_5486490.jpg
augmented_286_3735662.jpg
augmented_287_4052236.jpg
augmented_288_7990646.jpg
augmented_289_684137.jpg
augmented_290_3862959.jpg
augmented_291_8050086.jpg
augmented_292_4444811.jpg
augmented_293_4386654.jpg
augmented_295_626701.jpg
augmented_296_5729087.jpg
augmented_297_5004455.jpg
augmented_298_28483.jpg
augmented_299_9109313.jpg
augmented_300_8491698.jpg
augmented_301_7528442.jpg
augmented_307_9592146.jpg
augmented_308_2228484.jpg
augmented_310_5051451.jpg
augmented_311_9999725.jpg
augmented_312_1903911.jpg
augmented_314_2146392.jpg
augmented_315_8382625.jpg
augmented_316_359844.jpg
augmented_317_9159249.jpg
augmented_318_3582791.jpg
augmented_319_7351356.jpg
augmented_320_6461655.jpg
augmented_321_6035212.jpg
augmented_322_443475.jpg
augmented_323_6457636.jpg
augmented_324_5025307.jpg
augmented_325_6382582.jpg
augmented_328_5597362.jpg
augmented_329_2237903.jpg
augmented_330_6003293.jpg
augmented_331_3859793.jpg
augmented_332_6944798.jpg
augmented_333_1752596.jpg
augmented_334_6884430.jpg
augmented_335_9629347.jpg
augmented_336_7030686.jpg
augmented_337_7776553.jpg
augmented_340_5194897.jpg
augmented_341_6373695.jpg
augmented_342_6461673.jpg
augmented_343_9341154.jpg
augmented_344_2172467.jpg
augmented_345_5246138.jpg
augmented_346_2109773.jpg
augmented_349_5295540.jpg
augmented_352_2724890.jpg
augmented_353_6577634.jpg
augmented_354_2952508.jpg
augmented_355_2387324.jpg
augmented_356_7715021.jpg
augmented_357_8876967.jpg
augmented_360_6065822.jpg
augmented_361_9864209.jpg
augmented_362_8320449.jpg
augmented_363_5239697.jpg
augmented_366_2785526.jpg
augmented_367_8398298.jpg
augmented_368_2360412.jpg
augmented_369_7165097.jpg
augmented_370_5290937.jpg
augmented_372_7088517.jpg
augmented_373_1927331.jpg
augmented_374_231524.jpg
augmented_375_3218847.jpg
augmented_376_1550268.jpg
augmented_377_7431000.jpg
augmented_381_7280997.jpg
augmented_382_9482366.jpg
augmented_384_3425396.jpg
augmented_385_6919637.jpg
augmented_386_4066398.jpg
augmented_387_157443.jpg
augmented_388_5195874.jpg
augmented_389_269786.jpg
augmented_390_8842408.jpg
augmented_391_698602.jpg
augmented_392_2276895.jpg
augmented_393_7308125.jpg
augmented_394_5904785.jpg
augmented_396_4717371.jpg
augmented_397_7285910.jpg
augmented_398_2793463.jpg
augmented_399_3747287.jpg
```
</details>

---

## 3. Analysis of Prototype Scripts

### 3.1 `3_Preprocessing_&_Pipeline/rectify_dataset.py`
- **Methodology**: Classical OpenCV edge detection and contour analysis.
  1. Outer corner background sampling (12 border points) -> median `bg_val`.
  2. Background difference thresholding: `cv2.absdiff(gray, bg_val) > 6`.
  3. Morphological closure: rectangular kernel `(15, 15)`, 3 iterations.
  4. Contour extraction: filters for largest contour with area >= 8% of total area.
  5. Multi-epsilon polygon approximation: `cv2.approxPolyDP` with epsilons `[0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06, 0.08]`.
  6. Fallback: `cv2.minAreaRect(cnt)` if 4 convex corners are not found.
  7. Polar-angle sorting: `order_points_robust` starts from minimum (x+y) and guarantees clockwise order.
  8. Perspective warp: mapped to 1000 x 630. Checks aspect ratio; if vertical (`det_w < det_h`), warps to 630 x 1000 and rotates 90° clockwise.
  9. Orientation heuristic: Canny(50, 150) edge density comparison between top 180 rows and bottom 180 rows. Rotates 180° if `bot_edges > top_edges * 1.25`.
- **Failure Modes Observed**:
  - **180° Upside-Down Flip**: 82 augmented front images are flipped upside-down in `corrected_cards_v2`. The edge ratio heuristic fails on high-contrast backgrounds or darker greyscale cards.
  - **Trapezoidal Distortion**: Slight perspective skew when corner approxPolyDP catches a shadow edge.

### 3.2 `egyptian_id_pipeline.py`
- **Methodology**: 7-stage prototype combining OpenCV rectification, bilateral filtering, full-card EasyOCR (`['ar', 'en']`), regex matching, and DeepFace biometric verification.
- **Weaknesses**:
  - Performs unconstrained OCR over the entire card canvas instead of localized crops, leading to OCR noise, hallucinated Arabic words, and high CPU latency (> 3s).
  - Uses hardcoded keyword exclusion filters ("جمهورية", "مصر", etc.) to isolate names, which breaks when words are merged or distorted.
  - Merges name lines purely based on vertical threshold (< 30px) without field localization.

### 3.3 `3_Preprocessing_&_Pipeline/Card_Scripts/process_cards.py`
- Naive sequential OCR parser assuming fixed line order. Completely brittle on synthetic variations.

---

## 4. Deep Learning Model Benchmark & License Audit

All available candidate weights under `D:\Projects\OCR_Project\` were benchmarked on the host CPU (warm run):

| Model Name | File Path | Size | Task / Architecture | Classes | Inference Time (CPU) | License / Origin |
|---|---|---|---|---|---|---|
| `detect_id_card.pt` | `1_Models/detect_id_card.pt` | 6.0 MB | YOLOv8n (Detection) | 8 classes: `front-up`, `front-bottom`, `front-left`, `front-right`, `back-up`, `back-bottom`, `back-left`, `back-right` | ~0.15 s | AGPL-3.0 (Ultralytics weights) |
| `detect_odjects.pt` | `1_Models/detect_odjects.pt` | 6.0 MB | YOLOv8n (Detection) | 31 classes (`firstName`, `lastName`, `nid`, `dob`, `address`, `invalid_*`, etc.) | ~0.17 s | AGPL-3.0 |
| `detect_id.pt` | `1_Models/detect_id.pt` | 21.5 MB | YOLOv8s (Detection) | 10 classes (`0` through `9` Arabic-Indic digits) | ~0.14 s | AGPL-3.0 |
| `card_divider_model.pt` | `National_ID_Reader/.../` | 21.5 MB | YOLOv8s (Detection) | 6 classes: `firstName`, `name`, `idNo`, `city`, `gov`, `street` | ~0.15 s | MIT (National-ID-Reader GitHub) |
| `card_finder_seg.pt` | `National_ID_Reader/.../` | 22.8 MB | YOLOv8s-seg (Segmentation) | 1 class: `card-finder` | ~0.16 s | MIT (National-ID-Reader GitHub) |

**Assessment**:
- `detect_id_card.pt` is exceptionally reliable for detecting card orientation and immediately fixing the 82 upside-down rectification errors.
- `card_divider_model.pt` accurately detects bounding boxes for `firstName`, `name`, and `idNo` in ~0.15s on CPU.
- When compared to deterministic relative ROI bounding boxes (which take 0.00s latency), both approaches will be evaluated in Phase 2.

---

## 5. Host Runtime & Environment Specifications

- **Operating System**: Microsoft Windows 11 Pro (Build 26100)
- **Processor**: 13th Gen Intel(R) Core(TM) i7-13700H (14 physical cores, 20 logical threads)
- **RAM**: 15.6 GB Total, ~1.0–2.0 GB free (low available physical RAM; batch sizes must be small, single-image streaming)
- **Python Version**: 3.11.9
- **Core Libraries**:
  - `torch`: 2.14.1 (CPU build)
  - `torchvision`: 0.29.1
  - `ultralytics`: 8.4.171
  - `easyocr`: 1.7.2
  - `opencv-python`: 5.0.0.93
  - `numpy`: 2.5.3
  - `pandas`: 3.0.6
  - `scikit-image`: 0.26.0
  - `pillow`: 12.3.0
- **PaddleOCR**: Not installed (EasyOCR is installed and verified).

---

## 6. Field Geometry & Synthetic Card Layout Analysis

Analysis of 15 random front-side cards (`ID0`, `ID21`, `ID47`, `ID50`, `ID106`, `ID120`, `ID125`, `ID127`, `ID150`, `ID179`, `ID192`, `augmented_0_*`, `augmented_27_*`, `augmented_69_*`, `augmented_134_*`):

On the standard 1000 x 630 rectified canvas:
1. **Cardholder Portrait**: `x in [15, 280]`, `y in [30, 320]` (Left upper quadrant)
2. **Official Calligraphy Header**: `x in [350, 850]`, `y in [20, 130]`
3. **Cardholder Name (`ocr_extracted_name`)**:
   - `x in [500, 950]`, `y in [140, 270]`
   - **Structure**:
     - Line 1 (First Name): `y in [140, 200]`, `x in [800, 930]` (e.g., "مي", "حبيبة", "سليمان")
     - Line 2 (Father / Grandfather / Family Name): `y in [190, 260]`, `x in [500, 930]` (e.g., "منصور ماجد أسامة جلال")
     - Rule requirement: Join lines top-to-bottom with a single space (`"مي منصور ماجد أسامة جلال"`).
4. **Cardholder Address**: `x in [500, 950]`, `y in [270, 420]` (e.g., "شارع الجمهورية", "الشرقية")
5. **Date of Birth**: `x in [50, 350]`, `y in [450, 540]` (Arabic-Indic format: `YYYY/MM/DD`)
6. **National ID (`ocr_extracted_id_number`)**:
   - `x in [550, 950]`, `y in [470, 550]`
   - Printed in Arabic-Indic digits with spacing: `[Century][YY][MM][DD][Gov][Seq][Check]`
   - Example: `٢ ٦٥ ٠٢ ٢١ ٦٢٧٨٧٤١` -> Western digits: `26502216278741`
7. **Serial Number**: `x in [80, 350]`, `y in [560, 625]` (Laser printed Western alphanumeric: e.g., `AM3784462`)

---

## 7. Sign-off & Phase Gate

- **Phase 0 Status**: COMPLETED.
- **Proceeding to Phase 1**: Creation of `tools/label_review.py` human-in-the-loop verification workstation and dataset stratification for Dev / Test splits.
