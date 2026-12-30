# SignBridge — Baseline DTW Similarity Evaluation Report

> **Prototype baseline only.** This experiment evaluates raw, untrained Dynamic Time Warping (DTW) similarity on MediaPipe hand landmarks across 69 sentences with 2 recordings each. It is **not** a production-ready ISL recognition system.

## 1. Evaluation Setup
- **Dataset:** 69 sentence classes that have 2 distinct recordings (138 videos total) from `recognition/output/normalized/`.
- **Excluded 1-take classes (9):** `2, 4, 8, 25, 43, 53, 64, 74, 79`.
- **Two-way evaluation (138 queries per configuration):**
  - **Direction A:** Take 1 as reference (69 classes), Take 2 as query (69 queries).
  - **Direction B:** Take 2 as reference (69 classes), Take 1 as query (69 queries).
- **No self-comparison:** Every query is compared strictly against the opposite take across all 69 classes (`4,761` unique pairs computed once per configuration).
- **Skipped / invalid comparisons:** **0**.
- **Runtime:** **8.94 s** on CPU using pure NumPy and Python standard libraries (`TEMPORAL_STRIDE = 4`, sampling 25 FPS → 6.25 FPS / ~45 frames per video).

## 2. Feature Dimensions, Weighting & Distance Calculation
| Configuration | Features Used | Dims / Hand | Frame Cost Calculation |
| --- | --- | --- | --- |
| **Hand Shape** | `normalized_landmarks` (wrist-centered, palm-scaled) | 63 (`21 × 3`) | RMS Euclidean distance per active hand slot |
| **Hand Movement** | `wrist_relative_to_mid` (3) + `wrist_velocity` (3) | 6 | `0.5 × pos_RMS + 0.5 × vel_RMS` (falls back to `pos_RMS` when velocity is `NaN`) |
| **Combined** | Shape + Movement | 69 | `0.5 × shape_cost + 0.5 × movement_cost` |

- **DTW method:** Unconstrained standard dynamic programming (`min(diag, top, left)`) normalized by the optimal warping path length so longer videos are not penalized purely for length.
- **Missing-hand (`NaN`) handling:** Missing coordinates are **never** replaced with zeros. For each hand slot:
  - Present in both frames → exact RMS distance.
  - Present in only one frame → explicit `MISSING_HAND_PENALTY = 1.0`.
  - Absent in both frames → slot ignored (if both frames have 0 hands, frame cost = `0.0`).
- **Handedness / duplicate-label handling:** In the 138 two-take videos, **883 frames** (across 126 videos) had MediaPipe assign the same side label to both hands. Because unmirrored camera frames show `slot0.x > slot1.x` in **92.0%** of two-hand frames (`14,152 / 15,387`), duplicate-label frames were re-ordered in memory by raw wrist `x` (larger `x` → slot `0`, smaller `x` → slot `1`). **314** frames were swapped in memory. Saved NPZ files were not modified.

## 3. Results (Random Chance on 69 Classes: Top-1 = 1.45%, Top-5 = 7.25%)
| Feature Configuration | Direction A (T1 → T2) Top-1 / Top-5 | Direction B (T2 → T1) Top-1 / Top-5 | **Overall (138 q) Top-1** | **Overall (138 q) Top-5** |
| --- | --- | --- | --- | --- |
| **Hand Shape** | 0/69 (`0.00%`) / 7/69 (`10.14%`) | 1/69 (`1.45%`) / 8/69 (`11.59%`) | **1/138 (`0.72%`)** | **15/138 (`10.87%`)** |
| **Hand Movement** | 2/69 (`2.90%`) / 7/69 (`10.14%`) | 4/69 (`5.80%`) / 9/69 (`13.04%`) | **6/138 (`4.35%`)** | **16/138 (`11.59%`)** |
| **Combined (Shape + Movement)** | 6/69 (`8.70%`) / 24/69 (`34.78%`) | 9/69 (`13.04%`) / 29/69 (`42.03%`) | **15/138 (`10.87%`)** | **53/138 (`38.41%`)** |

**Classes matched Top-1 in both directions (Combined):**
- `srNo 23`: *christmas is a month of celebration*
- `srNo 24`: *this is not a leap year*
- `srNo 33`: *it is cold in pune*
- `srNo 71`: *birds fly in sky*

*(Full per-class predictions and all three 69×69 confusion matrices are saved in `results.json`, `per_class_results.csv`, and `confusion_matrix_*.csv`.)*

## 4. Key Error Analysis & Limitations
1. **Large Take 1 vs. Take 2 hand-detection gap:** Take 1 averages **70.3%** two-hand frames (**27.6%** one-hand), whereas Take 2 averages **50.7%** two-hand frames (**47.0%** one-hand). That mismatch triggers frequent `MISSING_HAND_PENALTY` costs even for matching sentences.
2. **Severe hubness (false-positive magnets):** In **Combined**, just 3 classes absorbed **78 of 123 wrong predictions** (`63%`):
   - `srNo 66` (*what is thecost of tickets*): predicted wrongly **34** times
   - `srNo 56` (*clothes are old*): predicted wrongly **23** times
   - `srNo 58` (*pants are old*): predicted wrongly **21** times
3. **Only 1 reference example per class:** Matching against a single take is very sensitive to signer differences, pacing, starting/ending rest poses, and tracking dropouts.
4. **No upper-body/face/pose landmarks:** ISL grammar depends heavily on facial expressions, eyebrows, head nods, and hand location relative to shoulders/face — none of which are captured by hand-only landmarks.
5. **Strided sampling & unconstrained DTW:** Sampling every 4th frame (6.25 FPS) can miss brief finger transitions, and unconstrained DTW allows excessive stretching of rest poses.
6. **Zero-weighted / uncalibrated distances:** Distance scales differ slightly across classes (`mean true dist` vs `mean top-1 pred dist`: Shape `0.73` vs `0.45`, Movement `1.12` vs `0.88`, Combined `0.98` vs `0.79`).

## 5. Generated Files
- `evaluate_dtw.py` — Pure NumPy + stdlib DTW evaluation script
- `results.json` — Full configuration, aggregate metrics, and per-class Top-1 / Top-5 results
- `per_class_results.csv` — Spreadsheet-friendly per-class comparison across all 3 configs
- `confusion_matrix_shape.csv`, `confusion_matrix_movement.csv`, `confusion_matrix_combined.csv` — 69×69 confusion matrices
- `report.md` — This report
