# SignBridge — DTW Baseline Diagnostic Report

> **Exploratory diagnostic only.** All variations below evaluate the same small 69-pair dataset (single signer). None of the exploratory configurations are independently validated, and the original baseline inside `recognition/output/dtw_baseline/` was left untouched.

## 1. Reproducibility & Code Audit
- **Original baseline reproduced identically:** `Shape 1/138 (0.72%) / 15/138 (10.87%)`, `Movement 6/138 (4.35%) / 16/138 (11.59%)`, `Combined 15/138 (10.87%) / 53/138 (38.41%)`.
- **Math verification:**
  - Brute-force per-frame RMS distance vs. vectorized `rms_distance_matrix` max error: `2.9 × 10⁻⁷` (float32 rounding only).
  - Fast anti-diagonal DTW vs. original `evaluate_dtw.dtw_normalized_distance` max difference: **`0.0000000000`**.
- **Design/consistency checks:**
  - DTW path-length normalization, `MISSING_HAND_PENALTY`, `NaN`-safe velocity fallback (uses `pos_RMS` when velocity is `NaN`), and duplicate-handedness spatial ordering all executed cleanly with **0 skipped comparisons**.
  - One subtle artifact to note: when **both** frames have 0 hands, frame cost is `0.0` (meaning two blank frames look perfectly identical).

## 2. Root Cause of Hubness & the Take 1 vs. Take 2 Gap
Visual inspection (`signer_comparison.jpg`) and wrist `x`-coordinate analysis revealed **the single biggest finding of this diagnostic**:

- **Take 1 and Take 2 are two camera viewpoints of the same signer:**
  - **Front View:** Both hands spread symmetrically across the torso (`median L_x ≈ 0.59, R_x ≈ 0.40`). Two-hand detection: **~71.7%** median.
  - **90° Side (Profile) View:** Signer faces right, so hands overlap in depth (`median L_x ≈ 0.60, R_x ≈ 0.58`). Two-hand detection drops to **~51.1%** median (far hand occluded), and duplicate-handedness jumps from **3** to **7** median frames per video.
- **Why the exact same 5 classes (`44, 46, 56, 58, 66`) became massive hubs:**
  - In **64 of 69 classes**, filename sorting put **Front View as Take 1** and **Side View as Take 2**.
  - In **exactly 5 classes — `srNo 44, 46, 56, 58, 66` — the filenames were reversed** (**Side View as Take 1, Front View as Take 2**).
  - So in Direction A (`Ref = Take 1, Query = Take 2`), **64 Side-View queries** matched the **5 Side-View references** in Take 1 (`srNo 44, 46, 56, 58, 66`) simply because they shared the **same camera angle**!
  - In Direction B (`Ref = Take 2, Query = Take 1`), **64 Front-View queries** matched those same **5 Front-View references** in Take 2!

## 3. Controlled Exploratory Sweeps (Original Take 1 vs. Take 2 Split)
*(Every run below keeps the original baseline split unchanged and varies one setting at a time.)*

| Experiment | Stride | Penalty | Shape / Move | Trimming | Top-1 (138 q) | Top-5 (138 q) | Top Hubs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Baseline (reproduced)** | 4 | 1.0 | 50 / 50 | None | **15 (`10.87%`)** | **53 (`38.41%`)** | 66 (34), 56 (23), 58 (21) |
| Stride 2 | 2 | 1.0 | 50 / 50 | None | 15 (`10.87%`) | **56 (`40.58%`)** | 66 (37), 56 (27), 44 (17) |
| Stride 1 (full 25 FPS) | 1 | 1.0 | 50 / 50 | None | 17 (`12.32%`) | 50 (`36.23%`) | 56 (27), 66 (26), 58 (22) |
| Penalty 0.5 | 4 | 0.5 | 50 / 50 | None | **3 (`2.17%`)** | **7 (`5.07%`)** | 44 (26), 58 (13), 1 (13) |
| Penalty 2.0 | 4 | 2.0 | 50 / 50 | None | **8 (`5.80%`)** | **37 (`26.81%`)** | 66 (43), 56 (29), 44 (14) |
| Weights 75 / 25 | 4 | 1.0 | 75 / 25 | None | 10 (`7.25%`) | 46 (`33.33%`) | 56 (34), 66 (33), 44 (20) |
| Weights 25 / 75 | 4 | 1.0 | 25 / 75 | None | 10 (`7.25%`) | 41 (`29.71%`) | 66 (27), 58 (26), 44 (22) |
| Trim zero-hand edges | 4 | 1.0 | 50 / 50 | `0-hand` edges (avg `0.57` lead, `0.01` trail) | 16 (`11.59%`) | **56 (`40.58%`)** | 66 (32), 56 (24), 58 (23) |
| Trim low-motion edges | 4 | 1.0 | 50 / 50 | `< 0.35` speed edges (avg `2.07` lead, `0.41` trail) | **19 (`13.77%`)** | **56 (`40.58%`)** | 56 (35), 66 (23), 58 (19) |

### What Helped vs. Hurt (On the Original Split)
- **Stride (`4 → 2 → 1`):** Tiny effect (`Top-1: 10.87% → 12.32%`, `Top-5: 38.41% → 40.58% / 36.23%`) at much higher compute cost — sampling rate was **not** the main bottleneck.
- **Missing-hand penalty (`0.5` and `2.0`):** Both **hurt** sharply compared to `1.0`. At `0.5`, dropping a hand became cheaper than matching a real hand shape; at `2.0`, occluded side-view hands dominated the total distance and made hubness worse (`srNo 66`: 43 wrong matches).
- **Shape/Movement weights (`75/25`, `25/75`):** Both **hurt** compared to balanced **`50/50`**.
- **Edge trimming:** Slightly **helped** (`zero-hand` edges: `11.59% / 40.58%`; conservative `low-motion` edges: `13.77% / 40.58%`) by removing idle lead-in frames (up to 28–31 frames on a few videos) without touching mid-sentence signing.

## 4. Exploratory View-Split Check (Fixing the 5 Swapped Pairs in Memory)
Without changing *any* DTW parameters (`stride=4, penalty=1.0, 50/50`), separating **all 69 Front-View videos** from **all 69 Side-View videos** produced:

| Config | Original Split (Top-1 / Top-5) | Unconfounded Front vs. Side (Top-1 / Top-5) |
| --- | --- | --- |
| **Hand Shape** | `0.72%` / `10.87%` | **`13.77%` / `40.58%`** |
| **Hand Movement** | `4.35%` / `11.59%` | **`7.25%` / `15.94%`** |
| **Combined** | `10.87%` / `38.41%` | **`34.06%` / `55.80%`** |

Top wrong-prediction counts dropped dramatically from **`66 (34), 56 (23), 58 (21)`** down to **`3 (12), 33 (11), 61 (10)`**.

> **Important caveat:** Even `34.06% / 55.80%` is strictly an **exploratory diagnostic** on the same small single-signer dataset — it is **not** independently validated accuracy, and real-world webcam users will sign from a **front-facing camera**, not a 90° side profile.

## 5. Recommended Next Step
1. **Explicitly tag viewpoint (`front` vs. `side`) in metadata** (separating the 69 Front-view references from the 69 Side-view videos cleanly without modifying the original video files). For SignBridge's **webcam** `/isl-to-text` page, **Front-view recordings** match the user's real camera orientation far better than Side-view recordings!
2. **Focus on viewpoint-robust features** before jumping to heavy models:
   - Hand-shape **internal angles / finger distances** (rotation-invariant — unaffected by camera angle!).
   - **MediaPipe Pose Landmarker** on **Front-view videos** to anchor hands relative to shoulders/head/face (compact, fast on 8 GB RAM, and meaningful for ISL).
3. **Evaluate honestly with a real cross-signer / extra-recording test set** whenever you collect additional takes or a second dataset, because 1 Front-view take per class cannot measure true signer generalization.

## 6. Files Saved in `recognition/output/dtw_diagnostics/`
- `run_diagnostics.py` — Reproducibility, sweeps, and view-split diagnostic script
- `diagnostics_results.json` — All numeric results, trim stats, and hub counts
- `hub_analysis.csv` — Per-class wrong-prediction counts and view order (`SWAPPED` vs `Standard`)
- `signer_comparison.jpg` — Mid-frame visual confirmation (`sr001_T1/T2` and `sr044_T1/T2`)
- `report.md` — This report
