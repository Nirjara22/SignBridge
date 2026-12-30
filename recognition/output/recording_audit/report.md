# SignBridge — Additional Recording Availability Audit Report

> **Read-only audit.** No files in `dataset-source/`, `src/data/`, `recognition/output/` (existing metadata or landmarks), or the Next.js application were modified, renamed, moved, or deleted. No packages were installed and no recognition/accuracy tests were run.

## 1. Summary Counts
| Metric | Count |
| --- | --- |
| **Subfolders in `dataset-source/`** | **0** |
| **Total files** | **153** (`152` MP4 videos + `1` Excel file: `marathi-English_ISLgloss1.xlsx`) |
| **Unique videos referenced in `src/data/isl-sentences.json`** | **147** (exact match with `viewpoint_metadata.json`) |
| **Front-facing videos in `combined_landmarks/manifest.json`** | **73** (exact subset of the 147) |
| **Unique video contents on disk (by SHA-256)** | **147** |
| **Missing referenced videos on disk** | **0** |
| **Unreferenced video files on disk** | **5** *(all 5 are exact SHA-256 byte-identical duplicates)* |
| **Additional unique recordings available** | **0** |

## 2. Unreferenced Video Files (All 5 Visually Inspected)
Every unreferenced MP4 file is an exact SHA-256 copy of a video already included in `src/data/isl-sentences.json`:

| Unreferenced File | `srNo` | Matches Referenced File | Viewpoint (Visual) | Unique? |
| --- | --- | --- | --- | --- |
| `2 Home welcome- Copy.mp4` | 2 | `2 Home welcome.mp4` | `front` | No (exact duplicate) |
| `4 mother food cook- Copy-CokUY0.mp4` | 4 | `4 mother food cook- Copy.mp4` | `side` | No (exact duplicate) |
| `8 aunty plants water(2)- Copy.mp4` | 8 | `8 aunty plants water(2).mp4` | `side` | No (exact duplicate) |
| `53 water cold- Copy.mp4` | 53 | `53 water cold.mp4` | `side` | No (exact duplicate) |
| `64 Money american use dollars-GZoEyI.mp4` | 64 | `64 Money american use dollars.mp4` | `side` | No (exact duplicate) |

## 3. Sentence Class Coverage (78 Classes)
- **Classes with > 1 unique front-facing recording:** **0 / 78**
- **Classes with > 2 unique recordings:** **0 / 78**
- **Breakdown:**
  - **69 classes:** 1 `front` + 1 `side` unique recording
  - **4 classes (`front`-only):** `2, 25, 74, 79`
  - **5 classes (`side`-only):** `4, 8, 43, 53, 64`

## 4. Signer Diversity Assessment
Across all visually inspected frames — **12 spread-out front-view videos** spanning `sr001` to `sr081` (`1, 9, 16, 22, 30, 36, 45, 51, 59, 66, 73, 81`), all **9 single-take videos**, the **5 swapped pairs**, borderline videos, and all **5 unreferenced copies** — **every inspected clip shows the same single male signer** wearing the same black polo shirt against the same green-screen studio background, recorded from two camera viewpoints (`front` and ~90° right-facing `side`).

*(Honest caveat: not every one of the 147 videos was opened individually as an image, so this conclusion is based on broad visual sampling across the full `sr001`–`sr081` range plus consistent framing/resolution/encoding across all 152 files.)*

## 5. Do We Have Enough Additional Front-Facing Recordings for an Independent Test Set?
**No.**
- Inside `dataset-source/`, there are **zero** extra unique front-facing recordings beyond the **73** already in `combined_landmarks/`.
- Every front-facing class has only **1** front-facing recording of the **same signer**.
- To perform genuine independent testing (especially **cross-signer** generalization for real webcam users), we will need **new front-facing recordings** — for example, recording a small test set yourself (and/or a second person) via the `/isl-to-text` webcam recorder for a subset of the 73 supported sentences, or importing a second multi-signer ISL dataset.
