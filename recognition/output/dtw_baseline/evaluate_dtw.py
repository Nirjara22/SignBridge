"""Baseline Dynamic Time Warping (DTW) similarity evaluation for SignBridge.

Uses only NumPy and Python standard libraries.
Reads normalized landmark NPZ files from recognition/output/normalized/
without modifying any raw video, JSON, normalized NPZ, or Next.js file.

Evaluation setup:
- Only the 69 sentence classes that have two distinct recordings (138 videos).
- Two-way evaluation (138 total queries):
    * Direction A: Take 1 as reference (69 classes), Take 2 as query (69 queries).
    * Direction B: Take 2 as reference (69 classes), Take 1 as query (69 queries).
- Every query is compared against all 69 reference classes (never itself).
- Three feature configurations evaluated separately:
    1. shape    -> normalized_landmarks (21 x 3 = 63 dims per hand)
    2. movement -> wrist_relative_to_mid (3 dims) + wrist_velocity (3 dims) per hand
    3. combined -> 0.5 * shape_frame_cost + 0.5 * movement_frame_cost
- Duplicate-handedness frames (both detections given the same MediaPipe side label)
  are spatially ordered in memory by raw wrist x-coordinate (larger x -> slot 0,
  smaller x -> slot 1) matching the dominant unmirrored camera orientation.
- Missing hands are NEVER replaced with zero coordinates. Frame pairs where only
  one video detects a hand in a slot incur an explicit MISSING_HAND_PENALTY.
"""

from collections import defaultdict
import csv
import json
from pathlib import Path
import time

import numpy as np

OUT_DIR = Path(__file__).resolve().parent
RECOGNITION_DIR = OUT_DIR.parent.parent
NORM_DIR = RECOGNITION_DIR / "output" / "normalized"
NORM_MANIFEST = NORM_DIR / "manifest.json"

# Temporal stride keeps real observed frames (no interpolation across NaNs)
# 25 FPS / 4 = 6.25 FPS (~45 frames average per video) for fast CPU DTW.
TEMPORAL_STRIDE = 4

# Explicit penalty in RMS coordinate units when one frame has a hand and the other does not.
MISSING_HAND_PENALTY = 1.0

# Explicit feature weights
MOVEMENT_POS_WEIGHT = 0.5
MOVEMENT_VEL_WEIGHT = 0.5
COMBINED_SHAPE_WEIGHT = 0.5
COMBINED_MOVEMENT_WEIGHT = 0.5


def resolve_duplicate_handedness_in_memory(arrays):
    """Order hands by wrist x-coordinate ONLY on frames with duplicate side labels.

    In unmirrored camera frames facing the signer, slot 0 (signer Left) normally
    sits at a higher x-coordinate than slot 1 (signer Right). This resolves
    duplicate labels cleanly in memory without editing any saved NPZ file.
    """
    nlms = arrays["normalized_landmarks"].copy()
    wpos = arrays["wrist_positions"].copy()
    wrel = arrays["wrist_relative_to_mid"].copy()
    wvel = arrays["wrist_velocity"].copy()
    valid = arrays["scale_valid"].copy()
    labels = arrays["handedness_label"].copy()

    swapped_frames = 0
    dup_frames = 0
    num_frames = nlms.shape[0]

    for t in range(num_frames):
        if valid[t, 0] and valid[t, 1] and str(labels[t, 0]) == str(labels[t, 1]):
            dup_frames += 1
            if wpos[t, 0, 0] < wpos[t, 1, 0]:
                # Swap slots 0 and 1 across all hand arrays
                nlms[t] = nlms[t, [1, 0]]
                wpos[t] = wpos[t, [1, 0]]
                wrel[t] = wrel[t, [1, 0]]
                wvel[t] = wvel[t, [1, 0]]
                valid[t] = valid[t, [1, 0]]
                labels[t] = labels[t, [1, 0]]
                swapped_frames += 1

    return nlms, wrel, wvel, valid, dup_frames, swapped_frames


def load_video_features(npz_path):
    """Load, fix duplicate-label ordering in memory, and stride-sample one video."""
    with np.load(str(npz_path), allow_pickle=False) as d:
        arrays = {k: d[k] for k in d.files}

    nlms, wrel, wvel, valid, dup_frames, swapped_frames = (
        resolve_duplicate_handedness_in_memory(arrays)
    )

    # Subsample real frames uniformly (every TEMPORAL_STRIDE-th frame)
    idx = np.arange(0, nlms.shape[0], TEMPORAL_STRIDE)

    shape = nlms[idx].reshape(len(idx), 2, 63).astype(np.float32)  # (T, 2, 63)
    pos = wrel[idx].astype(np.float32)                              # (T, 2, 3)
    vel = wvel[idx].astype(np.float32)                              # (T, 2, 3)
    hand_valid = valid[idx].astype(bool)                            # (T, 2)
    vel_valid = hand_valid & np.isfinite(vel).all(axis=-1)          # (T, 2)

    # Keep missing/invalid entries explicitly NaN
    shape[~hand_valid] = np.nan
    pos[~hand_valid] = np.nan
    vel[~vel_valid] = np.nan

    return {
        "shape": shape,
        "pos": pos,
        "vel": vel,
        "hand_valid": hand_valid,
        "vel_valid": vel_valid,
        "orig_frames": int(nlms.shape[0]),
        "sampled_frames": int(len(idx)),
        "dup_frames": dup_frames,
        "swapped_frames": swapped_frames,
    }


def rms_distance_matrix(a, va, b, vb, missing_penalty=MISSING_HAND_PENALTY):
    """Compute (Ta, Tb) pairwise RMS distance matrix for one hand slot.

    - Both valid: sqrt(mean((a_i - b_j)^2))
    - Only one valid: missing_penalty (never zero-fills coordinates)
    - Neither valid: NaN (ignored unless both slots are absent -> handled by caller)
    """
    ta, dim = a.shape
    tb = b.shape[0]
    out = np.full((ta, tb), np.nan, dtype=np.float32)

    both_mask = va[:, None] & vb[None, :]
    one_mask = va[:, None] ^ vb[None, :]

    if both_mask.any():
        # Replace NaN temporarily only for masked-out rows so BLAS dot product stays finite
        a_safe = np.where(va[:, None], a, 0.0).astype(np.float32)
        b_safe = np.where(vb[:, None], b, 0.0).astype(np.float32)
        a_sq = np.sum(a_safe * a_safe, axis=1, keepdims=True)
        b_sq = np.sum(b_safe * b_safe, axis=1, keepdims=True).T
        sq_dist = np.maximum(a_sq + b_sq - 2.0 * (a_safe @ b_safe.T), 0.0)
        rms = np.sqrt(sq_dist / float(dim))
        out[both_mask] = rms[both_mask]

    if one_mask.any():
        out[one_mask] = missing_penalty

    return out


def compute_pair_cost_matrices(v1, v2):
    """Compute (T1, T2) frame cost matrices for shape, movement, and combined."""
    t1 = v1["sampled_frames"]
    t2 = v2["sampled_frames"]

    shape_slots = []
    move_slots = []

    for s in range(2):
        # Hand shape RMS matrix for slot s (63 dims)
        s_mat = rms_distance_matrix(
            v1["shape"][:, s, :],
            v1["hand_valid"][:, s],
            v2["shape"][:, s, :],
            v2["hand_valid"][:, s],
        )
        shape_slots.append(s_mat)

        # Movement: wrist_relative_to_mid (3 dims) + wrist_velocity (3 dims)
        p_mat = rms_distance_matrix(
            v1["pos"][:, s, :],
            v1["hand_valid"][:, s],
            v2["pos"][:, s, :],
            v2["hand_valid"][:, s],
        )
        vel_mat = rms_distance_matrix(
            v1["vel"][:, s, :],
            v1["vel_valid"][:, s],
            v2["vel"][:, s, :],
            v2["vel_valid"][:, s],
        )

        # Combine pos & vel cleanly without replacing NaN velocity with zero:
        # - If both pos & vel valid: weighted sum
        # - If only pos valid (e.g. frame 0 or post-gap): use pos distance alone
        # - If neither valid: NaN
        m_mat = np.full((t1, t2), np.nan, dtype=np.float32)
        both_pv = np.isfinite(p_mat) & np.isfinite(vel_mat)
        only_p = np.isfinite(p_mat) & ~np.isfinite(vel_mat)
        m_mat[both_pv] = (
            MOVEMENT_POS_WEIGHT * p_mat[both_pv]
            + MOVEMENT_VEL_WEIGHT * vel_mat[both_pv]
        )
        m_mat[only_p] = p_mat[only_p]
        move_slots.append(m_mat)

    def combine_slots(slot0, slot1):
        """Average active hand slots; return 0.0 when both frames have 0 hands."""
        res = np.zeros((t1, t2), dtype=np.float32)
        v0 = np.isfinite(slot0)
        v1m = np.isfinite(slot1)
        both = v0 & v1m
        only0 = v0 & ~v1m
        only1 = ~v0 & v1m
        res[both] = 0.5 * (slot0[both] + slot1[both])
        res[only0] = slot0[only0]
        res[only1] = slot1[only1]
        return res

    shape_cost = combine_slots(shape_slots[0], shape_slots[1])
    move_cost = combine_slots(move_slots[0], move_slots[1])
    combined_cost = (
        COMBINED_SHAPE_WEIGHT * shape_cost
        + COMBINED_MOVEMENT_WEIGHT * move_cost
    )

    return shape_cost, move_cost, combined_cost


def dtw_normalized_distance(cost_matrix):
    """Standard unconstrained DTW normalized by optimal warping path length.

    Uses pure Python DP over the precomputed NumPy frame cost matrix so the
    algorithm is completely transparent and easy to follow.
    """
    rows, cols = cost_matrix.shape
    c = cost_matrix.tolist()

    dp_prev = [0.0] * cols
    len_prev = [0] * cols

    dp_prev[0] = c[0][0]
    len_prev[0] = 1
    for j in range(1, cols):
        dp_prev[j] = dp_prev[j - 1] + c[0][j]
        len_prev[j] = len_prev[j - 1] + 1

    for i in range(1, rows):
        ci = c[i]
        dp_curr = [0.0] * cols
        len_curr = [0] * cols

        dp_curr[0] = dp_prev[0] + ci[0]
        len_curr[0] = len_prev[0] + 1

        for j in range(1, cols):
            # Choose minimum predecessor: diagonal (match), top (ref step), left (query step)
            best_cost = dp_prev[j - 1]
            best_len = len_prev[j - 1]

            if dp_prev[j] < best_cost:
                best_cost = dp_prev[j]
                best_len = len_prev[j]

            if dp_curr[j - 1] < best_cost:
                best_cost = dp_curr[j - 1]
                best_len = len_curr[j - 1]

            dp_curr[j] = best_cost + ci[j]
            len_curr[j] = best_len + 1

        dp_prev = dp_curr
        len_prev = len_curr

    path_len = max(len_prev[cols - 1], 1)
    return float(dp_prev[cols - 1] / path_len)


def evaluate_distance_matrix(dist_matrix, class_ids):
    """Evaluate two-way Top-1, Top-5, per-class outcomes, and confusion matrix.

    dist_matrix[i, j] = DTW distance between Take 1 of class i and Take 2 of class j.
    - Direction A (Ref = Take 1, Query = Take 2): query j compares against all rows i.
    - Direction B (Ref = Take 2, Query = Take 1): query i compares against all cols j.
    """
    n = len(class_ids)
    confusion = np.zeros((n, n), dtype=np.int32)
    per_class = []

    dir_a_top1 = 0
    dir_a_top5 = 0
    dir_b_top1 = 0
    dir_b_top5 = 0

    for idx, sr_no in enumerate(class_ids):
        # Direction A: query = Take 2 (column idx), reference = all Take 1 (rows)
        dists_a = dist_matrix[:, idx]
        ranked_a = np.argsort(dists_a)
        pred_a_idx = int(ranked_a[0])
        top5_a = [int(k) for k in ranked_a[:5]]
        a_hit1 = pred_a_idx == idx
        a_hit5 = idx in top5_a
        if a_hit1:
            dir_a_top1 += 1
        if a_hit5:
            dir_a_top5 += 1
        confusion[idx, pred_a_idx] += 1

        # Direction B: query = Take 1 (row idx), reference = all Take 2 (cols)
        dists_b = dist_matrix[idx, :]
        ranked_b = np.argsort(dists_b)
        pred_b_idx = int(ranked_b[0])
        top5_b = [int(k) for k in ranked_b[:5]]
        b_hit1 = pred_b_idx == idx
        b_hit5 = idx in top5_b
        if b_hit1:
            dir_b_top1 += 1
        if b_hit5:
            dir_b_top5 += 1
        confusion[idx, pred_b_idx] += 1

        per_class.append(
            {
                "srNo": sr_no,
                "dirA_refTake1_queryTake2": {
                    "predictedSrNo": class_ids[pred_a_idx],
                    "distance": round(float(dists_a[pred_a_idx]), 4),
                    "trueDistance": round(float(dists_a[idx]), 4),
                    "top1": a_hit1,
                    "top5": a_hit5,
                    "top5SrNos": [class_ids[k] for k in top5_a],
                },
                "dirB_refTake2_queryTake1": {
                    "predictedSrNo": class_ids[pred_b_idx],
                    "distance": round(float(dists_b[pred_b_idx]), 4),
                    "trueDistance": round(float(dists_b[idx]), 4),
                    "top1": b_hit1,
                    "top5": b_hit5,
                    "top5SrNos": [class_ids[k] for k in top5_b],
                },
            }
        )

    total_queries = 2 * n
    overall_top1 = dir_a_top1 + dir_b_top1
    overall_top5 = dir_a_top5 + dir_b_top5

    return {
        "queriesEvaluated": total_queries,
        "directionA_refTake1_queryTake2": {
            "queries": n,
            "top1Correct": dir_a_top1,
            "top1AccuracyPercent": round((dir_a_top1 / n) * 100.0, 2),
            "top5Correct": dir_a_top5,
            "top5AccuracyPercent": round((dir_a_top5 / n) * 100.0, 2),
        },
        "directionB_refTake2_queryTake1": {
            "queries": n,
            "top1Correct": dir_b_top1,
            "top1AccuracyPercent": round((dir_b_top1 / n) * 100.0, 2),
            "top5Correct": dir_b_top5,
            "top5AccuracyPercent": round((dir_b_top5 / n) * 100.0, 2),
        },
        "overall": {
            "queries": total_queries,
            "top1Correct": overall_top1,
            "top1AccuracyPercent": round((overall_top1 / total_queries) * 100.0, 2),
            "top5Correct": overall_top5,
            "top5AccuracyPercent": round((overall_top5 / total_queries) * 100.0, 2),
        },
        "perClass": per_class,
        "confusionMatrix": confusion,
    }


def save_confusion_csv(csv_path, matrix, class_ids):
    """Save a (69 x 69) confusion matrix CSV with true srNo rows & predicted cols."""
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true_srNo\\pred_srNo"] + [str(c) for c in class_ids])
        for row_idx, sr_no in enumerate(class_ids):
            writer.writerow([str(sr_no)] + [int(x) for x in matrix[row_idx]])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with NORM_MANIFEST.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    by_sr = defaultdict(list)
    for entry in manifest["videos"]:
        by_sr[entry["srNo"]].append(entry)

    two_take_classes = sorted(sr for sr, vs in by_sr.items() if len(vs) == 2)
    excluded_one_take = sorted(sr for sr, vs in by_sr.items() if len(vs) == 1)

    print(f"Found {len(two_take_classes)} two-take classes (excluded {len(excluded_one_take)} one-take classes: {excluded_one_take})")

    take1_data = {}
    take2_data = {}
    class_meta = {}
    total_dup_frames = 0
    total_swapped_frames = 0

    for sr in two_take_classes:
        vs = sorted(by_sr[sr], key=lambda x: x["takeIndex"])
        t1 = load_video_features(NORM_DIR / vs[0]["normalizedFile"])
        t2 = load_video_features(NORM_DIR / vs[1]["normalizedFile"])
        take1_data[sr] = t1
        take2_data[sr] = t2
        class_meta[sr] = {
            "english": vs[0]["english"],
            "marathi": vs[0]["marathi"],
            "islGloss": vs[0]["islGloss"],
            "take1File": vs[0]["sourceFilename"],
            "take2File": vs[1]["sourceFilename"],
        }
        total_dup_frames += t1["dup_frames"] + t2["dup_frames"]
        total_swapped_frames += t1["swapped_frames"] + t2["swapped_frames"]

    print(
        f"Loaded 138 videos (stride={TEMPORAL_STRIDE}). "
        f"Duplicate-handedness frames found: {total_dup_frames}, "
        f"spatially swapped in memory: {total_swapped_frames}",
        flush=True,
    )

    n = len(two_take_classes)
    dist_shape = np.zeros((n, n), dtype=np.float32)
    dist_move = np.zeros((n, n), dtype=np.float32)
    dist_comb = np.zeros((n, n), dtype=np.float32)
    skipped_comparisons = []

    start_time = time.time()
    for i, sr_i in enumerate(two_take_classes):
        v1 = take1_data[sr_i]
        for j, sr_j in enumerate(two_take_classes):
            v2 = take2_data[sr_j]
            if v1["sampled_frames"] == 0 or v2["sampled_frames"] == 0:
                skipped_comparisons.append({"take1SrNo": sr_i, "take2SrNo": sr_j, "reason": "zero sampled frames"})
                dist_shape[i, j] = np.inf
                dist_move[i, j] = np.inf
                dist_comb[i, j] = np.inf
                continue

            s_cost, m_cost, c_cost = compute_pair_cost_matrices(v1, v2)
            dist_shape[i, j] = dtw_normalized_distance(s_cost)
            dist_move[i, j] = dtw_normalized_distance(m_cost)
            dist_comb[i, j] = dtw_normalized_distance(c_cost)

        if (i + 1) % 15 == 0 or (i + 1) == n:
            elapsed = time.time() - start_time
            print(f"Computed rows {i + 1}/{n} ({elapsed:.1f}s elapsed)", flush=True)

    res_shape = evaluate_distance_matrix(dist_shape, two_take_classes)
    res_move = evaluate_distance_matrix(dist_move, two_take_classes)
    res_comb = evaluate_distance_matrix(dist_comb, two_take_classes)

    # Save confusion matrix CSVs
    save_confusion_csv(OUT_DIR / "confusion_matrix_shape.csv", res_shape["confusionMatrix"], two_take_classes)
    save_confusion_csv(OUT_DIR / "confusion_matrix_movement.csv", res_move["confusionMatrix"], two_take_classes)
    save_confusion_csv(OUT_DIR / "confusion_matrix_combined.csv", res_comb["confusionMatrix"], two_take_classes)

    # Save combined per-class CSV for easy spreadsheet inspection
    per_class_csv = OUT_DIR / "per_class_results.csv"
    with per_class_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "srNo",
            "english",
            "shape_dirA_pred",
            "shape_dirA_top1",
            "shape_dirB_pred",
            "shape_dirB_top1",
            "move_dirA_pred",
            "move_dirA_top1",
            "move_dirB_pred",
            "move_dirB_top1",
            "comb_dirA_pred",
            "comb_dirA_top1",
            "comb_dirB_pred",
            "comb_dirB_top1",
        ])
        for idx, sr in enumerate(two_take_classes):
            ps = res_shape["perClass"][idx]
            pm = res_move["perClass"][idx]
            pc = res_comb["perClass"][idx]
            writer.writerow([
                sr,
                class_meta[sr]["english"],
                ps["dirA_refTake1_queryTake2"]["predictedSrNo"],
                ps["dirA_refTake1_queryTake2"]["top1"],
                ps["dirB_refTake2_queryTake1"]["predictedSrNo"],
                ps["dirB_refTake2_queryTake1"]["top1"],
                pm["dirA_refTake1_queryTake2"]["predictedSrNo"],
                pm["dirA_refTake1_queryTake2"]["top1"],
                pm["dirB_refTake2_queryTake1"]["predictedSrNo"],
                pm["dirB_refTake2_queryTake1"]["top1"],
                pc["dirA_refTake1_queryTake2"]["predictedSrNo"],
                pc["dirA_refTake1_queryTake2"]["top1"],
                pc["dirB_refTake2_queryTake1"]["predictedSrNo"],
                pc["dirB_refTake2_queryTake1"]["top1"],
            ])

    # Strip raw numpy matrices before JSON dump
    def clean_result(r):
        out = {k: v for k, v in r.items() if k != "confusionMatrix"}
        return out

    config_info = {
        "twoTakeClasses": len(two_take_classes),
        "excludedOneTakeClasses": excluded_one_take,
        "queriesPerConfiguration": 2 * len(two_take_classes),
        "temporalStride": TEMPORAL_STRIDE,
        "effectiveSamplingFps": round(25.0 / TEMPORAL_STRIDE, 2),
        "missingHandPenalty": MISSING_HAND_PENALTY,
        "featureDimensionsPerHand": {
            "shape": 63,
            "movement_pos": 3,
            "movement_vel": 3,
            "combined_total": 69,
        },
        "weights": {
            "movement": {
                "wrist_relative_to_mid": MOVEMENT_POS_WEIGHT,
                "wrist_velocity": MOVEMENT_VEL_WEIGHT,
            },
            "combined": {
                "shape": COMBINED_SHAPE_WEIGHT,
                "movement": COMBINED_MOVEMENT_WEIGHT,
            },
        },
        "dtwMethod": "Unconstrained standard DTW on frame-to-frame RMS distances, normalized by warping path length",
        "duplicateHandednessFramesInTwoTakeVideos": total_dup_frames,
        "duplicateHandednessFramesSwappedInMemory": total_swapped_frames,
        "skippedComparisons": skipped_comparisons,
        "elapsedSeconds": round(time.time() - start_time, 2),
    }

    results_json = {
        "config": config_info,
        "classMetadata": {str(sr): class_meta[sr] for sr in two_take_classes},
        "results": {
            "shape": clean_result(res_shape),
            "movement": clean_result(res_move),
            "combined": clean_result(res_comb),
        },
    }

    with (OUT_DIR / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results_json, f, ensure_ascii=False, indent=2)

    print("\n=== DTW BASELINE SUMMARY (69 classes, 138 queries/config) ===")
    for name, res in [
        ("Hand Shape", res_shape),
        ("Hand Movement", res_move),
        ("Combined (Shape + Movement)", res_comb),
    ]:
        ov = res["overall"]
        da = res["directionA_refTake1_queryTake2"]
        db = res["directionB_refTake2_queryTake1"]
        print(f"\n[{name}]")
        print(f"  Overall (138 q): Top-1 = {ov['top1Correct']}/138 ({ov['top1AccuracyPercent']:.2f}%) | Top-5 = {ov['top5Correct']}/138 ({ov['top5AccuracyPercent']:.2f}%)")
        print(f"  Dir A (T1->T2):  Top-1 = {da['top1Correct']}/69 ({da['top1AccuracyPercent']:.2f}%) | Top-5 = {da['top5Correct']}/69 ({da['top5AccuracyPercent']:.2f}%)")
        print(f"  Dir B (T2->T1):  Top-1 = {db['top1Correct']}/69 ({db['top1AccuracyPercent']:.2f}%) | Top-5 = {db['top5Correct']}/69 ({db['top5AccuracyPercent']:.2f}%)")

    print(f"\nSkipped/invalid comparisons: {len(skipped_comparisons)}")
    print(f"Total elapsed time: {config_info['elapsedSeconds']:.2f} s")
    print(f"Saved outputs in: {OUT_DIR}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
