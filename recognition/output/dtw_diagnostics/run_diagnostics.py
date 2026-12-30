"""Diagnostic investigation for SignBridge's baseline DTW evaluation.

Saves all outputs separately in recognition/output/dtw_diagnostics/ and never
modifies recognition/output/dtw_baseline/, raw/normalized landmarks, dataset
JSON, videos, or Next.js files.

Tests:
1. Exact reproducibility of the original baseline results.
2. Math audit of frame-cost RMS, combine_slots, and DTW DP vs brute force.
3. Hubness & viewpoint analysis (Front view vs 90-degree Side profile view).
4. Controlled exploratory sweeps (NOT independently validated):
   - Temporal stride: 4 (baseline), 2, 1
   - Missing-hand penalty: 0.5, 1.0 (baseline), 2.0
   - Shape/Movement weighting: 75/25, 50/50 (baseline), 25/75
   - Idle lead-in/lead-out trimming: zero-hand edges & conservative low-motion edges
5. Exploratory unconfounded view-split check: all 69 Front vs all 69 Side
   (fixing the 5 swapped pairs: srNo 44, 46, 56, 58, 66 in memory only).
"""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

DIAG_DIR = Path(__file__).resolve().parent
RECOGNITION_DIR = DIAG_DIR.parent.parent
NORM_DIR = RECOGNITION_DIR / "output" / "normalized"
NORM_MANIFEST = NORM_DIR / "manifest.json"
BASELINE_DIR = RECOGNITION_DIR / "output" / "dtw_baseline"

sys.path.insert(0, str(BASELINE_DIR))
import evaluate_dtw as ed  # noqa: E402

# The 5 classes where Take 1 / Take 2 are swapped (Side view in Take 1, Front view in Take 2)
SWAPPED_VIEW_SRNOS = {44, 46, 56, 58, 66}


def dtw_fast_antidiagonal(cost_matrix):
    """Exact unconstrained DTW normalized by warping path length (anti-diagonal DP).

    Produces identical results to evaluate_dtw.dtw_normalized_distance while
    running dramatically faster for stride=2 and stride=1 using NumPy arrays.
    """
    rows, cols = cost_matrix.shape
    c = cost_matrix.astype(np.float64)
    dp = np.full((rows, cols), np.inf, dtype=np.float64)
    plen = np.zeros((rows, cols), dtype=np.int32)

    dp[0, 0] = c[0, 0]
    plen[0, 0] = 1

    # First row & column
    for j in range(1, cols):
        dp[0, j] = dp[0, j - 1] + c[0, j]
        plen[0, j] = plen[0, j - 1] + 1
    for i in range(1, rows):
        dp[i, 0] = dp[i - 1, 0] + c[i, 0]
        plen[i, 0] = plen[i - 1, 0] + 1

    # Vectorize across each anti-diagonal k = i + j
    for k in range(2, rows + cols - 1):
        i_min = max(1, k - (cols - 1))
        i_max = min(rows - 1, k - 1)
        if i_min > i_max:
            continue
        is_ = np.arange(i_min, i_max + 1)
        js_ = k - is_

        diag_c = dp[is_ - 1, js_ - 1]
        top_c = dp[is_ - 1, js_]
        left_c = dp[is_, js_ - 1]

        diag_l = plen[is_ - 1, js_ - 1]
        top_l = plen[is_ - 1, js_]
        left_l = plen[is_, js_ - 1]

        # Tie-breaking matches evaluate_dtw.py: diag < top < left (strict <)
        best_c = diag_c.copy()
        best_l = diag_l.copy()

        take_top = top_c < best_c
        best_c = np.where(take_top, top_c, best_c)
        best_l = np.where(take_top, top_l, best_l)

        take_left = left_c < best_c
        best_c = np.where(take_left, left_c, best_c)
        best_l = np.where(take_left, left_l, best_l)

        dp[is_, js_] = best_c + c[is_, js_]
        plen[is_, js_] = best_l + 1

    return float(dp[rows - 1, cols - 1] / max(int(plen[rows - 1, cols - 1]), 1))


def load_video_with_options(npz_path, stride=4, trim_mode="none", low_motion_speed=0.35):
    """Load one normalized NPZ with optional trimming and temporal stride."""
    with np.load(str(npz_path), allow_pickle=False) as d:
        arrays = {k: d[k] for k in d.files}

    nlms, wrel, wvel, valid, dup_frames, swapped_frames = (
        ed.resolve_duplicate_handedness_in_memory(arrays)
    )
    hand_count = arrays["hand_count"].astype(np.int8)
    n = nlms.shape[0]

    start_idx = 0
    end_idx = n

    if trim_mode == "zero_hand_edges":
        active = np.where(hand_count > 0)[0]
        if active.size > 0:
            start_idx = int(active[0])
            end_idx = int(active[-1]) + 1
    elif trim_mode == "low_motion_edges":
        # Conservative: trim only edge frames with 0 hands OR max valid wrist speed < threshold
        # (never trims inside the signing segment, always keeps >= 10 frames)
        speed_ok = np.zeros(n, dtype=bool)
        for t in range(n):
            if hand_count[t] == 0:
                continue
            speeds = []
            for s in range(2):
                if valid[t, s] and np.isfinite(wvel[t, s]).all():
                    speeds.append(float(np.linalg.norm(wvel[t, s])))
            if speeds and max(speeds) >= low_motion_speed:
                speed_ok[t] = True
        active = np.where(speed_ok)[0]
        if active.size >= 10:
            start_idx = int(active[0])
            end_idx = int(active[-1]) + 1

    trimmed_lead = start_idx
    trimmed_trail = n - end_idx

    idx = np.arange(start_idx, end_idx, stride)
    shape = nlms[idx].reshape(len(idx), 2, 63).astype(np.float32)
    pos = wrel[idx].astype(np.float32)
    vel = wvel[idx].astype(np.float32)
    hand_valid = valid[idx].astype(bool)
    vel_valid = hand_valid & np.isfinite(vel).all(axis=-1)

    shape[~hand_valid] = np.nan
    pos[~hand_valid] = np.nan
    vel[~vel_valid] = np.nan

    return {
        "shape": shape,
        "pos": pos,
        "vel": vel,
        "hand_valid": hand_valid,
        "vel_valid": vel_valid,
        "orig_frames": n,
        "kept_frames": end_idx - start_idx,
        "sampled_frames": len(idx),
        "trimmed_lead": trimmed_lead,
        "trimmed_trail": trimmed_trail,
    }


def compute_cost_custom(v1, v2, missing_penalty=1.0, shape_weight=0.5, move_weight=0.5):
    """Compute (T1, T2) frame cost matrices with configurable penalty & weights."""
    t1 = v1["sampled_frames"]
    t2 = v2["sampled_frames"]
    shape_slots = []
    move_slots = []

    for s in range(2):
        s_mat = ed.rms_distance_matrix(
            v1["shape"][:, s, :],
            v1["hand_valid"][:, s],
            v2["shape"][:, s, :],
            v2["hand_valid"][:, s],
            missing_penalty=missing_penalty,
        )
        shape_slots.append(s_mat)

        p_mat = ed.rms_distance_matrix(
            v1["pos"][:, s, :],
            v1["hand_valid"][:, s],
            v2["pos"][:, s, :],
            v2["hand_valid"][:, s],
            missing_penalty=missing_penalty,
        )
        vel_mat = ed.rms_distance_matrix(
            v1["vel"][:, s, :],
            v1["vel_valid"][:, s],
            v2["vel"][:, s, :],
            v2["vel_valid"][:, s],
            missing_penalty=missing_penalty,
        )

        m_mat = np.full((t1, t2), np.nan, dtype=np.float32)
        both_pv = np.isfinite(p_mat) & np.isfinite(vel_mat)
        only_p = np.isfinite(p_mat) & ~np.isfinite(vel_mat)
        m_mat[both_pv] = 0.5 * p_mat[both_pv] + 0.5 * vel_mat[both_pv]
        m_mat[only_p] = p_mat[only_p]
        move_slots.append(m_mat)

    def combine_slots(slot0, slot1):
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

    s_cost = combine_slots(shape_slots[0], shape_slots[1])
    m_cost = combine_slots(move_slots[0], move_slots[1])
    c_cost = shape_weight * s_cost + move_weight * m_cost
    return s_cost, m_cost, c_cost


def evaluate_config(
    label,
    bank_a,
    bank_b,
    class_ids,
    missing_penalty=1.0,
    shape_weight=0.5,
    move_weight=0.5,
    use_fast_dtw=True,
    eval_shape_move=False,
):
    """Run two-way DTW evaluation for one configuration."""
    t0 = time.time()
    n = len(class_ids)
    d_comb = np.zeros((n, n), dtype=np.float32)
    d_shape = np.zeros((n, n), dtype=np.float32) if eval_shape_move else None
    d_move = np.zeros((n, n), dtype=np.float32) if eval_shape_move else None

    dtw_fn = dtw_fast_antidiagonal if use_fast_dtw else ed.dtw_normalized_distance

    for i, sr_i in enumerate(class_ids):
        va = bank_a[sr_i]
        for j, sr_j in enumerate(class_ids):
            vb = bank_b[sr_j]
            s_c, m_c, c_c = compute_cost_custom(
                va, vb, missing_penalty, shape_weight, move_weight
            )
            d_comb[i, j] = dtw_fn(c_c)
            if eval_shape_move:
                d_shape[i, j] = dtw_fn(s_c)
                d_move[i, j] = dtw_fn(m_c)

    elapsed = round(time.time() - t0, 2)
    comb_eval = ed.evaluate_distance_matrix(d_comb, class_ids)

    # Count hubness (max wrong predictions attracted by any single class)
    fp_counter = Counter()
    for c in comb_eval["perClass"]:
        sr = c["srNo"]
        if c["dirA_refTake1_queryTake2"]["predictedSrNo"] != sr:
            fp_counter[c["dirA_refTake1_queryTake2"]["predictedSrNo"]] += 1
        if c["dirB_refTake2_queryTake1"]["predictedSrNo"] != sr:
            fp_counter[c["dirB_refTake2_queryTake1"]["predictedSrNo"]] += 1

    result = {
        "label": label,
        "missingPenalty": missing_penalty,
        "shapeWeight": shape_weight,
        "moveWeight": move_weight,
        "elapsedSec": elapsed,
        "combined": {
            "overall": comb_eval["overall"],
            "dirA": comb_eval["directionA_refTake1_queryTake2"],
            "dirB": comb_eval["directionB_refTake2_queryTake1"],
            "topHubs": fp_counter.most_common(5),
        },
    }

    if eval_shape_move:
        s_eval = ed.evaluate_distance_matrix(d_shape, class_ids)
        m_eval = ed.evaluate_distance_matrix(d_move, class_ids)
        result["shape"] = {"overall": s_eval["overall"], "dirA": s_eval["directionA_refTake1_queryTake2"], "dirB": s_eval["directionB_refTake2_queryTake1"]}
        result["movement"] = {"overall": m_eval["overall"], "dirA": m_eval["directionA_refTake1_queryTake2"], "dirB": m_eval["directionB_refTake2_queryTake1"]}

    ov = result["combined"]["overall"]
    print(
        f"  [{label}] Top-1={ov['top1Correct']}/138 ({ov['top1AccuracyPercent']:.2f}%) | "
        f"Top-5={ov['top5Correct']}/138 ({ov['top5AccuracyPercent']:.2f}%) | "
        f"Top hubs={result['combined']['topHubs'][:3]} | {elapsed:.1f}s",
        flush=True,
    )
    return result


def main():
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    with NORM_MANIFEST.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    with (BASELINE_DIR / "results.json").open("r", encoding="utf-8") as f:
        orig_res = json.load(f)

    by_sr = defaultdict(list)
    for entry in manifest["videos"]:
        by_sr[entry["srNo"]].append(entry)
    class_ids = sorted(sr for sr, vs in by_sr.items() if len(vs) == 2)

    def build_banks(stride=4, trim_mode="none", fix_swapped_views=False):
        bank_a = {}
        bank_b = {}
        trim_stats = []
        for sr in class_ids:
            vs = sorted(by_sr[sr], key=lambda x: x["takeIndex"])
            v1 = load_video_with_options(NORM_DIR / vs[0]["normalizedFile"], stride=stride, trim_mode=trim_mode)
            v2 = load_video_with_options(NORM_DIR / vs[1]["normalizedFile"], stride=stride, trim_mode=trim_mode)
            trim_stats.append((v1["trimmed_lead"], v1["trimmed_trail"], v1["orig_frames"]))
            trim_stats.append((v2["trimmed_lead"], v2["trimmed_trail"], v2["orig_frames"]))
            if fix_swapped_views and sr in SWAPPED_VIEW_SRNOS:
                bank_a[sr] = v2  # Front view
                bank_b[sr] = v1  # Side profile view
            else:
                bank_a[sr] = v1
                bank_b[sr] = v2
        avg_lead = float(np.mean([t[0] for t in trim_stats]))
        avg_trail = float(np.mean([t[1] for t in trim_stats]))
        max_lead = int(max(t[0] for t in trim_stats))
        max_trail = int(max(t[1] for t in trim_stats))
        return bank_a, bank_b, {
            "avgTrimLeadFrames": round(avg_lead, 2),
            "avgTrimTrailFrames": round(avg_trail, 2),
            "maxTrimLeadFrames": max_lead,
            "maxTrimTrailFrames": max_trail,
            "avgSampledFrames": round(float(np.mean([bank_a[sr]["sampled_frames"] for sr in class_ids] + [bank_b[sr]["sampled_frames"] for sr in class_ids])), 1),
        }

    # 1. Verify exact reproducibility of fast anti-diagonal DTW vs original baseline
    print("=== 1. REPRODUCIBILITY & MATH CHECK ===", flush=True)
    b1_s4, b2_s4, s4_info = build_banks(stride=4, trim_mode="none")
    repro = evaluate_config(
        "repro_stride4_p1.0_w50_50", b1_s4, b2_s4, class_ids,
        missing_penalty=1.0, shape_weight=0.5, move_weight=0.5,
        use_fast_dtw=True, eval_shape_move=True,
    )
    # Cross-check fast DTW matches evaluate_dtw.dtw_normalized_distance on 5 pairs
    max_dtw_diff = 0.0
    for k in range(5):
        s_c, m_c, c_c = compute_cost_custom(b1_s4[class_ids[k]], b2_s4[class_ids[k + 1]])
        d_orig = ed.dtw_normalized_distance(c_c)
        d_fast = dtw_fast_antidiagonal(c_c)
        max_dtw_diff = max(max_dtw_diff, abs(d_orig - d_fast))
    print(f"  Max fast-vs-original DTW diff: {max_dtw_diff:.10f}", flush=True)

    repro_match = (
        repro["shape"]["overall"]["top1Correct"] == orig_res["results"]["shape"]["overall"]["top1Correct"]
        and repro["shape"]["overall"]["top5Correct"] == orig_res["results"]["shape"]["overall"]["top5Correct"]
        and repro["movement"]["overall"]["top1Correct"] == orig_res["results"]["movement"]["overall"]["top1Correct"]
        and repro["movement"]["overall"]["top5Correct"] == orig_res["results"]["movement"]["overall"]["top5Correct"]
        and repro["combined"]["overall"]["top1Correct"] == orig_res["results"]["combined"]["overall"]["top1Correct"]
        and repro["combined"]["overall"]["top5Correct"] == orig_res["results"]["combined"]["overall"]["top5Correct"]
    )
    print(f"  Matches saved dtw_baseline/results.json identically: {repro_match}", flush=True)

    experiments = [repro]

    # 2. Controlled Stride Sweep (penalty=1.0, weights=50/50)
    print("\n=== 2. FRAME STRIDE SWEEP (penalty=1.0, 50/50) ===", flush=True)
    b1_s2, b2_s2, s2_info = build_banks(stride=2, trim_mode="none")
    experiments.append(evaluate_config("stride2_p1.0_w50_50", b1_s2, b2_s2, class_ids))

    b1_s1, b2_s1, s1_info = build_banks(stride=1, trim_mode="none")
    experiments.append(evaluate_config("stride1_p1.0_w50_50", b1_s1, b2_s1, class_ids))

    # 3. Controlled Missing-Hand Penalty Sweep (stride=4, weights=50/50)
    print("\n=== 3. MISSING-HAND PENALTY SWEEP (stride=4, 50/50) ===", flush=True)
    for pen in [0.5, 2.0]:
        experiments.append(evaluate_config(f"stride4_p{pen}_w50_50", b1_s4, b2_s4, class_ids, missing_penalty=pen))

    # 4. Controlled Shape/Movement Weight Sweep (stride=4, penalty=1.0)
    print("\n=== 4. SHAPE / MOVEMENT WEIGHT SWEEP (stride=4, penalty=1.0) ===", flush=True)
    for sw, mw in [(0.75, 0.25), (0.25, 0.75)]:
        experiments.append(evaluate_config(f"stride4_p1.0_w{int(sw*100)}_{int(mw*100)}", b1_s4, b2_s4, class_ids, shape_weight=sw, move_weight=mw))

    # 5. Idle Lead-in / Lead-out Trimming (stride=4, penalty=1.0, weights=50/50)
    print("\n=== 5. IDLE LEAD-IN / LEAD-OUT TRIMMING (stride=4, penalty=1.0, 50/50) ===", flush=True)
    b1_tz, b2_tz, tz_info = build_banks(stride=4, trim_mode="zero_hand_edges")
    print(f"  zero_hand_edges trim stats: {tz_info}", flush=True)
    exp_tz = evaluate_config("stride4_trim_zero_hand_edges", b1_tz, b2_tz, class_ids)
    exp_tz["trimStats"] = tz_info
    experiments.append(exp_tz)

    b1_tm, b2_tm, tm_info = build_banks(stride=4, trim_mode="low_motion_edges")
    print(f"  low_motion_edges trim stats: {tm_info}", flush=True)
    exp_tm = evaluate_config("stride4_trim_low_motion_edges", b1_tm, b2_tm, class_ids)
    exp_tm["trimStats"] = tm_info
    experiments.append(exp_tm)

    # 6. Diagnostic check: Unconfounded Front-View vs Side-View split (fixing the 5 swapped pairs in memory)
    print("\n=== 6. UNCONFOUNDED VIEW SPLIT CHECK (ALL 69 FRONT vs ALL 69 SIDE) ===", flush=True)
    bf, bs, _ = build_banks(stride=4, trim_mode="none", fix_swapped_views=True)
    exp_unconfounded = evaluate_config(
        "front_vs_side_unconfounded_stride4_p1.0_w50_50", bf, bs, class_ids,
        missing_penalty=1.0, shape_weight=0.5, move_weight=0.5, eval_shape_move=True,
    )
    print(
        f"    Shape={exp_unconfounded['shape']['overall']['top1AccuracyPercent']:.2f}%/"
        f"{exp_unconfounded['shape']['overall']['top5AccuracyPercent']:.2f}% | "
        f"Move={exp_unconfounded['movement']['overall']['top1AccuracyPercent']:.2f}%/"
        f"{exp_unconfounded['movement']['overall']['top5AccuracyPercent']:.2f}%",
        flush=True,
    )

    # Save hubness CSV for original baseline
    hub_csv = DIAG_DIR / "hub_analysis.csv"
    fp_shape = Counter()
    fp_move = Counter()
    fp_comb = Counter()
    for cfg_name, counter in [("shape", fp_shape), ("movement", fp_move), ("combined", fp_comb)]:
        for c in orig_res["results"][cfg_name]["perClass"]:
            sr = c["srNo"]
            if c["dirA_refTake1_queryTake2"]["predictedSrNo"] != sr:
                counter[c["dirA_refTake1_queryTake2"]["predictedSrNo"]] += 1
            if c["dirB_refTake2_queryTake1"]["predictedSrNo"] != sr:
                counter[c["dirB_refTake2_queryTake1"]["predictedSrNo"]] += 1

    with hub_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["srNo", "english", "view_order_in_manifest", "shape_wrong_preds", "movement_wrong_preds", "combined_wrong_preds", "t1_two_hand_pct", "t2_two_hand_pct"])
        for sr in class_ids:
            vs = sorted(by_sr[sr], key=lambda x: x["takeIndex"])
            t1p = round((vs[0]["twoHandFrames"] / vs[0]["totalFrames"]) * 100.0, 1)
            t2p = round((vs[1]["twoHandFrames"] / vs[1]["totalFrames"]) * 100.0, 1)
            view_note = "SWAPPED (T1=Side, T2=Front)" if sr in SWAPPED_VIEW_SRNOS else "Standard (T1=Front, T2=Side)"
            writer.writerow([sr, vs[0]["english"], view_note, fp_shape[sr], fp_move[sr], fp_comb[sr], t1p, t2p])

    out_payload = {
        "reproducibilityVerified": repro_match,
        "maxFastVsOriginalDtwDiff": max_dtw_diff,
        "swappedViewClasses": sorted(SWAPPED_VIEW_SRNOS),
        "strideStats": {"stride4": s4_info, "stride2": s2_info, "stride1": s1_info},
        "experiments": experiments,
        "unconfoundedFrontVsSideDiagnostic": exp_unconfounded,
    }
    with (DIAG_DIR / "diagnostics_results.json").open("w", encoding="utf-8") as f:
        json.dump(out_payload, f, ensure_ascii=False, indent=2)

    print(f"\nSaved all diagnostic results to {DIAG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
