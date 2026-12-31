"""Single-video experimental ISL recognition inference for SignBridge.

Usage:
    recognition/.venv/Scripts/python.exe recognition/predict_sign.py <video_path>

Reuses the existing MediaPipe Tasks API models, hand/pose helper functions,
normalization, combined shoulder-relative coordinates, and DTW implementation
from this repository without modifying any saved dataset or landmark files.

Compares strictly against the 73 front-facing reference recordings listed in
recognition/output/combined_landmarks/manifest.json (verified against
recognition/output/viewpoint_metadata.json). The 5 side-only classes
(4, 8, 43, 53, 64) are excluded.

Outputs a single JSON object prefixed by `SIGNBRIDGE_RESULT:` on stdout.
"""

import json
from pathlib import Path
import sys
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

RECOGNITION_DIR = Path(__file__).resolve().parent
HAND_MODEL_PATH = RECOGNITION_DIR / "models" / "hand_landmarker.task"
POSE_MODEL_PATH = RECOGNITION_DIR / "models" / "pose_landmarker_full.task"
VIEWPOINT_METADATA_PATH = RECOGNITION_DIR / "output" / "viewpoint_metadata.json"
COMBINED_DIR = RECOGNITION_DIR / "output" / "combined_landmarks"
COMBINED_MANIFEST_PATH = COMBINED_DIR / "manifest.json"

# Safely reuse existing repository functions (all guarded by __main__ checks)
sys.path.insert(0, str(RECOGNITION_DIR))
sys.path.insert(0, str(RECOGNITION_DIR / "output" / "dtw_baseline"))
sys.path.insert(0, str(RECOGNITION_DIR / "output" / "dtw_diagnostics"))

from combine_landmarks import combine_one_video  # noqa: E402
from evaluate_dtw import (  # noqa: E402
    TEMPORAL_STRIDE,
    compute_pair_cost_matrices,
    resolve_duplicate_handedness_in_memory,
)
from extract_landmarks import assign_hand_slots  # noqa: E402
from normalize_landmarks import normalize_video_npz  # noqa: E402
from run_diagnostics import dtw_fast_antidiagonal  # noqa: E402

RESULT_PREFIX = "SIGNBRIDGE_RESULT:"

# Conservative rejection thresholds (NOT calibrated probabilities/percentages)
MIN_SAMPLED_FRAMES = 8
MIN_HAND_DETECTION_RATIO = 0.30
MAX_ACCEPTABLE_DTW_DISTANCE = 0.58
STRONG_DISTANCE_CUTOFF = 0.25
MODERATE_DISTANCE_CUTOFF = 0.45
MIN_ACCEPTABLE_MARGIN = 0.08
STRONG_MARGIN_CUTOFF = 0.15

UNRECOGNIZED_MESSAGE = "Unable to recognize this sign. Please try again."


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def emit_json(payload):
    """Print the final JSON result as ASCII-safe JSON on a dedicated stdout line.

    Using ensure_ascii=True emits Marathi Devanagari characters as \\uXXXX
    escapes so Windows cp1252 consoles never raise UnicodeEncodeError.
    JavaScript JSON.parse() restores the exact original Unicode text.
    """
    print(RESULT_PREFIX + json.dumps(payload, ensure_ascii=True), flush=True)


def extract_query_hand_and_pose(video_path):
    """Extract hand + pose landmarks from a single video at TEMPORAL_STRIDE.

    Sampling every TEMPORAL_STRIDE-th frame matches the DTW baseline rate
    (~6.25 FPS for 25 FPS videos) and keeps single-video CPU latency low.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Could not decode the uploaded video file.")

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    # Guard against missing or bogus FPS metadata common in WebM recordings
    fps = raw_fps if 1.0 <= raw_fps <= 120.0 else 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    hand_bytes = HAND_MODEL_PATH.read_bytes()
    pose_bytes = POSE_MODEL_PATH.read_bytes()

    hand_options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=hand_bytes),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    pose_options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=pose_bytes),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )

    timestamps = []
    hand_lms_rows = []
    hand_pres_rows = []
    hand_counts = []
    hand_label_rows = []
    hand_score_rows = []

    pose_lms_rows = []
    pose_vis_rows = []
    pose_pres_rows = []
    pose_present_rows = []

    total_video_frames = 0
    last_timestamp_ms = -1

    try:
        with vision.HandLandmarker.create_from_options(hand_options) as hand_lm, \
             vision.PoseLandmarker.create_from_options(pose_options) as pose_lm:
            while True:
                ret, frame_bgr = cap.read()
                if not ret:
                    break

                frame_index = total_video_frames
                total_video_frames += 1

                if frame_index % TEMPORAL_STRIDE != 0:
                    continue

                # Use deterministic frame-index timestamps matching extract_landmarks.py
                # (avoids decoder-specific CAP_PROP_POS_MSEC differences between Windows & Linux)
                timestamp_ms = int(round((frame_index / fps) * 1000))
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + int(round((TEMPORAL_STRIDE / fps) * 1000))
                last_timestamp_ms = timestamp_ms

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

                # --- Hand detection ---
                h_res = hand_lm.detect_for_video(mp_image, timestamp_ms)
                detected_count = min(len(h_res.hand_landmarks), 2)

                f_hlms = np.full((2, 21, 3), np.nan, dtype=np.float32)
                f_hpres = np.zeros(2, dtype=bool)
                f_hlabels = ["", ""]
                f_hscores = np.full(2, np.nan, dtype=np.float32)

                if detected_count > 0:
                    assigned, _ = assign_hand_slots(h_res.hand_landmarks, h_res.handedness)
                    for slot in range(2):
                        if assigned[slot] is None:
                            continue
                        lms, label, score = assigned[slot]
                        f_hpres[slot] = True
                        f_hlabels[slot] = label
                        f_hscores[slot] = score
                        for lm_idx, lm in enumerate(lms[:21]):
                            f_hlms[slot, lm_idx, 0] = lm.x
                            f_hlms[slot, lm_idx, 1] = lm.y
                            f_hlms[slot, lm_idx, 2] = lm.z

                # --- Pose detection ---
                p_res = pose_lm.detect_for_video(mp_image, timestamp_ms)
                f_plms = np.full((33, 3), np.nan, dtype=np.float32)
                f_pvis = np.full(33, np.nan, dtype=np.float32)
                f_ppres = np.full(33, np.nan, dtype=np.float32)
                p_detected = bool(p_res.pose_landmarks and len(p_res.pose_landmarks) > 0)

                if p_detected:
                    lms = p_res.pose_landmarks[0]
                    for lm_idx, lm in enumerate(lms[:33]):
                        f_plms[lm_idx, 0] = lm.x
                        f_plms[lm_idx, 1] = lm.y
                        f_plms[lm_idx, 2] = lm.z
                        f_pvis[lm_idx] = (
                            float(lm.visibility) if lm.visibility is not None else np.nan
                        )
                        f_ppres[lm_idx] = (
                            float(lm.presence) if lm.presence is not None else np.nan
                        )

                timestamps.append(timestamp_ms)
                hand_lms_rows.append(f_hlms)
                hand_pres_rows.append(f_hpres)
                hand_counts.append(detected_count)
                hand_label_rows.append(f_hlabels)
                hand_score_rows.append(f_hscores)

                pose_lms_rows.append(f_plms)
                pose_vis_rows.append(f_pvis)
                pose_pres_rows.append(f_ppres)
                pose_present_rows.append(p_detected)
    finally:
        cap.release()

    if len(timestamps) == 0:
        raise RuntimeError("No readable video frames were found.")

    raw_hand = {
        "timestamps_ms": np.array(timestamps, dtype=np.int64),
        "landmarks": np.stack(hand_lms_rows, axis=0).astype(np.float32),
        "hand_present": np.stack(hand_pres_rows, axis=0).astype(bool),
        "hand_count": np.array(hand_counts, dtype=np.int8),
        "handedness_label": np.array(hand_label_rows, dtype="U8"),
        "handedness_score": np.stack(hand_score_rows, axis=0).astype(np.float32),
        "fps": np.float32(fps),
        "width": np.int32(width),
        "height": np.int32(height),
        "sr_no": np.int32(-1),
    }

    raw_pose = {
        "timestamps_ms": np.array(timestamps, dtype=np.int64),
        "pose_landmarks": np.stack(pose_lms_rows, axis=0).astype(np.float32),
        "visibility": np.stack(pose_vis_rows, axis=0).astype(np.float32),
        "presence": np.stack(pose_pres_rows, axis=0).astype(np.float32),
        "pose_present": np.array(pose_present_rows, dtype=bool),
        "fps": np.float32(fps),
        "width": np.int32(width),
        "height": np.int32(height),
        "sr_no": np.int32(-1),
    }

    return raw_hand, raw_pose, total_video_frames


def to_dtw_features(combined_arrays, already_strided=False):
    """Build baseline DTW feature dictionary from a combined_landmarks dict.

    Preserves missing hands explicitly as NaN, fixes duplicate-handedness
    frames in memory using the existing evaluate_dtw helper, and recomputes
    wrist velocity on the strided frames so query and reference always share
    the exact same time step (fixing the 40 ms vs 160 ms dt mismatch).
    """
    baseline_view = {
        "normalized_landmarks": combined_arrays["hand_normalized_landmarks"],
        "wrist_positions": combined_arrays["hand_wrist_positions"],
        "wrist_relative_to_mid": combined_arrays["hand_wrist_relative_to_mid"],
        "wrist_velocity": combined_arrays["hand_wrist_velocity"],
        "scale_valid": combined_arrays["hand_scale_valid"],
        "handedness_label": combined_arrays["handedness_label"],
    }
    nlms, wrel, _, valid, _, _ = resolve_duplicate_handedness_in_memory(
        baseline_view
    )
    ts_all = combined_arrays["timestamps_ms"].astype(np.int64)

    if already_strided:
        idx = np.arange(nlms.shape[0])
    else:
        idx = np.arange(0, nlms.shape[0], TEMPORAL_STRIDE)

    shape = nlms[idx].reshape(len(idx), 2, 63).astype(np.float32)
    pos = wrel[idx].astype(np.float32)
    ts = ts_all[idx]
    hand_valid = valid[idx].astype(bool)

    # Recompute velocity identically across the sampled frames (never zero-fill gaps)
    vel = np.full_like(pos, np.nan)
    for t in range(1, len(idx)):
        dt_sec = (ts[t] - ts[t - 1]) / 1000.0
        if dt_sec <= 0:
            continue
        inv_dt = np.float32(1.0 / dt_sec)
        for s in range(2):
            if hand_valid[t, s] and hand_valid[t - 1, s]:
                vel[t, s] = (pos[t, s] - pos[t - 1, s]) * inv_dt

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
        "sampled_frames": int(len(idx)),
    }


def classify_match_reliability(best_dist, margin):
    """Return (recognized, uncertaintyLabel, reason) using conservative rules.

    Note: DTW distance and margin are NOT calibrated probabilities.
    """
    if best_dist > MAX_ACCEPTABLE_DTW_DISTANCE:
        return (
            False,
            "Unreliable (high distance)",
            "Best match distance exceeded the experimental reliability threshold.",
        )

    if best_dist > STRONG_DISTANCE_CUTOFF and margin < MIN_ACCEPTABLE_MARGIN:
        return (
            False,
            "Unreliable (ambiguous)",
            "Multiple reference sentences were too close to distinguish reliably.",
        )

    if best_dist <= STRONG_DISTANCE_CUTOFF and margin >= STRONG_MARGIN_CUTOFF:
        return True, "Strong match (experimental)", ""

    if best_dist <= MODERATE_DISTANCE_CUTOFF and margin >= MIN_ACCEPTABLE_MARGIN:
        return True, "Moderate match (experimental)", ""

    return True, "Weak match — verify carefully (experimental)", ""


def main():
    t0 = time.time()

    if len(sys.argv) < 2:
        emit_json(
            {
                "ok": False,
                "recognized": False,
                "message": "No video path was provided to the recognition script.",
            }
        )
        return 1

    video_path = Path(sys.argv[1])
    if not video_path.is_file():
        emit_json(
            {
                "ok": False,
                "recognized": False,
                "message": "Uploaded video file could not be accessed.",
            }
        )
        return 1

    # Load verified front-facing reference list strictly from metadata
    vp_data = json.loads(VIEWPOINT_METADATA_PATH.read_text(encoding="utf-8"))
    allowed_front_keys = {
        (v["srNo"], v["sourceFilename"])
        for v in vp_data["videos"]
        if v.get("viewpoint") == "front"
    }

    combined_manifest = json.loads(COMBINED_MANIFEST_PATH.read_text(encoding="utf-8"))
    references = [
        entry
        for entry in combined_manifest["videos"]
        if (entry["srNo"], entry["sourceFilename"]) in allowed_front_keys
    ]

    try:
        raw_hand, raw_pose, total_video_frames = extract_query_hand_and_pose(video_path)
    except Exception as exc:
        print(f"Video processing error: {exc}", file=sys.stderr, flush=True)
        emit_json(
            {
                "ok": False,
                "recognized": False,
                "message": UNRECOGNIZED_MESSAGE,
                "reason": "Could not process the uploaded video file.",
            }
        )
        return 1

    # Reuse existing normalization and shoulder-relative combination pipeline
    norm_hand, _ = normalize_video_npz(raw_hand)
    combined_query, _ = combine_one_video(norm_hand, raw_pose)
    query_feats = to_dtw_features(combined_query, already_strided=True)

    sampled_frames = query_feats["sampled_frames"]
    frames_with_hand = int((combined_query["hand_count"] > 0).sum())
    hand_detection_ratio = frames_with_hand / sampled_frames if sampled_frames else 0.0
    valid_shoulder_frames = int(combined_query["shoulder_valid"].sum())

    diagnostics = {
        "totalVideoFrames": total_video_frames,
        "sampledFrames": sampled_frames,
        "framesWithHands": frames_with_hand,
        "handDetectionRatio": round(hand_detection_ratio, 3),
        "validShoulderFrames": valid_shoulder_frames,
        "referenceCount": len(references),
    }

    # Early conservative rejection for insufficient frames or missing hands
    if sampled_frames < MIN_SAMPLED_FRAMES:
        emit_json(
            {
                "ok": True,
                "recognized": False,
                "message": UNRECOGNIZED_MESSAGE,
                "uncertaintyLabel": "Insufficient video length",
                "reason": f"Only {sampled_frames} sampled frames were read (minimum {MIN_SAMPLED_FRAMES} required).",
                "diagnostics": diagnostics,
                "topMatches": [],
                "elapsedSec": round(time.time() - t0, 2),
            }
        )
        return 0

    if hand_detection_ratio < MIN_HAND_DETECTION_RATIO:
        emit_json(
            {
                "ok": True,
                "recognized": False,
                "message": UNRECOGNIZED_MESSAGE,
                "uncertaintyLabel": "Insufficient hand detection",
                "reason": (
                    f"Hands were detected in only {frames_with_hand}/{sampled_frames} "
                    f"sampled frames ({hand_detection_ratio * 100:.1f}%)."
                ),
                "diagnostics": diagnostics,
                "topMatches": [],
                "elapsedSec": round(time.time() - t0, 2),
            }
        )
        return 0

    # Compare query against all 73 front-facing combined landmark references
    scored = []
    for entry in references:
        ref_path = COMBINED_DIR / entry["combinedFile"]
        with np.load(str(ref_path), allow_pickle=False) as ref_npz:
            ref_arrays = {k: ref_npz[k] for k in ref_npz.files}
        ref_feats = to_dtw_features(ref_arrays, already_strided=False)

        _, _, combined_cost = compute_pair_cost_matrices(query_feats, ref_feats)
        dist = dtw_fast_antidiagonal(combined_cost)

        scored.append(
            {
                "srNo": entry["srNo"],
                "english": entry["english"],
                "marathi": entry["marathi"],
                "islGloss": entry["islGloss"],
                "distance": round(float(dist), 4),
            }
        )

    scored.sort(key=lambda item: item["distance"])
    best = scored[0]
    second = scored[1] if len(scored) > 1 else None
    margin = round(float(second["distance"] - best["distance"]), 4) if second else 0.0

    recognized, uncertainty_label, reject_reason = classify_match_reliability(
        best["distance"], margin
    )

    payload = {
        "ok": True,
        "recognized": recognized,
        "message": (
            "Experimental match found."
            if recognized
            else UNRECOGNIZED_MESSAGE
        ),
        "uncertaintyLabel": uncertainty_label,
        "reason": reject_reason,
        "distance": best["distance"],
        "margin": margin,
        "match": best if recognized else None,
        "topMatches": scored[:5],
        "diagnostics": diagnostics,
        "elapsedSec": round(time.time() - t0, 2),
    }

    emit_json(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
