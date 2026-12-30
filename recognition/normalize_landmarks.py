"""Normalize extracted MediaPipe hand landmarks for SignBridge.

Reads raw extracted landmark NPZ files from recognition/output/landmarks/
(leaving them completely untouched) and writes normalized NPZ files plus a
manifest.json into recognition/output/normalized/.

Normalization per detected hand in each frame:
1. Wrist-centered handshape coordinates:
   centered = landmarks - landmarks[wrist (0)]
   (So landmark 0 sits at (0, 0, 0) for every valid hand.)
2. Hand-scale normalization:
   palm_scale = ||landmarks[middle_mcp (9)] - landmarks[wrist (0)]||_2
   normalized_landmarks = centered / palm_scale
   (Uses a small epsilon guard to avoid division by zero.)
3. Relative movement preservation (without losing spatial motion):
   - `wrist_positions`: raw frame-normalized wrist (x, y, z)
   - `wrist_relative_to_mid`: (wrist - video_ref_center) / video_ref_scale
   - `wrist_velocity`: frame-to-frame wrist delta per second / video_ref_scale
     (NaN when either adjacent frame is missing that hand)

Missing hands stay explicitly NaN everywhere and are tracked with
`hand_present` (boolean). Handedness labels and confidence scores are
preserved verbatim.

Does not implement DTW, train any model, or modify original videos/JSON/app.
"""

import json
from pathlib import Path
import sys
import time

import numpy as np

RECOGNITION_DIR = Path(__file__).resolve().parent
INPUT_DIR = RECOGNITION_DIR / "output" / "landmarks"
INPUT_MANIFEST = INPUT_DIR / "manifest.json"
OUTPUT_DIR = RECOGNITION_DIR / "output" / "normalized"
OUTPUT_FILES_DIR = OUTPUT_DIR / "files"
OUTPUT_MANIFEST = OUTPUT_DIR / "manifest.json"

WRIST_IDX = 0
MIDDLE_MCP_IDX = 9
MIN_VALID_SCALE = 1e-6
SMALL_SCALE_WARN_THRESHOLD = 0.015


def normalize_video_npz(data):
    """Normalize one extracted video's landmark dictionary using pure NumPy."""
    timestamps_ms = data["timestamps_ms"].astype(np.int64)
    raw_landmarks = data["landmarks"].astype(np.float32)  # (N, 2, 21, 3)
    hand_present = data["hand_present"].astype(bool)      # (N, 2)
    hand_count = data["hand_count"].astype(np.int8)       # (N,)
    handedness_label = data["handedness_label"]           # (N, 2)
    handedness_score = data["handedness_score"].astype(np.float32)
    fps = np.float32(data["fps"])
    width = np.int32(data["width"])
    height = np.int32(data["height"])
    sr_no = np.int32(data["sr_no"])

    num_frames = raw_landmarks.shape[0]

    normalized_landmarks = np.full((num_frames, 2, 21, 3), np.nan, dtype=np.float32)
    palm_scale = np.full((num_frames, 2), np.nan, dtype=np.float32)
    scale_valid = np.zeros((num_frames, 2), dtype=bool)
    wrist_positions = np.full((num_frames, 2, 3), np.nan, dtype=np.float32)
    wrist_relative = np.full((num_frames, 2, 3), np.nan, dtype=np.float32)
    wrist_velocity = np.full((num_frames, 2, 3), np.nan, dtype=np.float32)

    invalid_scale_hands = 0
    small_scale_hands = 0

    # Step 1 & 2: Wrist-origin translation + palm-length scale normalization
    for t in range(num_frames):
        for s in range(2):
            if not hand_present[t, s]:
                continue

            hand = raw_landmarks[t, s]  # (21, 3)
            wrist = hand[WRIST_IDX]     # (3,)
            middle_mcp = hand[MIDDLE_MCP_IDX]

            wrist_positions[t, s] = wrist

            dist = float(np.linalg.norm(middle_mcp - wrist))
            if not np.isfinite(dist) or dist < MIN_VALID_SCALE:
                invalid_scale_hands += 1
                continue

            if dist < SMALL_SCALE_WARN_THRESHOLD:
                small_scale_hands += 1

            palm_scale[t, s] = np.float32(dist)
            scale_valid[t, s] = True
            normalized_landmarks[t, s] = (hand - wrist) / np.float32(dist)

    # Step 3: Preserve relative spatial movement using video-level median reference
    valid_wrists = wrist_positions[scale_valid]
    valid_scales = palm_scale[scale_valid]

    if valid_wrists.shape[0] > 0 and valid_scales.shape[0] > 0:
        video_ref_center = np.median(valid_wrists, axis=0).astype(np.float32)
        video_ref_scale = np.float32(max(float(np.median(valid_scales)), MIN_VALID_SCALE))

        for t in range(num_frames):
            for s in range(2):
                if not scale_valid[t, s]:
                    continue
                wrist_relative[t, s] = (
                    wrist_positions[t, s] - video_ref_center
                ) / video_ref_scale

        # Frame-to-frame normalized wrist velocity (per second)
        for t in range(1, num_frames):
            dt_sec = (timestamps_ms[t] - timestamps_ms[t - 1]) / 1000.0
            if dt_sec <= 0:
                continue
            for s in range(2):
                if scale_valid[t, s] and scale_valid[t - 1, s]:
                    wrist_velocity[t, s] = (
                        wrist_relative[t, s] - wrist_relative[t - 1, s]
                    ) / np.float32(dt_sec)
    else:
        video_ref_center = np.full(3, np.nan, dtype=np.float32)
        video_ref_scale = np.float32(np.nan)

    arrays = {
        "timestamps_ms": timestamps_ms,
        "normalized_landmarks": normalized_landmarks,
        "wrist_positions": wrist_positions,
        "wrist_relative_to_mid": wrist_relative,
        "wrist_velocity": wrist_velocity,
        "palm_scale": palm_scale,
        "scale_valid": scale_valid,
        "video_ref_center": video_ref_center,
        "video_ref_scale": video_ref_scale,
        "hand_present": hand_present,
        "hand_count": hand_count,
        "handedness_label": handedness_label,
        "handedness_score": handedness_score,
        "fps": fps,
        "width": width,
        "height": height,
        "sr_no": sr_no,
    }

    zero_hand_frames = int((hand_count == 0).sum())
    one_hand_frames = int((hand_count == 1).sum())
    two_hand_frames = int((hand_count == 2).sum())

    stats = {
        "totalFrames": num_frames,
        "zeroHandFrames": zero_hand_frames,
        "oneHandFrames": one_hand_frames,
        "twoHandFrames": two_hand_frames,
        "validScaledHands": int(scale_valid.sum()),
        "invalidScaleHands": invalid_scale_hands,
        "smallScaleHands": small_scale_hands,
        "videoRefScale": round(float(video_ref_scale), 6) if np.isfinite(video_ref_scale) else None,
        "videoRefCenter": (
            [round(float(x), 6) for x in video_ref_center]
            if np.isfinite(video_ref_center).all()
            else None
        ),
    }

    return arrays, stats


def verify_normalized_npz(npz_path, expected_frames):
    """Reload a normalized NPZ file and verify shapes, origin, scale, and NaN rules."""
    with np.load(str(npz_path), allow_pickle=False) as d:
        required = {
            "timestamps_ms",
            "normalized_landmarks",
            "wrist_positions",
            "wrist_relative_to_mid",
            "wrist_velocity",
            "palm_scale",
            "scale_valid",
            "video_ref_center",
            "video_ref_scale",
            "hand_present",
            "hand_count",
            "handedness_label",
            "handedness_score",
            "fps",
            "width",
            "height",
            "sr_no",
        }
        missing = required - set(d.files)
        if missing:
            raise ValueError(f"{npz_path.name} missing keys: {sorted(missing)}")

        nlms = d["normalized_landmarks"]
        valid = d["scale_valid"]
        present = d["hand_present"]
        wrist_rel = d["wrist_relative_to_mid"]
        vel = d["wrist_velocity"]
        ts = d["timestamps_ms"]

        if ts.shape != (expected_frames,):
            raise ValueError(f"{npz_path.name} bad timestamps shape: {ts.shape}")
        if nlms.shape != (expected_frames, 2, 21, 3):
            raise ValueError(f"{npz_path.name} bad normalized_landmarks shape: {nlms.shape}")
        if wrist_rel.shape != (expected_frames, 2, 3):
            raise ValueError(f"{npz_path.name} bad wrist_relative_to_mid shape: {wrist_rel.shape}")
        if vel.shape != (expected_frames, 2, 3):
            raise ValueError(f"{npz_path.name} bad wrist_velocity shape: {vel.shape}")

        if valid.any():
            # Wrist landmark (index 0) must sit at origin (0, 0, 0)
            wrist_origin = nlms[:, :, WRIST_IDX, :][valid]
            if not np.allclose(wrist_origin, 0.0, atol=1e-6):
                raise ValueError(f"{npz_path.name} wrist not centered at origin")

            # Distance from wrist (0) to middle MCP (9) must equal 1.0
            mid_vec = nlms[:, :, MIDDLE_MCP_IDX, :][valid]
            mid_dist = np.linalg.norm(mid_vec, axis=-1)
            if not np.allclose(mid_dist, 1.0, atol=1e-5):
                raise ValueError(f"{npz_path.name} palm scale not normalized to 1.0")

            if not np.isfinite(nlms[valid]).all():
                raise ValueError(f"{npz_path.name} contains non-finite normalized values")
            if not np.isfinite(wrist_rel[valid]).all():
                raise ValueError(f"{npz_path.name} contains non-finite relative wrist values")

        if (~valid).any():
            if not np.isnan(nlms[~valid]).all():
                raise ValueError(f"{npz_path.name} missing/invalid hands must stay NaN")
            if not np.isnan(wrist_rel[~valid]).all():
                raise ValueError(f"{npz_path.name} missing/invalid wrists must stay NaN")

        # Absent detections must never be marked scale_valid
        if (valid & ~present).any():
            raise ValueError(f"{npz_path.name} has scale_valid True where hand_present is False")


def main():
    if not INPUT_MANIFEST.is_file():
        print(f"ERROR: Input manifest not found: {INPUT_MANIFEST}", file=sys.stderr)
        return 1

    with INPUT_MANIFEST.open("r", encoding="utf-8") as f:
        input_manifest = json.load(f)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILES_DIR.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    output_videos = []
    failed_videos = []
    verified_count = 0

    for entry in input_manifest["videos"]:
        src_path = INPUT_DIR / entry["landmarkFile"]
        dst_name = Path(entry["landmarkFile"]).name
        dst_path = OUTPUT_FILES_DIR / dst_name
        rel_dst_path = f"files/{dst_name}"

        if not src_path.is_file():
            failed_videos.append(
                {"id": entry["id"], "error": f"Missing source NPZ: {src_path}"}
            )
            continue

        try:
            with np.load(str(src_path), allow_pickle=False) as raw_data:
                arrays, stats = normalize_video_npz(raw_data)

            np.savez_compressed(str(dst_path), **arrays)
            verify_normalized_npz(dst_path, stats["totalFrames"])
            verified_count += 1

            output_videos.append(
                {
                    "id": entry["id"],
                    "srNo": entry["srNo"],
                    "takeIndex": entry["takeIndex"],
                    "english": entry["english"],
                    "marathi": entry["marathi"],
                    "islGloss": entry["islGloss"],
                    "sourceFilename": entry["sourceFilename"],
                    "rawLandmarkFile": f"../landmarks/{entry['landmarkFile']}",
                    "normalizedFile": rel_dst_path,
                    "npzSizeBytes": dst_path.stat().st_size,
                    "fps": entry["fps"],
                    "width": entry["width"],
                    "height": entry["height"],
                    "durationSec": entry["durationSec"],
                    "duplicateHandednessFrames": entry.get("duplicateHandednessFrames", 0),
                    **stats,
                }
            )
        except Exception as exc:
            failed_videos.append({"id": entry["id"], "error": str(exc)})

    total_frames = sum(v["totalFrames"] for v in output_videos)
    total_zero = sum(v["zeroHandFrames"] for v in output_videos)
    total_one = sum(v["oneHandFrames"] for v in output_videos)
    total_two = sum(v["twoHandFrames"] for v in output_videos)
    total_valid_hands = sum(v["validScaledHands"] for v in output_videos)
    total_invalid_scale = sum(v["invalidScaleHands"] for v in output_videos)
    total_small_scale = sum(v["smallScaleHands"] for v in output_videos)
    total_dup_handedness = sum(v["duplicateHandednessFrames"] for v in output_videos)
    total_bytes = sum(v["npzSizeBytes"] for v in output_videos)

    summary = {
        "method": {
            "referenceOrigin": "Wrist landmark (index 0) translated to (0, 0, 0) per hand per frame",
            "scaleReference": "3D Euclidean distance from wrist (index 0) to middle finger MCP (index 9)",
            "minValidScaleEpsilon": MIN_VALID_SCALE,
            "movementPreservation": "Raw wrist_positions plus video-median-centered, scale-normalized wrist_relative_to_mid and frame-to-frame wrist_velocity",
            "handednessHandling": "Slots preserved (0=Left, 1=Right) without destructive mirroring; handedness_label and handedness_score retained verbatim",
            "missingHandHandling": "Missing/invalid hands kept explicitly as NaN across all coordinate/velocity arrays and flagged False in hand_present/scale_valid",
        },
        "totalVideosTargeted": len(input_manifest["videos"]),
        "videosNormalizedSuccessfully": len(output_videos),
        "videosVerifiedReloaded": verified_count,
        "videosFailed": len(failed_videos),
        "totalSentenceClasses": len({v["srNo"] for v in output_videos}),
        "totalFrames": total_frames,
        "zeroHandFrames": total_zero,
        "oneHandFrames": total_one,
        "twoHandFrames": total_two,
        "totalValidScaledHands": total_valid_hands,
        "totalInvalidScaleHands": total_invalid_scale,
        "totalSmallScaleHandsUnder0_015": total_small_scale,
        "duplicateHandednessFrames": total_dup_handedness,
        "totalNormalizedSizeMB": round(total_bytes / (1024 * 1024), 2),
        "elapsedSeconds": round(time.time() - start_time, 2),
    }

    manifest = {
        "summary": summary,
        "failedVideos": failed_videos,
        "videos": output_videos,
    }

    with OUTPUT_MANIFEST.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("=== NORMALIZATION REPORT ===")
    print(f"Videos normalized successfully: {summary['videosNormalizedSuccessfully']} / {summary['totalVideosTargeted']}")
    print(f"Videos reloaded & verified:     {summary['videosVerifiedReloaded']}")
    print(f"Failed videos:                  {summary['videosFailed']}")
    print(f"Total frames:                   {summary['totalFrames']}")
    print(f"Frames with 0 / 1 / 2 hands:    {total_zero} / {total_one} / {total_two}")
    print(f"Valid scaled hand instances:    {total_valid_hands}")
    print(f"Invalid scale (<1e-6) hands:    {total_invalid_scale}")
    print(f"Small scale (<0.015) hands:     {total_small_scale}")
    print(f"Duplicate-handedness frames:    {total_dup_handedness}")
    print(f"Total normalized NPZ size:      {summary['totalNormalizedSizeMB']:.2f} MB")
    print(f"Elapsed time:                   {summary['elapsedSeconds']:.2f} s")
    print(f"Manifest saved to:              {OUTPUT_MANIFEST}")

    if failed_videos:
        print("\n=== FAILED VIDEOS ===")
        for fv in failed_videos:
            print(f"  {fv['id']}: {fv['error']}")

    return 0 if not failed_videos else 1


if __name__ == "__main__":
    raise SystemExit(main())
