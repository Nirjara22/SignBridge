"""Extract MediaPipe hand landmarks from all 147 unique SignBridge videos.

Reads src/data/isl-sentences.json (which already excludes the 5 exact
SHA-256 duplicate files), processes each unique MP4 video in dataset-source/
using the MediaPipe Tasks API (HandLandmarker, RunningMode.VIDEO), and saves
compact compressed NumPy (.npz) files plus a manifest.json inside
recognition/output/landmarks/.

Does not modify any original video or Next.js file.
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
PROJECT_ROOT = RECOGNITION_DIR.parent
DATASET_JSON = PROJECT_ROOT / "src" / "data" / "isl-sentences.json"
DATASET_DIR = PROJECT_ROOT / "dataset-source"
MODEL_PATH = RECOGNITION_DIR / "models" / "hand_landmarker.task"
OUTPUT_DIR = RECOGNITION_DIR / "output" / "landmarks"
FILES_DIR = OUTPUT_DIR / "files"
MANIFEST_PATH = OUTPUT_DIR / "manifest.json"


def assign_hand_slots(hand_landmarks_list, handedness_list):
    """Map up to 2 detected hands to stable slots (0=Left, 1=Right).

    If MediaPipe assigns the same handedness label to both detections in a
    single frame, the second hand is placed into the remaining free slot and
    `had_duplicate_label` is returned as True so it is explicitly tracked.
    """
    assigned = [None, None]
    had_duplicate_label = False

    for idx, landmarks in enumerate(hand_landmarks_list[:2]):
        label = ""
        score = float("nan")
        if handedness_list and idx < len(handedness_list) and handedness_list[idx]:
            cat = handedness_list[idx][0]
            label = str(cat.category_name or "")
            score = float(cat.score)

        preferred = 0 if label == "Left" else (1 if label == "Right" else idx)
        if assigned[preferred] is None:
            assigned[preferred] = (landmarks, label, score)
        else:
            had_duplicate_label = True
            fallback = 1 - preferred
            if assigned[fallback] is None:
                assigned[fallback] = (landmarks, label, score)

    return assigned, had_duplicate_label


def process_video(video_path, model_bytes, sr_no):
    """Run MediaPipe HandLandmarker in VIDEO mode on one video and return arrays + stats."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    timestamps = []
    landmarks_rows = []
    present_rows = []
    hand_counts = []
    label_rows = []
    score_rows = []

    zero_hand_frames = 0
    one_hand_frames = 0
    two_hand_frames = 0
    duplicate_handedness_frames = 0
    incomplete_landmark_frames = 0

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            frame_index = 0
            while True:
                ret, frame_bgr = cap.read()
                if not ret:
                    break

                # Strictly increasing timestamp in milliseconds for VIDEO mode
                timestamp_ms = int(round((frame_index / fps) * 1000))
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                detected_count = min(len(result.hand_landmarks), 2)

                frame_landmarks = np.full((2, 21, 3), np.nan, dtype=np.float32)
                frame_present = np.zeros(2, dtype=bool)
                frame_labels = ["", ""]
                frame_scores = np.full(2, np.nan, dtype=np.float32)

                if detected_count == 0:
                    zero_hand_frames += 1
                else:
                    if detected_count == 1:
                        one_hand_frames += 1
                    else:
                        two_hand_frames += 1

                    assigned, had_dup = assign_hand_slots(
                        result.hand_landmarks, result.handedness
                    )
                    if had_dup:
                        duplicate_handedness_frames += 1

                    for slot in range(2):
                        if assigned[slot] is None:
                            continue
                        lms, label, score = assigned[slot]
                        frame_present[slot] = True
                        frame_labels[slot] = label
                        frame_scores[slot] = score

                        if len(lms) != 21:
                            incomplete_landmark_frames += 1

                        for lm_idx, lm in enumerate(lms[:21]):
                            frame_landmarks[slot, lm_idx, 0] = lm.x
                            frame_landmarks[slot, lm_idx, 1] = lm.y
                            frame_landmarks[slot, lm_idx, 2] = lm.z

                timestamps.append(timestamp_ms)
                landmarks_rows.append(frame_landmarks)
                present_rows.append(frame_present)
                hand_counts.append(detected_count)
                label_rows.append(frame_labels)
                score_rows.append(frame_scores)

                frame_index += 1
    finally:
        cap.release()

    total_frames = len(timestamps)
    if total_frames == 0:
        raise RuntimeError(f"Video yielded 0 readable frames: {video_path}")

    arrays = {
        "timestamps_ms": np.array(timestamps, dtype=np.int64),
        "landmarks": np.stack(landmarks_rows, axis=0).astype(np.float32),
        "hand_present": np.stack(present_rows, axis=0).astype(bool),
        "hand_count": np.array(hand_counts, dtype=np.int8),
        "handedness_label": np.array(label_rows, dtype="U8"),
        "handedness_score": np.stack(score_rows, axis=0).astype(np.float32),
        "fps": np.float32(fps),
        "width": np.int32(width),
        "height": np.int32(height),
        "sr_no": np.int32(sr_no),
    }

    frames_with_hands = one_hand_frames + two_hand_frames
    detection_rate = (frames_with_hands / total_frames) * 100.0
    duration_sec = total_frames / fps

    stats = {
        "fps": round(fps, 3),
        "width": width,
        "height": height,
        "durationSec": round(duration_sec, 3),
        "totalFrames": total_frames,
        "zeroHandFrames": zero_hand_frames,
        "oneHandFrames": one_hand_frames,
        "twoHandFrames": two_hand_frames,
        "framesWithAnyHand": frames_with_hands,
        "detectionRatePercent": round(detection_rate, 2),
        "duplicateHandednessFrames": duplicate_handedness_frames,
        "incompleteLandmarkFrames": incomplete_landmark_frames,
    }

    return arrays, stats


def verify_npz(npz_path, expected_frames):
    """Reload a saved NPZ file and verify shapes, dtypes, and NaN/finite consistency."""
    with np.load(str(npz_path), allow_pickle=False) as data:
        required = {
            "timestamps_ms",
            "landmarks",
            "hand_present",
            "hand_count",
            "handedness_label",
            "handedness_score",
            "fps",
            "width",
            "height",
            "sr_no",
        }
        missing_keys = required - set(data.files)
        if missing_keys:
            raise ValueError(f"{npz_path.name} missing keys: {sorted(missing_keys)}")

        ts = data["timestamps_ms"]
        lms = data["landmarks"]
        present = data["hand_present"]
        counts = data["hand_count"]

        if ts.shape != (expected_frames,):
            raise ValueError(f"{npz_path.name} bad timestamps shape: {ts.shape}")
        if lms.shape != (expected_frames, 2, 21, 3):
            raise ValueError(f"{npz_path.name} bad landmarks shape: {lms.shape}")
        if present.shape != (expected_frames, 2):
            raise ValueError(f"{npz_path.name} bad hand_present shape: {present.shape}")
        if not np.all(counts == present.sum(axis=1)):
            raise ValueError(f"{npz_path.name} hand_count mismatch with hand_present")

        if present.any() and not np.isfinite(lms[present]).all():
            raise ValueError(f"{npz_path.name} has non-finite values where hand_present is True")
        if (~present).any() and not np.isnan(lms[~present]).all():
            raise ValueError(f"{npz_path.name} has non-NaN values where hand_present is False")


def main():
    if not DATASET_JSON.is_file():
        print(f"ERROR: Dataset JSON not found: {DATASET_JSON}", file=sys.stderr)
        return 1
    if not MODEL_PATH.is_file():
        print(f"ERROR: Model file not found: {MODEL_PATH}", file=sys.stderr)
        return 1

    with DATASET_JSON.open("r", encoding="utf-8") as f:
        sentences = json.load(f)

    # Build ordered list of unique video tasks from isl-sentences.json
    tasks = []
    seen_filenames = set()
    for record in sentences:
        for take_idx, filename in enumerate(record["videos"], start=1):
            if filename in seen_filenames:
                continue
            seen_filenames.add(filename)
            tasks.append(
                {
                    "srNo": record["srNo"],
                    "takeIndex": take_idx,
                    "english": record["english"],
                    "marathi": record["marathi"],
                    "islGloss": record["islGloss"],
                    "filename": filename,
                }
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FILES_DIR.mkdir(parents=True, exist_ok=True)

    model_bytes = MODEL_PATH.read_bytes()

    print(f"Starting landmark extraction for {len(tasks)} unique videos...")
    print(f"MediaPipe version: {mp.__version__} | OpenCV version: {cv2.__version__}")
    print(f"Output directory: {OUTPUT_DIR}", flush=True)

    start_time = time.time()
    manifest_videos = []
    failed_videos = []
    verified_count = 0

    for idx, task in enumerate(tasks, start=1):
        video_path = DATASET_DIR / task["filename"]
        npz_name = f"sr{task['srNo']:03d}_take{task['takeIndex']}.npz"
        npz_path = FILES_DIR / npz_name
        rel_npz_path = f"files/{npz_name}"

        if not video_path.is_file():
            failed_videos.append(
                {
                    "srNo": task["srNo"],
                    "filename": task["filename"],
                    "error": "Video file not found in dataset-source/",
                }
            )
            print(f"[{idx}/{len(tasks)}] FAILED (missing): {task['filename']}", flush=True)
            continue

        try:
            arrays, stats = process_video(video_path, model_bytes, task["srNo"])
            np.savez_compressed(str(npz_path), **arrays)
            verify_npz(npz_path, stats["totalFrames"])
            verified_count += 1

            manifest_videos.append(
                {
                    "id": f"sr{task['srNo']:03d}_take{task['takeIndex']}",
                    "srNo": task["srNo"],
                    "takeIndex": task["takeIndex"],
                    "english": task["english"],
                    "marathi": task["marathi"],
                    "islGloss": task["islGloss"],
                    "sourceFilename": task["filename"],
                    "landmarkFile": rel_npz_path,
                    "npzSizeBytes": npz_path.stat().st_size,
                    **stats,
                }
            )
        except Exception as exc:
            failed_videos.append(
                {
                    "srNo": task["srNo"],
                    "filename": task["filename"],
                    "error": str(exc),
                }
            )
            print(f"[{idx}/{len(tasks)}] FAILED: {task['filename']} -> {exc}", flush=True)
            continue

        if idx == 1 or idx % 10 == 0 or idx == len(tasks):
            elapsed = time.time() - start_time
            print(
                f"[{idx}/{len(tasks)}] {task['filename']} -> "
                f"{stats['totalFrames']} frames, {stats['detectionRatePercent']:.1f}% detected "
                f"({elapsed:.1f}s elapsed)",
                flush=True,
            )

    # Aggregate summary metrics
    total_frames = sum(v["totalFrames"] for v in manifest_videos)
    total_zero = sum(v["zeroHandFrames"] for v in manifest_videos)
    total_one = sum(v["oneHandFrames"] for v in manifest_videos)
    total_two = sum(v["twoHandFrames"] for v in manifest_videos)
    total_any = total_one + total_two
    total_dup_handedness = sum(v["duplicateHandednessFrames"] for v in manifest_videos)
    total_incomplete = sum(v["incompleteLandmarkFrames"] for v in manifest_videos)
    total_npz_bytes = sum(v["npzSizeBytes"] for v in manifest_videos)

    per_video_avg_rate = (
        sum(v["detectionRatePercent"] for v in manifest_videos) / len(manifest_videos)
        if manifest_videos
        else 0.0
    )
    frame_weighted_rate = (
        (total_any / total_frames) * 100.0 if total_frames > 0 else 0.0
    )

    lowest_videos = sorted(
        manifest_videos, key=lambda v: v["detectionRatePercent"]
    )[:5]

    summary = {
        "mediaPipeVersion": mp.__version__,
        "modelFile": "recognition/models/hand_landmarker.task",
        "runningMode": "VIDEO",
        "numHands": 2,
        "coordinateFormat": "landmarks shape (N, 2, 21, 3) float32; slot 0=Left, slot 1=Right; NaN when absent",
        "totalVideosTargeted": len(tasks),
        "videosProcessedSuccessfully": len(manifest_videos),
        "videosVerifiedReloaded": verified_count,
        "videosFailed": len(failed_videos),
        "totalSentenceClasses": len({v["srNo"] for v in manifest_videos}),
        "totalFramesProcessed": total_frames,
        "zeroHandFrames": total_zero,
        "oneHandFrames": total_one,
        "twoHandFrames": total_two,
        "framesWithAtLeastOneHand": total_any,
        "averageDetectionRatePerVideoPercent": round(per_video_avg_rate, 2),
        "overallFrameDetectionRatePercent": round(frame_weighted_rate, 2),
        "duplicateHandednessFrames": total_dup_handedness,
        "incompleteLandmarkFrames": total_incomplete,
        "totalLandmarkSizeMB": round(total_npz_bytes / (1024 * 1024), 2),
        "elapsedSeconds": round(time.time() - start_time, 1),
    }

    manifest = {
        "summary": summary,
        "failedVideos": failed_videos,
        "videos": manifest_videos,
    }

    with MANIFEST_PATH.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("\n=== EXTRACTION REPORT ===")
    print(f"Videos processed successfully: {summary['videosProcessedSuccessfully']} / {summary['totalVideosTargeted']}")
    print(f"Videos reloaded & verified:    {summary['videosVerifiedReloaded']}")
    print(f"Failed videos:                 {summary['videosFailed']}")
    print(f"Total frames processed:        {summary['totalFramesProcessed']}")
    print(f"Frames with 0 hands:           {summary['zeroHandFrames']} ({(total_zero/total_frames*100):.2f}%)")
    print(f"Frames with 1 hand:            {summary['oneHandFrames']} ({(total_one/total_frames*100):.2f}%)")
    print(f"Frames with 2 hands:           {summary['twoHandFrames']} ({(total_two/total_frames*100):.2f}%)")
    print(f"Average detection rate/video:  {summary['averageDetectionRatePerVideoPercent']:.2f}%")
    print(f"Overall frame detection rate:  {summary['overallFrameDetectionRatePercent']:.2f}%")
    print(f"Duplicate-handedness frames:   {summary['duplicateHandednessFrames']}")
    print(f"Incomplete landmark frames:    {summary['incompleteLandmarkFrames']}")
    print(f"Total NPZ storage size:        {summary['totalLandmarkSizeMB']:.2f} MB")
    print(f"Total elapsed time:            {summary['elapsedSeconds']:.1f} s")
    print(f"Manifest saved to:             {MANIFEST_PATH}")

    print("\n=== LOWEST 5 DETECTION RATE VIDEOS ===")
    for v in lowest_videos:
        print(
            f"  [srNo {v['srNo']:2d}] {v['sourceFilename']}: "
            f"{v['detectionRatePercent']:.2f}% "
            f"({v['zeroHandFrames']}/{v['totalFrames']} zero-hand frames)"
        )

    if failed_videos:
        print("\n=== FAILED VIDEOS ===")
        for fv in failed_videos:
            print(f"  [srNo {fv['srNo']}] {fv['filename']}: {fv['error']}")

    return 0 if not failed_videos else 1


if __name__ == "__main__":
    raise SystemExit(main())
