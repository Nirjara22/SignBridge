"""Extract MediaPipe Pose landmarks from the 73 front-facing SignBridge videos.

Selects videos strictly from recognition/output/viewpoint_metadata.json
where viewpoint == "front" (never from filename sorting). Joins sentence
metadata (english, marathi, islGloss) from src/data/isl-sentences.json.

Saves compact compressed NumPy (.npz) files and a manifest.json inside
recognition/output/pose_landmarks/ without modifying any original video,
dataset JSON, viewpoint metadata, hand landmarks, DTW results, or Next.js app.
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
VIEWPOINT_METADATA_PATH = RECOGNITION_DIR / "output" / "viewpoint_metadata.json"
MODEL_PATH = RECOGNITION_DIR / "models" / "pose_landmarker_full.task"
OUTPUT_DIR = RECOGNITION_DIR / "output" / "pose_landmarks"
FILES_DIR = OUTPUT_DIR / "files"
MANIFEST_PATH = OUTPUT_DIR / "manifest.json"

# Standard MediaPipe Pose 33-landmark indices relevant for sign language
KEY_UPPER_BODY_INDICES = {
    "nose": 0,
    "left_eye_inner": 1,
    "left_eye": 2,
    "left_eye_outer": 3,
    "right_eye_inner": 4,
    "right_eye": 5,
    "right_eye_outer": 6,
    "left_ear": 7,
    "right_ear": 8,
    "mouth_left": 9,
    "mouth_right": 10,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_pinky": 17,
    "right_pinky": 18,
    "left_index": 19,
    "right_index": 20,
    "left_thumb": 21,
    "right_thumb": 22,
}

UPPER_BODY_CHECK_IDS = [0, 7, 8, 11, 12, 13, 14, 15, 16]


def process_video(video_path, model_bytes, sr_no):
    """Run MediaPipe PoseLandmarker in VIDEO mode on one video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )

    timestamps = []
    landmarks_rows = []
    visibility_rows = []
    presence_rows = []
    pose_present_rows = []

    missing_pose_frames = 0
    incomplete_landmark_frames = 0
    low_vis_shoulder_frames = 0
    low_vis_wrist_frames = 0

    try:
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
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

                frame_landmarks = np.full((33, 3), np.nan, dtype=np.float32)
                frame_visibility = np.full(33, np.nan, dtype=np.float32)
                frame_presence = np.full(33, np.nan, dtype=np.float32)
                detected = bool(result.pose_landmarks and len(result.pose_landmarks) > 0)

                if not detected:
                    missing_pose_frames += 1
                else:
                    lms = result.pose_landmarks[0]
                    if len(lms) != 33:
                        incomplete_landmark_frames += 1

                    for lm_idx, lm in enumerate(lms[:33]):
                        frame_landmarks[lm_idx, 0] = lm.x
                        frame_landmarks[lm_idx, 1] = lm.y
                        frame_landmarks[lm_idx, 2] = lm.z
                        frame_visibility[lm_idx] = (
                            float(lm.visibility) if lm.visibility is not None else np.nan
                        )
                        frame_presence[lm_idx] = (
                            float(lm.presence) if lm.presence is not None else np.nan
                        )

                    # Track frames with low visibility (< 0.5) on key signing joints
                    sh_vis = frame_visibility[[11, 12]]
                    if not (np.isfinite(sh_vis).all() and (sh_vis >= 0.5).all()):
                        low_vis_shoulder_frames += 1

                    wr_vis = frame_visibility[[15, 16]]
                    if not (np.isfinite(wr_vis).all() and (wr_vis >= 0.5).all()):
                        low_vis_wrist_frames += 1

                timestamps.append(timestamp_ms)
                landmarks_rows.append(frame_landmarks)
                visibility_rows.append(frame_visibility)
                presence_rows.append(frame_presence)
                pose_present_rows.append(detected)

                frame_index += 1
    finally:
        cap.release()

    total_frames = len(timestamps)
    if total_frames == 0:
        raise RuntimeError(f"Video yielded 0 readable frames: {video_path}")

    detected_frames = total_frames - missing_pose_frames
    detection_rate = (detected_frames / total_frames) * 100.0

    # Save full 33 landmarks plus convenience metadata scalars
    arrays = {
        "timestamps_ms": np.array(timestamps, dtype=np.int64),
        "pose_landmarks": np.stack(landmarks_rows, axis=0).astype(np.float32),  # (N, 33, 3)
        "visibility": np.stack(visibility_rows, axis=0).astype(np.float32),     # (N, 33)
        "presence": np.stack(presence_rows, axis=0).astype(np.float32),         # (N, 33)
        "pose_present": np.array(pose_present_rows, dtype=bool),                # (N,)
        "fps": np.float32(fps),
        "width": np.int32(width),
        "height": np.int32(height),
        "sr_no": np.int32(sr_no),
    }

    stats = {
        "fps": round(fps, 3),
        "width": width,
        "height": height,
        "durationSec": round(total_frames / fps, 3),
        "totalFrames": total_frames,
        "detectedFrames": detected_frames,
        "missingPoseFrames": missing_pose_frames,
        "detectionRatePercent": round(detection_rate, 2),
        "incompleteLandmarkFrames": incomplete_landmark_frames,
        "lowVisibilityShoulderFrames": low_vis_shoulder_frames,
        "lowVisibilityWristFrames": low_vis_wrist_frames,
    }

    return arrays, stats


def verify_pose_npz(npz_path, expected_frames):
    """Reload a saved pose NPZ file and verify shapes, finite/NaN rules, and keys."""
    with np.load(str(npz_path), allow_pickle=False) as d:
        required = {
            "timestamps_ms",
            "pose_landmarks",
            "visibility",
            "presence",
            "pose_present",
            "fps",
            "width",
            "height",
            "sr_no",
        }
        missing = required - set(d.files)
        if missing:
            raise ValueError(f"{npz_path.name} missing keys: {sorted(missing)}")

        ts = d["timestamps_ms"]
        lms = d["pose_landmarks"]
        vis = d["visibility"]
        pres = d["presence"]
        pp = d["pose_present"]

        if ts.shape != (expected_frames,):
            raise ValueError(f"{npz_path.name} bad timestamps shape: {ts.shape}")
        if lms.shape != (expected_frames, 33, 3):
            raise ValueError(f"{npz_path.name} bad pose_landmarks shape: {lms.shape}")
        if vis.shape != (expected_frames, 33):
            raise ValueError(f"{npz_path.name} bad visibility shape: {vis.shape}")
        if pres.shape != (expected_frames, 33):
            raise ValueError(f"{npz_path.name} bad presence shape: {pres.shape}")
        if pp.shape != (expected_frames,):
            raise ValueError(f"{npz_path.name} bad pose_present shape: {pp.shape}")

        if pp.any() and not np.isfinite(lms[pp]).all():
            raise ValueError(f"{npz_path.name} has non-finite values where pose_present is True")
        if (~pp).any() and not np.isnan(lms[~pp]).all():
            raise ValueError(f"{npz_path.name} has non-NaN values where pose_present is False")


def main():
    if not VIEWPOINT_METADATA_PATH.is_file():
        print(f"ERROR: Viewpoint metadata not found: {VIEWPOINT_METADATA_PATH}", file=sys.stderr)
        return 1
    if not MODEL_PATH.is_file():
        print(f"ERROR: Pose model not found: {MODEL_PATH}", file=sys.stderr)
        return 1

    vp_data = json.loads(VIEWPOINT_METADATA_PATH.read_text(encoding="utf-8"))
    sentences = json.loads(DATASET_JSON.read_text(encoding="utf-8"))
    sentence_by_sr = {r["srNo"]: r for r in sentences}

    # Select strictly front-facing videos from viewpoint_metadata.json
    front_videos = [
        v for v in vp_data["videos"] if v.get("viewpoint") == "front"
    ]
    front_videos.sort(key=lambda v: (v["srNo"], v["takeIndex"]))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FILES_DIR.mkdir(parents=True, exist_ok=True)

    model_bytes = MODEL_PATH.read_bytes()

    print(f"Starting Pose Landmarker extraction for {len(front_videos)} front-facing videos...")
    print(f"MediaPipe version: {mp.__version__} | OpenCV version: {cv2.__version__}")
    print(f"Model: {MODEL_PATH.name} ({len(model_bytes)/(1024*1024):.2f} MB)")
    print(f"Output directory: {OUTPUT_DIR}", flush=True)

    start_time = time.time()
    manifest_videos = []
    failed_videos = []
    verified_count = 0

    for idx, entry in enumerate(front_videos, start=1):
        sr_no = entry["srNo"]
        rec_id = entry["recordingId"]
        filename = entry["sourceFilename"]
        video_path = DATASET_DIR / filename
        npz_name = f"{rec_id}.npz"
        npz_path = FILES_DIR / npz_name
        rel_npz_path = f"files/{npz_name}"
        meta = sentence_by_sr.get(sr_no, {})

        if not video_path.is_file():
            failed_videos.append(
                {"recordingId": rec_id, "filename": filename, "error": "Source video not found"}
            )
            print(f"[{idx}/{len(front_videos)}] FAILED (missing): {filename}", flush=True)
            continue

        try:
            arrays, stats = process_video(video_path, model_bytes, sr_no)
            np.savez_compressed(str(npz_path), **arrays)
            verify_pose_npz(npz_path, stats["totalFrames"])
            verified_count += 1

            manifest_videos.append(
                {
                    "id": rec_id,
                    "srNo": sr_no,
                    "takeIndex": entry["takeIndex"],
                    "viewpoint": entry["viewpoint"],
                    "viewpointConfidence": entry["confidence"],
                    "english": meta.get("english", ""),
                    "marathi": meta.get("marathi", ""),
                    "islGloss": meta.get("islGloss", ""),
                    "sourceFilename": filename,
                    "poseFile": rel_npz_path,
                    "npzSizeBytes": npz_path.stat().st_size,
                    **stats,
                }
            )
        except Exception as exc:
            failed_videos.append(
                {"recordingId": rec_id, "filename": filename, "error": str(exc)}
            )
            print(f"[{idx}/{len(front_videos)}] FAILED: {filename} -> {exc}", flush=True)
            continue

        if idx == 1 or idx % 10 == 0 or idx == len(front_videos):
            elapsed = time.time() - start_time
            print(
                f"[{idx}/{len(front_videos)}] {filename} -> "
                f"{stats['totalFrames']} frames, {stats['detectionRatePercent']:.1f}% detected "
                f"({elapsed:.1f}s elapsed)",
                flush=True,
            )

    total_frames = sum(v["totalFrames"] for v in manifest_videos)
    total_detected = sum(v["detectedFrames"] for v in manifest_videos)
    total_missing = sum(v["missingPoseFrames"] for v in manifest_videos)
    total_incomplete = sum(v["incompleteLandmarkFrames"] for v in manifest_videos)
    total_low_sh = sum(v["lowVisibilityShoulderFrames"] for v in manifest_videos)
    total_low_wr = sum(v["lowVisibilityWristFrames"] for v in manifest_videos)
    total_bytes = sum(v["npzSizeBytes"] for v in manifest_videos)

    avg_rate = (
        sum(v["detectionRatePercent"] for v in manifest_videos) / len(manifest_videos)
        if manifest_videos
        else 0.0
    )
    overall_rate = (total_detected / total_frames) * 100.0 if total_frames > 0 else 0.0

    summary = {
        "mediaPipeVersion": mp.__version__,
        "modelFile": "recognition/models/pose_landmarker_full.task",
        "runningMode": "VIDEO",
        "numPoses": 1,
        "selectedBy": "recognition/output/viewpoint_metadata.json (viewpoint == 'front')",
        "landmarkFormat": "pose_landmarks shape (N, 33, 3) float32; visibility/presence (N, 33) float32; pose_present (N,) bool; NaN when pose absent",
        "keyUpperBodyIndices": KEY_UPPER_BODY_INDICES,
        "totalFrontVideosTargeted": len(front_videos),
        "videosProcessedSuccessfully": len(manifest_videos),
        "videosVerifiedReloaded": verified_count,
        "videosFailed": len(failed_videos),
        "totalSentenceClassesCovered": len({v["srNo"] for v in manifest_videos}),
        "totalFramesProcessed": total_frames,
        "detectedFrames": total_detected,
        "missingPoseFrames": total_missing,
        "averageDetectionRatePerVideoPercent": round(avg_rate, 2),
        "overallFrameDetectionRatePercent": round(overall_rate, 2),
        "incompleteLandmarkFrames": total_incomplete,
        "lowVisibilityShoulderFramesUnder0_5": total_low_sh,
        "lowVisibilityWristFramesUnder0_5": total_low_wr,
        "totalPoseSizeMB": round(total_bytes / (1024 * 1024), 2),
        "elapsedSeconds": round(time.time() - start_time, 1),
    }

    manifest = {
        "summary": summary,
        "failedVideos": failed_videos,
        "videos": manifest_videos,
    }

    with MANIFEST_PATH.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("\n=== POSE EXTRACTION REPORT ===")
    print(f"Front videos processed successfully: {summary['videosProcessedSuccessfully']} / {summary['totalFrontVideosTargeted']}")
    print(f"Videos reloaded & verified:          {summary['videosVerifiedReloaded']}")
    print(f"Failed videos:                       {summary['videosFailed']}")
    print(f"Total frames processed:              {summary['totalFramesProcessed']}")
    print(f"Frames with pose detected:           {summary['detectedFrames']} ({summary['overallFrameDetectionRatePercent']:.2f}%)")
    print(f"Frames missing pose (NaN):           {summary['missingPoseFrames']} ({(total_missing/total_frames*100):.2f}%)")
    print(f"Average detection rate per video:    {summary['averageDetectionRatePerVideoPercent']:.2f}%")
    print(f"Incomplete landmark frames (<33):    {summary['incompleteLandmarkFrames']}")
    print(f"Low-visibility shoulder frames:      {summary['lowVisibilityShoulderFramesUnder0_5']}")
    print(f"Low-visibility wrist frames:         {summary['lowVisibilityWristFramesUnder0_5']}")
    print(f"Total NPZ storage size:              {summary['totalPoseSizeMB']:.2f} MB")
    print(f"Total elapsed time:                  {summary['elapsedSeconds']:.1f} s")
    print(f"Manifest saved to:                   {MANIFEST_PATH}")

    return 0 if not failed_videos else 1


if __name__ == "__main__":
    raise SystemExit(main())
