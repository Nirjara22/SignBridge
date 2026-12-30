"""First MediaPipe Tasks API Hand Landmarker test on one dataset video.

Uses the current MediaPipe Tasks API (RunningMode.VIDEO) and OpenCV.
Reads a single MP4 video from dataset-source/ without modifying it,
prints hand detection statistics and 21 landmarks for a sample frame,
and saves an annotated video (plus a sample JPEG frame) to recognition/output/.
"""

from pathlib import Path
import sys

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Paths relative to the project root (parent of recognition/)
RECOGNITION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = RECOGNITION_DIR.parent
MODEL_PATH = RECOGNITION_DIR / "models" / "hand_landmarker.task"
VIDEO_PATH = PROJECT_ROOT / "dataset-source" / "1 hello you how.mp4"
OUTPUT_DIR = RECOGNITION_DIR / "output"
OUTPUT_VIDEO_PATH = OUTPUT_DIR / "1_hello_you_how_hands.mp4"
OUTPUT_IMAGE_PATH = OUTPUT_DIR / "sample_frame_hands.jpg"

# Standard 21-point MediaPipe hand skeleton connections (no legacy mp.solutions needed)
HAND_CONNECTIONS = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index finger
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle finger
    (5, 9), (9, 10), (10, 11), (11, 12),
    # Ring finger
    (9, 13), (13, 14), (14, 15), (15, 16),
    # Pinky finger
    (13, 17), (17, 18), (18, 19), (19, 20),
    # Palm base to pinky knuckle
    (0, 17),
]


def draw_hand_landmarks(frame_bgr, hand_landmarks_list, handedness_list):
    """Draw detected hand landmarks, connections, and handedness label onto a BGR frame."""
    height, width = frame_bgr.shape[:2]

    for idx, landmarks in enumerate(hand_landmarks_list):
        # Distinct color per hand (teal for first, amber/blue for second)
        point_color = (136, 148, 13) if idx == 0 else (216, 78, 29)  # BGR
        line_color = (180, 210, 90) if idx == 0 else (250, 165, 96)

        points = []
        for lm in landmarks:
            px = int(lm.x * width)
            py = int(lm.y * height)
            points.append((px, py))

        for start_i, end_i in HAND_CONNECTIONS:
            cv2.line(frame_bgr, points[start_i], points[end_i], line_color, 3)

        for px, py in points:
            cv2.circle(frame_bgr, (px, py), 6, point_color, -1)
            cv2.circle(frame_bgr, (px, py), 6, (255, 255, 255), 2)

        # Draw handedness label near wrist (landmark 0)
        label = "Hand"
        if handedness_list and idx < len(handedness_list) and handedness_list[idx]:
            cat = handedness_list[idx][0]
            label = f"{cat.category_name} ({cat.score:.2f})"
        wrist_x, wrist_y = points[0]
        cv2.putText(
            frame_bgr,
            label,
            (max(10, wrist_x - 30), max(30, wrist_y - 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame_bgr,
            label,
            (max(10, wrist_x - 30), max(30, wrist_y - 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            point_color,
            2,
            cv2.LINE_AA,
        )


def main():
    if not MODEL_PATH.is_file():
        print(f"ERROR: Model file not found at {MODEL_PATH}", file=sys.stderr)
        return 1

    if not VIDEO_PATH.is_file():
        print(f"ERROR: Video file not found at {VIDEO_PATH}", file=sys.stderr)
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        print(f"ERROR: OpenCV could not open video {VIDEO_PATH}", file=sys.stderr)
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUTPUT_VIDEO_PATH), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        print(f"ERROR: OpenCV could not create output video {OUTPUT_VIDEO_PATH}", file=sys.stderr)
        return 1

    # Configure MediaPipe Tasks API HandLandmarker in VIDEO mode (up to 2 hands)
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    total_frames = 0
    frames_with_hands = 0
    frames_with_two_hands = 0
    total_hands_detected = 0
    max_hands_in_frame = 0

    sample_frame_index = None
    sample_hand_label = None
    sample_landmarks = None
    snapshot_saved = False

    print(f"Video: {VIDEO_PATH.name} ({width}x{height} @ {fps:.2f} FPS)")
    print(f"Model: {MODEL_PATH}")
    print(f"MediaPipe version: {mp.__version__}")
    print("Processing frames in VIDEO mode (num_hands=2)...")

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ret, frame_bgr = cap.read()
                if not ret:
                    break

                frame_index = total_frames
                total_frames += 1

                # Strictly increasing timestamp in milliseconds for VIDEO mode
                timestamp_ms = int(round((frame_index / fps) * 1000))

                # MediaPipe expects RGB image data
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                num_hands = len(result.hand_landmarks)

                if num_hands > 0:
                    frames_with_hands += 1
                    total_hands_detected += num_hands
                    if num_hands >= 2:
                        frames_with_two_hands += 1
                    if num_hands > max_hands_in_frame:
                        max_hands_in_frame = num_hands

                    draw_hand_landmarks(
                        frame_bgr, result.hand_landmarks, result.handedness
                    )

                    # Save landmarks from a mid-video frame (prefer 2 hands if seen)
                    if sample_landmarks is None or (
                        not snapshot_saved and num_hands == 2
                    ):
                        sample_frame_index = frame_index
                        sample_landmarks = result.hand_landmarks[0]
                        if result.handedness and result.handedness[0]:
                            sample_hand_label = result.handedness[0][0].category_name
                        else:
                            sample_hand_label = "Unknown"

                        # Save snapshot JPEG once we hit a 2-hand frame (or first detected frame)
                        if num_hands == 2:
                            cv2.imwrite(str(OUTPUT_IMAGE_PATH), frame_bgr)
                            snapshot_saved = True

                # Overlay compact frame counter
                cv2.putText(
                    frame_bgr,
                    f"Frame {frame_index} | Hands: {num_hands}",
                    (24, 48),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (255, 255, 255),
                    4,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame_bgr,
                    f"Frame {frame_index} | Hands: {num_hands}",
                    (24, 48),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (20, 40, 44),
                    2,
                    cv2.LINE_AA,
                )

                writer.write(frame_bgr)

                if sample_landmarks is not None and not snapshot_saved and frame_index == sample_frame_index:
                    cv2.imwrite(str(OUTPUT_IMAGE_PATH), frame_bgr)
    finally:
        cap.release()
        writer.release()

    print("\n=== HAND DETECTION SUMMARY ===")
    print(f"Total frames processed: {total_frames}")
    print(f"Frames with at least one hand detected: {frames_with_hands}")
    print(f"Frames with two hands detected: {frames_with_two_hands}")
    print(f"Total hand detections (sum across frames): {total_hands_detected}")
    print(f"Maximum hands detected in a single frame: {max_hands_in_frame}")
    print(f"Annotated video saved to: {OUTPUT_VIDEO_PATH}")
    if OUTPUT_IMAGE_PATH.is_file():
        print(f"Sample snapshot saved to: {OUTPUT_IMAGE_PATH}")

    if sample_landmarks is not None:
        print(
            f"\n=== 21 LANDMARK COORDINATES (Frame {sample_frame_index}, Hand: {sample_hand_label}) ==="
        )
        for lm_idx, lm in enumerate(sample_landmarks):
            print(f"  Landmark {lm_idx:2d}: x={lm.x:.6f}, y={lm.y:.6f}, z={lm.z:.6f}")
    else:
        print("\nNo hands were detected in any frame.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
