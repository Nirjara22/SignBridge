"""Combine normalized hand landmarks and pose landmarks for the 73 front-facing videos.

Selects videos strictly from recognition/output/viewpoint_metadata.json
where viewpoint == "front", matches normalized hand NPZ and pose NPZ files
by BOTH sentence ID (`srNo`) and exact `sourceFilename`, verifies exact
timestamp and frame-count alignment, and builds body-relative features
anchored to the shoulder midpoint and scaled by 2D shoulder width.

Saves outputs separately in recognition/output/combined_landmarks/.
Does not modify any original video, raw/normalized hand file, pose file,
viewpoint metadata, dataset JSON, DTW result, or Next.js file.

Coordinate convention (unmirrored front-facing camera):
- Image x increases left -> right (so signer's LEFT shoulder [11] has larger x
  than signer's RIGHT shoulder [12]).
- Image y increases top -> bottom (smaller y = higher / near head).
- Image z represents relative depth (smaller / negative z = closer to camera).
- 2D shoulder coordinate system:
    * origin = midpoint of Left (11) and Right (12) shoulders
    * scale  = 2D Euclidean distance between shoulders (||L_xy - R_xy||)
    * axis_x = unit vector from Right shoulder (12) -> Left shoulder (11)
    * axis_y = (-axis_x.y, axis_x.x), pointing downward along the torso
    * local_z = (P_z - midpoint_z) / shoulder_width
"""

import json
from pathlib import Path
import sys
import time

import numpy as np

RECOGNITION_DIR = Path(__file__).resolve().parent
VIEWPOINT_METADATA_PATH = RECOGNITION_DIR / "output" / "viewpoint_metadata.json"
NORM_DIR = RECOGNITION_DIR / "output" / "normalized"
NORM_MANIFEST_PATH = NORM_DIR / "manifest.json"
POSE_DIR = RECOGNITION_DIR / "output" / "pose_landmarks"
POSE_MANIFEST_PATH = POSE_DIR / "manifest.json"

OUTPUT_DIR = RECOGNITION_DIR / "output" / "combined_landmarks"
OUTPUT_FILES_DIR = OUTPUT_DIR / "files"
OUTPUT_MANIFEST_PATH = OUTPUT_DIR / "manifest.json"

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
ARM_INDICES = [13, 14, 15, 16]     # L_elbow, R_elbow, L_wrist, R_wrist
ELBOW_INDICES = [13, 14]           # L_elbow, R_elbow
WRIST_INDICES = [15, 16]           # L_wrist, R_wrist
FACE_INDICES = list(range(0, 11))  # nose, eyes, ears, mouth

MIN_VISIBILITY = 0.5
MIN_SHOULDER_WIDTH = 0.05


def project_into_shoulder_frame(point, midpoint, width, axis_x, axis_y):
    """Return (relative_to_mid, in_shoulder_frame) for one 3D point."""
    diff = point - midpoint
    rel = diff / width
    local_x = float(np.dot(diff[:2], axis_x)) / width
    local_y = float(np.dot(diff[:2], axis_y)) / width
    local_z = float(diff[2]) / width
    in_frame = np.array([local_x, local_y, local_z], dtype=np.float32)
    return rel.astype(np.float32), in_frame


def combine_one_video(hand_data, pose_data):
    """Build combined lossless + body-relative arrays for one video."""
    h_ts = hand_data["timestamps_ms"].astype(np.int64)
    p_ts = pose_data["timestamps_ms"].astype(np.int64)

    if h_ts.shape != p_ts.shape or not np.array_equal(h_ts, p_ts):
        raise ValueError(
            f"Timestamp/frame mismatch: hand {h_ts.shape} vs pose {p_ts.shape}"
        )

    num_frames = h_ts.shape[0]

    # Original pose arrays (kept verbatim)
    pose_lms = pose_data["pose_landmarks"].astype(np.float32)
    pose_vis = pose_data["visibility"].astype(np.float32)
    pose_pres = pose_data["presence"].astype(np.float32)
    pose_present = pose_data["pose_present"].astype(bool)

    # Original hand arrays (kept verbatim)
    h_nlms = hand_data["normalized_landmarks"].astype(np.float32)
    h_wpos = hand_data["wrist_positions"].astype(np.float32)
    h_wrel_mid = hand_data["wrist_relative_to_mid"].astype(np.float32)
    h_wvel = hand_data["wrist_velocity"].astype(np.float32)
    h_palm = hand_data["palm_scale"].astype(np.float32)
    h_svalid = hand_data["scale_valid"].astype(bool)
    h_present = hand_data["hand_present"].astype(bool)
    h_count = hand_data["hand_count"].astype(np.int8)
    h_label = hand_data["handedness_label"]
    h_score = hand_data["handedness_score"].astype(np.float32)

    # Shoulder reference frame arrays
    shoulder_midpoint = np.full((num_frames, 3), np.nan, dtype=np.float32)
    shoulder_width = np.full(num_frames, np.nan, dtype=np.float32)
    shoulder_valid = np.zeros(num_frames, dtype=bool)
    shoulder_axis_x = np.full((num_frames, 2), np.nan, dtype=np.float32)
    shoulder_axis_y = np.full((num_frames, 2), np.nan, dtype=np.float32)

    # Body-relative hand wrist arrays (from Hand Landmarker)
    hand_wrist_rel_sh = np.full((num_frames, 2, 3), np.nan, dtype=np.float32)
    hand_wrist_in_frame = np.full((num_frames, 2, 3), np.nan, dtype=np.float32)
    hand_wrist_sh_vel = np.full((num_frames, 2, 3), np.nan, dtype=np.float32)

    # Body-relative pose arm/shoulder/face arrays
    pose_shoulders_in_frame = np.full((num_frames, 2, 3), np.nan, dtype=np.float32)
    pose_elbows_rel_sh = np.full((num_frames, 2, 3), np.nan, dtype=np.float32)
    pose_elbows_in_frame = np.full((num_frames, 2, 3), np.nan, dtype=np.float32)
    pose_wrists_rel_sh = np.full((num_frames, 2, 3), np.nan, dtype=np.float32)
    pose_wrists_in_frame = np.full((num_frames, 2, 3), np.nan, dtype=np.float32)
    pose_arm_vel = np.full((num_frames, 4, 3), np.nan, dtype=np.float32)
    pose_face_in_frame = np.full((num_frames, len(FACE_INDICES), 3), np.nan, dtype=np.float32)

    pose_upper_body_valid = np.zeros((num_frames, 4), dtype=bool)
    pose_face_valid = np.zeros((num_frames, len(FACE_INDICES)), dtype=bool)

    # Cross-check metadata comparing Hand Landmarker slot (0=L,1=R) vs Pose wrists (15=L,16=R)
    hand_to_pose_match_idx = np.full((num_frames, 2), -1, dtype=np.int8)
    hand_to_pose_dist = np.full((num_frames, 2), np.nan, dtype=np.float32)
    hand_pose_label_mismatch = np.zeros((num_frames, 2), dtype=bool)

    invalid_shoulder_frames = 0
    low_vis_elbow_count = 0
    low_vis_wrist_count = 0
    low_vis_face_count = 0
    mismatch_hand_instances = 0
    checked_hand_instances = 0

    for t in range(num_frames):
        if not pose_present[t]:
            invalid_shoulder_frames += 1
            continue

        ls = pose_lms[t, LEFT_SHOULDER]
        rs = pose_lms[t, RIGHT_SHOULDER]
        ls_vis = pose_vis[t, LEFT_SHOULDER]
        rs_vis = pose_vis[t, RIGHT_SHOULDER]

        if (
            not np.isfinite(ls).all()
            or not np.isfinite(rs).all()
            or not np.isfinite(ls_vis)
            or not np.isfinite(rs_vis)
            or ls_vis < MIN_VISIBILITY
            or rs_vis < MIN_VISIBILITY
        ):
            invalid_shoulder_frames += 1
            continue

        vec_2d = ls[:2] - rs[:2]
        width = float(np.linalg.norm(vec_2d))
        if not np.isfinite(width) or width < MIN_SHOULDER_WIDTH:
            invalid_shoulder_frames += 1
            continue

        midpoint = (0.5 * (ls + rs)).astype(np.float32)
        ax = (vec_2d / width).astype(np.float32)
        # Rotate +90 deg in image space (y downward) -> points down along torso
        ay = np.array([-ax[1], ax[0]], dtype=np.float32)

        shoulder_midpoint[t] = midpoint
        shoulder_width[t] = np.float32(width)
        shoulder_valid[t] = True
        shoulder_axis_x[t] = ax
        shoulder_axis_y[t] = ay

        # Shoulders in shoulder frame
        for idx, sh_id in enumerate((LEFT_SHOULDER, RIGHT_SHOULDER)):
            _, in_f = project_into_shoulder_frame(pose_lms[t, sh_id], midpoint, width, ax, ay)
            pose_shoulders_in_frame[t, idx] = in_f

        # Elbows (13=L, 14=R)
        for idx, el_id in enumerate(ELBOW_INDICES):
            pt = pose_lms[t, el_id]
            vis = pose_vis[t, el_id]
            if np.isfinite(pt).all() and np.isfinite(vis) and vis >= MIN_VISIBILITY:
                rel, in_f = project_into_shoulder_frame(pt, midpoint, width, ax, ay)
                pose_elbows_rel_sh[t, idx] = rel
                pose_elbows_in_frame[t, idx] = in_f
                pose_upper_body_valid[t, idx] = True
            else:
                low_vis_elbow_count += 1

        # Pose wrists (15=L, 16=R)
        for idx, wr_id in enumerate(WRIST_INDICES):
            pt = pose_lms[t, wr_id]
            vis = pose_vis[t, wr_id]
            if np.isfinite(pt).all() and np.isfinite(vis) and vis >= MIN_VISIBILITY:
                rel, in_f = project_into_shoulder_frame(pt, midpoint, width, ax, ay)
                pose_wrists_rel_sh[t, idx] = rel
                pose_wrists_in_frame[t, idx] = in_f
                pose_upper_body_valid[t, 2 + idx] = True
            else:
                low_vis_wrist_count += 1

        # Face landmarks (0..10)
        for idx, f_id in enumerate(FACE_INDICES):
            pt = pose_lms[t, f_id]
            vis = pose_vis[t, f_id]
            if np.isfinite(pt).all() and np.isfinite(vis) and vis >= MIN_VISIBILITY:
                _, in_f = project_into_shoulder_frame(pt, midpoint, width, ax, ay)
                pose_face_in_frame[t, idx] = in_f
                pose_face_valid[t, idx] = True
            else:
                low_vis_face_count += 1

        # Hand Landmarker wrists relative to shoulder midpoint & shoulder coordinate frame
        for s in range(2):
            if not h_svalid[t, s]:
                continue
            hw = h_wpos[t, s]
            rel, in_f = project_into_shoulder_frame(hw, midpoint, width, ax, ay)
            hand_wrist_rel_sh[t, s] = rel
            hand_wrist_in_frame[t, s] = in_f

            # Explicit cross-check against valid Pose wrists (never assumes labels match)
            dists = []
            for p_idx in range(2):
                if pose_upper_body_valid[t, 2 + p_idx]:
                    pw = pose_lms[t, WRIST_INDICES[p_idx]]
                    d_sh = float(np.linalg.norm(hw[:2] - pw[:2])) / width
                    dists.append((d_sh, p_idx))
            if dists:
                best_dist, best_p_idx = min(dists, key=lambda x: x[0])
                hand_to_pose_match_idx[t, s] = np.int8(best_p_idx)
                hand_to_pose_dist[t, s] = np.float32(best_dist)
                checked_hand_instances += 1
                if best_p_idx != s:
                    hand_pose_label_mismatch[t, s] = True
                    mismatch_hand_instances += 1

    # Velocities per second in shoulder-normalized frame (NaN whenever adjacent frame invalid)
    for t in range(1, num_frames):
        dt_sec = (h_ts[t] - h_ts[t - 1]) / 1000.0
        if dt_sec <= 0:
            continue
        inv_dt = np.float32(1.0 / dt_sec)

        for s in range(2):
            if (
                shoulder_valid[t]
                and shoulder_valid[t - 1]
                and h_svalid[t, s]
                and h_svalid[t - 1, s]
            ):
                hand_wrist_sh_vel[t, s] = (
                    hand_wrist_in_frame[t, s] - hand_wrist_in_frame[t - 1, s]
                ) * inv_dt

        # Pose arm velocity: [L_elbow, R_elbow, L_wrist, R_wrist]
        pose_arm_seq = (
            pose_elbows_in_frame,
            pose_wrists_in_frame,
        )
        for j in range(4):
            if pose_upper_body_valid[t, j] and pose_upper_body_valid[t - 1, j]:
                if j < 2:
                    cur = pose_arm_seq[0][t, j]
                    prev = pose_arm_seq[0][t - 1, j]
                else:
                    cur = pose_arm_seq[1][t, j - 2]
                    prev = pose_arm_seq[1][t - 1, j - 2]
                pose_arm_vel[t, j] = (cur - prev) * inv_dt

    arrays = {
        # Metadata & timing
        "timestamps_ms": h_ts,
        "fps": np.float32(hand_data["fps"]),
        "width": np.int32(hand_data["width"]),
        "height": np.int32(hand_data["height"]),
        "sr_no": np.int32(hand_data["sr_no"]),
        # Original hand group (unchanged)
        "hand_normalized_landmarks": h_nlms,
        "hand_wrist_positions": h_wpos,
        "hand_wrist_relative_to_mid": h_wrel_mid,
        "hand_wrist_velocity": h_wvel,
        "hand_palm_scale": h_palm,
        "hand_scale_valid": h_svalid,
        "hand_present": h_present,
        "hand_count": h_count,
        "handedness_label": h_label,
        "handedness_score": h_score,
        # Original pose group (unchanged)
        "pose_landmarks": pose_lms,
        "pose_visibility": pose_vis,
        "pose_presence": pose_pres,
        "pose_present": pose_present,
        # Shoulder coordinate system
        "shoulder_midpoint": shoulder_midpoint,
        "shoulder_width": shoulder_width,
        "shoulder_valid": shoulder_valid,
        "shoulder_axis_x": shoulder_axis_x,
        "shoulder_axis_y": shoulder_axis_y,
        # Body-relative hand movement group
        "hand_wrist_rel_shoulder": hand_wrist_rel_sh,
        "hand_wrist_in_shoulder_frame": hand_wrist_in_frame,
        "hand_wrist_shoulder_velocity": hand_wrist_sh_vel,
        # Body-relative arm & face group
        "pose_shoulders_in_frame": pose_shoulders_in_frame,
        "pose_elbows_rel_shoulder": pose_elbows_rel_sh,
        "pose_elbows_in_frame": pose_elbows_in_frame,
        "pose_wrists_rel_shoulder": pose_wrists_rel_sh,
        "pose_wrists_in_frame": pose_wrists_in_frame,
        "pose_arm_velocity": pose_arm_vel,
        "pose_face_in_frame": pose_face_in_frame,
        "pose_upper_body_valid": pose_upper_body_valid,
        "pose_face_valid": pose_face_valid,
        # Hand <-> Pose cross-check metadata
        "hand_to_pose_match_idx": hand_to_pose_match_idx,
        "hand_to_pose_dist": hand_to_pose_dist,
        "hand_pose_label_mismatch": hand_pose_label_mismatch,
    }

    valid_sw = shoulder_width[shoulder_valid]
    stats = {
        "totalFrames": num_frames,
        "validShoulderFrames": int(shoulder_valid.sum()),
        "invalidShoulderFrames": invalid_shoulder_frames,
        "medianShoulderWidth": round(float(np.median(valid_sw)), 4) if valid_sw.size else None,
        "lowVisibilityElbowInstances": low_vis_elbow_count,
        "lowVisibilityWristInstances": low_vis_wrist_count,
        "lowVisibilityFaceInstances": low_vis_face_count,
        "checkedHandPoseMatches": checked_hand_instances,
        "handPoseLabelMismatches": mismatch_hand_instances,
    }

    return arrays, stats


def verify_combined_npz(npz_path, expected_frames):
    """Reload combined NPZ and verify keys, shapes, orthonormal axes, and NaN rules."""
    with np.load(str(npz_path), allow_pickle=False) as d:
        required = {
            "timestamps_ms",
            "hand_normalized_landmarks",
            "hand_wrist_rel_shoulder",
            "hand_wrist_in_shoulder_frame",
            "hand_wrist_shoulder_velocity",
            "pose_elbows_rel_shoulder",
            "pose_elbows_in_frame",
            "pose_wrists_rel_shoulder",
            "pose_wrists_in_frame",
            "pose_arm_velocity",
            "pose_face_in_frame",
            "shoulder_midpoint",
            "shoulder_width",
            "shoulder_valid",
            "shoulder_axis_x",
            "shoulder_axis_y",
            "hand_to_pose_match_idx",
            "hand_pose_label_mismatch",
            "pose_upper_body_valid",
            "pose_face_valid",
            "hand_scale_valid",
        }
        missing = required - set(d.files)
        if missing:
            raise ValueError(f"{npz_path.name} missing keys: {sorted(missing)}")

        if d["timestamps_ms"].shape != (expected_frames,):
            raise ValueError(f"{npz_path.name} bad timestamps shape")
        if d["hand_normalized_landmarks"].shape != (expected_frames, 2, 21, 3):
            raise ValueError(f"{npz_path.name} bad hand_normalized_landmarks shape")
        if d["hand_wrist_in_shoulder_frame"].shape != (expected_frames, 2, 3):
            raise ValueError(f"{npz_path.name} bad hand_wrist_in_shoulder_frame shape")
        if d["pose_elbows_in_frame"].shape != (expected_frames, 2, 3):
            raise ValueError(f"{npz_path.name} bad pose_elbows_in_frame shape")
        if d["pose_arm_velocity"].shape != (expected_frames, 4, 3):
            raise ValueError(f"{npz_path.name} bad pose_arm_velocity shape")
        if d["pose_face_in_frame"].shape != (expected_frames, 11, 3):
            raise ValueError(f"{npz_path.name} bad pose_face_in_frame shape")

        sv = d["shoulder_valid"]
        hv = d["hand_scale_valid"]
        comb_hv = sv[:, None] & hv

        if sv.any():
            ax = d["shoulder_axis_x"][sv]
            ay = d["shoulder_axis_y"][sv]
            if not np.allclose(np.linalg.norm(ax, axis=-1), 1.0, atol=1e-5):
                raise ValueError(f"{npz_path.name} axis_x not unit length")
            if not np.allclose(np.linalg.norm(ay, axis=-1), 1.0, atol=1e-5):
                raise ValueError(f"{npz_path.name} axis_y not unit length")
            if not np.allclose(np.sum(ax * ay, axis=-1), 0.0, atol=1e-5):
                raise ValueError(f"{npz_path.name} shoulder axes not orthogonal")

        if comb_hv.any() and not np.isfinite(d["hand_wrist_in_shoulder_frame"][comb_hv]).all():
            raise ValueError(f"{npz_path.name} non-finite valid body-relative hand wrist")
        if (~comb_hv).any() and not np.isnan(d["hand_wrist_in_shoulder_frame"][~comb_hv]).all():
            raise ValueError(f"{npz_path.name} missing body-relative hand wrist must stay NaN")

        ubv = d["pose_upper_body_valid"]
        if (~ubv[:, :2]).any() and not np.isnan(d["pose_elbows_in_frame"][~ubv[:, :2]]).all():
            raise ValueError(f"{npz_path.name} invalid elbow must stay NaN")
        if (~ubv[:, 2:]).any() and not np.isnan(d["pose_wrists_in_frame"][~ubv[:, 2:]]).all():
            raise ValueError(f"{npz_path.name} invalid pose wrist must stay NaN")


def main():
    vp = json.loads(VIEWPOINT_METADATA_PATH.read_text(encoding="utf-8"))
    norm_manifest = json.loads(NORM_MANIFEST_PATH.read_text(encoding="utf-8"))
    pose_manifest = json.loads(POSE_MANIFEST_PATH.read_text(encoding="utf-8"))

    # Match strictly by (srNo, exact sourceFilename) — never by filename sorting
    norm_by_key = {(v["srNo"], v["sourceFilename"]): v for v in norm_manifest["videos"]}
    pose_by_key = {(v["srNo"], v["sourceFilename"]): v for v in pose_manifest["videos"]}

    fronts = [v for v in vp["videos"] if v.get("viewpoint") == "front"]
    fronts.sort(key=lambda v: (v["srNo"], v["takeIndex"]))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILES_DIR.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    output_videos = []
    failed_videos = []
    verified_count = 0

    for entry in fronts:
        key = (entry["srNo"], entry["sourceFilename"])
        rec_id = entry["recordingId"]
        nv = norm_by_key.get(key)
        pv = pose_by_key.get(key)

        if nv is None or pv is None:
            failed_videos.append(
                {
                    "recordingId": rec_id,
                    "sourceFilename": entry["sourceFilename"],
                    "error": f"Missing match (hand={nv is not None}, pose={pv is not None})",
                }
            )
            continue

        hand_path = NORM_DIR / nv["normalizedFile"]
        pose_path = POSE_DIR / pv["poseFile"]
        dst_name = f"{rec_id}.npz"
        dst_path = OUTPUT_FILES_DIR / dst_name

        try:
            with np.load(str(hand_path), allow_pickle=False) as hd, \
                 np.load(str(pose_path), allow_pickle=False) as pd:
                arrays, stats = combine_one_video(hd, pd)

            np.savez_compressed(str(dst_path), **arrays)
            verify_combined_npz(dst_path, stats["totalFrames"])
            verified_count += 1

            output_videos.append(
                {
                    "id": rec_id,
                    "srNo": entry["srNo"],
                    "takeIndex": entry["takeIndex"],
                    "viewpoint": entry["viewpoint"],
                    "viewpointConfidence": entry["confidence"],
                    "english": nv["english"],
                    "marathi": nv["marathi"],
                    "islGloss": nv["islGloss"],
                    "sourceFilename": entry["sourceFilename"],
                    "handNormalizedFile": f"../normalized/{nv['normalizedFile']}",
                    "poseFile": f"../pose_landmarks/{pv['poseFile']}",
                    "combinedFile": f"files/{dst_name}",
                    "npzSizeBytes": dst_path.stat().st_size,
                    "fps": nv["fps"],
                    "width": nv["width"],
                    "height": nv["height"],
                    "durationSec": nv["durationSec"],
                    **stats,
                }
            )
        except Exception as exc:
            failed_videos.append(
                {"recordingId": rec_id, "sourceFilename": entry["sourceFilename"], "error": str(exc)}
            )

    total_frames = sum(v["totalFrames"] for v in output_videos)
    valid_sh = sum(v["validShoulderFrames"] for v in output_videos)
    invalid_sh = sum(v["invalidShoulderFrames"] for v in output_videos)
    low_el = sum(v["lowVisibilityElbowInstances"] for v in output_videos)
    low_wr = sum(v["lowVisibilityWristInstances"] for v in output_videos)
    low_fc = sum(v["lowVisibilityFaceInstances"] for v in output_videos)
    checked_hp = sum(v["checkedHandPoseMatches"] for v in output_videos)
    mismatch_hp = sum(v["handPoseLabelMismatches"] for v in output_videos)
    total_bytes = sum(v["npzSizeBytes"] for v in output_videos)

    summary = {
        "conventions": {
            "cameraOrientation": "Unmirrored front-facing view (signer Left shoulder [11] has larger image x than Right shoulder [12])",
            "referenceOrigin": "Midpoint between Pose left_shoulder (11) and right_shoulder (12)",
            "scaleFactor": "2D image-plane Euclidean distance between shoulders (||L_xy - R_xy||)",
            "shoulderCoordinateSystem": {
                "axis_x": "Unit vector from Right shoulder (12) to Left shoulder (11) (camera-right)",
                "axis_y": "(-axis_x.y, axis_x.x), pointing downward along torso (matches image y convention: negative = above shoulders)",
                "local_z": "(z - midpoint_z) / shoulder_width",
            },
            "featureGroups": {
                "handshape": "hand_normalized_landmarks (N, 2, 21, 3)",
                "handMovementBodyRelative": "hand_wrist_rel_shoulder (N, 2, 3), hand_wrist_in_shoulder_frame (N, 2, 3), hand_wrist_shoulder_velocity (N, 2, 3)",
                "poseArmMovementBodyRelative": "pose_elbows_rel_shoulder (N, 2, 3), pose_elbows_in_frame (N, 2, 3), pose_wrists_rel_shoulder (N, 2, 3), pose_wrists_in_frame (N, 2, 3), pose_arm_velocity (N, 4, 3)",
                "poseFaceBodyRelative": "pose_face_in_frame (N, 11, 3) for Pose indices 0..10",
                "originalPreserved": "All original normalized hand arrays and full 33-point raw pose arrays retained verbatim",
            },
            "missingAndLowVisHandling": "Visibility threshold = 0.5; min shoulder width = 0.05; invalid values stay NaN and are masked via boolean validity arrays",
            "handednessCrossCheck": "Hand Landmarker slots (0=Left,1=Right) are NOT blindly assumed to match Pose wrists (15=Left,16=Right); mismatches are recorded in hand_pose_label_mismatch",
        },
        "totalFrontVideosTargeted": len(fronts),
        "videosCombinedSuccessfully": len(output_videos),
        "videosVerifiedReloaded": verified_count,
        "videosFailed": len(failed_videos),
        "totalFrames": total_frames,
        "validShoulderFrames": valid_sh,
        "invalidShoulderFrames": invalid_sh,
        "lowVisibilityElbowInstances": low_el,
        "lowVisibilityWristInstances": low_wr,
        "lowVisibilityFaceInstances": low_fc,
        "checkedHandPoseMatches": checked_hp,
        "handPoseLabelMismatches": mismatch_hp,
        "handPoseAgreementPercent": round(((checked_hp - mismatch_hp) / checked_hp) * 100.0, 2) if checked_hp else 0.0,
        "totalCombinedSizeMB": round(total_bytes / (1024 * 1024), 2),
        "elapsedSeconds": round(time.time() - start_time, 2),
    }

    manifest = {
        "summary": summary,
        "failedVideos": failed_videos,
        "videos": output_videos,
    }

    with OUTPUT_MANIFEST_PATH.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("=== COMBINED LANDMARKS REPORT ===")
    print(f"Front videos combined:        {summary['videosCombinedSuccessfully']} / {summary['totalFrontVideosTargeted']}")
    print(f"Videos reloaded & verified:   {summary['videosVerifiedReloaded']}")
    print(f"Failed videos:                {summary['videosFailed']}")
    print(f"Total frames (all matched):   {summary['totalFrames']}")
    print(f"Valid shoulder frames:        {summary['validShoulderFrames']} / {summary['totalFrames']}")
    print(f"Invalid shoulder frames:      {summary['invalidShoulderFrames']}")
    print(f"Low-vis elbow instances:      {summary['lowVisibilityElbowInstances']}")
    print(f"Low-vis wrist instances:      {summary['lowVisibilityWristInstances']}")
    print(f"Low-vis face instances:       {summary['lowVisibilityFaceInstances']}")
    print(f"Hand-to-Pose wrist agreement: {checked_hp - mismatch_hp} / {checked_hp} ({summary['handPoseAgreementPercent']:.2f}%)")
    print(f"Hand-to-Pose label mismatches:{mismatch_hp}")
    print(f"Total combined NPZ size:      {summary['totalCombinedSizeMB']:.2f} MB")
    print(f"Elapsed time:                 {summary['elapsedSeconds']:.2f} s")
    print(f"Manifest saved to:            {OUTPUT_MANIFEST_PATH}")

    if failed_videos:
        print("\n=== FAILED VIDEOS ===")
        for fv in failed_videos:
            print(f"  {fv['recordingId']}: {fv['error']}")

    return 0 if not failed_videos else 1


if __name__ == "__main__":
    raise SystemExit(main())
