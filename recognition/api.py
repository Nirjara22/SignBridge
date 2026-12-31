"""FastAPI web service wrapping SignBridge's existing recognition pipeline.

Reuses recognition/predict_sign.py directly (no duplicated algorithm, no changes
to dataset videos, models, landmark files, or predict_sign.py itself).

Endpoints:
- GET  /health    -> readiness check (models + 73 front-facing references)
- POST /recognise -> accepts multipart/form-data video (.mp4/.webm), runs the
                     existing MediaPipe + DTW pipeline against the 73 preloaded
                     front-facing references, and returns the exact same JSON
                     schema as predict_sign.py.

Start locally (after installing requirements.txt in an appropriate env):
    uvicorn api:app --host 0.0.0.0 --port 8000 --workers 1
"""

from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import uuid

import anyio
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np

# Ensure recognition/ is importable regardless of working directory
RECOGNITION_DIR = Path(__file__).resolve().parent
if str(RECOGNITION_DIR) not in sys.path:
    sys.path.insert(0, str(RECOGNITION_DIR))

import predict_sign as ps  # noqa: E402

ALLOWED_EXTENSIONS = {".mp4", ".webm"}
ALLOWED_MIME_PREFIXES = ("video/mp4", "video/webm")
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming chunks

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
RECOGNITION_TIMEOUT_SEC = float(os.getenv("RECOGNITION_TIMEOUT_SEC", "90"))

_raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000")
ALLOWED_ORIGINS = [o.strip() for o in _raw_origins.split(",") if o.strip()]

# Preloaded reference cache & single-request lock (keeps RAM stable on 1-2 GB hosts)
_references = []
_inference_lock = threading.Lock()
_startup_error = None


def _load_front_references():
    """Load and stride-sample the 73 front-facing combined landmark references once."""
    if not ps.HAND_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Missing hand model: {ps.HAND_MODEL_PATH}")
    if not ps.POSE_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Missing pose model: {ps.POSE_MODEL_PATH}")
    if not ps.VIEWPOINT_METADATA_PATH.is_file():
        raise FileNotFoundError(f"Missing viewpoint metadata: {ps.VIEWPOINT_METADATA_PATH}")
    if not ps.COMBINED_MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Missing combined manifest: {ps.COMBINED_MANIFEST_PATH}")

    vp_data = json.loads(ps.VIEWPOINT_METADATA_PATH.read_text(encoding="utf-8"))
    allowed_front_keys = {
        (v["srNo"], v["sourceFilename"])
        for v in vp_data["videos"]
        if v.get("viewpoint") == "front"
    }

    combined_manifest = json.loads(ps.COMBINED_MANIFEST_PATH.read_text(encoding="utf-8"))
    loaded = []

    for entry in combined_manifest["videos"]:
        if (entry["srNo"], entry["sourceFilename"]) not in allowed_front_keys:
            continue

        ref_path = ps.COMBINED_DIR / entry["combinedFile"]
        if not ref_path.is_file():
            raise FileNotFoundError(f"Missing reference NPZ: {ref_path}")

        with np.load(str(ref_path), allow_pickle=False) as ref_npz:
            ref_arrays = {k: ref_npz[k] for k in ref_npz.files}

        loaded.append(
            {
                "srNo": entry["srNo"],
                "english": entry["english"],
                "marathi": entry["marathi"],
                "islGloss": entry["islGloss"],
                "features": ps.to_dtw_features(ref_arrays, already_strided=False),
            }
        )

    if not loaded:
        raise RuntimeError("No front-facing reference recordings were loaded.")

    return loaded


def _get_safe_extension(filename, content_type):
    ext = Path(filename or "").suffix.lower()
    if ext in ALLOWED_EXTENSIONS:
        return ext
    mime = (content_type or "").lower()
    if mime.startswith("video/mp4"):
        return ".mp4"
    if mime.startswith("video/webm"):
        return ".webm"
    return ""


def _run_recognition(video_path: Path):
    """Run predict_sign's exact pipeline against preloaded front-facing references."""
    t0 = time.time()

    with _inference_lock:
        raw_hand, raw_pose, total_video_frames = ps.extract_query_hand_and_pose(video_path)
        norm_hand, _ = ps.normalize_video_npz(raw_hand)
        combined_query, _ = ps.combine_one_video(norm_hand, raw_pose)
        query_feats = ps.to_dtw_features(combined_query, already_strided=True)

        sampled_frames = query_feats["sampled_frames"]
        frames_with_hand = int((combined_query["hand_count"] > 0).sum())
        hand_detection_ratio = (
            frames_with_hand / sampled_frames if sampled_frames else 0.0
        )
        valid_shoulder_frames = int(combined_query["shoulder_valid"].sum())

        diagnostics = {
            "totalVideoFrames": total_video_frames,
            "sampledFrames": sampled_frames,
            "framesWithHands": frames_with_hand,
            "handDetectionRatio": round(hand_detection_ratio, 3),
            "validShoulderFrames": valid_shoulder_frames,
            "referenceCount": len(_references),
        }

        if sampled_frames < ps.MIN_SAMPLED_FRAMES:
            return {
                "ok": True,
                "recognized": False,
                "message": ps.UNRECOGNIZED_MESSAGE,
                "uncertaintyLabel": "Insufficient video length",
                "reason": (
                    f"Only {sampled_frames} sampled frames were read "
                    f"(minimum {ps.MIN_SAMPLED_FRAMES} required)."
                ),
                "diagnostics": diagnostics,
                "topMatches": [],
                "elapsedSec": round(time.time() - t0, 2),
            }

        if hand_detection_ratio < ps.MIN_HAND_DETECTION_RATIO:
            return {
                "ok": True,
                "recognized": False,
                "message": ps.UNRECOGNIZED_MESSAGE,
                "uncertaintyLabel": "Insufficient hand detection",
                "reason": (
                    f"Hands were detected in only {frames_with_hand}/{sampled_frames} "
                    f"sampled frames ({hand_detection_ratio * 100:.1f}%)."
                ),
                "diagnostics": diagnostics,
                "topMatches": [],
                "elapsedSec": round(time.time() - t0, 2),
            }

        scored = []
        for ref in _references:
            _, _, combined_cost = ps.compute_pair_cost_matrices(
                query_feats, ref["features"]
            )
            dist = ps.dtw_fast_antidiagonal(combined_cost)
            scored.append(
                {
                    "srNo": ref["srNo"],
                    "english": ref["english"],
                    "marathi": ref["marathi"],
                    "islGloss": ref["islGloss"],
                    "distance": round(float(dist), 4),
                }
            )

        scored.sort(key=lambda item: item["distance"])
        best = scored[0]
        second = scored[1] if len(scored) > 1 else None
        margin = (
            round(float(second["distance"] - best["distance"]), 4) if second else 0.0
        )

        recognized, uncertainty_label, reject_reason = ps.classify_match_reliability(
            best["distance"], margin
        )

        return {
            "ok": True,
            "recognized": recognized,
            "message": (
                "Experimental match found." if recognized else ps.UNRECOGNIZED_MESSAGE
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


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _references, _startup_error
    try:
        _references = _load_front_references()
        _startup_error = None
        print(
            f"SignBridge recognition service ready: {len(_references)} front-facing references loaded.",
            file=sys.stderr,
            flush=True,
        )
    except Exception as exc:
        _references = []
        _startup_error = str(exc)
        print(
            f"SignBridge recognition startup ERROR: {exc}",
            file=sys.stderr,
            flush=True,
        )
    yield


app = FastAPI(
    title="SignBridge Recognition API",
    description=(
        "Experimental limited-vocabulary ISL recognition service using "
        "MediaPipe Hand/Pose Landmarker and DTW against 73 front-facing "
        "single-signer reference recordings."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    models_ready = ps.HAND_MODEL_PATH.is_file() and ps.POSE_MODEL_PATH.is_file()
    ready = models_ready and len(_references) > 0 and _startup_error is None
    status_code = 200 if ready else 503
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "ok" if ready else "error",
            "service": "signbridge-recognition",
            "modelsReady": models_ready,
            "referenceCount": len(_references),
            "maxUploadMB": MAX_UPLOAD_MB,
            "timeoutSeconds": RECOGNITION_TIMEOUT_SEC,
            "error": _startup_error,
        },
    )


@app.post("/recognise")
async def recognise(video: UploadFile = File(...)):
    if _startup_error is not None or not _references:
        return JSONResponse(
            status_code=503,
            content={
                "ok": False,
                "recognized": False,
                "message": "Recognition service is not ready right now.",
            },
        )

    safe_ext = _get_safe_extension(video.filename, video.content_type)
    mime = (video.content_type or "").lower()
    has_allowed_mime = mime == "" or any(
        mime.startswith(prefix) for prefix in ALLOWED_MIME_PREFIXES
    )

    if not safe_ext or not has_allowed_mime:
        return JSONResponse(
            status_code=400,
            content={
                "ok": False,
                "recognized": False,
                "message": "Unsupported file format. Please provide an MP4 or WebM video.",
            },
        )

    temp_path = Path(tempfile.gettempdir()) / f"signbridge-{uuid.uuid4().hex}{safe_ext}"
    total_bytes = 0

    try:
        # Stream upload to temp file in 1 MB chunks to avoid spiking RAM
        with temp_path.open("wb") as out_file:
            while True:
                chunk = await video.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "ok": False,
                            "recognized": False,
                            "message": f"Video is too large. Please keep uploads under {MAX_UPLOAD_MB} MB.",
                        },
                    )
                out_file.write(chunk)

        if total_bytes == 0:
            return JSONResponse(
                status_code=400,
                content={
                    "ok": False,
                    "recognized": False,
                    "message": "The uploaded video file is empty.",
                },
            )

        with anyio.fail_after(RECOGNITION_TIMEOUT_SEC):
            result = await anyio.to_thread.run_sync(_run_recognition, temp_path)

        return JSONResponse(status_code=200, content=result)

    except TimeoutError:
        return JSONResponse(
            status_code=504,
            content={
                "ok": False,
                "recognized": False,
                "message": ps.UNRECOGNIZED_MESSAGE,
                "reason": "Recognition timed out. Please try a shorter video.",
            },
        )
    except Exception as exc:
        print(f"Recognition request failed: {exc}", file=sys.stderr, flush=True)
        return JSONResponse(
            status_code=500,
            content={
                "ok": False,
                "recognized": False,
                "message": ps.UNRECOGNIZED_MESSAGE,
                "reason": "Could not process the uploaded video file.",
            },
        )
    finally:
        await video.close()
        try:
            if temp_path.exists():
                temp_path.unlink()
        except OSError:
            pass
