"use client";

import { useEffect, useRef, useState } from "react";
import styles from "./IslToTextWorkspace.module.css";

const DEFAULT_IDLE_MESSAGE =
  "Upload or record a front-facing MP4/WebM signing video, then click Recognise Sign to match against the 73 front-facing reference sentences. (Side-view recordings and the 5 side-only classes 4, 8, 43, 53, 64 are not supported.)";

const UNRECOGNIZED_MESSAGE =
  "Unable to recognize this sign. Please try again.";

function formatFileSize(bytes) {
  if (!bytes || bytes <= 0) return "0 KB";
  const mb = bytes / (1024 * 1024);
  if (mb >= 1) {
    return `${mb.toFixed(2)} MB`;
  }
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function getSupportedRecorderMimeType() {
  if (typeof window === "undefined" || !window.MediaRecorder) {
    return "";
  }

  const candidates = [
    "video/webm;codecs=vp9",
    "video/webm;codecs=vp8",
    "video/webm",
    "video/mp4",
  ];

  return (
    candidates.find((type) => MediaRecorder.isTypeSupported(type)) || ""
  );
}

export default function IslToTextWorkspace() {
  const [inputMode, setInputMode] = useState("upload"); // "upload" | "webcam"

  // Uploaded MP4 state
  const [uploadedFile, setUploadedFile] = useState(null);
  const [uploadedUrl, setUploadedUrl] = useState("");

  // Webcam & recording state
  const [cameraStream, setCameraStream] = useState(null);
  const [isCameraLoading, setIsCameraLoading] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [recordedBlob, setRecordedBlob] = useState(null);
  const [recordedUrl, setRecordedUrl] = useState("");
  const [showRecordedPreview, setShowRecordedPreview] = useState(false);

  // Feedback & recognition state
  const [error, setError] = useState("");
  const [isRecognising, setIsRecognising] = useState(false);
  const [recognitionResult, setRecognitionResult] = useState(null);

  const fileInputRef = useRef(null);
  const liveVideoRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const recordedChunksRef = useRef([]);
  const activeStreamRef = useRef(null);

  // Revoke object URLs whenever they change or the component unmounts.
  useEffect(() => {
    return () => {
      if (uploadedUrl) {
        URL.revokeObjectURL(uploadedUrl);
      }
    };
  }, [uploadedUrl]);

  useEffect(() => {
    return () => {
      if (recordedUrl) {
        URL.revokeObjectURL(recordedUrl);
      }
    };
  }, [recordedUrl]);

  // Attach the live webcam stream to the preview <video> element.
  useEffect(() => {
    if (liveVideoRef.current && cameraStream && !showRecordedPreview) {
      liveVideoRef.current.srcObject = cameraStream;
    }
  }, [cameraStream, showRecordedPreview]);

  // Ensure camera and recorder are stopped when leaving the page.
  useEffect(() => {
    return () => {
      if (
        mediaRecorderRef.current &&
        mediaRecorderRef.current.state !== "inactive"
      ) {
        mediaRecorderRef.current.stop();
      }
      if (activeStreamRef.current) {
        activeStreamRef.current.getTracks().forEach((track) => track.stop());
        activeStreamRef.current = null;
      }
    };
  }, []);

  function stopCameraTracks() {
    if (
      mediaRecorderRef.current &&
      mediaRecorderRef.current.state !== "inactive"
    ) {
      mediaRecorderRef.current.stop();
    }

    if (activeStreamRef.current) {
      activeStreamRef.current.getTracks().forEach((track) => track.stop());
      activeStreamRef.current = null;
    }

    setCameraStream(null);
    setIsRecording(false);
  }

  function handleModeChange(nextMode) {
    if (nextMode === inputMode || isRecognising) return;

    setError("");
    setRecognitionResult(null);

    if (nextMode === "upload") {
      stopCameraTracks();
    }

    setInputMode(nextMode);
  }

  // ---- Upload handlers ----
  function handleFileChange(event) {
    const file = event.target.files?.[0];
    setRecognitionResult(null);

    if (!file) {
      return;
    }

    const isMp4 =
      file.type === "video/mp4" || file.name.toLowerCase().endsWith(".mp4");

    if (!isMp4) {
      setError("Please select a valid MP4 video file.");
      event.target.value = "";
      return;
    }

    setError("");
    setUploadedFile(file);
    setUploadedUrl(URL.createObjectURL(file));
  }

  function handleClearUpload() {
    setUploadedFile(null);
    setUploadedUrl("");
    setRecognitionResult(null);
    setError("");

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  // ---- Webcam handlers ----
  async function handleStartCamera() {
    setError("");
    setRecognitionResult(null);

    if (
      typeof navigator === "undefined" ||
      !navigator.mediaDevices ||
      !navigator.mediaDevices.getUserMedia
    ) {
      setError(
        "Webcam access is not supported in this browser or context. Try opening the app on localhost or HTTPS."
      );
      return;
    }

    setIsCameraLoading(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: false,
      });
      activeStreamRef.current = stream;
      setCameraStream(stream);
      setShowRecordedPreview(false);
    } catch (err) {
      if (err?.name === "NotAllowedError") {
        setError(
          "Camera permission was denied. Please allow camera access in your browser settings and try again."
        );
      } else if (err?.name === "NotFoundError") {
        setError("No camera device was found on this computer.");
      } else {
        setError("Unable to start the camera. Please check your device and try again.");
      }
    } finally {
      setIsCameraLoading(false);
    }
  }

  function handleStopCamera() {
    stopCameraTracks();
    setError("");
  }

  function handleStartRecording() {
    if (!activeStreamRef.current) {
      setError("Please click Start Camera before recording.");
      return;
    }

    if (typeof window === "undefined" || !window.MediaRecorder) {
      setError("Video recording is not supported in this browser.");
      return;
    }

    setError("");
    setRecognitionResult(null);
    setShowRecordedPreview(false);
    setRecordedBlob(null);
    setRecordedUrl("");
    recordedChunksRef.current = [];

    try {
      const mimeType = getSupportedRecorderMimeType();
      const recorder = mimeType
        ? new MediaRecorder(activeStreamRef.current, { mimeType })
        : new MediaRecorder(activeStreamRef.current);

      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          recordedChunksRef.current.push(event.data);
        }
      };

      recorder.onstop = () => {
        const finalType = mimeType || "video/webm";
        const blob = new Blob(recordedChunksRef.current, { type: finalType });
        if (blob.size > 0) {
          setRecordedBlob(blob);
          setRecordedUrl(URL.createObjectURL(blob));
        }
        setIsRecording(false);
      };

      mediaRecorderRef.current = recorder;
      recorder.start();
      setIsRecording(true);
    } catch {
      setError("Could not start video recording. Please try again.");
      setIsRecording(false);
    }
  }

  function handleStopRecording() {
    if (
      mediaRecorderRef.current &&
      mediaRecorderRef.current.state === "recording"
    ) {
      mediaRecorderRef.current.stop();
    }
  }

  function handleShowPreview() {
    if (!recordedUrl) return;
    setShowRecordedPreview(true);
  }

  function handleReturnToLive() {
    setShowRecordedPreview(false);
  }

  function handleDiscardRecording() {
    setRecordedBlob(null);
    setRecordedUrl("");
    setShowRecordedPreview(false);
    setRecognitionResult(null);
    setError("");
  }

  // ---- Recognise Sign handler (calls POST /api/recognise) ----
  async function handleRecogniseSign() {
    if (isRecognising) return;

    if (isRecording) {
      setError("Please stop recording before clicking Recognise Sign.");
      return;
    }

    const activeFile =
      inputMode === "upload" ? uploadedFile : recordedBlob;

    if (!activeFile) {
      setError(
        inputMode === "upload"
          ? "Please upload an MP4 video before clicking Recognise Sign."
          : "Please record a signing video before clicking Recognise Sign."
      );
      setRecognitionResult(null);
      return;
    }

    setError("");
    setIsRecognising(true);
    setRecognitionResult(null);

    try {
      const formData = new FormData();
      if (inputMode === "upload") {
        formData.append("video", uploadedFile, uploadedFile.name);
      } else {
        const ext = recordedBlob.type.includes("mp4") ? "mp4" : "webm";
        formData.append("video", recordedBlob, `webcam-recording.${ext}`);
      }

      const response = await fetch("/api/recognise", {
        method: "POST",
        body: formData,
      });

      const data = await response.json();
      setRecognitionResult(data);
    } catch {
      setRecognitionResult({
        ok: false,
        recognized: false,
        message: UNRECOGNIZED_MESSAGE,
        reason: "Could not reach the recognition endpoint.",
        topMatches: [],
      });
    } finally {
      setIsRecognising(false);
    }
  }

  const matched = recognitionResult?.recognized ? recognitionResult.match : null;
  const topMatches = Array.isArray(recognitionResult?.topMatches)
    ? recognitionResult.topMatches
    : [];

  const statusBadgeText = isRecognising
    ? "Processing..."
    : !recognitionResult
      ? "Experimental"
      : matched
        ? `Match • #${matched.srNo}`
        : "Not recognised";

  return (
    <div className={styles.layout}>
      {/* Input Panel */}
      <section className={styles.panel} aria-labelledby="input-heading">
        <h2 id="input-heading" className={styles.panelTitle}>
          Provide a Signing Video
        </h2>

        {/* Method switcher */}
        <div
          className={styles.modeTabs}
          role="tablist"
          aria-label="Choose video input method"
        >
          <button
            type="button"
            role="tab"
            aria-selected={inputMode === "upload"}
            onClick={() => handleModeChange("upload")}
            className={`${styles.modeTab} ${
              inputMode === "upload" ? styles.modeTabActive : ""
            }`}
          >
            Upload Video (MP4)
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={inputMode === "webcam"}
            onClick={() => handleModeChange("webcam")}
            className={`${styles.modeTab} ${
              inputMode === "webcam" ? styles.modeTabActive : ""
            }`}
          >
            Use Webcam
          </button>
        </div>

        {/* Upload mode */}
        {inputMode === "upload" ? (
          <div className={styles.sectionBody}>
            <div className={styles.field}>
              <label htmlFor="isl-video-upload" className={styles.label}>
                Select an ISL video file (.mp4)
              </label>
              <input
                ref={fileInputRef}
                id="isl-video-upload"
                type="file"
                accept="video/mp4,.mp4"
                onChange={handleFileChange}
                className={styles.fileInput}
              />
            </div>

            {uploadedUrl ? (
              <div className={styles.mediaBlock}>
                <div className={styles.videoWrapper}>
                  <video
                    key={uploadedUrl}
                    controls
                    preload="metadata"
                    playsInline
                    className={styles.videoPlayer}
                  >
                    <source src={uploadedUrl} type="video/mp4" />
                    Your browser does not support HTML5 video playback.
                  </video>
                </div>

                <div className={styles.fileMetaRow}>
                  <p className={styles.fileMeta}>
                    <strong>{uploadedFile?.name}</strong> (
                    {formatFileSize(uploadedFile?.size)})
                  </p>
                  <button
                    type="button"
                    onClick={handleClearUpload}
                    className={styles.secondaryButton}
                  >
                    Remove
                  </button>
                </div>
              </div>
            ) : (
              <div className={styles.emptyStage}>
                <svg
                  width="36"
                  height="36"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                  className={styles.stageIcon}
                >
                  <path d="M12 16V4" />
                  <path d="m7 9 5-5 5 5" />
                  <path d="M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" />
                </svg>
                <p className={styles.stageText}>
                  Choose an MP4 video from your device to preview it here.
                </p>
              </div>
            )}
          </div>
        ) : null}

        {/* Webcam mode */}
        {inputMode === "webcam" ? (
          <div className={styles.sectionBody}>
            <div className={styles.videoWrapper}>
              {showRecordedPreview && recordedUrl ? (
                <video
                  key={recordedUrl}
                  src={recordedUrl}
                  controls
                  playsInline
                  className={styles.videoPlayer}
                />
              ) : cameraStream ? (
                <video
                  ref={liveVideoRef}
                  autoPlay
                  muted
                  playsInline
                  className={`${styles.videoPlayer} ${styles.mirroredVideo}`}
                />
              ) : (
                <div className={styles.cameraIdle}>
                  <svg
                    width="38"
                    height="38"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.6"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    aria-hidden="true"
                    className={styles.stageIcon}
                  >
                    <path d="m16 10 4.5-2.5a1 1 0 0 1 1.5.9v7.2a1 1 0 0 1-1.5.9L16 14" />
                    <rect x="2" y="6" width="14" height="12" rx="2.5" />
                  </svg>
                  <p className={styles.cameraIdleText}>
                    Camera is off. Click <strong>Start Camera</strong> to grant
                    permission and begin.
                  </p>
                </div>
              )}

              {isRecording ? (
                <span className={styles.recordingIndicator} aria-live="polite">
                  <span className={styles.recordingDot} aria-hidden="true" />
                  Recording...
                </span>
              ) : null}
            </div>

            <div className={styles.controlsRow}>
              {!cameraStream ? (
                <button
                  type="button"
                  onClick={handleStartCamera}
                  disabled={isCameraLoading}
                  className={styles.secondaryButton}
                >
                  {isCameraLoading ? "Starting..." : "Start Camera"}
                </button>
              ) : (
                <>
                  {!isRecording ? (
                    <button
                      type="button"
                      onClick={handleStartRecording}
                      className={styles.secondaryButton}
                    >
                      Start Recording
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={handleStopRecording}
                      className={styles.stopButton}
                    >
                      Stop Recording
                    </button>
                  )}

                  <button
                    type="button"
                    onClick={handleStopCamera}
                    className={styles.ghostButton}
                  >
                    Stop Camera
                  </button>
                </>
              )}

              {recordedUrl && !isRecording ? (
                !showRecordedPreview ? (
                  <button
                    type="button"
                    onClick={handleShowPreview}
                    className={styles.secondaryButton}
                  >
                    Preview
                  </button>
                ) : cameraStream ? (
                  <button
                    type="button"
                    onClick={handleReturnToLive}
                    className={styles.ghostButton}
                  >
                    Live Camera
                  </button>
                ) : null
              ) : null}

              {recordedUrl && !isRecording ? (
                <button
                  type="button"
                  onClick={handleDiscardRecording}
                  className={styles.ghostButton}
                >
                  Discard
                </button>
              ) : null}
            </div>

            {recordedBlob ? (
              <p className={styles.fileMeta}>
                Recorded clip ready ({formatFileSize(recordedBlob.size)}). Click{" "}
                <strong>Preview</strong> to play it back.
              </p>
            ) : null}
          </div>
        ) : null}

        {error ? (
          <p role="alert" className={styles.errorText}>
            {error}
          </p>
        ) : null}

        <div className={styles.actions}>
          <button
            type="button"
            onClick={handleRecogniseSign}
            disabled={isRecognising}
            className={styles.primaryButton}
          >
            {isRecognising ? "Recognising..." : "Recognise Sign"}
          </button>
        </div>
      </section>

      {/* Result Panel */}
      <section
        className={styles.panel}
        aria-labelledby="result-heading"
        aria-live="polite"
      >
        <div className={styles.resultHeader}>
          <h2 id="result-heading" className={styles.panelTitle}>
            Recognition Result
          </h2>
          <span
            className={`${styles.statusBadge} ${
              matched ? styles.statusSuccess : ""
            }`}
          >
            {statusBadgeText}
          </span>
        </div>

        {/* Loading state */}
        {isRecognising ? (
          <div className={styles.noticeBox}>
            <p className={styles.noticeText}>
              Extracting hand and pose landmarks and comparing against 73
              front-facing reference videos...
            </p>
          </div>
        ) : null}

        {/* Initial idle state */}
        {!isRecognising && !recognitionResult ? (
          <div className={styles.noticeBox}>
            <p className={styles.noticeText}>{DEFAULT_IDLE_MESSAGE}</p>
          </div>
        ) : null}

        {/* Rejected / unreliable / error state */}
        {!isRecognising && recognitionResult && !matched ? (
          <div className={styles.rejectBox} role="status">
            <p className={styles.rejectText}>
              {recognitionResult.message || UNRECOGNIZED_MESSAGE}
            </p>
            {recognitionResult.uncertaintyLabel ? (
              <p className={styles.attemptMeta}>
                Status: <strong>{recognitionResult.uncertaintyLabel}</strong>
              </p>
            ) : null}
            {recognitionResult.reason ? (
              <p className={styles.attemptMeta}>{recognitionResult.reason}</p>
            ) : null}
          </div>
        ) : null}

        {/* Recognised state */}
        {!isRecognising && matched ? (
          <div className={styles.noticeBox}>
            <p className={styles.noticeText}>
              {recognitionResult.uncertaintyLabel || "Experimental match"}
            </p>
            <p className={styles.attemptMeta}>
              DTW distance:{" "}
              <strong>{Number(recognitionResult.distance).toFixed(4)}</strong>{" "}
              &bull; Margin vs. #2:{" "}
              <strong>{Number(recognitionResult.margin).toFixed(4)}</strong>{" "}
              &bull; Time: {recognitionResult.elapsedSec}s
            </p>
          </div>
        ) : null}

        <dl className={styles.detailsGrid}>
          <div className={styles.detailItem}>
            <dt className={styles.detailLabel}>Recognised English Sentence</dt>
            <dd className={styles.detailValue}>
              {matched ? matched.english : "\u2014"}
            </dd>
          </div>
          <div className={styles.detailItem}>
            <dt className={styles.detailLabel}>Marathi Translation</dt>
            <dd className={styles.detailValue}>
              {matched ? matched.marathi : "\u2014"}
            </dd>
          </div>
          <div className={styles.detailItem}>
            <dt className={styles.detailLabel}>ISL Gloss</dt>
            <dd className={styles.detailValue}>
              {matched ? matched.islGloss : "\u2014"}
            </dd>
          </div>
        </dl>

        {/* Ranked candidate list (transparent experimental output) */}
        {!isRecognising && topMatches.length > 0 ? (
          <div className={styles.candidatesBlock}>
            <h3 className={styles.candidatesTitle}>
              Top Ranked Candidates (Lower DTW Distance = Closer)
            </h3>
            <ol className={styles.candidatesList}>
              {topMatches.map((item) => (
                <li key={item.srNo} className={styles.candidateRow}>
                  <span className={styles.candidateText}>
                    <strong>#{item.srNo}</strong> {item.english}
                  </span>
                  <span className={styles.candidateDist}>
                    {Number(item.distance).toFixed(4)}
                  </span>
                </li>
              ))}
            </ol>
          </div>
        ) : null}

        <p className={styles.privacyNote}>
          Experimental limited-vocabulary recognition (73 front-facing
          single-signer reference sentences; 5 side-only classes excluded). This
          is not unrestricted continuous ISL translation. DTW distance is a
          similarity score, not a calibrated confidence percentage. Uploaded
          videos are deleted automatically right after processing.
        </p>
      </section>
    </div>
  );
}
