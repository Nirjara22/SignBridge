import { spawn } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

export const runtime = "nodejs";

const PROJECT_ROOT = process.cwd();
const PYTHON_EXECUTABLE = path.join(
  PROJECT_ROOT,
  "recognition",
  ".venv",
  "Scripts",
  "python.exe"
);
const PREDICT_SCRIPT = path.join(PROJECT_ROOT, "recognition", "predict_sign.py");

const MAX_UPLOAD_BYTES = 50 * 1024 * 1024; // 50 MB safety limit
const LOCAL_TIMEOUT_MS = 60_000; // 60 s for local Python subprocess
const REMOTE_TIMEOUT_MS = 120_000; // 120 s (> FastAPI's 90 s timeout)
const RESULT_PREFIX = "SIGNBRIDGE_RESULT:";
const UNRECOGNIZED_MESSAGE = "Unable to recognize this sign. Please try again.";

const ALLOWED_EXTENSIONS = new Set([".mp4", ".webm"]);
const ALLOWED_MIME_PREFIXES = ["video/mp4", "video/webm"];

function getSafeExtension(file) {
  const name = typeof file.name === "string" ? file.name.toLowerCase() : "";
  const ext = path.extname(name);
  if (ALLOWED_EXTENSIONS.has(ext)) {
    return ext;
  }

  const mime = typeof file.type === "string" ? file.type.toLowerCase() : "";
  if (mime.startsWith("video/mp4")) return ".mp4";
  if (mime.startsWith("video/webm")) return ".webm";
  return "";
}

function getRemoteRecogniseUrl() {
  const raw = process.env.RECOGNITION_API_URL?.trim();
  if (!raw) {
    return null;
  }

  const normalized = raw.replace(/\/+$/, "");
  const parsed = new URL(normalized);
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error("Invalid RECOGNITION_API_URL protocol.");
  }

  return `${normalized}/recognise`;
}

async function forwardToRecognitionService(targetUrl, videoFile, safeExt) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REMOTE_TIMEOUT_MS);

  const forwardForm = new FormData();
  const safeName =
    typeof videoFile.name === "string" && videoFile.name.trim()
      ? videoFile.name.trim()
      : `upload${safeExt}`;
  forwardForm.append("video", videoFile, safeName);

  try {
    const response = await fetch(targetUrl, {
      method: "POST",
      body: forwardForm,
      signal: controller.signal,
      cache: "no-store",
    });

    let data = null;
    try {
      data = await response.json();
    } catch {
      console.error(
        `Remote recognition service returned non-JSON body (HTTP ${response.status}).`
      );
      return Response.json(
        {
          ok: false,
          recognized: false,
          message: UNRECOGNIZED_MESSAGE,
          reason: "Recognition service returned an unreadable response.",
        },
        { status: 502 }
      );
    }

    if (response.ok) {
      // Preserve the exact FastAPI JSON structure expected by the frontend.
      return Response.json(data, { status: 200 });
    }

    // Pass through safe user-facing fields only (never expose internal URLs/secrets).
    console.error(
      `Remote recognition service returned HTTP ${response.status}.`
    );
    const safeStatus =
      response.status >= 400 && response.status < 600 ? response.status : 502;
    return Response.json(
      {
        ok: false,
        recognized: false,
        message:
          typeof data?.message === "string" && data.message.trim()
            ? data.message
            : UNRECOGNIZED_MESSAGE,
        reason:
          typeof data?.reason === "string" && data.reason.trim()
            ? data.reason
            : undefined,
      },
      { status: safeStatus }
    );
  } catch (err) {
    if (err?.name === "AbortError") {
      console.error("Remote recognition request timed out.");
      return Response.json(
        {
          ok: false,
          recognized: false,
          message: UNRECOGNIZED_MESSAGE,
          reason: "Recognition timed out. Please try a shorter video.",
        },
        { status: 504 }
      );
    }

    console.error("Failed to reach remote recognition service:", err?.name || "Error");
    return Response.json(
      {
        ok: false,
        recognized: false,
        message: "Recognition service is temporarily unavailable. Please try again in a moment.",
      },
      { status: 503 }
    );
  } finally {
    clearTimeout(timer);
  }
}

function runPythonInference(videoPath) {
  return new Promise((resolve, reject) => {
    const child = spawn(PYTHON_EXECUTABLE, [PREDICT_SCRIPT, videoPath], {
      cwd: PROJECT_ROOT,
      windowsHide: true,
      stdio: ["ignore", "pipe", "pipe"],
      env: {
        ...process.env,
        PYTHONIOENCODING: "utf-8",
        PYTHONUTF8: "1",
      },
    });

    const stdoutChunks = [];
    const stderrChunks = [];
    let settled = false;

    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        child.kill();
        reject(new Error("Recognition timed out. Please try a shorter video."));
      }
    }, LOCAL_TIMEOUT_MS);

    child.stdout.on("data", (chunk) => {
      stdoutChunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
    });

    child.stderr.on("data", (chunk) => {
      stderrChunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
    });

    child.on("error", (err) => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        console.error("Failed to spawn Python recognizer:", err);
        reject(new Error("Could not start the recognition service."));
      }
    });

    child.on("close", (code) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);

      const stdout = Buffer.concat(stdoutChunks).toString("utf8");
      const stderr = Buffer.concat(stderrChunks).toString("utf8");

      const lines = stdout.split(/\r?\n/);
      const resultLine = [...lines]
        .reverse()
        .find((line) => line.startsWith(RESULT_PREFIX));

      if (!resultLine) {
        console.error(
          `Python recognizer failed (exit code ${code}):`,
          stderr.trim() || "(no stderr output)"
        );
        reject(
          new Error("Recognition could not complete because of a processing error.")
        );
        return;
      }

      try {
        const parsed = JSON.parse(resultLine.slice(RESULT_PREFIX.length));
        resolve(parsed);
      } catch {
        console.error("Failed to parse Python recognizer JSON output.");
        reject(new Error("Recognition returned an unreadable response."));
      }
    });
  });
}

export async function POST(request) {
  let formData;
  try {
    formData = await request.formData();
  } catch {
    return Response.json(
      {
        ok: false,
        recognized: false,
        message: "Invalid upload request. Expected multipart form data.",
      },
      { status: 400 }
    );
  }

  const videoFile = formData.get("video");
  if (!videoFile || typeof videoFile.arrayBuffer !== "function") {
    return Response.json(
      {
        ok: false,
        recognized: false,
        message: "Please upload an MP4 or WebM signing video.",
      },
      { status: 400 }
    );
  }

  if (videoFile.size <= 0) {
    return Response.json(
      {
        ok: false,
        recognized: false,
        message: "The uploaded video file is empty.",
      },
      { status: 400 }
    );
  }

  if (videoFile.size > MAX_UPLOAD_BYTES) {
    return Response.json(
      {
        ok: false,
        recognized: false,
        message: "Video is too large. Please keep uploads under 50 MB.",
      },
      { status: 413 }
    );
  }

  const safeExt = getSafeExtension(videoFile);
  const mime = typeof videoFile.type === "string" ? videoFile.type.toLowerCase() : "";
  const hasAllowedMime =
    mime === "" || ALLOWED_MIME_PREFIXES.some((prefix) => mime.startsWith(prefix));

  if (!safeExt || !hasAllowedMime) {
    return Response.json(
      {
        ok: false,
        recognized: false,
        message: "Unsupported file format. Please provide an MP4 or WebM video.",
      },
      { status: 400 }
    );
  }

  // Remote FastAPI mode (used on Render when RECOGNITION_API_URL is configured)
  let remoteUrl = null;
  try {
    remoteUrl = getRemoteRecogniseUrl();
  } catch (err) {
    console.error("Invalid recognition service configuration:", err?.message);
    return Response.json(
      {
        ok: false,
        recognized: false,
        message: "Recognition service is not configured properly.",
      },
      { status: 500 }
    );
  }

  if (remoteUrl) {
    return forwardToRecognitionService(remoteUrl, videoFile, safeExt);
  }

  // Local Windows development fallback (when RECOGNITION_API_URL is not set)
  if (!fs.existsSync(PYTHON_EXECUTABLE) || !fs.existsSync(PREDICT_SCRIPT)) {
    return Response.json(
      {
        ok: false,
        recognized: false,
        message: "Recognition environment is not available on this server.",
      },
      { status: 500 }
    );
  }

  const tempFilename = `signbridge-${crypto.randomUUID()}${safeExt}`;
  const tempFilePath = path.join(os.tmpdir(), tempFilename);

  try {
    const buffer = Buffer.from(await videoFile.arrayBuffer());
    await fs.promises.writeFile(tempFilePath, buffer);

    const result = await runPythonInference(tempFilePath);
    return Response.json(result, { status: result.ok === false ? 500 : 200 });
  } catch (err) {
    return Response.json(
      {
        ok: false,
        recognized: false,
        message: UNRECOGNIZED_MESSAGE,
        reason: err?.message || "Unexpected recognition error.",
      },
      { status: 500 }
    );
  } finally {
    try {
      await fs.promises.unlink(tempFilePath);
    } catch {
      // Ignore cleanup errors if the file was never written.
    }
  }
}
