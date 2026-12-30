import fs from "node:fs";
import path from "node:path";
import { Readable } from "node:stream";
import sentences from "@/data/isl-sentences.json";

export const runtime = "nodejs";

// Build an allowlist from the prepared dataset JSON.
// Only filenames listed inside the dataset's `videos` arrays may be served.
const ALLOWED_VIDEOS = new Set(sentences.flatMap((record) => record.videos));
const DATASET_DIR = path.resolve(process.cwd(), "dataset-source");

/**
 * Parse an HTTP Range header (for example: "bytes=0-1023", "bytes=1024-", "bytes=-512").
 * Returns { start, end } if valid, or null if invalid / unsatisfiable.
 */
function parseByteRange(rangeHeader, fileSize) {
  const match = /^bytes=(\d*)-(\d*)$/.exec(rangeHeader.trim());
  if (!match) {
    return null;
  }

  const [, startStr, endStr] = match;

  if (startStr === "" && endStr === "") {
    return null;
  }

  let start;
  let end;

  if (startStr === "") {
    // Suffix range: "bytes=-500" means the last 500 bytes
    const suffixLength = Number.parseInt(endStr, 10);
    if (!Number.isFinite(suffixLength) || suffixLength <= 0) {
      return null;
    }
    start = Math.max(fileSize - suffixLength, 0);
    end = fileSize - 1;
  } else {
    start = Number.parseInt(startStr, 10);
    end = endStr === "" ? fileSize - 1 : Number.parseInt(endStr, 10);
  }

  if (
    !Number.isFinite(start) ||
    !Number.isFinite(end) ||
    start < 0 ||
    end < start ||
    start >= fileSize
  ) {
    return null;
  }

  return {
    start,
    end: Math.min(end, fileSize - 1),
  };
}

function isSafeFilename(filename) {
  if (!filename || typeof filename !== "string") {
    return false;
  }

  // Reject path separators, null bytes, and parent directory references.
  if (
    filename.includes("/") ||
    filename.includes("\\") ||
    filename.includes("\0") ||
    filename.includes("..")
  ) {
    return false;
  }

  if (path.basename(filename) !== filename) {
    return false;
  }

  return filename.toLowerCase().endsWith(".mp4");
}

export async function GET(request, context) {
  const { filename: rawFilename } = await context.params;

  let decodedFilename;
  try {
    decodedFilename = decodeURIComponent(rawFilename);
  } catch {
    return Response.json(
      { error: "Invalid filename encoding." },
      { status: 400 }
    );
  }

  if (!isSafeFilename(decodedFilename)) {
    return Response.json({ error: "Invalid video filename." }, { status: 400 });
  }

  if (!ALLOWED_VIDEOS.has(decodedFilename)) {
    return Response.json(
      { error: "Video not found in dataset." },
      { status: 404 }
    );
  }

  const filePath = path.resolve(DATASET_DIR, decodedFilename);

  // Extra defense-in-depth check that the resolved path stays inside dataset-source/.
  if (!filePath.startsWith(DATASET_DIR + path.sep)) {
    return Response.json({ error: "Access denied." }, { status: 403 });
  }

  let fileStats;
  try {
    fileStats = await fs.promises.stat(filePath);
    if (!fileStats.isFile()) {
      return Response.json({ error: "Video file not found." }, { status: 404 });
    }
  } catch {
    return Response.json({ error: "Video file not found." }, { status: 404 });
  }

  const fileSize = fileStats.size;
  const rangeHeader = request.headers.get("range");

  if (rangeHeader) {
    const byteRange = parseByteRange(rangeHeader, fileSize);
    if (!byteRange) {
      return new Response(null, {
        status: 416,
        headers: {
          "Content-Range": `bytes */${fileSize}`,
        },
      });
    }

    const { start, end } = byteRange;
    const chunkSize = end - start + 1;
    const nodeStream = fs.createReadStream(filePath, { start, end });
    const webStream = Readable.toWeb(nodeStream);

    return new Response(webStream, {
      status: 206,
      headers: {
        "Content-Range": `bytes ${start}-${end}/${fileSize}`,
        "Accept-Ranges": "bytes",
        "Content-Length": String(chunkSize),
        "Content-Type": "video/mp4",
        "Cache-Control": "public, max-age=3600",
      },
    });
  }

  const nodeStream = fs.createReadStream(filePath);
  const webStream = Readable.toWeb(nodeStream);

  return new Response(webStream, {
    status: 200,
    headers: {
      "Content-Length": String(fileSize),
      "Accept-Ranges": "bytes",
      "Content-Type": "video/mp4",
      "Cache-Control": "public, max-age=3600",
    },
  });
}
