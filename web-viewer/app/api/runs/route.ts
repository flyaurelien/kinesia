import fs from "node:fs";
import { Readable, Transform } from "node:stream";
import { pipeline } from "node:stream/promises";

import { createRun, deleteRun, listRuns } from "@/lib/server/store";
import { startProcessing } from "@/lib/server/worker";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const VIDEO_TYPES = /\.(mp4|mov|m4v|avi|mkv|webm)$/i;
const MAX_PEOPLE = 128; // the form's limit (components/library/new-analysis.tsx) and the CLI's
const MAX_BYTES = 20 * 1024 ** 3; // far above a 10-minute 4K phone clip; stops a runaway upload filling the disk

/** Fails the upload once it passes MAX_BYTES. */
function sizeLimit(): Transform {
  let total = 0;
  return new Transform({
    transform(chunk: Buffer, _encoding, done) {
      total += chunk.length;
      done(total > MAX_BYTES ? new Error(`the file is larger than ${MAX_BYTES / 1024 ** 3} GB`) : null, chunk);
    },
  });
}

export async function GET() {
  return Response.json({ runs: listRuns() });
}

/**
 * Upload a video and start its analysis. The body is the raw file; options
 * travel in the query string (`name`, `filename`, `max_people`).
 */
export async function POST(request: Request) {
  const url = new URL(request.url);
  const filename = url.searchParams.get("filename") ?? "video.mp4";
  if (!VIDEO_TYPES.test(filename)) {
    return Response.json({ error: "Unsupported file type: use MP4, MOV, M4V, AVI, MKV or WebM." }, { status: 400 });
  }
  if (!request.body) return Response.json({ error: "Empty upload." }, { status: 400 });
  const name = (url.searchParams.get("name") ?? "").trim() || filename.replace(/\.[^.]+$/, "");
  const people = url.searchParams.get("max_people");
  const maxPeople = people ? Number(people) : undefined;
  if (maxPeople !== undefined && !(Number.isInteger(maxPeople) && maxPeople >= 1 && maxPeople <= MAX_PEOPLE)) {
    return Response.json({ error: `max_people must be a whole number from 1 to ${MAX_PEOPLE}.` }, { status: 400 });
  }

  const { id, sourcePath } = createRun({ name, originalName: filename, maxPeople });
  try {
    await pipeline(Readable.fromWeb(request.body as never), sizeLimit(), fs.createWriteStream(sourcePath));
  } catch (error) {
    deleteRun(id);
    return Response.json({ error: `Upload interrupted: ${String(error)}` }, { status: 500 });
  }
  if (fs.statSync(sourcePath).size === 0) {
    deleteRun(id);
    return Response.json({ error: "The uploaded file is empty." }, { status: 400 });
  }
  try {
    await startProcessing(id);
  } catch (error) {
    deleteRun(id);
    return Response.json({ error: (error as Error).message }, { status: 500 });
  }
  return Response.json({ id }, { status: 201 });
}
