import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

import { projectRoot, pythonExecutable, runDir } from "./paths";

function environment(): NodeJS.ProcessEnv {
  const root = projectRoot();
  return {
    ...process.env,
    KINESIA_ROOT: root,
    PYTHONPATH: path.join(root, "src"),
    PYTHONUNBUFFERED: "1",
  };
}

/** Why `kinesia` could not be launched, in words a user can act on. */
function launchError(error: Error): string {
  return `Could not start Python (${pythonExecutable()}): ${error.message}. Install Kinesia first (see the README), or set KINESIA_PYTHON.`;
}

/**
 * Start `kinesia process <id>` detached: it outlives this server and resumes
 * on re-run. Rejects when Python itself cannot be launched.
 */
export function startProcessing(id: string): Promise<void> {
  const dir = runDir(id);
  const log = fs.openSync(path.join(dir, "orchestrator.log"), "a");
  return new Promise((resolve, reject) => {
    const child = spawn(pythonExecutable(), ["-m", "kinesia.cli", "process", id], {
      cwd: projectRoot(),
      env: environment(),
      detached: true,
      windowsHide: true,
      stdio: ["ignore", log, log],
    });
    fs.closeSync(log);
    child.once("error", (error) => reject(new Error(launchError(error))));
    child.once("spawn", () => {
      child.unref();
      resolve();
    });
  });
}

/** `kinesia cancel` waits for the local worker to stop before deleting the job. */
export const CANCEL_TIMEOUT_MS = 150_000;

/** Run a short `kinesia` command and return its output (exit code 1 when it cannot start). */
export function runCli(args: string[], timeoutMs = 60_000): Promise<{ code: number; output: string }> {
  return new Promise((resolve) => {
    const child = spawn(pythonExecutable(), ["-m", "kinesia.cli", ...args], {
      cwd: projectRoot(),
      env: environment(),
      windowsHide: true,
      stdio: ["ignore", "pipe", "pipe"],
    });
    let output = "";
    child.stdout.on("data", (chunk) => (output += chunk));
    child.stderr.on("data", (chunk) => (output += chunk));
    const timer = setTimeout(() => child.kill(), timeoutMs);
    child.once("error", (error) => {
      clearTimeout(timer);
      resolve({ code: 1, output: launchError(error) });
    });
    child.once("close", (code) => {
      clearTimeout(timer);
      resolve({ code: code ?? 1, output });
    });
  });
}
