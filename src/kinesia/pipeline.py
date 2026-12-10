"""The life of one analysis: prepare the video, run the GPU stages, build the scene.

Every step is idempotent, so ``process`` can be re-run after a crash or a
cancel: finished steps are skipped, and the GPU job itself resumes stage by
stage.

By default the GPU stages run on this machine's NVIDIA GPU, in a child process
(``python -m kinesia.inference.job``). To run them somewhere else, write a
:class:`Runner` subclass, and point ``KINESIA_RUNNER`` at it as
``module:Class`` (with ``KINESIA_PLUGIN_PATH`` naming the folders to import it
from).
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

from .paths import project_root, run_dir
from .settings import FOCAL_MODELS, inference_environment, load_local_env, model_files
from .video import normalize, probe, write_poster

EVENT_PREFIX = "KINESIA "
# SAM 3.1 keeps every decoded frame in host memory (~6 MB each) and its GPU
# state grows by ~19 MB per frame with 20 people: see "Capture advice".
MAX_FRAMES = 6000

DEFAULT_REQUEST = {
    "prompt": "person",  # measured: finds more people than "human", "people", "player" or "athlete"
    "max_people": 64,
    "min_person_height": 48,
}

STAGE_MESSAGES = {
    "tracking": "Tracking people",
    "camera": "Measuring the camera",
    "bodies": "Reconstructing bodies",
    "appearance": "Describing people",
    "packing": "Packaging results",
}

# What the GPU stages write to raw/; an analysis missing one (made by an older
# version) gets just that stage when processed again.
GPU_RESULTS = ("tracks.jsonl.gz", "camera.json", "bodies.npz", "appearance.npz")

# What a machine that cannot analyse is told, by the doctor and by a refused analysis.
VIEWER_ONLY = (
    "This computer can view analyses and build their 3D scenes. Analysing a new video needs an NVIDIA GPU "
    "with CUDA, or an Apple silicon Mac."
)

# The steps the processing screen shows, as (state or GPU stage, label, detail).
LOCAL_STEPS = [
    {"key": "preparing", "label": "Prepare", "detail": "Normalize the video (frame rate, size, rotation)"},
    {"key": "tracking", "label": "Track people", "detail": "SAM 3.1 follows everyone through the video"},
    {"key": "camera", "label": "Camera", "detail": "Estimate the lens's focal length from the picture (AnyCalib or MoGe-2)"},
    {"key": "bodies", "label": "Bodies", "detail": "SAM 3D Body reconstructs each person in 3D"},
    {"key": "appearance", "label": "Appearance", "detail": "DINOv3 describes each person, to tell people apart"},
    {"key": "building", "label": "3D scene", "detail": "Who is who, smooth motion, ground the feet"},
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def replace_file(partial: Path, path: Path) -> None:
    """Move ``partial`` over ``path``, retrying while Windows refuses to replace
    a file another process is reading."""
    for _ in range(40):
        try:
            partial.replace(path)
            return
        except PermissionError:
            time.sleep(0.05)
    try:
        partial.replace(path)
    except OSError:
        partial.unlink(missing_ok=True)
        raise


class Status:
    """``status.json``: what the web app shows while an analysis runs."""

    def __init__(self, path: Path):
        self.path = path
        self.data: dict = {"history": []}
        self.opened = time.time()
        self.reload()

    def reload(self) -> None:
        """Pick up changes written by another process (a cancel from the web app)."""
        if self.path.is_file():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, PermissionError):  # being rewritten: keep what we have
                pass

    @property
    def marker(self) -> Path:
        """Where a cancel is also written: a file no progress report rewrites, so a
        report racing the cancel cannot erase it."""
        return self.path.with_name("cancel")

    def cancelled_at(self) -> float:
        try:
            return float(self.marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return 0.0

    @property
    def cancelled(self) -> bool:
        """Whether a cancel arrived after this process started working on the run."""
        self.reload()
        return self.cancelled_at() >= self.opened

    def update(self, state: str | None = None, message: str | None = None, **fields) -> None:
        self.reload()
        if state != "cancelled" and self.cancelled:
            # A concurrent cancel wins over this process's state, and undoes a
            # report written over it; the report's fields (the GPU job's pid,
            # which the cancel needs) are still kept.
            restore = self.data.get("state") != "cancelled"
            state, message = "cancelled", "Cancelled" if restore else None
            fields["cancelled_at"] = self.cancelled_at()
        elif state == "cancelled":
            fields["cancelled_at"] = time.time()
            marker = self.marker.with_name(f"cancel.{os.getpid()}-{threading.get_ident()}.part")
            marker.write_text(repr(fields["cancelled_at"]), encoding="utf-8")
            replace_file(marker, self.marker)
        if state is not None and state != self.data.get("state"):
            self.data.setdefault("history", []).append({"t": now(), "state": state, "message": message})
            self.data["state"] = state
        if message is not None:
            self.data["message"] = message
        self.data.update(fields)
        self.data["updated_at"] = now()
        # One partial file per writer: a cancel and the worker may write at the same moment.
        partial = self.path.with_name(f"{self.path.name}.{os.getpid()}-{threading.get_ident()}.part")
        partial.write_text(json.dumps(self.data, indent=1))
        replace_file(partial, self.path)

    def get(self, key: str, default=None):
        return self.data.get(key, default)


def parse_event(line: str) -> dict | None:
    index = line.find(EVENT_PREFIX)
    if index < 0:
        return None
    try:
        return json.loads(line[index + len(EVENT_PREFIX) :])
    except json.JSONDecodeError:
        return None


def parse_events(log: str) -> list[dict]:
    """Every event of a job's log, for a custom :class:`Runner` that reads it after the fact."""
    return [event for event in map(parse_event, log.splitlines()) if event is not None]


def prepare(folder: Path) -> dict:
    """Normalize the upload and write ``request.json``; return the request."""
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    video = folder / "video.mp4"
    if not video.is_file():
        info = normalize(folder / meta["source"], video)
    else:
        info = probe(video, count_frames=True)
    if info.frames > MAX_FRAMES:
        raise ValueError(
            f"the video has {info.frames} frames after normalization; trim it to at most "
            f"{MAX_FRAMES} ({MAX_FRAMES / max(info.fps, 1):.0f} s at {info.fps:.0f} fps)"
        )
    if not (folder / "poster.jpg").is_file():
        write_poster(video, folder / "poster.jpg")
    request = {**DEFAULT_REQUEST, **meta.get("request", {}), "video": info.to_json()}
    (folder / "request.json").write_text(json.dumps(request, indent=1))
    meta["video"] = info.to_json()
    (folder / "run.json").write_text(json.dumps(meta, indent=1))
    return request


def is_process(pid: int, *words: str) -> bool:
    """Whether ``pid`` is alive and its command line contains every one of ``words``.

    Guards against signalling a process that reused the pid of a finished one.
    """
    if not pid:
        return False
    try:
        command = psutil.Process(pid).cmdline()
    except psutil.Error:  # gone, a zombie, or someone else's
        return False
    return all(any(word in part for part in command) for word in words)


def stop_process(pid: int, *words: str, timeout: float = 45) -> None:
    """Stop ``pid`` if it is still the expected process, and wait for it to exit.

    SIGTERM, so the process can clean up; Windows has no such signal and ends
    the process at once.
    """
    if pid == os.getpid() or not is_process(pid, *words):
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:  # already gone
        return
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and is_process(pid, *words):
        time.sleep(0.5)


class Runner:
    """Carries one analysis through its steps, reporting progress in ``status.json``."""

    steps: list[dict] = LOCAL_STEPS

    def __init__(self, run_id: str):
        self.run_id = run_id
        self.folder = run_dir(run_id)
        self.status = Status(self.folder / "status.json")

    @classmethod
    def check(cls) -> dict:
        """``{"ok", "label", "detail"}``: whether analyses can run, for the app's status badge."""
        raise NotImplementedError

    def process(self) -> None:
        raise NotImplementedError

    def cancel(self) -> None:
        raise NotImplementedError

    def build_scene(self) -> None:
        from .scene.build import build_scene

        self.status.update("building", "Building the 3D scene")
        build_scene(self.folder)

    def stop_worker(self) -> None:
        """Stop this run's ``kinesia process`` worker (not this process)."""
        stop_process(int(self.status.get("pid") or 0), "kinesia", "process", self.run_id)


class LocalRunner(Runner):
    """The GPU stages on this machine: an NVIDIA GPU, or an Apple silicon Mac."""

    job_module = "kinesia.inference.job"
    # What the GPU stages import, beyond the locked environment (``kinesia setup``);
    # MoGe-2 is only imported by runs created with ``--focal-model moge-2``.
    packages = ("sam3", "triton", "anycalib", "timm", "roma")
    mac_packages = ("mlx_vlm", "anycalib", "timm", "roma")  # SAM 3.1 runs through MLX on Apple silicon

    @classmethod
    def check(cls) -> dict:
        from .inference.device import device_memory_gb, device_name, pick_device

        try:
            device = pick_device()
            gpu, memory = device_name(device), device_memory_gb(device)
        except Exception as error:  # noqa: BLE001 - reported, not raised
            return {"ok": False, "device": None, "label": "No GPU", "detail": f"{VIEWER_ONLY} ({error})"}
        if device not in ("cuda", "mps"):
            return {"ok": False, "device": device, "label": gpu, "detail": VIEWER_ONLY}

        def not_ready(label: str, detail: str) -> dict:
            return {"ok": False, "device": device, "label": label, "detail": detail}

        checkout = os.environ.get("SAM3_SOURCE", "").strip()  # then sam3 is not an installed package
        wanted = cls.mac_packages if device == "mps" else cls.packages
        packages = [name for name in wanted if importlib.util.find_spec(name) is None and not (checkout and name == "sam3")]
        if packages:
            return not_ready("Setup needed", f"Run `kinesia setup`: missing Python packages {', '.join(packages)}")
        optional = set(list(FOCAL_MODELS.values())[1:])  # checked by the runs that ask for them
        files = model_files()
        if device == "mps":
            from .inference.mlx import SAM31, fetch

            del files["SAM31_CHECKPOINT"]
        missing = [f"{name} ({path})" for name, path in files.items() if name not in optional and not path.exists()]
        if device == "mps":
            try:
                fetch(SAM31, offline=True)
            except Exception:  # noqa: BLE001 - not downloaded, or only partly
                missing.append(SAM31[0])
        if missing:
            return not_ready("Models missing", "Run `kinesia setup`. Not found: " + ", ".join(missing))
        tools = [name for name in ("ffmpeg", "ffprobe") if shutil.which(name) is None]
        if tools:
            return not_ready("ffmpeg missing", f"Install ffmpeg and put it on PATH: {', '.join(tools)} not found")
        return {"ok": True, "device": device, "label": gpu.replace("NVIDIA ", ""), "detail": f"{gpu}, {memory:.0f} GB"}

    def process(self) -> None:
        self.status.update(
            None, pid=os.getpid(), error=None, steps=self.steps, location="this computer",
            started_at=self.status.get("started_at") or now(),
        )  # fmt: skip
        try:
            computed = False
            if not all((self.folder / "raw" / name).is_file() for name in GPU_RESULTS):
                ready = self.check()
                if not ready["ok"]:
                    raise RuntimeError(f"{ready['label']}: {ready['detail']}")
                self.status.update("preparing", "Preparing the video")
                prepare(self.folder)
                self._gpu_stages()
                if self.status.cancelled:
                    self.status.update()  # shows the cancel, even if a report was written over it
                    return
                computed = True
            if computed or not (self.folder / "scene" / "scene.json").is_file():
                self.build_scene()
            self.status.update("done", "Ready", finished_at=now(), progress=None, stage=None)
        except Exception as error:
            if self.status.cancelled:
                self.status.update()
            else:
                self.status.update("failed", str(error).splitlines()[0][:300], error=str(error)[-4000:])
            raise

    def _gpu_stages(self) -> None:
        self.status.update("running", "Starting on the GPU", stage=None, progress=None, gpu_started_at=now())
        command = [sys.executable, "-u", "-m", self.job_module, "--run-dir", str(self.folder)]
        log_path = self.folder / "gpu.log"
        error = None
        with log_path.open("a", encoding="utf-8") as log, subprocess.Popen(
            command, cwd=project_root(), env=inference_environment(),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1,
        ) as job:  # fmt: skip
            self.status.update(None, job_pid=job.pid)
            try:
                assert job.stdout is not None
                for line in job.stdout:
                    log.write(line)
                    event = parse_event(line)
                    if event is None:
                        continue
                    kind, stage = event.get("event"), event.get("stage")
                    if kind == "error":
                        error = event.get("message")
                    elif kind == "stage":
                        done = event.get("state") == "done"
                        self.status.update("running", STAGE_MESSAGES.get(stage, "Working on the GPU"), stage=stage,
                                           progress={"done": 1, "total": 1} if done else None)  # fmt: skip
                    elif kind == "progress":
                        self.status.update(None, stage=stage, progress={"done": event["done"], "total": event["total"]})
                    if self.status.cancelled:
                        break
                code = job.wait() if not self.status.cancelled else None
            finally:
                if job.poll() is None:  # this worker is stopping: never leave the GPU job behind
                    job.terminate()
                    try:
                        job.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        job.kill()
        if self.status.cancelled:
            return
        if code != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(error or f"the GPU stages failed (exit {code}):\n{tail}")
        receipts = self.folder / "raw" / "receipts.json"
        self.status.update(
            None, gpu_finished_at=now(), job_pid=None,
            receipts=json.loads(receipts.read_text(encoding="utf-8")) if receipts.is_file() else None,
        )  # fmt: skip

    def cancel(self) -> None:
        self.status.update("cancelled", "Cancelled")
        self.stop_worker()  # it stops its GPU job on the way out
        stop_process(int(self.status.get("job_pid") or 0), self.job_module, self.run_id)


def runner_class() -> type[Runner]:
    """The configured runner: ``KINESIA_RUNNER`` (``module:Class``), or the local GPU."""
    load_local_env()
    spec = os.environ.get("KINESIA_RUNNER", "").strip()
    if not spec:
        return LocalRunner
    for entry in filter(None, os.environ.get("KINESIA_PLUGIN_PATH", "").split(os.pathsep)):
        path = Path(entry).expanduser()
        path = path if path.is_absolute() else project_root() / path
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    module, _, name = spec.partition(":")
    runner = getattr(importlib.import_module(module), name)
    if not (isinstance(runner, type) and issubclass(runner, Runner)):
        raise TypeError(f"KINESIA_RUNNER={spec} is not a kinesia.pipeline.Runner subclass")
    return runner
