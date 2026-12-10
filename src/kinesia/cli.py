"""``kinesia`` command line: create, process and inspect analyses.

    kinesia setup                                      # install everything this computer can run
    kinesia app [--port 4001]                          # start the web app
    kinesia new input/match.mp4 --name "Sunday match"   # prints the run id
    kinesia new input/clips                            # one analysis per video of a folder
    kinesia progress <run-id>...                       # progress bar and elapsed time
    kinesia process <run-id>                           # GPU stages, then the 3D scene
    kinesia cancel <run-id>                            # stop it (the GPU is freed)
    kinesia scene <run-id>                             # rebuild the 3D scene
    kinesia appearance <run-id> [--device mps]         # describe people (older analyses), rebuild
    kinesia doctor [--json]                            # can analyses run here?
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

from .paths import run_dir, runs_root
from .settings import FOCAL_MODELS, load_local_env

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}  # the web app's too
MAX_PEOPLE = 128  # the web app's limit too (components/library/new-analysis.tsx)


def people_limit(text: str) -> int:
    value = int(text)
    if not 1 <= value <= MAX_PEOPLE:
        raise argparse.ArgumentTypeError(f"must be between 1 and {MAX_PEOPLE}")
    return value


def slug(text: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return value[:48] or "video"


def new_run(source: Path, name: str | None = None, request: dict | None = None) -> str:
    """Create an analysis folder holding a copy of ``source``; return its id."""
    if not source.is_file():
        raise FileNotFoundError(source)
    label = name or source.stem.replace("_", " ").replace("-", " ").strip() or "Video"
    base = run_id = f"{slug(label)}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    count = 1
    while run_dir(run_id).exists():  # a folder may hold take.mp4 and take.mov
        count += 1
        run_id = f"{base}-{count}"
    folder = run_dir(run_id)
    folder.mkdir(parents=True)
    target = folder / f"source{source.suffix.lower() or '.mp4'}"
    shutil.copy2(source, target)
    meta = {
        "id": run_id,
        "name": label,
        "source": target.name,
        "original_name": source.name,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "request": request or {},
    }
    (folder / "run.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (folder / "status.json").write_text(json.dumps({"state": "new", "history": []}))
    return run_id


def progress_line(run_id: str, width: int = 20) -> str:
    """One analysis on one line: a bar over its steps, the current step, the time spent."""
    from .pipeline import Status

    status = Status(run_dir(run_id) / "status.json")
    state, steps = status.get("state", "new"), status.get("steps") or []
    current = status.get("stage") if state == "running" else state
    keys = [step["key"] for step in steps]
    detail, fraction = state, 0.0
    if state == "done":
        fraction = 1.0
    elif current in keys:
        index = keys.index(current)
        progress = status.get("progress") or {}
        part = progress["done"] / progress["total"] if progress.get("total") else 0.0
        fraction = (index + part) / len(keys)
        count = f" {progress['done']}/{progress['total']}" if progress.get("total", 0) > 1 else ""
        detail = steps[index]["label"] + count
    elif state == "failed":
        detail = f"failed: {status.get('message', '')}"
    elapsed = ""
    if started := status.get("started_at"):
        ended = status.get("finished_at") or (status.get("updated_at") if state in {"failed", "cancelled"} else None)
        seconds = int((datetime.fromisoformat(ended) if ended else datetime.now().astimezone()).timestamp()
                      - datetime.fromisoformat(started).timestamp())  # fmt: skip
        elapsed = f" | {seconds // 60} min {seconds % 60:02d} s"
    filled = int(fraction * width)
    return f"[{'#' * filled}{'-' * (width - filled)}] {fraction:4.0%} | {detail}{elapsed} | {run_id}"


def known_run(run_id: str) -> bool:
    """Whether ``run_id`` names an existing analysis."""
    try:
        return (run_dir(run_id) / "run.json").is_file()
    except ValueError:  # not a valid id
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kinesia", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    setup = sub.add_parser("setup", help="install the packages, the model files and the web app for this computer")
    setup.add_argument("--scene-only", action="store_true", help="only what viewing and rebuilding analyses needs")
    setup.add_argument("--offline", action="store_true", help="only reuse model files already downloaded")

    app = sub.add_parser("app", help="start the web app")
    app.add_argument("--port", type=int, default=4001)

    create = sub.add_parser("new", help="create an analysis from a video file, or one per video of a folder")
    create.add_argument("video", type=Path)
    create.add_argument("--name")
    create.add_argument("--max-people", type=people_limit, help=f"at most this many people (1 to {MAX_PEOPLE})")
    create.add_argument("--moving-camera", action="store_true", help="the camera moves: skip the steps that assume it is still")
    lens = create.add_mutually_exclusive_group()
    lens.add_argument("--focal", type=float, help="the camera's focal length in pixels of this video, if it is calibrated")
    lens.add_argument("--focal-model", choices=list(FOCAL_MODELS),
                        help=f"the model that estimates the focal length when --focal is not given (default: {next(iter(FOCAL_MODELS))})")
    create.add_argument("--first-people", action="store_true",
                        help="follow only the people already in the picture when it starts (a patient and a therapist, not passers-by)")
    create.add_argument("--tracker", choices=("video", "roster"),
                        help="video (default): SAM 3.1's video tracker, up to --max-people; "
                             "roster: every frame detected on its own and linked, no limit on the number of people (crowds)")
    create.add_argument("--min-person-height", type=int, metavar="PIXELS",
                        help="people shorter than this get no 3D body (default: 48)")

    for command in ("process", "cancel", "status", "scene"):
        sub.add_parser(command).add_argument("run_id")

    sub.add_parser("progress", help="a progress bar and the time spent, one line per analysis").add_argument("run_ids", nargs="+")

    describe = sub.add_parser("appearance", help="describe the people of an older analysis here, then rebuild its scene")
    describe.add_argument("run_id")
    describe.add_argument("--device", default="auto", help="cuda, mps or cpu (default: the best one available)")

    doctor = sub.add_parser("doctor", help="check the GPU and the model files")
    doctor.add_argument("--json", action="store_true")

    sub.add_parser("list", help="list analyses")

    args = parser.parse_args(argv)
    load_local_env()

    if args.command == "new":
        if args.video.is_dir():
            videos = sorted(p for p in args.video.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES and not p.name.startswith("."))
            if args.name or args.focal:
                parser.error("--name and --focal apply to one video, not to a folder")
        else:
            videos = [args.video] if args.video.is_file() else []
        if not videos:
            print(f"kinesia: no such video: {args.video}", file=sys.stderr)
            return 1
    if args.command == "progress":
        unknown = [run_id for run_id in args.run_ids if not known_run(run_id)]
        if unknown:
            print(f"kinesia: no analysis named {', '.join(unknown)} (see `kinesia list`)", file=sys.stderr)
            return 1
        print("\n".join(map(progress_line, args.run_ids)))
        return 0
    if hasattr(args, "run_id") and not known_run(args.run_id):
        print(f"kinesia: no analysis named {args.run_id} (see `kinesia list`)", file=sys.stderr)
        return 1

    if args.command == "setup":
        from .setup import run_setup

        return run_setup(scene_only=args.scene_only, offline=args.offline)
    if args.command == "app":
        from .webapp import serve

        return serve(args.port)
    if args.command == "new":
        request = {"max_people": args.max_people} if args.max_people else {}
        if args.moving_camera:
            request["camera"] = "moving"
        if args.first_people:
            request["people"] = "first"
        if args.tracker:
            request["tracker"] = args.tracker
        if args.min_person_height:
            request["min_person_height"] = args.min_person_height
        if args.focal_model:
            request["focal_model"] = args.focal_model
        if args.focal:
            from .video import probe

            request["focal"] = {"pixels": args.focal, "width": probe(args.video).width}
        for video in videos:
            print(new_run(video, args.name, request))
        return 0
    if args.command == "list":
        for folder in sorted(runs_root().glob("*/run.json")):
            status = folder.parent / "status.json"
            state = json.loads(status.read_text(encoding="utf-8")).get("state") if status.is_file() else "?"
            print(f"{folder.parent.name}\t{state}")
        return 0
    if args.command == "status":
        print((run_dir(args.run_id) / "status.json").read_text(encoding="utf-8"))
        return 0
    if args.command == "scene":
        from .scene.build import build_scene

        build_scene(run_dir(args.run_id))
        return 0
    if args.command == "appearance":
        from .inference.appearance import HUB, describe_run, load_model
        from .inference.device import pick_device
        from .paths import models_root
        from .scene.build import build_scene
        from .settings import model_files

        device = args.device
        if device == "auto":
            try:
                device = pick_device()
            except RuntimeError:
                device = "cpu"
        model = load_model(model_files()["DINOV3_WEIGHTS"], device, models_root() / "torch" / "hub" / HUB)
        print(describe_run(model, run_dir(args.run_id), device=device))
        del model
        build_scene(run_dir(args.run_id))
        return 0
    if args.command in {"process", "cancel"}:
        import signal

        from .pipeline import Status, is_process, runner_class

        if args.command == "process":
            pid = int(Status(run_dir(args.run_id) / "status.json").get("pid") or 0)
            if pid != os.getpid() and is_process(pid, "kinesia", "process", args.run_id):
                print(f"kinesia: {args.run_id} is already being processed (pid {pid})", file=sys.stderr)
                return 1

        # Stopping the worker must still run its cleanup (it stops the GPU job).
        # Windows ends the worker at once instead; `cancel` then stops the job itself.
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

        runner = runner_class()(args.run_id)
        if args.command == "cancel":
            runner.cancel()
            return 0
        try:
            runner.process()
        except (RuntimeError, ValueError) as error:  # explained in status.json and gpu.log
            print(f"kinesia: {error}", file=sys.stderr)
            return 1
        return 0
    if args.command == "doctor":
        from .pipeline import runner_class

        report = runner_class().check()
        print(json.dumps(report) if args.json else f"{'ok' if report['ok'] else 'not ready'}: {report['label']} ({report['detail']})")
        return 0 if report["ok"] else 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
