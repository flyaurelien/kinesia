"""The GPU stages of one analysis: people tracking, the lens, 3D bodies, appearance.

    python -m kinesia.inference.job --run-dir output/<run-id>

Reads ``video.mp4`` and ``request.json`` from the run folder and writes the
results to ``raw/``. Stages are resumable: a stage whose output already exists
is skipped, so an interrupted job carries on where it stopped. Progress is
printed as ``KINESIA {json}`` lines, which the runner turns into the status the
app shows.

``--run-dir`` may be given several times: the analyses then share one job,
stage by stage, and each model is loaded once for all of them. Loading the
models takes about three minutes, far longer than a few seconds of video
need, so many short clips (a benchmark) cost a fraction of the GPU time. One
analysis that fails does not stop the others; the job fails at the end.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import time
import traceback
from collections.abc import Callable
from pathlib import Path

EVENT_PREFIX = "KINESIA "
RESULTS = (
    "tracks.jsonl.gz",
    "camera.json",
    "bodies.npz",
    "appearance.npz",
    "receipts.json",
)


def emit(event: str, **fields) -> None:
    print(
        EVENT_PREFIX
        + json.dumps({"event": event, "t": round(time.time(), 1), **fields}),
        flush=True,
    )


class Progress:
    """Throttled progress events for one stage."""

    def __init__(self, stage: str, every: float = 5.0):
        self.stage, self.every, self._last = stage, every, 0.0

    def __call__(self, done: int, total: int) -> None:
        now = time.monotonic()
        if done >= total or now - self._last >= self.every:
            self._last = now
            emit("progress", stage=self.stage, done=done, total=total)


def emit_memory(stage: str, device) -> None:
    """GPU memory still held once a stage has released its model (should be near 0)."""
    import torch

    if str(device).startswith("cuda"):
        emit(
            "memory",
            after=stage,
            allocated_gb=round(torch.cuda.memory_allocated() / 1e9, 2),
        )


class Analysis:
    """One run folder: its request, its ``raw/`` results and its receipts."""

    def __init__(self, run_dir: Path):
        self.dir = run_dir
        self.request = json.loads(
            (run_dir / "request.json").read_text(encoding="utf-8")
        )
        self.video = run_dir / "video.mp4"
        info = self.request["video"]
        self.info = info
        self.width, self.height, self.frames = (
            int(info["width"]),
            int(info["height"]),
            int(info["frames"]),
        )
        self.raw = run_dir / "raw"
        self.raw.mkdir(exist_ok=True)
        path = self.raw / "receipts.json"
        self.receipts: dict = json.loads(path.read_text()) if path.is_file() else {}

    def lacks(self, name: str) -> bool:
        return not (self.raw / name).is_file()

    def save_receipts(self) -> None:
        (self.raw / "receipts.json").write_text(json.dumps(self.receipts, indent=1))


def run(
    run_dir: Path,
    *,
    sam31_checkpoint: str,
    sam3_source: str | None,
    body_dir: str,
    dinov3_weights: str,
    package: bool = False,
) -> None:
    run_many(
        [run_dir],
        sam31_checkpoint=sam31_checkpoint,
        sam3_source=sam3_source,
        body_dir=body_dir,
        dinov3_weights=dinov3_weights,
        package=package,
    )


def run_many(
    run_dirs: list[Path],
    *,
    sam31_checkpoint: str,
    sam3_source: str | None,
    body_dir: str,
    dinov3_weights: str,
    package: bool = False,
) -> None:
    import numpy as np
    import torch

    from .device import device_name, pick_device, release_memory

    runs = [Analysis(folder) for folder in run_dirs]
    single = len(runs) == 1
    device = pick_device()
    for a in runs:
        a.receipts.update(
            gpu=device_name(device),
            torch=torch.__version__,
            node=os.environ.get("NODE_NAME"),
        )
    failed: dict[Path, str] = {}

    def each(
        stage: str, todo: list[Analysis], work: Callable[[Analysis], None]
    ) -> None:
        """``work`` on each analysis still standing; a failure only stops its own."""
        for a in todo:
            if a.dir in failed:
                continue
            if not single:
                emit("analysis", run=a.dir.name, stage=stage)
            try:
                work(a)
            except Exception as error:
                if single:
                    raise
                failed[a.dir] = f"{stage}: {type(error).__name__}: {error}"
                emit("error", run=a.dir.name, message=failed[a.dir])
                traceback.print_exc()

    # 1. People: SAM 3.1 video tracking, or per-frame detection (the roster) with no cap.
    from .roster import CAP as ROSTER_CAP

    def objects(a: Analysis) -> int:
        return ROSTER_CAP if a.request.get("tracker") == "roster" else int(a.request.get("max_people", 64))

    todo = [a for a in runs if a.lacks("tracks.jsonl.gz")]
    for max_objects in sorted({objects(a) for a in todo}):
        from .roster import track_roster
        from .tracking import build_predictor, track_video

        emit("stage", stage="tracking", state="loading")
        if device == "mps":
            from . import mlx

            predictor = mlx.build_tracker()
        else:
            predictor = build_predictor(sam31_checkpoint, sam3_source, max_objects=max_objects)

        def track(a: Analysis, predictor=predictor) -> None:
            emit("stage", stage="tracking", state="running", total=a.frames)
            if device == "mps":
                from .mlx import track as tracker
            else:
                tracker = track_roster if a.request.get("tracker") == "roster" else track_video
            result = tracker(
                predictor,
                a.video,
                a.raw / "tracks.jsonl.gz",
                prompt=a.request.get("prompt", "person"),
                frame_count=a.frames,
                width=a.width,
                height=a.height,
                header={
                    "fps": a.info["fps"],
                    "frames": a.frames,
                    "max_people": a.request.get("max_people", 64),
                },
                on_frame=Progress("tracking"),
            )
            a.receipts["tracking"] = {
                **result,
                "model": "facebook/sam3.1 sam3.1_multiplex.pt",
            }
            a.save_receipts()
            emit("stage", stage="tracking", state="done", **result)

        each("tracking", [a for a in todo if objects(a) == max_objects], track)
        # ``track`` holds the predictor too: both must go to free the GPU.
        del track, predictor
        release_memory(device)
        emit_memory("tracking", device)
        # SAM 3's constructors enter bf16 autocast "for the entire process" and
        # never leave it; nothing after tracking should run under it.
        if device == "cuda":
            torch.set_autocast_enabled("cuda", False)

    from ..tracks import read_tracks

    # 2. The (fixed) camera's focal length, which the body model needs: the
    # calibrated one when given, else measured from the picture.
    def lens(a: Analysis) -> None:
        from ..settings import FOCAL_MODELS
        from .lens import DEFAULT_MODEL, estimate_focal

        emit("stage", stage="camera", state="running")
        given = a.request.get("focal")
        if (
            given
        ):  # in pixels of the uploaded video, which normalization may have resized
            focal, source, samples = (
                float(given["pixels"]) * a.width / float(given["width"]),
                "given",
                [],
            )
        else:
            model_name = a.request.get("focal_model", DEFAULT_MODEL)
            weights = os.environ.get(FOCAL_MODELS.get(model_name, ""))
            # A model the run asked for by name must not fall back to the image diagonal.
            if "focal_model" in a.request and not (weights and Path(weights).is_file()):
                raise RuntimeError(
                    f"no weights for the focal-length model {model_name}: run `kinesia setup`"
                )
            focal, source, samples = estimate_focal(
                a.video,
                a.frames,
                a.width,
                a.height,
                Path(weights) if weights else None,
                device,
                model_name,
            )
        K = [[focal, 0.0, a.width / 2.0], [0.0, focal, a.height / 2.0], [0.0, 0.0, 1.0]]
        (a.raw / "camera.json").write_text(
            json.dumps({"K": K, "source": source, "samples": samples})
        )
        a.receipts["camera"] = {
            "focal": round(focal, 1),
            "source": source,
            "samples": samples,
        }
        a.save_receipts()
        emit(
            "stage", stage="camera", state="done", focal=round(focal, 1), source=source
        )

    each("camera", [a for a in runs if a.lacks("camera.json")], lens)

    # 3. Bodies: SAM 3D Body for every tracked person.
    todo = [a for a in runs if a.lacks("bodies.npz") and a.dir not in failed]
    if todo:
        from .bodies import load_model, merge_chunks, reconstruct_bodies

        emit("stage", stage="bodies", state="loading")
        estimator = load_model(body_dir, device)

        def bodies(a: Analysis) -> None:
            cam_int = np.asarray(
                json.loads((a.raw / "camera.json").read_text())["K"], dtype=np.float32
            )
            emit("stage", stage="bodies", state="running", total=a.frames)
            result = reconstruct_bodies(
                estimator,
                a.video,
                read_tracks(a.raw / "tracks.jsonl.gz").frames,
                a.raw / "bodies",
                width=a.width,
                height=a.height,
                cam_int=cam_int,
                min_height=float(a.request.get("min_person_height", 48)),
                device=device,
                on_frame=Progress("bodies"),
            )
            rows = merge_chunks(a.raw / "bodies", a.raw / "bodies.npz")
            a.receipts["bodies"] = {
                **result,
                "rows": rows,
                "model": "facebook/sam-3d-body-dinov3",
            }
            a.save_receipts()
            emit("stage", stage="bodies", state="done", **result)

        each("bodies", todo, bodies)
        del bodies, estimator
        release_memory(device)
        emit_memory("bodies", device)

    # 4. Appearance: what each person looks like, to tell people apart.
    todo = [a for a in runs if a.lacks("appearance.npz") and a.dir not in failed]
    if todo:
        from .appearance import describe_run
        from .appearance import load_model as load_appearance

        emit("stage", stage="appearance", state="loading")
        model = load_appearance(Path(dinov3_weights), device)

        def appearance(a: Analysis) -> None:
            emit("stage", stage="appearance", state="running", total=a.frames)
            result = describe_run(
                model, a.dir, device=device, on_frame=Progress("appearance")
            )
            a.receipts["appearance"] = {
                **result,
                "model": "DINOv3 ViT-H+/16 LVD-1689M (timm/vit_huge_plus_patch16_dinov3.lvd1689m)",
            }
            a.save_receipts()
            emit("stage", stage="appearance", state="done", **result)

        each("appearance", todo, appearance)
        del appearance, model
        release_memory(device)

    for a in runs:
        if a.dir not in failed:
            a.save_receipts()  # this job's GPU, even when every stage was already done
    if package:
        # 5. For a runner that computes elsewhere: one archive per analysis to bring back.
        emit("stage", stage="packing", state="running")

        def pack(a: Analysis) -> None:
            bundle, partial = a.dir / "out.tar", a.dir / "out.tar.part"
            with tarfile.open(partial, "w") as archive:
                for name in RESULTS:
                    if not a.lacks(name):
                        archive.add(a.raw / name, arcname=f"raw/{name}")
            partial.replace(bundle)
            if single:
                emit("done", package=bundle.name, size=bundle.stat().st_size)

        each("packing", runs, pack)
    if failed:
        raise RuntimeError(
            f"{len(failed)} of {len(runs)} analyses failed: "
            + "; ".join(f"{p.name} ({m})" for p, m in failed.items())
        )
    if not (package and single):
        emit("done")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        action="append",
        required=True,
        help="an analysis folder; repeat for several",
    )
    parser.add_argument(
        "--sam31-checkpoint", default=os.environ.get("SAM31_CHECKPOINT")
    )
    parser.add_argument("--sam3-source", default=os.environ.get("SAM3_SOURCE") or None)
    parser.add_argument("--body-dir", default=os.environ.get("SAM3D_BODY_DIR"))
    parser.add_argument("--dinov3-weights", default=os.environ.get("DINOV3_WEIGHTS"))
    parser.add_argument(
        "--package", action="store_true", help="also write out.tar with the results"
    )
    args = parser.parse_args()
    try:
        run_many(
            args.run_dir,
            sam31_checkpoint=args.sam31_checkpoint,
            sam3_source=args.sam3_source,
            body_dir=args.body_dir,
            dinov3_weights=args.dinov3_weights,
            package=args.package,
        )
    except Exception as error:
        emit("error", message=f"{type(error).__name__}: {error}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
