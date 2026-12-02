"""The camera's focal length, from the picture alone (on the GPU).

Kinesia films with a fixed camera, so the background never moves and gives
no cue about the lens. Two single-image estimators are available; a run picks
one with ``--focal-model`` (default AnyCalib):

* AnyCalib (Tirado-Garín and Civera, ICCV 2025) regresses the viewing ray of
  every pixel and fits a pinhole camera to them; its pinhole model was
  trained on perspective crops of panoramas only.
* MoGe-2 (Wang et al., 2025) estimates the camera intrinsics with the scene's
  geometry; it is the field-of-view estimator SAM 3D Body's authors use.

In Kinesia's runs on the benchmark videos with a calibrated camera, the focal
length was off by 6.0% (MuPoTS-3D, 20 videos), 3.3% (CMU Panoptic, 16) and
21.8% (BEDLAM, 250) on average with AnyCalib, against 8.1%, 11.1% and 33.8%
with MoGe-2. A few frames spread over the clip are measured and the median
focal length kept. Without the model's weights, SAM 3D Body's default (focal
length = image diagonal) is used and the result says so.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..settings import FOCAL_MODELS
from ..video import read_frames

SAMPLES = 6
DEFAULT_MODEL = next(iter(FOCAL_MODELS))


def default_focal(width: int, height: int) -> float:
    return float(np.hypot(width, height))


def _anycalib(weights: Path, device: str) -> tuple[object, Callable]:
    import torch
    from anycalib import AnyCalib

    model = AnyCalib(model_id=None)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    model = model.to(device).eval()

    def focal(image, height: int) -> float:
        # [fx, fy, cx, cy] in pixels; SAM 3D Body keeps the vertical focal for both axes.
        return float(model.predict(image, cam_id="pinhole")["intrinsics"][1])

    return model, focal


def _moge2(weights: Path, device: str) -> tuple[object, Callable]:
    from moge.model.v2 import MoGeModel

    model = MoGeModel.from_pretrained(str(weights)).to(device).eval()

    def focal(image, height: int) -> float:
        # Normalized intrinsics; SAM 3D Body keeps the vertical focal for both axes.
        intrinsics = model.infer(image)["intrinsics"].float().cpu().numpy()
        return float(intrinsics[1, 1] * height)

    return model, focal


MODELS = {"anycalib": _anycalib, "moge-2": _moge2}


def estimate_focal(
    video: Path,
    frame_count: int,
    width: int,
    height: int,
    weights: Path | None,
    device: str,
    model_name: str = DEFAULT_MODEL,
) -> tuple[float, str, list[float]]:
    """``(focal in pixels, source, per-frame estimates)``; ``source`` names the model."""
    if model_name not in MODELS:
        raise ValueError(f"unknown focal-length model {model_name!r} (choose from {', '.join(MODELS)})")
    if weights is None or not weights.is_file():
        return default_focal(width, height), "default", []
    import torch

    from .device import release_memory

    model, focal = MODELS[model_name](weights, device)
    wanted = set(np.linspace(0, max(0, frame_count - 1), SAMPLES).astype(int).tolist())
    estimates = []
    with torch.inference_mode():
        for index, rgb in read_frames(video):
            if index not in wanted:
                continue
            image = torch.as_tensor(rgb, dtype=torch.float32, device=device).permute(2, 0, 1) / 255.0
            estimates.append(focal(image, height))
            if len(estimates) == len(wanted):
                break
    del model, focal
    release_memory(device)
    if not estimates:
        return default_focal(width, height), "default", []
    return float(np.median(estimates)), model_name, [round(e, 1) for e in estimates]
