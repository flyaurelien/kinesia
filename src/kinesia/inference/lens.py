"""The camera's focal length, from the picture alone (AnyCalib, on the GPU).

Kinesia films with a fixed camera, so the background never moves and gives
no cue about the lens. AnyCalib (Tirado-Garín and Civera, ICCV 2025)
regresses the viewing ray of every pixel and fits a pinhole camera to them;
its pinhole model was trained on perspective crops of panoramas only. On one
frame of every benchmark video with a calibrated camera, its focal length was
off by 6.2% (MuPoTS-3D, 20 videos), 3.7% (CMU Panoptic, 16) and 21.8%
(BEDLAM, 250) on average, against 8.9%, 11.3% and 33.8% for MoGe-2, the
estimator SAM 3D Body's authors use. A few frames spread over the clip are
measured and the median focal length kept. Without the model, SAM 3D Body's
default (focal length = image diagonal) is used and the result says so.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..video import read_frames

SAMPLES = 6


def default_focal(width: int, height: int) -> float:
    return float(np.hypot(width, height))


def estimate_focal(
    video: Path, frame_count: int, width: int, height: int, weights: Path | None, device: str
) -> tuple[float, str, list[float]]:
    """``(focal in pixels, source, per-frame estimates)``."""
    if weights is None or not weights.is_file():
        return default_focal(width, height), "default", []
    import torch
    from anycalib import AnyCalib

    from .device import release_memory

    model = AnyCalib(model_id=None)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    model = model.to(device).eval()
    wanted = set(np.linspace(0, max(0, frame_count - 1), SAMPLES).astype(int).tolist())
    estimates = []
    with torch.inference_mode():
        for index, rgb in read_frames(video):
            if index not in wanted:
                continue
            image = torch.as_tensor(rgb, dtype=torch.float32, device=device).permute(2, 0, 1) / 255.0
            # [fx, fy, cx, cy] in pixels; SAM 3D Body keeps the vertical focal for both axes.
            estimates.append(float(model.predict(image, cam_id="pinhole")["intrinsics"][1]))
            if len(estimates) == len(wanted):
                break
    del model
    release_memory(device)
    if not estimates:
        return default_focal(width, height), "default", []
    return float(np.median(estimates)), "anycalib", [round(e, 1) for e in estimates]
