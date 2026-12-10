"""SAM 3.1 on Apple silicon, through MLX (``mlx-vlm``).

Meta's SAM 3.1 code needs CUDA and Triton. Here its image detector runs in MLX
on every frame, and the detections are linked by the ``roster`` linking: the
same tracks file comes out, without SAM 3.1's video memory.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np

# The MLX community's conversion of Meta's checkpoint, pinned.
SAM31 = ("mlx-community/sam3.1-bf16", "a992e302ea9b0f03f41dfd93414a4fd0e818f65b")


def fetch(model: tuple[str, str], offline: bool = False) -> str:
    """The folder of ``model`` in the Hugging Face cache, downloading it if needed."""
    from huggingface_hub import snapshot_download

    return snapshot_download(model[0], revision=model[1], local_files_only=offline)


def build_tracker():
    from mlx_vlm.models.sam3.generate import Sam3Predictor
    from mlx_vlm.models.sam3_1.processing_sam3_1 import Sam31Processor
    from mlx_vlm.utils import load_model

    folder = Path(fetch(SAM31))
    return Sam3Predictor(load_model(folder), Sam31Processor.from_pretrained(str(folder)), score_threshold=0.5)


def detect(predictor, image_rgb: np.ndarray, prompt: str) -> list:
    """Every ``prompt`` object of one RGB frame, in the roster's form."""
    # shortcut: the whole frame at 1008 px, no tiles; far people are missed, tile as roster.py does if it matters
    import mlx.core as mx
    from mlx_vlm.models.sam3_1.generate import _detect_with_backbone, _get_backbone_features
    from PIL import Image

    from .. import masks as mask_ops
    from .roster import _Detection, _largest_part, keep

    picture = Image.fromarray(image_rgb)
    pixels = mx.array(predictor.processor.preprocess_image(picture)["pixel_values"])
    features = _get_backbone_features(predictor.model, pixels)
    result = _detect_with_backbone(predictor, features, [prompt], picture.size, 0.5)
    found = []
    for score, mask in zip(result.scores, result.masks):
        mask = np.asarray(mask) > 0
        bounds = mask_ops.extent(mask)
        if bounds is None:
            continue
        part = _largest_part(mask[bounds[1] : bounds[3], bounds[0] : bounds[2]])
        ys, xs = np.nonzero(part)
        x0, y0 = bounds[0] + int(xs.min()), bounds[1] + int(ys.min())
        x1, y1 = bounds[0] + int(xs.max()) + 1, bounds[1] + int(ys.max()) + 1
        crop = part[y0 - bounds[1] : y1 - bounds[1], x0 - bounds[0] : x1 - bounds[0]]
        found.append(_Detection(float(score), (x0, y0, x1, y1), crop, [float(x0), float(y0), float(x1), float(y1)]))
    return keep(found)


def track(predictor, video: Path, output: Path, *, prompt: str, frame_count: int, width: int, height: int,
          header: dict, on_frame: Callable[[int, int], None] | None = None) -> dict:  # fmt: skip
    """Detect every frame of ``video``, link the detections and write them to ``output``."""
    from ..tracks import TracksWriter
    from .roster import link_frames

    writer = TracksWriter(output, {**header, "width": width, "height": height, "prompt": prompt, "tracker": "roster"})
    started = time.monotonic()
    try:
        result = link_frames(writer, video, lambda frame: detect(predictor, frame, prompt),
                             frame_count=frame_count, width=width, height=height, on_frame=on_frame)  # fmt: skip
    except BaseException:
        writer.abort()
        raise
    writer.close()
    return {"tracker": "roster", "runtime": "mlx", "seconds": round(time.monotonic() - started, 1), **result}
