"""Every person of every frame, with no limit on their number (the "roster" tracker).

SAM 3.1's video tracker keeps a memory per masklet. Its GPU state grows with
people x frames, and once its slots are taken it ignores newcomers: on a
crowded street (Pexels 18516073, 2026-12-06) 32 slots were full on frame 0 and
two freed in 12 s, while far more people walked by. Its image detector has
neither limit. Here every frame is detected on its own, as a one-frame SAM 3.1
session per tile with the text prompt, and the detections are linked from frame
to frame by an open roster: the number of people is neither given nor bounded,
an unmatched detection starts a new masklet at once, and a masklet unseen for
more than ``PATIENCE`` frames is closed. GPU memory no longer depends on the
clip's length or on how many people it holds.

Tiles: SAM 3.1 resizes what it is given to ``INPUT`` px, so a far person of a
wide frame shrinks below what it detects; cut into tiles the same person is
enlarged. The tile side brings the median person to ``TARGET`` px at the
model's input, measured on three frames.

What the video tracker did and the roster does not: memory through
occlusions. A masklet that loses its person under another one is closed after
``PATIENCE`` frames, or follows the wrong person for a moment; the scene build
cuts masklets where they change person and joins the pieces of each person by
appearance (``scene/identity.py``), which is where identity is settled.
"""

from __future__ import annotations

import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

import numpy as np

from .. import masks as mask_ops
from ..tracks import FrameTracks, TracksWriter

CAP = 200  # objects of a one-frame session: the image detector's number of queries
INPUT = 1008  # px: SAM 3.1's input side
# Measured on a 20 s street crowd (median person 29 px): 669 px tiles track 106 people per
# frame instead of 85 with 1472 px tiles (73 instead of 68 tall enough for a body), for 2.8x
# the tracking time; 336 px tiles found only ~20 more per frame on 3 frames, for 4x more.
# shortcut: one clip; re-measure on clips whose people are much smaller or larger
TARGET = 44  # px of sqrt(mask area) at SAM's input
TILE, MIN_TILE, OVERLAP = 2000, 336, 160  # px: largest and smallest tile side; shared by neighbours
MIN_SCORE, INSIDE = 0.5, 0.5  # detections kept; share of a mask inside a better one that drops it
MIN_MASK_PIXELS = 64
GATE, W_DIST, PATIENCE = 0.6, 0.5, 15  # body heights per frame; cost weight; frames
# The released predictor's video-only heuristics: on a one-frame video they withhold every object.
STILL = dict(
    hotstart_delay=0,
    masklet_confirmation_enable=False,
    suppress_det_close_to_boundary=False,
    new_det_thresh=0.1,
    score_threshold_detection=0.1,
)


@contextmanager
def still_mode(predictor):
    """Run the predictor with ``STILL`` settings, restored afterwards."""
    model = predictor.model
    saved = {key: getattr(model, key) for key in STILL}
    for key, value in STILL.items():
        setattr(model, key, value)
    try:
        yield
    finally:
        for key, value in saved.items():
            setattr(model, key, value)


def tiles(width: int, height: int, side: int = TILE) -> list[tuple[int, int, int, int]]:
    """Boxes ``(x0, y0, x1, y1)`` covering the image, none larger than ``side``.

    Neighbours share ``OVERLAP`` px, or a third of ``side`` when tiles are smaller than that.
    """
    share = min(OVERLAP, side // 3)

    def cuts(size: int) -> list[tuple[int, int]]:
        n = 1 if size <= side else -(-(size - share) // (side - share))
        length = -(-(size + (n - 1) * share) // n)
        starts = [round(k * (size - length) / max(n - 1, 1)) for k in range(n)]
        return [(a, a + length) for a in starts]

    return [(x0, y0, x1, y1) for y0, y1 in cuts(height) for x0, x1 in cuts(width)]


def _largest_part(mask: np.ndarray) -> np.ndarray:
    """The mask's largest connected part: SAM 3.1 masks carry far specks."""
    import cv2

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 2:
        return mask.astype(bool)
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


class _Detection:
    __slots__ = ("score", "box", "bounds", "crop")

    def __init__(self, score: float, bounds: tuple[int, int, int, int], crop: np.ndarray, box):
        self.score, self.bounds, self.crop, self.box = score, bounds, crop, box

    def area(self) -> int:
        return int(self.crop.sum())

    def overlap(self, other: "_Detection") -> int:
        x0, y0 = max(self.bounds[0], other.bounds[0]), max(self.bounds[1], other.bounds[1])
        x1, y1 = min(self.bounds[2], other.bounds[2]), min(self.bounds[3], other.bounds[3])
        if x1 <= x0 or y1 <= y0:
            return 0
        a = self.crop[y0 - self.bounds[1] : y1 - self.bounds[1], x0 - self.bounds[0] : x1 - self.bounds[0]]
        b = other.crop[y0 - other.bounds[1] : y1 - other.bounds[1], x0 - other.bounds[0] : x1 - other.bounds[0]]
        return int(np.count_nonzero(a & b))

    def full(self, height: int, width: int) -> np.ndarray:
        mask = np.zeros((height, width), bool)
        x0, y0, x1, y1 = self.bounds
        mask[y0:y1, x0:x1] = self.crop
        return mask


def keep(found: list[_Detection]) -> list[_Detection]:
    """Detections kept, best score first: confident, large enough, not mostly inside a better one.

    Neighbouring tiles see the same person twice; the copy inside a better mask goes.
    """
    kept: list[_Detection] = []
    for d in sorted(found, key=lambda d: -d.score):
        area = d.area()
        if d.score < MIN_SCORE or area < MIN_MASK_PIXELS:
            continue
        if any(d.overlap(k) > INSIDE * area for k in kept):
            continue
        kept.append(d)
    return kept


def _one_frame(predictor, folder: str, prompt: str) -> dict:
    """SAM 3.1's outputs for the single JPEG in ``folder``."""
    session = predictor.handle_request(dict(type="start_session", resource_path=folder, offload_video_to_cpu=True))["session_id"]
    try:
        predictor.handle_request(dict(type="add_prompt", session_id=session, frame_index=0, text=prompt))
        request = dict(type="propagate_in_video", session_id=session, propagation_direction="forward", start_frame_index=0)
        outputs = {}
        for response in predictor.handle_stream_request(request):
            outputs = response["outputs"]
        return outputs
    finally:
        predictor.handle_request(dict(type="close_session", session_id=session))


def detect(predictor, image_rgb: np.ndarray, prompt: str, side: int) -> list[_Detection]:
    """Every ``prompt`` object of one RGB frame, tile by tile, in full-frame pixels."""
    import cv2

    from .tracking import _numpy

    height, width = image_rgb.shape[:2]
    found: list[_Detection] = []
    with tempfile.TemporaryDirectory() as folder:
        for x0, y0, x1, y1 in tiles(width, height, side):
            cv2.imwrite(str(Path(folder) / "00000.jpg"), cv2.cvtColor(image_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 97])
            outputs = _one_frame(predictor, folder, prompt)
            if not outputs:
                continue
            scores = _numpy(outputs["out_probs"]).reshape(-1).astype(float)
            masks = _numpy(outputs["out_binary_masks"]).astype(bool, copy=False).reshape(len(scores), y1 - y0, x1 - x0)
            for score, mask in zip(scores, masks):
                bounds = mask_ops.extent(mask)
                if bounds is None:
                    continue
                part = _largest_part(mask[bounds[1] : bounds[3], bounds[0] : bounds[2]])
                ys, xs = np.nonzero(part)
                bx0, by0 = bounds[0] + int(xs.min()), bounds[1] + int(ys.min())
                bx1, by1 = bounds[0] + int(xs.max()) + 1, bounds[1] + int(ys.max()) + 1
                # a mask cut by a tile edge inside the image is whole in the neighbouring tile
                if (bx0 == 0 and x0 > 0) or (by0 == 0 and y0 > 0) or (bx1 == x1 - x0 and x1 < width) or (by1 == y1 - y0 and y1 < height):
                    continue
                crop = part[by0 - bounds[1] : by1 - bounds[1], bx0 - bounds[0] : bx1 - bounds[0]]
                found.append(
                    _Detection(
                        float(score),
                        (bx0 + x0, by0 + y0, bx1 + x0, by1 + y0),
                        crop,
                        [float(bx0 + x0), float(by0 + y0), float(bx1 + x0), float(by1 + y0)],
                    )
                )
    return keep(found)


def tile_side(predictor, frames: list[np.ndarray], prompt: str) -> tuple[int, float]:
    """Tile side that brings the median person of ``frames`` to ``TARGET`` px at SAM's input.

    A first pass with tiles of ``INPUT`` px measures the people's size (square root of
    the mask area). Returns the side and that size (0 when nobody was found).
    """
    sizes = [d.area() ** 0.5 for frame in frames for d in detect(predictor, frame, prompt, INPUT)]
    if not sizes:
        return INPUT, 0.0
    size = float(np.median(sizes))
    return int(np.clip(INPUT * size / TARGET, MIN_TILE, TILE)), size


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


class Roster:
    """Open roster: the masklet of each detection, frame after frame.

    Hungarian matching between the frame's boxes and the masklets seen in the last
    ``PATIENCE`` frames; cost (1 - IoU with the box moved by its velocity) + ``W_DIST``
    x centre distance in box heights; a match needs IoU > 0 or a distance under ``GATE``
    heights per frame of gap + 0.5. A masklet left unmatched whose predicted box
    overlaps a box given to another masklet is hidden under it (two people crossing):
    that box's owner keeps its velocity from before the contact.
    """

    def __init__(self) -> None:
        self.state: dict[int, dict] = {}
        self.born = 0
        self.frame = -1

    def step(self, boxes: list[list[float]]) -> list[int]:
        from scipy.optimize import linear_sum_assignment

        self.frame += 1
        f = self.frame
        boxes = [np.asarray(b, float) for b in boxes]
        self.state = {i: s for i, s in self.state.items() if f - s["frame"] <= PATIENCE}
        ids = list(self.state)
        ahead = {i: s["box"] + np.r_[s["vel"], s["vel"]] * (f - s["frame"]) for i, s in self.state.items()}
        assign: dict[int, int] = {}
        if ids and boxes:
            cost = np.full((len(ids), len(boxes)), 1e6)
            stacked = np.array(boxes)
            centres = (stacked[:, :2] + stacked[:, 2:]) / 2
            for a, i in enumerate(ids):
                gap, pb = f - self.state[i]["frame"], ahead[i]
                height = max(pb[3] - pb[1], 1.0)
                dist = np.linalg.norm(centres - (pb[:2] + pb[2:]) / 2, axis=1) / height
                touching = (stacked[:, 0] < pb[2]) & (pb[0] < stacked[:, 2]) & (stacked[:, 1] < pb[3]) & (pb[1] < stacked[:, 3])
                for j in np.flatnonzero(touching | (dist < GATE * gap + 0.5)):
                    cost[a, j] = (1 - _iou(pb, boxes[j])) + W_DIST * dist[j]
            rows, cols = linear_sum_assignment(cost)
            assign = {int(j): ids[a] for a, j in zip(rows, cols) if cost[a, j] < 1e6}
        shared = set()
        for i in set(ids) - set(assign.values()):
            over = {j: _iou(ahead[i], boxes[j]) for j in assign}
            if over and max(over.values()) > 0:
                shared.add(max(over, key=over.get))
        names = []
        for j, b in enumerate(boxes):
            if j in assign:
                i, st = assign[j], self.state[assign[j]]
                vel = ((b[:2] + b[2:]) / 2 - (st["box"][:2] + st["box"][2:]) / 2) / max(f - st["frame"], 1)
                self.state[i] = {"box": b, "vel": st["vel"] if j in shared else 0.5 * st["vel"] + 0.5 * vel, "frame": f}
            else:
                i, self.born = self.born, self.born + 1
                self.state[i] = {"box": b, "vel": np.zeros(2), "frame": f}
            names.append(i)
        return names


def link_frames(
    writer: TracksWriter,
    video: Path,
    detect_frame: Callable[[np.ndarray], list[_Detection]],
    *,
    frame_count: int,
    width: int,
    height: int,
    on_frame: Callable[[int, int], None] | None = None,
) -> dict:
    """Link what ``detect_frame`` finds in each frame of ``video`` and write it."""
    from ..video import read_frames

    roster = Roster()
    per_frame: list[int] = []
    done = 0
    for index, frame in read_frames(video):
        found = detect_frame(frame)
        ids = roster.step([d.box for d in found])
        record = FrameTracks(index, [], [], [], [])
        for track_id, d in zip(ids, found):
            full = d.full(height, width)
            box = mask_ops.clean_box(full, d.bounds)
            if box is None:
                continue
            record.ids.append(int(track_id))
            record.scores.append(d.score)
            record.boxes.append(list(box))
            record.rles.append(mask_ops.encode(full, d.bounds))
        writer.write(record)
        per_frame.append(len(record.ids))
        done += 1
        if on_frame:
            on_frame(done, frame_count)
    if done != frame_count:
        raise RuntimeError(f"read {done} frames of {frame_count}")
    return {
        "frames": done,
        "masklets": roster.born,
        "people_per_frame": {"median": int(np.median(per_frame)) if per_frame else 0, "max": max(per_frame, default=0)},
    }


def track_roster(
    predictor,
    video: Path,
    output: Path,
    *,
    prompt: str,
    frame_count: int,
    width: int,
    height: int,
    header: dict,
    on_frame: Callable[[int, int], None] | None = None,
) -> dict:
    """Detect every frame of ``video``, link the detections and write them to ``output``."""
    import torch

    from ..video import read_frames

    writer = TracksWriter(output, {**header, "width": width, "height": height, "prompt": prompt, "tracker": "roster"})
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16), still_mode(predictor):
            probes = [frame for index, frame in read_frames(video) if index in {0, frame_count // 2, max(frame_count - 1, 0)}]
            side, size = tile_side(predictor, probes, prompt)
            count = len(tiles(width, height, side))
            linked = link_frames(writer, video, lambda frame: detect(predictor, frame, prompt, side),
                                 frame_count=frame_count, width=width, height=height, on_frame=on_frame)  # fmt: skip
    except BaseException:
        writer.abort()
        raise
    writer.close()
    torch.cuda.synchronize()
    return {
        "tracker": "roster",
        "seconds": round(time.monotonic() - started, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "tile_side_px": side,
        "tiles": count,
        "median_person_px": round(size, 1),
        **linked,
    }
