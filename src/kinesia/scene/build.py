"""Turn the GPU results of one analysis into the 3D scene the viewer plays.

Input  (``raw/``): SAM 3.1 tracks, SAM 3D Body estimates, camera intrinsics.
Output (``scene/``): ``scene.json``, ``mesh.bin``, ``people.bin``,
``overlay.json`` and ``metrics.json``.

Runs locally once the GPU results are downloaded, and can be re-run at any
time (``kinesia scene <run>``): it only needs the CPU and the body model files.
"""

from __future__ import annotations

import colorsys
import json
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .. import masks as mask_ops
from ..paths import models_root
from ..tracks import TracksFile, read_tracks
from ..video import read_frames
from . import export, filters, quat
from .body_model import BodyModel
from .ground import (
    Plane,
    UPRIGHT,
    WorldFrame,
    find_floor,
    floor_factors,
    lowest_foot,
    lowest_gathering,
    lowest_point,
    smooth_scales,
)
from .identity import Observations, identify
from .keypoints import BODY, BONES, LEFT_HIP, NECK, RIGHT_HIP
from .metrics import SERIES, person_metrics
from .motion import PersonFrames, animate, body_height

SCENE_VERSION = 1
MIN_PERSON_FRAMES = 8
MAX_ASPECT = 2.5  # box width / height beyond which a box may hold a bench, a banner or a group...
FIRST_PEOPLE_SECONDS = 0.5  # with "first people": who appears this soon after the first person is kept
HEIGHT_RANGE = (0.9, 2.1)  # metres: people are not taller or shorter than this
BODY_WIDTH = 0.85  # ...unless the body found in it spans this much of its width (someone lying, a push-up)
TELEPORT_SPEED = 15.0  # m/s; a masklet moving faster between sightings has changed person
SPRINT_HEIGHTS = 7.0  # the same across the picture, in person heights per second (crouched sprint)
OFF_FLOOR_SHARE = 0.3  # pieces whose feet miss the floor this often are not on it
OFF_FLOOR_SEEN = 3  # ...judged on at least this many frames with the feet in the picture
MIN_FLOOR_FEET = 20  # person-frames with their feet in the picture needed to measure the floor
MAX_TILT = np.deg2rad(45.0)  # a floor this far from square to upright people is not the floor
MIN_HEIGHT = 0.12  # metres: a floor nearer the camera than this holds the camera, it is not under it
# A painted or printed figure never moves. Measured on murals, the 2D joints
# stay within 0.5-1.8% of the figure's height for the whole clip and its
# pixels within 0.7-3.3 grey levels of their median. A bystander standing still
# can hold a pose as well (2%), but their pixels change by 9 levels or more.
# What makes those levels is mostly the camera's noise, which a clean or
# rendered video lacks: there a living body that barely moves changes by 4-5
# levels only, while the scenery around it does not change at all. A picture
# changes like the wall it is on (twice its surroundings on a mural, measured);
# a living body far more (5 times for the still bystander, thousands of times
# in a render).
PICTURE_SPREAD = 0.03  # of the figure's height, for 90% of the frames
PICTURE_CHANGE = 6.0  # grey levels from the median picture, in a typical frame
PICTURE_CONTRAST = 3.0  # ...and no more than this many times the change of the scenery around it
PICTURE_SECONDS = 3.0  # judged only over this long: briefly, anyone can stand still
SHRINK = 0.6  # a box this much smaller than usual around that moment shows only part of its person
# Views that tell who someone is: the person is this tall, shows most of their
# box and is not hidden behind someone else.
SEEN_HEIGHT = 60  # pixels
SEEN_SHARE = 0.25  # of the box covered by the person's own mask
HIDDEN_SHARE = 0.3  # of the box covered by other people's masks


def palette(count: int) -> list[str]:
    """Distinct, saturated colours that read well on a light background."""
    colours = []
    for i in range(count):
        hue = (0.58 + i * 0.618034) % 1.0
        lightness = 0.46 if i % 2 == 0 else 0.56
        r, g, b = colorsys.hls_to_rgb(hue, lightness, 0.72)
        colours.append(f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}")
    return colours


def _pieces(rows: dict, points_rc: np.ndarray, rate: float) -> np.ndarray:
    """A piece id per row (-1 for glitches).

    Two things go wrong inside a masklet. For a frame or two its mask can
    swallow a neighbour: the box balloons and the body model's estimate jumps,
    then comes back. Those frames are glitches and are dropped. Occasionally
    SAM 3.1 hands the masklet over to someone else for good: to a spectator
    behind the player (the distance jumps, e.g. from 20 to 40 metres, and
    stays), or to a player nearby (the body jumps sideways in the picture).
    The masklet is cut there. Sideways motion is judged in the image, where it
    is precise, in person heights; distance on the body model's own estimate,
    with a tolerance that grows with distance, where monocular depth is noisy.
    """
    pelvis = 0.5 * (points_rc[:, LEFT_HIP] + points_rc[:, RIGHT_HIP])
    pelvis_2d = 0.5 * (rows["kp2d"][:, LEFT_HIP] + rows["kp2d"][:, RIGHT_HIP]).astype(np.float64)
    heights = (rows["box"][:, 3] - rows["box"][:, 1]).astype(np.float64).clip(1.0)
    piece = np.full(len(pelvis), -1, dtype=np.int64)
    window = max(3, int(round(0.25 * rate)))  # glitch test: each side of a frame
    side = max(2, int(round(0.125 * rate)))  # change test: each side of a boundary
    next_id = 0
    for track in np.unique(rows["track"]):
        index = np.flatnonzero(rows["track"] == track)
        index = index[np.argsort(rows["frame"][index], kind="stable")]
        p, q, h = pelvis[index], pelvis_2d[index], heights[index]
        scale = np.median(h)
        depth_tolerance = 1.0 + 0.2 * np.linalg.norm(p, axis=1)
        bad = (np.linalg.norm(p - filters.rolling_median(p, 2 * window + 1), axis=1) > depth_tolerance) | (
            np.linalg.norm(q - filters.rolling_median(q, 2 * window + 1), axis=1) > 0.75 * scale
        )
        index, p, q, depth_tolerance = index[~bad], p[~bad], q[~bad], depth_tolerance[~bad]
        frames = rows["frame"][index]
        excess = np.full(max(0, len(index) - 1), -np.inf)
        for j in range(len(index) - 1):
            b, a = slice(max(0, j - side + 1), j + 1), slice(j + 1, j + 1 + side)
            seconds = (frames[j + 1] - frames[j] + side) / rate
            person = max(float(np.max(heights[index[b]])), float(np.max(heights[index[a]])))
            sideways = np.linalg.norm(np.median(q[a], axis=0) - np.median(q[b], axis=0)) / person
            distance = abs(np.linalg.norm(np.median(p[a], axis=0)) - np.linalg.norm(np.median(p[b], axis=0)))
            excess[j] = max(
                sideways - (SPRINT_HEIGHTS * seconds + 0.5),
                distance - (TELEPORT_SPEED * seconds + depth_tolerance[j]),
            )
        cuts = np.zeros(len(excess), dtype=bool)
        for lo, hi in _runs(excess > 0):  # one cut per change, where it is clearest
            cuts[lo + int(np.argmax(excess[lo:hi]))] = True
        ids = next_id + np.concatenate([[0], np.cumsum(cuts)]).astype(np.int64)
        piece[index] = ids
        next_id = int(ids[-1]) + 1 if len(ids) else next_id
    return piece


def _still_poses(rows: dict, rate: float) -> list[int]:
    """Masklets whose pose never moves over at least ``PICTURE_SECONDS``."""
    still = []
    kp2d, box = rows["kp2d"].astype(np.float64), rows["box"].astype(np.float64)
    for track in np.unique(rows["track"]):
        index = np.flatnonzero(rows["track"] == track)
        if np.ptp(rows["frame"][index]) < PICTURE_SECONDS * rate:
            continue
        height = np.median(box[index, 3] - box[index, 1])
        offset = np.linalg.norm(kp2d[index] - np.median(kp2d[index], axis=0), axis=2)
        if np.percentile(np.median(offset, axis=1), 90) < PICTURE_SPREAD * height:
            still.append(int(track))
    return still


def _unchanging(frames: Iterable[tuple[int, np.ndarray]], rows: dict, tracks: list[int]) -> list[int]:
    """Of ``tracks``, those whose pixels stay the same: the figure itself never changes.

    Compared in a typical frame (the median over frames), so that people
    walking in front of a mural now and then do not make it look alive, and
    against the scenery around the figure (half its width on each side, a
    quarter of its height above and below), so that what counts as unchanged
    follows the video's own noise.
    """
    regions, inside, around = {}, {track: [] for track in tracks}, {track: [] for track in tracks}
    for track in tracks:
        index = np.flatnonzero(rows["track"] == track)
        x0, y0, x1, y1 = np.median(rows["box"][index], axis=0)
        w, h = x1 - x0, y1 - y0
        box = [round(v) for v in (x0, y0, x1, y1)]
        ring = [round(v) for v in (x0 - 0.5 * w, y0 - 0.25 * h, x1 + 0.5 * w, y1 + 0.25 * h)]
        regions[track] = (set(rows["frame"][index].tolist()), box, ring)
    masks: dict[int, np.ndarray] = {}
    for number, image in frames:
        grey = image.mean(axis=2) if image.ndim == 3 else image
        height, width = grey.shape
        for track, (seen, box, ring) in regions.items():
            if number not in seen:
                continue
            x0, y0, x1, y1 = max(box[0], 0), max(box[1], 0), min(box[2], width), min(box[3], height)
            inside[track].append(grey[y0:y1, x0:x1])
            r0, s0, r1, s1 = max(ring[0], 0), max(ring[1], 0), min(ring[2], width), min(ring[3], height)
            if track not in masks:
                mask = np.ones((s1 - s0, r1 - r0), dtype=bool)
                mask[max(y0 - s0, 0) : y1 - s0, max(x0 - r0, 0) : x1 - r0] = False
                masks[track] = mask
            around[track].append(grey[s0:s1, r0:r1])
    unchanging = []
    for track in tracks:
        if not inside[track]:
            continue
        change = _typical_change(np.stack(inside[track]).astype(np.float32))
        mask = masks[track]
        scenery = 0.0
        if mask.any():
            stack = np.stack(around[track]).astype(np.float32)
            deviation = np.abs(stack - np.median(stack, axis=0))[:, mask]
            # a median over the ring: people walking through part of it do not count
            scenery = float(np.median(np.median(deviation, axis=1)))
        if change < PICTURE_CHANGE and change <= PICTURE_CONTRAST * scenery:
            unchanging.append(track)
    return unchanging


def _typical_change(stack: np.ndarray) -> float:
    """Mean distance of the pixels from their median, in a typical frame."""
    return float(np.median(np.abs(stack - np.median(stack, axis=0)).mean(axis=(1, 2))))


def _pictures(rows: dict, rate: float, video: Path) -> np.ndarray:
    """Rows of masklets that are pictures of people (murals, posters), not people.

    Asked for "person", SAM 3.1 also follows painted figures. With a fixed
    camera they never move: the body model reads the same pose in every
    frame, and their pixels stay the same. A living body sways, breathes and
    shifts its weight, even when it holds a pose.
    """
    still = _still_poses(rows, rate)
    pictures = _unchanging(read_frames(video), rows, still) if still and video.is_file() else []
    return np.isin(rows["track"], pictures)


def _not_a_body(rows: dict) -> np.ndarray:
    """Rows whose box is far wider than the body SAM 3D Body found in it.

    Asked for "person", SAM 3.1 sometimes returns a bench, a banner or several
    people under one mask: a box much wider than it is tall, the body model's
    guess filling only a slice of it. Someone lying down or doing push-ups is
    just as wide, but their body spans the whole box.
    """
    box = rows["box"].astype(np.float64)
    width = box[:, 2] - box[:, 0]
    body = np.ptp(rows["kp2d"][:, list(BODY), 0].astype(np.float64), axis=1)
    return (width > MAX_ASPECT * (box[:, 3] - box[:, 1])) & (body < BODY_WIDTH * width)


def _first_people(candidates: list, rate: float) -> list:
    """Only the people in the picture when it starts (``kinesia new --first-people``).

    A study often films given people, a patient and a therapist, an athlete
    and a coach; whoever walks in later is not one of them. "When it starts"
    is when the first person is seen, give or take half a second for the
    others to be detected.
    """
    if not candidates:
        return candidates
    start = min(int(person.frames[0]) for person, _ in candidates)
    return [(person, index) for person, index in candidates if person.frames[0] <= start + FIRST_PEOPLE_SECONDS * rate]


def _not_on_the_floor(candidates: list, model: BodyModel) -> list[int]:
    """The people whose feet are not on the floor, though they seem to be.

    The floor correction slides each person along their camera ray until
    their lowest foot meets the floor, and scales them with it. Someone whose
    feet rest higher (seated with raised feet on a machine, on a step, on a
    bed) would be pushed away and blown up: a patient on a leg press came out
    2.4 m tall. A correction that makes a person taller or shorter than people
    are is not trusted.
    """
    raised = []
    for n, (person, _) in enumerate(candidates):
        height = body_height(person, model) * float(np.median(person.depth))
        if not HEIGHT_RANGE[0] <= height <= HEIGHT_RANGE[1]:
            raised.append(n)
    return raised


def _scene_depth(candidates: list, raised: list[int]) -> float:
    """The floor correction of the others, which the lens shares; 1 (SAM 3D Body's own depth) if alone."""
    others = [float(np.median(person.depth)) for n, (person, _) in enumerate(candidates) if n not in raised]
    return float(np.median(others)) if others else 1.0


def _partial_views(rows: dict, piece: np.ndarray, rate: float) -> np.ndarray:
    """Rows whose box suddenly shrinks well below its size around that moment.

    When someone passes in front, a mask can cover only the head and
    shoulders for a moment; the body model then guesses the rest of the body,
    and its distance with it (one such guess put a player 1.3 m away). Those
    rows still tell who the person is and how they hold themselves, but not
    where they are: the motion takes their position from the frames around.
    """
    box = rows["box"].astype(np.float64)
    diagonal = np.hypot(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1])
    partial = np.zeros(len(piece), dtype=bool)
    window = max(3, int(round(2 * rate)) | 1)
    for p in np.unique(piece[piece >= 0]):
        index = np.flatnonzero(piece == p)
        index = index[np.argsort(rows["frame"][index], kind="stable")]
        partial[index] = diagonal[index] < SHRINK * filters.rolling_median(diagonal[index], window)
    return partial


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """``(start, end)`` of each run of True values (end exclusive)."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], flags.astype(np.int8), [0]])))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _keep_on_floor(rows: dict, piece: np.ndarray, depth: np.ndarray, reachable: np.ndarray, cut: np.ndarray) -> np.ndarray:
    """Rows to keep; fills in the floor factor where it could not be measured (in place).

    A piece that mostly cannot reach the floor is someone off the playing
    surface and is left out, once its feet were seen a few times: a single
    glimpse of feet at the picture's edge decides nothing. Elsewhere, frames
    whose factor is unknown (feet cut off by the picture, or hidden) take it
    from the neighbouring frames. When no piece would reach the floor, the
    floor is what is wrong (someone alone who sits or lies most of the clip),
    and nobody is left out.
    """
    keep = piece >= 0
    reliable = reachable & ~cut
    pieces = np.unique(piece[keep])
    off = []
    for p in pieces:
        index = np.flatnonzero(piece == p)
        seen = ~cut[index]
        if seen.sum() >= OFF_FLOOR_SEEN and np.mean(~reachable[index][seen]) > OFF_FLOOR_SHARE:
            off.append(p)
    if len(off) == len(pieces):
        off = []
    for p in pieces:
        index = np.flatnonzero(piece == p)
        index = index[np.argsort(rows["frame"][index], kind="stable")]
        if p in off:
            keep[index] = False
            continue
        good = reliable[index]
        if good.all():
            continue
        frames = rows["frame"][index]
        depth[index[~good]] = np.interp(frames[~good], frames[good], depth[index[good]]) if good.any() else 1.0
    return keep


def _floor(points_rc: np.ndarray, cut: np.ndarray) -> tuple[Plane, bool, bool]:
    """The floor, whether it was measured on feet in the picture, and whether
    it was set under people lying rather than fitted to their feet.

    When the picture cuts off almost everyone's feet (a camera framing people
    from the waist or the knees up), the floor is fitted to the feet SAM 3D
    Body guesses instead: it still gives the scene its "up" and its ground,
    but it cannot tell anyone's distance, so people keep their own, and it
    holds nobody's feet.

    Someone alone who lies or sits on the floor most of the clip has no feet
    to fit: their raised feet, whose depth errs along the camera rays, fit a
    wall or a slope through the camera. A plane that far from square to
    upright trunks, or that runs through the camera, is not the floor; the
    floor is then square to upright trunks, under the lowest resting points.
    """
    trunk = points_rc[:, NECK] - 0.5 * (points_rc[:, LEFT_HIP] + points_rc[:, RIGHT_HIP])
    trunk = trunk / np.linalg.norm(trunk, axis=1, keepdims=True).clip(1e-9)
    up = np.median(trunk, axis=0)
    up = up / np.linalg.norm(up)
    measured = np.count_nonzero(~cut) >= MIN_FLOOR_FEET
    points = points_rc[~cut] if measured else points_rc
    plane = find_floor(points, up=up)
    upright = _upright(trunk)
    if plane.normal @ upright >= np.cos(MAX_TILT) and plane.offset >= MIN_HEIGHT:
        return plane, measured, False
    lowest = lowest_point(points, -upright)
    below = -(lowest @ upright)
    return Plane(upright, max(lowest_gathering(below, np.linalg.norm(lowest, axis=1)), 0.0)), measured, True


def _upright(trunk: np.ndarray) -> np.ndarray:
    """The direction upright trunks (unit vectors) point: the scene's "up".

    Someone lying holds their trunk level, so only upright trunks count:
    judged first against the picture's own up, cameras being close to level,
    then against the direction found. With no upright trunk, the picture's up.
    """
    up = np.array([0.0, -1.0, 0.0])  # image up in camera coordinates
    for _ in range(3):
        upright = trunk @ up > np.cos(UPRIGHT)
        if not upright.any():
            break
        up = np.median(trunk[upright], axis=0)
        up = up / np.linalg.norm(up)
    return up


def _positions(rows: dict, points_rc: np.ndarray, depth: np.ndarray, world: WorldFrame, rate: float, piece: np.ndarray) -> np.ndarray:
    """World position of each row's body root (between the hips)."""
    hips = 0.5 * (points_rc[:, LEFT_HIP] + points_rc[:, RIGHT_HIP])
    positions = np.full((len(piece), 3), np.nan)
    for p in np.unique(piece):
        index = np.flatnonzero(piece == p)
        index = index[np.argsort(rows["frame"][index], kind="stable")]
        # A piece's ends are where its person enters or leaves the picture,
        # often with the feet cut off: the raw depth factor is least reliable
        # exactly there, so positions use the smoothed one.
        positions[index] = world.apply(hips[index] * smooth_scales(depth[index], rate)[:, None])
    return positions


def _appearance(raw: Path, rows: dict, width: int, height: int) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Each row's appearance features, colour histograms and whether it is a clear view.

    They come from ``appearance.npz`` (DINOv3 and colours of the masked
    person, from the GPU stages). Analyses made before that stage existed fall
    back on SAM 3D Body's own image features, which tell people apart less
    well, and on the box alone to judge the view.
    """
    box = rows["box"].astype(np.float64)
    clear = (box[:, 3] - box[:, 1] >= SEEN_HEIGHT) & (box[:, 0] > 2) & (box[:, 1] > 2)
    clear &= (box[:, 2] < width - 3) & (box[:, 3] < height - 3)  # wholly in the picture
    path = raw / "appearance.npz"
    if not path.is_file():
        if "embed" not in rows:
            raise FileNotFoundError(f"{path} is missing: run `kinesia appearance` on this analysis")
        return rows["embed"].astype(np.float64), None, clear
    with np.load(path) as data:
        found = {(int(f), int(t)): i for i, (f, t) in enumerate(zip(data["frame"], data["track"]))}
        index = np.array([found.get((int(f), int(t)), -1) for f, t in zip(rows["frame"], rows["track"])])
        if (index < 0).any():
            raise ValueError(f"appearance.npz lacks {int((index < 0).sum())} of the bodies; delete it to compute it again")
        clear &= (data["visible"][index] >= SEEN_SHARE) & (data["hidden"][index] < HIDDEN_SHARE)
        return data["dino"][index].astype(np.float64), data["colour"][index].astype(np.float64), clear


def _overlay(tracks: TracksFile, spans: dict[int, list[tuple[int, int, int]]]) -> list[list]:
    """Per frame: ``[person, x0, y0, x1, y1, polygon, ...]`` for the video overlay.

    ``spans`` maps a SAM 3.1 track to the ``(first, last, person)`` frame spans
    during which it shows that person.
    """
    frames = []
    for record in tracks.frames:
        entries = []
        for i, track in enumerate(record.ids):
            person = next((who for first, last, who in spans.get(track, ()) if first <= record.frame <= last), None)
            if person is None:
                continue
            mask = record.mask(i, tracks.height, tracks.width)
            box = [round(v) for v in record.boxes[i]]
            entries.append([person, *box, mask_ops.outline(mask)])
        frames.append(entries)
    return frames


def build_scene(folder: Path, body_dir: Path | None = None, log=print) -> dict:
    started = time.monotonic()
    raw, out = folder / "raw", folder / "scene"
    out.mkdir(exist_ok=True)
    request = json.loads((folder / "request.json").read_text())
    rate = float(request["video"]["fps"])
    fixed_camera = request.get("camera", "fixed") != "moving"
    tracks = read_tracks(raw / "tracks.jsonl.gz")
    with np.load(raw / "bodies.npz") as data:
        rows = {key: data[key] for key in data.files}
    camera = json.loads((raw / "camera.json").read_text())
    focal = float(camera["K"][0][0])
    model = BodyModel(body_dir or models_root() / "sam-3d-body-dinov3")

    log("floor")
    rows = {key: value[~_not_a_body(rows)] for key, value in rows.items()}
    picture = _pictures(rows, rate, folder / "video.mp4")
    pictures = len(np.unique(rows["track"][picture]))
    rows = {key: value[~picture] for key, value in rows.items()}
    points_rc = rows["kp3d"].astype(np.float64) + rows["cam_t"].astype(np.float64)[:, None, :]
    cut = rows["box"][:, 3] >= tracks.height - 2  # feet below the picture: their position is a guess
    plane, measured, lying = _floor(points_rc, cut)
    if not measured:
        log("feet out of the picture: the floor is guessed, people keep their own distance and their feet are not held on it")
    lowest = (lowest_point if lying else lowest_foot)(points_rc, -plane.normal)
    depth, reachable = floor_factors(lowest, plane)
    if not fixed_camera or not measured:  # no floor to measure: keep SAM 3D Body's own distance and size
        depth, reachable = np.ones_like(depth), np.ones_like(reachable)
    piece = _pieces(rows, points_rc, rate)
    keep = _keep_on_floor(rows, piece, depth, reachable, cut)
    off_floor = len(np.unique(piece[~keep & (piece >= 0)]))
    rows, points_rc, lowest, depth, piece = ({k: v[keep] for k, v in rows.items()}, points_rc[keep], lowest[keep], depth[keep], piece[keep])
    world = WorldFrame.from_floor(plane, np.median(lowest * depth[:, None], axis=0))

    log("identities")
    appearance, colour, clear = _appearance(raw, rows, tracks.width, tracks.height)
    position = _positions(rows, points_rc, depth, world, rate, piece)
    found = identify(Observations(rows["frame"], rows["track"], piece, position, clear, appearance, colour), rate)

    log("motion")
    partial = _partial_views(rows, found.pieces, rate)  # their pose, yes; their position, no
    candidates = []
    for who in range(int(found.person.max()) + 1 if len(found.person) else 0):
        index = np.flatnonzero(found.person == who)
        index = index[np.argsort(rows["frame"][index], kind="stable")]
        frames = rows["frame"][index]
        keep = np.concatenate([[True], np.diff(frames) > 0])  # one estimate per frame
        index, frames = index[keep], frames[keep]
        if len(index) < MIN_PERSON_FRAMES:
            continue
        person = PersonFrames(
            frames=frames,
            model_params=rows["model_params"][index],
            shape=rows["shape"][index],
            cam_t=rows["cam_t"][index].astype(np.float64),
            boxes=rows["box"][index],
            camera=np.tile([0.0, 0.0, 0.0, 1.0], (len(index), 1)),  # fixed camera: one camera frame
            depth=depth[index],
            image_height=tracks.height,
            placed=~partial[index],
        )
        candidates.append((person, index))
    if request.get("people") == "first":
        candidates = _first_people(candidates, rate)
    raised = _not_on_the_floor(candidates, model) if fixed_camera and measured else []
    motions, people = [], []
    for n, (person, index) in enumerate(candidates):
        if n in raised:
            person.depth = np.full(len(index), _scene_depth(candidates, raised))
        # A guessed floor cannot hold feet: only a measured one does.
        motions.append(animate(person, model, rate, world.rotation, world.origin, world.camera_position, fixed_camera and measured))
        people.append(index)

    colours = palette(len(motions))
    spans: dict[int, list[tuple[int, int, int]]] = {}
    for person, index in enumerate(people):
        for p in np.unique(found.pieces[index]):
            frames = rows["frame"][index][found.pieces[index] == p]
            track = int(rows["track"][index][found.pieces[index] == p][0])
            spans.setdefault(track, []).append((int(frames.min()), int(frames.max()), person))
    metrics = [person_metrics(motion, rate) for motion in motions]

    log("export")
    mesh_layout = export.write_mesh(out / "mesh.bin", model)
    people_layout = export.write_people(out / "people.bin", motions)
    export.write_json(out / "overlay.json", {"frames": _overlay(tracks, spans)})
    export.write_json(
        out / "metrics.json",
        {"series_labels": SERIES, "people": [{"summary": m["summary"], "series": m["series"]} for m in metrics]},
    )

    scene = {
        "version": SCENE_VERSION,
        "fps": rate,
        "frames": len(tracks.frames),
        "width": tracks.width,
        "height": tracks.height,
        "camera": {
            "focal": focal,
            "focal_source": camera.get("source", "default"),
            "position": np.round(world.camera_position, 4).tolist(),
            "rotation": np.round(quat.from_matrix(world.rotation), 6).tolist(),
        },
        "floor": {"camera_height": round(float(plane.offset), 3), "measured": measured},
        "mesh": {"file": "mesh.bin", "layout": mesh_layout, "vertices": int(model.faces.max()) + 1, "joints": model.joint_names},
        "people_file": "people.bin",
        "encoding": {
            "quat_scale": export.QUAT_SCALE,
            "local_t_unit": export.LOCAL_T_UNIT,
            "keypoint_unit": export.KEYPOINT_UNIT,
            "flags": {"measured": export.FLAG_MEASURED, "left_contact": export.FLAG_LEFT_CONTACT, "right_contact": export.FLAG_RIGHT_CONTACT},
            "pelvis_joint": 1,
        },
        "bones": [list(b) for b in BONES],
        "people": [
            {
                "id": i,
                "label": f"Person {i + 1}",
                "color": colours[i],
                "tracks": sorted({int(t) for t in rows["track"][index]}),
                "segments": [list(s) for s in motion.segments],
                "first": int(motion.frames[0]),
                "last": int(motion.frames[-1]),
                "measured": int(motion.measured.sum()),
                "summary": metrics[i]["summary"],
                "layout": people_layout[i],
            }
            for i, (index, motion) in enumerate(zip(people, motions))
        ],
        "identity": {
            "features": "dinov3+colour" if colour is not None else "sam-3d-body",
            "pieces": int(len(np.unique(found.pieces[found.pieces >= 0]))),
            "cuts": found.cuts,
            "links": found.links,
            "ambiguous": found.ambiguous,
            "leftovers": found.leftovers,
            "calibration": found.calibration,
            "off_floor": off_floor,
            "pictures": pictures,
        },
        "built_seconds": round(time.monotonic() - started, 1),
    }
    export.write_json(out / "scene.json", scene)
    log(
        f"scene: {len(motions)} people from {scene['identity']['pieces']} pieces of masklets "
        f"({len(found.cuts)} cut at a change of person, {off_floor} off the floor, {pictures} pictures of people) "
        f"in {scene['built_seconds']} s"
    )
    return scene

