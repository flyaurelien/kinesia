"""Score Kinesia on the CMU Panoptic multi-person test set, as the papers do.

The test set of Zanfir et al. (CVPR 2018) is four sequences of the Panoptic
studio (Joo et al.): haggling, mafia, ultimatum and pizza, seen by the HD
cameras 00_16 and 00_30, two blocks of 600 consecutive frames each: 9600
images of 2 to 8 people, with 3D joints from the studio's 480 views. Two
evaluation codes exist for it, and they do not compute the same thing, so
both are ported, each on the annotations its authors used: the files
Jiang et al. released with CRMH (``panoptic_annot/<sequence>.pkl``).

CRMH protocol (Jiang et al., CVPR 2020, ``PanopticEvalHandler`` in
``mmdetection/mmdet/core/utils/eval_utils.py``; 3DCrowdNet says it follows
it). The 17 Human3.6M joints of every annotated person and
of every prediction are centred, the truth on Panoptic's body centre and
the prediction on its regressed pelvis. Each annotated person takes the
nearest prediction in that centred 3D space, on the joints visible for
everyone in the image: no threshold, two people may take the same
prediction, and a person nobody detected still takes one. MPJPE is the mean
over annotated people and the 17 joints, per sequence, and the published
number is the plain mean of the four sequences. An image without any
prediction cannot be scored this way and is left out; its people are
counted in the output. The two rows below may therefore not be averaged
over exactly the same people: Kinesia carries people through frames where
SAM 3D Body sees nobody.

BEV protocol (Sun et al., CVPR 2022, ``simple_romp/evaluation/
eval_cmu_panoptic.py``), the only one where a missed
person costs something. 14 joints: the 12 limb joints, the neck and the
pelvis. An annotated person is kept if more than 5 of these joints fall in
the annotation's 832 x 512 frame. The truth is centred on the body centre
after its 13 other joints are moved by (0, 6, 3) cm, the prediction on its
pelvis. People are matched in 2D by ``match_2d_greedy``: pairs are visited
from the closest, and accepted if the boxes around their joints overlap
(IoU >= 0.05); each rejected pair counts towards the number of predictions
at which the search stops, as in the original. A matched person scores the
mean error of its 14 joints, a missed one 150 mm. The published numbers are
the mean over people of each sequence, and over the people of all four.
BEV's authors list 22 corrupted frames of haggling (camera 00_16, frames
2945 to 2954; camera 00_30, frames 1402 to 1412 and 1414) and release no
prediction for them: their people count as missed, for every system here.
``--check-bev`` scores BEV's released predictions, which must give the
90.7, 103.7, 113.1, 125.2 and 109.5 mm of its paper.

The rest is not part of a published MPJPE protocol on this test set. It
uses the people matched by the BEV protocol and Panoptic's own joints
(``hdPose3d_stage1``), in the camera's frame, with their person ids; a
joint counts if its confidence is above 0.1, and a person whose 14 joints
all count enters PA-MPJPE and the temporal measures. These joints are not
moved by BEV's (0, 6, 3) cm, so the absolute measures (PA-MPJPE, MRPE) carry
the difference between Panoptic's body centre and neck and the regressed
Human3.6M pelvis and thorax; the temporal ones do not.

  detection   precision, recall and F1 of people. A prediction that matches
              nobody is a false positive, unless at most 5 of its 14 joints
              are in the frame (the rule that keeps annotated people) or it
              matches an annotated person left out by that rule.
  PA-MPJPE    after a similarity alignment (mm, 14 joints, no offset).
  MRPE, PCOD  the measures Multi-HMR reports on Panoptic (Baradel et al.,
              ECCV 2024, table 6a): mean error of the pelvis position, and
              share of pairs of people in an image whose order in depth is
              right, or whose depths differ by less than 30 cm for both.
              MRPE is not like for like with a method given the studio's
              calibration: the analysis estimates its own focal length
              from the video, and a focal 12% too short brings everyone
              12% closer. A second MRPE scales each predicted pelvis by
              calibrated focal / focal used, to tell that part from the
              rest.
  temporal    Accel, Jitter, foot sliding on the ankles, MPJVE_rel,
              W-MPJPE100, WA-MPJPE100 and RTE, the ports of WHAM and GVHMR
              in ``benchmark_mupots.py``, at the clips' own frame rate
              (29.97 fps), following each annotated person through a clip.
              The camera is fixed, so its frame is a world frame. MPJVE_rel
              and Accel average the 14 joints with the pelvis among them,
              whose centred error is zero: 13/14 of a mean over the others.
              The ground truth's jitter is taken where each row matched
              the person, so it can differ a little between the rows.
  tracking    ID switches, MOTA, IDF1 (py-motmetrics) and HOTA (TrackEval)
              against Panoptic's person ids, one clip being one sequence,
              boxes drawn around the 14 projected joints, 10% wider on each
              side, for the truth and for the predictions alike. Predicted
              people with at most 5 joints in the frame are left out, as
              annotated ones are; so are the unmatched predictions that
              lie on an annotated person left out, and the corrupted frames.

No paper publishes temporal or tracking numbers on these clips; they compare
the two rows below, not Kinesia with the literature.

Joints come from the body mesh, as for the published SMPL-based methods: the
MHR mesh is carried onto the SMPL topology (``mhr2smpl_mapping.npz``), then
SPIN's Human3.6M regressor gives the 17 joints.

Two rows are scored on the same detections:

  sam3d     SAM 3D Body on each frame (``raw/bodies.npz``), with SAM 3.1's
            masklets as tracks: Kinesia without its video stage
  kinesia   the people of the built scene

Usage:
  uv run --no-sync --with scipy --with motmetrics \\
    --with "trackeval @ git+https://github.com/JonathonLuiten/TrackEval.git" \\
    python scripts/benchmark_panoptic.py <panoptic_annot> <raw> \\
    <mhr2smpl_mapping.npz> <J_regressor_h36m.npy> <run id>... \\
    [--json out.json] [--cache folder] \\
    [--check-bev cmu_panoptic_predictions.npz]

``<raw>`` holds, for each sequence under Panoptic's full name, for example
``160422_haggling1``, ``<name>/calibration_<name>.json`` and
``<name>/hdPose3d_stage1_coco19.tar`` (or ``hdPose3d_stage1.tar``). Each run
is an analysis of one block of one camera, 600 frames at the camera's frame
rate, named ``panoptic-<short name>-<camera>-<first frame>``, for example
``panoptic-haggling1-16-1402``. Any subset of the 16 clips can be scored; a
sequence's numbers are those of its clips that were given.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_mupots import (
    H36M_TO_MUPOTS,
    Joints,
    align,
    body_box,
    for_json,
    mean,
    motion_errors,
    per_frame,
    project,
    raw_detections,
    raw_per_frame,
    scene_people,
    share,
    tracking,
    unpickle_numpy,
)

from kinesia.paths import run_dir
from kinesia.scene.body_model import BodyModel
from kinesia.settings import load_local_env, model_files
from kinesia.video import probe

SEQUENCES = {
    "haggling1": "160422_haggling1",
    "mafia2": "160422_mafia2",
    "ultimatum1": "160422_ultimatum1",
    "pizza1": "160906_pizza1",
}
BLOCKS = {
    "haggling1": (1402, 2942),
    "mafia2": (452, 5402),
    "ultimatum1": (332, 1712),
    "pizza1": (302, 2102),
}
FRAMES = 600  # of a block
# The frames BEV's authors found corrupted (``green_frames``, ROMP's
# ``romp/lib/dataset/cmu_panoptic_eval.py``), as (sequence, camera, frame).
GREEN = {("haggling1", "16", frame) for frame in range(2945, 2955)} | {
    ("haggling1", "30", frame) for frame in [*range(1402, 1413), 1414]
}
# SPIN's 24 joints (0-5 right then left leg from the ankles, 6-11 right then
# left arm from the wrists, 12 neck, 13 head top, 14 pelvis, 15 thorax, 16
# spine, 17 jaw, 18 head) as the 17 of SPIN's Human3.6M regressor, and those
# as BEV's 14: legs, arms, neck, pelvis.
J24_TO_H36M = np.array([14, 3, 4, 5, 2, 1, 0, 16, 12, 17, 18, 9, 10, 11, 8, 7, 6])
H36M_TO_J14 = np.array([6, 5, 4, 1, 2, 3, 16, 15, 14, 11, 12, 13, 8, 0])
J24_TO_J14 = J24_TO_H36M[H36M_TO_J14]
# ROMP's order of the same 17 joints, in which BEV's predictions are released
H36M_TO_J17 = np.array([6, 5, 4, 1, 2, 3, 16, 15, 14, 11, 12, 13, 8, 10, 0, 7, 9])
# Panoptic's own joints (0 neck, 2 body centre, 3-5 left arm, 6-8 left leg,
# 9-11 right arm, 12-14 right leg, in ``joints19`` and ``joints15`` alike)
PANOPTIC_TO_J14 = np.array([14, 13, 12, 6, 7, 8, 11, 10, 9, 3, 4, 5, 0, 2])
PELVIS = 13  # of the 14 joints
# The 14 joints in the layout ``benchmark_mupots.motion_errors`` expects:
# pelvis, neck, right arm, left arm, right leg, left leg, and the pelvis again
# where it reads the root.
MOTION = np.array([13, 12, 8, 7, 6, 9, 10, 11, 2, 1, 0, 3, 4, 5, 13])
MOTION_FPS = 30  # the rate ``motion_errors`` assumes in its units
MISS_MM = 150
MATCH_IOU = 0.05
INSIDE = 5  # a person is kept with more joints than this in the frame
CONFIDENCE = 0.1  # of a Panoptic joint, below which it is not reliable
BEV_PAPER = {"haggling1": 90.7, "mafia2": 103.7, "ultimatum1": 113.1, "pizza1": 125.2}
BEV_PAPER_MEAN = 109.5
TEMPORAL = (
    "MPJVE_rel (mm/frame)",
    "Accel (m/s^2)",
    "Jitter (10 m/s^3)",
    "Jitter of the ground truth (10 m/s^3)",
    "Foot sliding, ankles (mm)",
    "W-MPJPE100 (mm)",
    "WA-MPJPE100 (mm)",
    "RTE (%)",
)
OFFSETS = (-2, -1, 0, 1, 2)


# -- ground truth -----------------------------------------------------------------


def image_name(sequence: str, camera: str, frame: int) -> str:
    """An image's name in BEV's files."""
    return f"{SEQUENCES[sequence]}-00_{camera}_{frame:08d}.jpg"


def load_annotations(folder: Path, sequence: str) -> dict[str, dict]:
    """CRMH's annotations of one sequence, by image name."""
    entries = unpickle_numpy(folder / f"{SEQUENCES[sequence]}.pkl")
    out = {}
    for entry in entries:
        parts = entry["filename"].split("/")
        out[parts[1] + "-" + parts[-1].replace(".png", ".jpg")] = entry
    return out


class Studio:
    """Panoptic's own 3D joints of one sequence, seen from its cameras."""

    def __init__(self, folder: Path, sequence: str):
        name = SEQUENCES[sequence]
        calibration = json.loads(
            (folder / name / f"calibration_{name}.json").read_text()
        )
        self.cameras = {
            c["name"]: (np.array(c["R"]), np.array(c["t"]).reshape(3))
            for c in calibration["cameras"]
        }
        self.focals = {c["name"]: c["K"][0][0] for c in calibration["cameras"]}
        self.archive = next((folder / name).glob("hdPose3d_stage1*.tar"))
        self.spans = {}  # frame -> where its file lies in the archive
        with tarfile.open(self.archive) as tar:
            for member in tar:
                found = re.search(r"body3DScene_(\d+)\.json$", member.name)
                if found:
                    self.spans[int(found.group(1))] = (member.offset_data, member.size)

    def bodies(self, camera: str, frame: int) -> tuple[list[int], np.ndarray]:
        """Person ids and their 14 joints (n, 14, 4) in the camera's frame:
        metres, and Panoptic's confidence."""
        offset, size = self.spans[frame]
        with self.archive.open("rb") as handle:
            handle.seek(offset)
            scene = json.loads(handle.read(size))
        rotation, translation = self.cameras[f"00_{camera}"]
        ids, joints = [], []
        for body in scene["bodies"]:
            raw = body["joints19"] if "joints19" in body else body["joints15"]
            raw = np.array(raw).reshape(-1, 4)[PANOPTIC_TO_J14]
            seen = (raw[:, :3] @ rotation.T + translation) / 100.0  # cm -> m
            ids.append(int(body["id"]))
            joints.append(np.concatenate([seen, raw[:, 3:]], axis=1))
        return ids, np.array(joints).reshape(-1, 14, 4)


def identify(entry: dict, ids: list[int], bodies: np.ndarray) -> list[int]:
    """Which of Panoptic's bodies each person of a CRMH annotation is (its
    index, -1 if none): CRMH stores the same joints centred on the body
    centre, but for a few people, some or all joints of another estimate."""
    centred = entry["kpts3d"][:, J24_TO_J14[:PELVIS], :3]
    theirs = bodies[:, :PELVIS, :3] - bodies[:, [PELVIS], :3]
    gap = np.abs(centred[:, None] - theirs[None]).max(axis=3)  # (people, bodies, 13)
    agreeing = (gap < 1e-3).sum(axis=2)
    out = [-1] * len(centred)
    for flat in np.argsort(-agreeing, axis=None, kind="stable"):
        person, body = divmod(int(flat), len(ids))
        if agreeing[person, body] and out[person] < 0 and body not in out:
            out[person] = body
    return out


def clip_truth(
    annotations: dict[str, dict], studio: Studio, sequence: str, camera: str, start: int
) -> list[dict]:
    """Each frame of a clip: CRMH's annotation and, for each of its people,
    Panoptic's id (-1 if not found) and absolute joints (14, 4)."""
    out = []
    for frame in range(start, start + FRAMES):
        entry = annotations[image_name(sequence, camera, frame)]
        ids, bodies = studio.bodies(camera, frame)
        which = identify(entry, ids, bodies) if ids else [-1] * len(entry["kpts3d"])
        out.append({
            "entry": entry,
            "ids": [ids[b] if b >= 0 else -1 for b in which],
            "absolute": [bodies[b] if b >= 0 else None for b in which],
            "green": (sequence, camera, frame) in GREEN,
        })  # fmt: skip
    return out


# -- the CRMH protocol ------------------------------------------------------------


def crmh_errors(entry: dict, predicted: np.ndarray) -> np.ndarray:
    """``PanopticEvalHandler.handle``: each annotated person's error (mm, mean
    of 17 joints) against the nearest of the ``predicted`` (n, 17, 3)."""
    annotated = entry["kpts3d"]
    visible = annotated[:, J24_TO_H36M, 3]
    truth = annotated[:, J24_TO_H36M, :3] - annotated[:, [14], :3]
    centred = predicted - predicted[:, [0]]
    # the joints visible for every annotated person
    shared = (visible.sum(axis=0) >= len(visible) - 0.1)[None, :, None]
    gap = (shared * truth)[:, None] - (shared * centred)[None]
    nearest = np.linalg.norm(gap.reshape(len(truth), len(centred), -1), axis=2)
    paired = centred[nearest.argmin(axis=1)]
    error = np.linalg.norm(paired - truth, axis=2) * visible
    return 1000.0 * error.mean(axis=1)


# -- the BEV protocol -------------------------------------------------------------


def inside(points: np.ndarray, width: float, height: float) -> np.ndarray:
    """Which 2D points fall in a frame (``determine_visible_person``; the
    confidence it is also given is not read: it lands in ``out=``)."""
    x, y = points[..., 0], points[..., 1]
    return (0 < x) & (x < width) & (0 < y) & (y < height)


def bev_truth(entry: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``load_gts``: the annotated people BEV keeps and leaves out (indices),
    and for those kept, their 2D joints (n, 14, 2) in pixels of the full
    frame and their 3D joints (n, 14, 3), hidden ones at -2."""
    points = entry["kpts2d"][:, J24_TO_J14]
    seen = inside(points, entry["width"], entry["height"]).sum(axis=1) > INSIDE
    kept, left_out = np.flatnonzero(seen), np.flatnonzero(~seen)
    pixels = points[kept, :, :2] * 1920.0 / 832.0
    joints = entry["kpts3d"][kept][:, J24_TO_J14]
    hidden = joints[:, :, 3] < 0.2
    joints = joints[:, :, :3].copy()
    joints[hidden] = -2.0
    joints[:, :PELVIS] += np.array([0.0, 0.06, 0.03])
    return kept, left_out, pixels, joints


def joints_iou(a: np.ndarray, b: np.ndarray) -> float:
    """``get_bbx_overlap``: IoU of the boxes around two sets of 2D joints."""
    (ax0, ay0), (ax1, ay1) = a.min(axis=0), a.max(axis=0)
    (bx0, by0), (bx1, by1) = b.min(axis=0), b.max(axis=0)
    width = max(0.0, min(ax1, bx1) - max(ax0, bx0) + 1)
    height = max(0.0, min(ay1, by1) - max(ay0, by0) + 1)
    both = width * height
    area_a = (ax1 - ax0 + 1) * (ay1 - ay0 + 1)
    area_b = (bx1 - bx0 + 1) * (by1 - by0 + 1)
    return both / float(area_a + area_b - both)


def match_2d_greedy(
    predicted: np.ndarray, truth: np.ndarray, valid: np.ndarray
) -> list[tuple[int, int]]:
    """BEV's ``match_2d_greedy``: ``(prediction, annotated person)`` pairs.

    Pairs are visited from the smallest 2D distance over the person's valid
    joints (the spectral norm of their differences, as in the original). A
    pair whose boxes do not overlap enough counts as a false positive, whether
    or not its two people are still free, and the search stops once matches
    and such pairs are as many as the predictions.
    """
    count, people = len(predicted), len(truth)
    if not count or not people:
        return []
    # ``l2_error`` is ``np.linalg.norm(a - b, 2)`` of a (joints, 2) matrix: its
    # largest singular value, not the root of the sum of squares
    distance = np.array([
        [np.linalg.norm(pred[valid[g]] - truth[g][valid[g]], 2) for g in range(people)]
        for pred in predicted
    ])  # fmt: skip
    free_pred = np.ones(count, dtype=bool)
    free_truth = np.ones(people, dtype=bool)
    rejected, pairs = 0, []
    for flat in np.argsort(distance, axis=None, kind="stable"):
        if not free_truth.any() or len(pairs) + rejected >= count:
            break
        p, g = divmod(int(flat), people)
        if joints_iou(predicted[p], truth[g]) < MATCH_IOU:
            rejected += 1
        elif free_pred[p] and free_truth[g]:
            pairs.append((p, g))
            free_pred[p] = free_truth[g] = False
    return pairs


def bev_errors(entry: dict, pixels: np.ndarray, joints: np.ndarray) -> dict:
    """``evaluation_results`` on one image: ``errors`` (mm), one per annotated
    person kept, 150 for a missed one; ``pairs``, ``(prediction, person of
    the annotation)``; ``missed`` and ``left_out``, people of the annotation.
    ``pixels`` (n, 17, 2) and ``joints`` (n, 17, 3) are the predictions."""
    kept, left_out, truth_2d, truth_3d = bev_truth(entry)
    root = truth_3d[:, [PELVIS]]
    visible = truth_3d[:, :, 0] > -2.0
    valid = truth_2d[:, :, 0] > -2.0
    some = valid.sum(axis=1) != 0
    kept, truth_2d, truth_3d = kept[some], truth_2d[some], (truth_3d - root)[some]
    valid, visible = valid[some], visible[some]
    centred = joints[:, H36M_TO_J14] - joints[:, [0]]
    pairs = match_2d_greedy(pixels[:, H36M_TO_J14], truth_2d, valid)
    errors = [
        1000.0 * (np.linalg.norm(centred[p] - truth_3d[g], axis=1) * visible[g]).mean()
        for p, g in pairs
    ]
    found = {g for _, g in pairs}
    missed = [g for g in range(len(kept)) if g not in found]
    return {
        "errors": errors + [float(MISS_MM)] * len(missed),
        "pairs": [(p, int(kept[g])) for p, g in pairs],
        "missed": [int(kept[g]) for g in missed],
        "left_out": left_out,
    }


# -- one clip ---------------------------------------------------------------------


def no_poses() -> tuple[np.ndarray, np.ndarray]:
    return np.zeros((0, 17, 2)), np.zeros((0, 17, 3))


def stacked(people: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """2D joints (n, 17, 2) and 3D joints (n, 17, 3) of a frame's people."""
    if not people:
        return no_poses()
    return np.array([p["pixels"] for p in people]), np.array(
        [p["joints"] for p in people]
    )


def in_frame(pixels: np.ndarray, entry: dict) -> bool:
    """Whether a predicted person passes the rule that keeps annotated ones."""
    points = pixels[H36M_TO_J14] * 832.0 / 1920.0
    return inside(points, entry["width"], entry["height"]).sum() > INSIDE


def score_clip(
    truth: list[dict], predictions: list[list[dict]], fps: float, refocus: float
) -> dict:
    """Every sample of one clip for one system.

    ``predictions`` holds, for each frame, people as ``{id, joints (17, 3) in
    metres in the camera's frame, pixels (17, 2)}``; ``refocus`` is the
    calibrated focal length over the one the predictions were made with.
    Returns the samples each measure is the mean of, the counts of the
    detection scores, and what the tracking measures need: ``(ground truth,
    per-frame boxes)``.
    """
    lists = ("crmh", "bev", "pa_mpjpe", "root", "refocused", "order")
    out: dict = {key: [] for key in lists}
    counts = dict.fromkeys(("unscored", "matched", "missed", "false"), 0)
    followed: dict[int, list] = {}
    track_truth, track_boxes = {}, []
    for i, frame in enumerate(truth):
        entry, people = frame["entry"], predictions[i]
        pixels, joints = stacked(people)
        if len(people):
            out["crmh"].extend(crmh_errors(entry, joints))
        else:
            counts["unscored"] += len(entry["kpts3d"])
        if frame["green"]:
            people, (pixels, joints) = [], no_poses()
        scored = bev_errors(entry, pixels, joints)
        out["bev"].extend(scored["errors"])
        counts["matched"] += len(scored["pairs"])
        counts["missed"] += len(scored["missed"])

        # false positives: unmatched, in the frame, and nobody BEV leaves out
        taken = {p for p, _ in scored["pairs"]}
        spare = [p for p in range(len(people)) if p not in taken]
        spare = [p for p in spare if in_frame(pixels[p], entry)]
        others = entry["kpts2d"][scored["left_out"]][:, J24_TO_J14, :2] * 1920.0 / 832.0
        excused = match_2d_greedy(
            pixels[spare][:, H36M_TO_J14], others, np.ones(others.shape[:2], dtype=bool)
        )
        counts["false"] += len(spare) - len(excused)

        depths = []
        for p, person in scored["pairs"]:
            absolute = frame["absolute"][person]
            if absolute is None or absolute[PELVIS, 3] <= CONFIDENCE:
                continue
            body, true_body = 1000.0 * joints[p][H36M_TO_J14], 1000.0 * absolute[:, :3]
            out["root"].append(np.linalg.norm(body[PELVIS] - true_body[PELVIS]))
            out["refocused"].append(
                np.linalg.norm(refocus * body[PELVIS] - true_body[PELVIS])
            )
            depths.append((body[PELVIS, 2], true_body[PELVIS, 2]))
            if np.any(absolute[:, 3] <= CONFIDENCE):
                continue
            aligned = align(true_body, body)(body)
            out["pa_mpjpe"].append(np.linalg.norm(aligned - true_body, axis=1).mean())
            followed.setdefault(frame["ids"][person], []).append(
                (i, body[MOTION], true_body[MOTION])
            )
        for a in range(len(depths)):
            for b in range(a + 1, len(depths)):
                gap, true_gap = depths[b][0] - depths[a][0], depths[b][1] - depths[a][1]
                close = abs(gap) < 300 and abs(true_gap) < 300
                out["order"].append(gap * true_gap > 0 or close)

        # tracking: the people BEV keeps, under Panoptic's ids
        ignored = {spare[p] for p, _ in excused}  # on someone BEV leaves out
        shown = [
            person
            for p, person in enumerate(people)
            if p not in ignored and in_frame(person["pixels"], entry)
        ]
        track_boxes.append([
            {"id": p["id"], "box": body_box(p["pixels"][H36M_TO_J14])} for p in shown
        ])  # fmt: skip
        if frame["green"]:
            continue
        kept, _, truth_2d, _ = bev_truth(entry)
        known = [k for k, person in enumerate(kept) if frame["ids"][person] >= 0]
        boxes = [body_box(truth_2d[k]) for k in known]
        boxes = [[*box[:2], *(box[2:] - box[:2])] for box in boxes]
        track_truth[str(i)] = (
            None,
            None,
            boxes,
            [frame["ids"][kept[k]] for k in known],
        )

    tracks = [
        tuple(np.array(column) for column in zip(*run)) for run in followed.values()
    ]
    moving = motion_errors(tracks)
    rate = fps / MOTION_FPS
    moving["Accel (m/s^2)"] = moving["Accel (m/s^2)"] * rate**2
    for key in ("Jitter (10 m/s^3)", "Jitter of the ground truth (10 m/s^3)"):
        moving[key] = moving[key] * rate**3
    out = {key: np.array(values) for key, values in out.items()}
    out |= {key: moving[key] for key in TEMPORAL}
    return out | counts | {"tracking": (track_truth, track_boxes)}


def frame_alignment(truth: list[dict], predictions: list[list[dict]]) -> dict:
    """Mean 2D distance (px) between the annotated people and the predictions
    matched to them as in the BEV protocol, the annotation being taken
    ``offset`` frames after the analysed frame: the smallest must be at 0.
    Over all matched people, and over the tenth of them that move fastest in
    the image."""
    out = {}
    for offset in OFFSETS:
        gaps, speeds = [], []
        for i, people in enumerate(predictions):
            j = i + offset
            if not people or not 1 <= j < len(truth):
                continue
            pixels, joints = stacked(people)
            entry, before = truth[j]["entry"], truth[j - 1]["entry"]
            now = entry["kpts2d"][:, J24_TO_J14, :2] * 1920.0 / 832.0
            previous = before["kpts2d"][:, J24_TO_J14, :2] * 1920.0 / 832.0
            for p, person in bev_errors(entry, pixels, joints)["pairs"]:
                gap = pixels[p][H36M_TO_J14] - now[person]
                gaps.append(np.linalg.norm(gap, axis=1).mean())
                same = len(now) == len(previous)  # the same people, in order
                moved = now[person] - previous[person] if same else np.zeros(2)
                speeds.append(np.linalg.norm(moved, axis=-1).mean())
        gaps, speeds = np.array(gaps), np.array(speeds)
        fast = gaps[speeds >= np.quantile(speeds, 0.9)] if len(gaps) else gaps
        out[f"{offset:+d}"] = {"all people": mean(gaps), "fastest tenth": mean(fast)}
    return out


# -- tables -----------------------------------------------------------------------


def ratio(part: float, whole: float) -> float | None:
    return 100.0 * part / whole if whole else None


def pooled(clips: list[dict], key: str):
    """One measure's samples, or the sum of a count, over some clips."""
    if isinstance(clips[0][key], int):
        return sum(clip[key] for clip in clips)
    return np.concatenate([clip[key] for clip in clips])


def protocol_scores(clips: list[dict]) -> dict:
    """The two published measures over some clips."""
    crmh, bev = pooled(clips, "crmh"), pooled(clips, "bev")
    return {
        "CRMH protocol, MPJPE (mm)": mean(crmh),
        "CRMH protocol, people": len(crmh),
        "CRMH protocol, people in images without a prediction": pooled(
            clips, "unscored"
        ),
        "BEV protocol, MPJPE (mm)": mean(bev),
        "BEV protocol, people": len(bev),
        "BEV protocol, people missed": pooled(clips, "missed"),
    }


def other_scores(clips: list[dict]) -> dict:
    """The measures outside the published protocols over some clips."""
    matched, missed = pooled(clips, "matched"), pooled(clips, "missed")
    false = pooled(clips, "false")
    return {
        "detection precision": ratio(matched, matched + false),
        "detection recall": ratio(matched, matched + missed),
        "detection F1": ratio(2 * matched, 2 * matched + false + missed),
        "PA-MPJPE (mm)": mean(pooled(clips, "pa_mpjpe")),
        "MRPE (mm)": mean(pooled(clips, "root")),
        "MRPE at the calibrated focal (mm)": mean(pooled(clips, "refocused")),
        "PCOD": share(pooled(clips, "order")),
        **{key: mean(pooled(clips, key)) for key in TEMPORAL},
    }


def summarise(clips: dict[tuple, dict]) -> dict:
    """One system's table from its ``score_clip`` of each clip, keyed by
    ``(sequence, camera, first frame)``."""
    sequences = [s for s in SEQUENCES if any(key[0] == s for key in clips)]
    of = {s: [clip for key, clip in clips.items() if key[0] == s] for s in sequences}
    protocols = {s: protocol_scores(of[s]) for s in sequences}
    others = {s: other_scores(of[s]) for s in sequences}
    everyone = np.concatenate([pooled(of[s], "bev") for s in sequences])

    def over_sequences(rows: dict, key: str) -> float | None:
        return mean(rows[s][key] for s in sequences)

    names = {key: "-".join(map(str, key)) for key in clips}
    tracks = tracking({names[key]: clip["tracking"] for key, clip in clips.items()})
    per_clip = tracks.pop("per sequence")
    tracks = {key.replace("sequences", "clips"): value for key, value in tracks.items()}
    tracks["per clip"] = {
        name.removeprefix("TS"): scores for name, scores in per_clip.items()
    }
    return {
        "CRMH protocol": {
            "MPJPE, mean of sequences (mm)": over_sequences(
                protocols, "CRMH protocol, MPJPE (mm)"
            ),
        },
        "BEV protocol": {
            "MPJPE, all people (mm)": mean(everyone),
            "MPJPE, mean of sequences (mm)": over_sequences(
                protocols, "BEV protocol, MPJPE (mm)"
            ),
        },
        "outside the published protocols": {
            key: over_sequences(others, key) for key in others[sequences[0]]
        },
        "per sequence": {s: protocols[s] | others[s] for s in sequences},
        "per clip": {names[key]: other_scores([clip]) for key, clip in clips.items()},
        "tracking": tracks,
    }


def show(value: float | None) -> str:
    if value is None:
        return f"{'-':>9s}"
    return f"{value:9d}" if isinstance(value, int) else f"{value:9.1f}"


def progress(sam3d: dict, kinesia: dict) -> str:
    """One clip's two published measures, for both systems."""
    crmh = " -> ".join(show(mean(c["crmh"])).strip() for c in (sam3d, kinesia))
    bev = " -> ".join(show(mean(c["bev"])).strip() for c in (sam3d, kinesia))
    missed = f"{sam3d['missed']} -> {kinesia['missed']} of {len(sam3d['bev'])}"
    return f"CRMH {crmh}  BEV {bev}  missed {missed}"


def print_table(table: dict, systems: list[str]) -> None:
    """Each measure per sequence and its summary, one line per system."""
    sequences = list(table[systems[0]]["per sequence"])
    print(f"{'':58s}" + "".join(f"{s:>12s}" for s in [*sequences, "summary"]))
    first = table[systems[0]]
    summaries = {
        "CRMH protocol, MPJPE (mm)": ("CRMH protocol", "MPJPE, mean of sequences (mm)"),
        "BEV protocol, MPJPE (mm)": ("BEV protocol", "MPJPE, all people (mm)"),
    }
    for key in first["per sequence"][sequences[0]]:
        for system in systems:
            rows = table[system]["per sequence"]
            if key in summaries:
                part, name = summaries[key]
                summary = table[system][part][name]
            else:
                summary = table[system]["outside the published protocols"].get(key)
            cells = [rows[s][key] for s in sequences] + [summary]
            line = "".join(f"   {show(c)}" for c in cells)
            print(f"{key[:48]:48s} {system:9s}{line}")
    for key in ("IDs", "MOTA", "IDF1", "HOTA, combined over clips"):
        for system in systems:
            value = table[system]["tracking"][key]
            print(f"{'tracking, ' + key:48s} {system:9s}   {show(value)}")


# -- BEV's released predictions ---------------------------------------------------


def load_bev(path: Path) -> dict:
    """BEV's ``predictions.npz``: image name -> [2D joints, 3D joints]."""
    with zipfile.ZipFile(path) as archive:
        content = io.BytesIO(archive.read("results.npy"))
    version = np.lib.format.read_magic(content)
    if version == (1, 0):
        np.lib.format.read_array_header_1_0(content)
    else:
        np.lib.format.read_array_header_2_0(content)
    with tempfile.TemporaryDirectory() as folder:  # the pickle after the header
        payload = Path(folder) / "results.pkl"
        payload.write_bytes(content.read())
        results = unpickle_numpy(payload)
    return results[()] if isinstance(results, np.ndarray) else results


def check_bev(annotations: dict[str, dict[str, dict]], path: Path) -> tuple[dict, bool]:
    """Score BEV's released predictions with both protocols, and say whether
    the BEV protocol gives the numbers of BEV's paper within 0.5 mm."""
    results = load_bev(path)
    to_h36m = np.argsort(H36M_TO_J17)
    table: dict = {"per sequence": {}}
    everyone = []
    for sequence, entries in annotations.items():
        crmh, bev, unscored = [], [], 0
        for name, entry in entries.items():
            if name in results:
                pixels, joints = (np.asarray(a)[:, to_h36m] for a in results[name])
                crmh.extend(crmh_errors(entry, joints))
            else:
                pixels, joints = no_poses()
                unscored += len(entry["kpts3d"])
            bev.extend(bev_errors(entry, pixels, joints)["errors"])
        everyone.extend(bev)
        table["per sequence"][sequence] = {
            "BEV protocol, MPJPE (mm)": mean(bev),
            "BEV protocol, people": len(bev),
            "BEV protocol, published (mm)": BEV_PAPER[sequence],
            "CRMH protocol, MPJPE (mm)": mean(crmh),
            "CRMH protocol, people": len(crmh),
            "CRMH protocol, people in images without a prediction": unscored,
        }
    rows = table["per sequence"].values()
    table["BEV protocol, all people (mm)"] = mean(everyone)
    table["BEV protocol, published (mm)"] = BEV_PAPER_MEAN
    table["BEV protocol, mean of sequences (mm)"] = mean(
        row["BEV protocol, MPJPE (mm)"] for row in rows
    )
    table["CRMH protocol, mean of sequences (mm)"] = mean(
        row["CRMH protocol, MPJPE (mm)"] for row in rows
    )
    gaps = [
        abs(row["BEV protocol, MPJPE (mm)"] - row["BEV protocol, published (mm)"])
        for row in rows
    ]
    if len(annotations) == len(SEQUENCES):
        gaps.append(abs(table["BEV protocol, all people (mm)"] - BEV_PAPER_MEAN))
    return table, max(gaps) <= 0.5


# -- driver -----------------------------------------------------------------------


def scene_focal(folder: Path) -> float:
    """The focal length (px of the analysed video) of a run's built scene."""
    return float(
        json.loads((folder / "scene" / "scene.json").read_text())["camera"]["focal"]
    )


def clip_of(run: str) -> tuple[str, str, int]:
    """``(sequence, camera, first frame)`` from an analysis id."""
    found = re.match(r"panoptic-([a-z0-9]+)-(\d+)-(\d+)(?:-|$)", run)
    if not found or found.group(1) not in SEQUENCES:
        raise SystemExit(f"{run}: not named panoptic-<sequence>-<camera>-<first frame>")
    sequence, camera, start = found.group(1), found.group(2), int(found.group(3))
    if camera not in ("16", "30") or start not in BLOCKS[sequence]:
        raise SystemExit(f"{run}: not a block of the test set")
    return sequence, camera, start


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "annotations", type=Path, help="CRMH's panoptic_annot folder (<sequence>.pkl)"
    )
    parser.add_argument(
        "raw", type=Path, help="folder of Panoptic's calibrations and hdPose3d_stage1"
    )
    parser.add_argument(
        "mapping",
        type=Path,
        help="MHR's tools/mhr_smpl_conversion/assets/mhr2smpl_mapping.npz",
    )
    parser.add_argument("regressor", type=Path, help="SPIN's data/J_regressor_h36m.npy")
    parser.add_argument("runs", nargs="*", help="analysis ids, one per clip")
    parser.add_argument(
        "--check-bev",
        type=Path,
        metavar="NPZ",
        help="BEV's released cmu_panoptic_predictions.npz: score it first, and "
        "stop if the BEV protocol does not give the paper's numbers",
    )
    parser.add_argument("--json", type=Path, help="where to write every number")
    parser.add_argument(
        "--cache",
        type=Path,
        help="folder keeping SAM 3D Body's own estimates between runs of this script",
    )
    args = parser.parse_args()
    if not args.runs and not args.check_bev:
        parser.error("nothing to score: give run ids or --check-bev")

    table: dict = {}
    annotations: dict[str, dict[str, dict]] = {}
    if args.check_bev:
        annotations = {s: load_annotations(args.annotations, s) for s in SEQUENCES}
        table["BEV's released predictions"], same = check_bev(
            annotations, args.check_bev
        )
        print(json.dumps(for_json(table), indent=1))
        if not same:
            print("the BEV protocol does not reproduce BEV's paper", file=sys.stderr)
            return 1

    systems = ["sam3d", "kinesia"]
    clips: dict[str, dict] = {name: {} for name in systems}
    studios: dict[str, Studio] = {}
    alignment = {}
    if args.runs:
        load_local_env()
        model = BodyModel(model_files()["SAM3D_BODY_DIR"])
        joints = Joints(model, args.mapping, args.regressor)
    from_mupots = np.argsort(H36M_TO_MUPOTS)
    for run in args.runs:
        key = sequence, camera, start = clip_of(run)
        folder = run_dir(run)
        meta = json.loads((folder / "run.json").read_text())
        source = probe(folder / meta["source"])
        video = meta["video"]
        if video["frames"] != FRAMES or abs(source.fps - video["fps"]) > 0.01:
            raise SystemExit(f"{run}: not {FRAMES} frames at the camera's frame rate")
        scale = source.width / video["width"]
        if sequence not in annotations:
            annotations[sequence] = load_annotations(args.annotations, sequence)
        if sequence not in studios:
            studios[sequence] = Studio(args.raw, sequence)
        truth = clip_truth(
            annotations[sequence], studios[sequence], sequence, camera, start
        )

        ours = per_frame(scene_people(folder, joints), 1, FRAMES, scale, "analysed")
        for frame in ours:
            for person in frame:
                person["pixels"] = person["uv"][from_mupots]
        cached = args.cache / f"{run}.npz" if args.cache else None
        if cached and cached.is_file():
            with np.load(cached) as data:
                raw = {name: data[name] for name in data.files}
        else:
            raw = raw_detections(folder, model, joints)
            if cached:
                cached.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cached, **raw)
        camera_matrix = np.array(
            json.loads((folder / "raw" / "camera.json").read_text())["K"]
        )
        theirs = raw_per_frame(raw, camera_matrix, 1, FRAMES, scale)
        focal, centre = camera_matrix[0, 0], camera_matrix[:2, 2]
        for frame in theirs:
            for person in frame:
                person["pixels"] = project(person["joints"], focal, centre) * scale

        name = "-".join(map(str, key))
        alignment[name] = frame_alignment(truth, theirs)
        calibrated = studios[sequence].focals[f"00_{camera}"]
        used = {"sam3d": focal * scale, "kinesia": scene_focal(folder) * scale}
        for system, predictions in (("sam3d", theirs), ("kinesia", ours)):
            clips[system][key] = score_clip(
                truth, predictions, video["fps"], calibrated / used[system]
            )
        r, k = clips["sam3d"][key], clips["kinesia"][key]
        print(f"{name:20s} {progress(r, k)}  px at frame offsets: " + "  ".join(
            f"{offset} {show(values['fastest tenth']).strip()}"
            for offset, values in alignment[name].items()
        ))  # fmt: skip

    if args.runs:
        for system in systems:
            table[system] = summarise(clips[system])
        table["frame alignment (px)"] = alignment
        print_table(table, systems)
    if args.json:
        args.json.write_text(json.dumps(for_json(table), indent=1, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
