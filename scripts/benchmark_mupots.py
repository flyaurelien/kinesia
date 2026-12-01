"""Score Kinesia on MuPoTS-3D with the measures the literature publishes on it.

MuPoTS-3D (Mehta et al., 3DV 2018) films 2 or 3 people at a time with one
fixed camera, 5 sequences indoors (30 fps) and 15 outdoors (60 fps), with
true 3D joints from markerless multi-view capture. Every measure below is
ported from a published evaluation, computed per sequence and then averaged
over the 20 sequences.

Pose, the official protocol (``mpii_mupots_multiperson_eval.m`` and its
helpers ``mpii_multiperson_get_identity_matching``,
``mpii_map_to_gt_bone_lengths``, ``mpii_compute_3d_pck`` and
``mpii_evaluate_multiperson_errors_visibility_mask``): each frame's
predictions are matched to the annotated people by their 2D joints (40 px);
a matched pose is centred on its pelvis, its bones are scaled to the true
lengths of the universal skeleton, and a joint is correct within 15 cm
(3DPCK_rel, 14 joints). "All" counts every annotated person, a missed one
scoring zero; "Matched" only the people found. AUC_rel averages 3DPCK over
0, 5, ..., 150 mm. Both are split on the joints the dataset labels occluded
or visible.

Absolute placement: 3DPCK_abs is the same script with ``is_relative=0``
(Moon et al., ICCV 2019). PCK_root and PCOD follow SMAP's ``mupots_smap.m``
and ``cal_ordinal.m`` (Zhen et al., ECCV 2020), on matched people: the
pelvis within 15 cm, and for each pair of people in a frame, their order in
depth right or both depth gaps under 30 cm. Both are averaged over the
sequences, as SMAP's table says; SMAP's script averages PCOD so but pools
the roots of all sequences, and by default also counts the missed people.
PCK_root is also given at the 25 cm of Moon et al.'s AP_25^root, as a plain
share of matched roots. MRPE is the mean pelvis position error (Moon et al.,
eq. 5). N-MRPE is MRPE once each sequence's predictions are rescaled by the
one factor that best fits all their joints to the truth, which leaves out
the scale a single image cannot give (Veges and Lorincz, ICONIP 2020,
``training/callbacks.py``). Detection recall is the share of annotated people that are matched.

MPJPE and PA-MPJPE (mm, 14 joints, metric skeleton ``annot3``, matched
people), as Veges and Lorincz (2020) print them on MuPoTS-3D; the Procrustes
alignment is the similarity transform of WHAM's evaluation.

Temporal measures, all at 30 fps: the 15 sequences filmed at 60 fps are
subsampled by 2, which are the frames Kinesia analyses. MPJVE_rel and
MPJVE_abs (mm per frame) are POTR-3D's (Park et al., ICCV 2023; the paper
gives the formula and no code, so the difference of successive frames is
VideoPose3D's ``mean_velocity_error``), also given on the native frames.
Accel (m/s^2), Jitter (10 m/s^3) and Foot sliding (mm) are WHAM's
``lib/eval/eval_utils.py`` and GVHMR's ``hmr4d/utils/eval/eval_utils.py``
(``compute_error_accel``, ``compute_jitter``, ``compute_foot_sliding``):
second differences of pelvis-centred joints against the truth, third
differences of the predicted absolute joints, and how far a predicted foot
moves between frames where the true one moves less than 1 cm. The 14 scored
joints stand for the 24 SMPL joints of the reference, the pelvis for the
middle of the hips, and Accel keeps every sample, as GVHMR (WHAM drops the
first and the last). MuPoTS-3D annotates no foot vertices, so foot sliding
is taken on the two ankles. The jitter of the ground truth itself is given
as a reference. A difference never spans a frame where the person is missed,
which is the rule of ``compute_error_accel``'s visibility mask; the callers
in WHAM and GVHMR drop such frames first and difference across the gap.

World-frame trajectory, as WHAM and GVHMR (``first_align_joints``,
``global_align_joints``, ``compute_rte``): the camera is fixed, so the camera
frame of ``annot3`` is a world frame. W-MPJPE100 and WA-MPJPE100 (mm) cut
each annotated person's matched frames into 100-frame chunks at 30 fps and
align each chunk with a similarity transform fitted on its first two frames,
or on all of it; RTE (%) aligns the whole pelvis trajectory rigidly and
divides the error by the length of the true path. As in the reference code,
frames without a prediction are dropped before chunking and the last chunk
may be shorter. The reference scores 24 SMPL joints, which MuPoTS-3D does
not annotate: the 14 scored joints are used.

Tracking, the protocol of T3DP (NeurIPS 2021) and PHALP (CVPR 2022), whose
ground-truth boxes are used as released (``_DATA/mupots_gt.pickle``):
py-motmetrics with IoU matching (``max_iou=0.99``) for ID switches, MOTA and
IDF1 over all sequences, and TrackEval's HOTA, both combined over sequences
(``HOTA.combine_sequences``) and averaged per sequence. Every system's
boxes are drawn as the ground truth's: around its 17 projected joints, 10%
wider on each side. Not everyone in the picture is annotated, so the same
measures are also given with the tracks of unannotated people left out, as
TRACE (CVPR 2023) does.

Joints come from the body mesh, as for the published SMPL-based methods: the
MHR mesh is carried onto the SMPL topology by Meta's barycentric map
(``mhr2smpl_mapping.npz``, from facebookresearch/MHR), then the Human3.6M
regressor (``J_regressor_h36m.npy``, from SPIN) gives the 17 joints.

Two rows are scored on the same detections:

  sam3d     SAM 3D Body on each analysed frame (``raw/bodies.npz``), with
            SAM 3.1's masklets as tracks: Kinesia without its video stage
  kinesia   the people of the built scene: identities, temporal model,
            floor and contact physics

Kinesia analyses at most 30 frames per second. With ``--frames all`` the
frames in between are linear interpolations of their two neighbours for
Kinesia and missing for SAM 3D Body; ``--frames analysed`` scores only the
analysed frames.

Usage:
  uv run --no-sync --with scipy --with motmetrics \\
    --with "trackeval @ git+https://github.com/JonathonLuiten/TrackEval.git" \\
    python scripts/benchmark_mupots.py <MultiPersonTestSet> <mupots_gt.pickle> \\
    <mhr2smpl_mapping.npz> <J_regressor_h36m.npy> <run id>... [--json out.json]

Each run must be an analysis of one sequence's frames as a video named
``mupots-ts<N>.mp4``, made at the sequence's frame rate, with its scene built.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kinesia.paths import run_dir
from kinesia.scene import motion, quat
from kinesia.scene.body_model import BodyModel
from kinesia.settings import load_local_env, model_files
from kinesia.video import probe

# Joints of SPIN's Human3.6M regressor (0 pelvis, 1-3 left leg, 4-6 right leg,
# 7 spine, 8 thorax, 9 nose, 10 head top, 11-13 left arm, 14-16 right arm; see
# SPIN's H36M_TO_J17) in MuPoTS's "relevant" order: head top, neck, R shoulder,
# elbow, wrist, L shoulder, elbow, wrist, R hip, knee, ankle, L hip, knee,
# ankle, pelvis, spine, head.
H36M_TO_MUPOTS = [10, 8, 14, 15, 16, 11, 12, 13, 4, 5, 6, 1, 2, 3, 0, 7, 9]
# mpii_get_joints("relevant"): each joint's parent; the safe order, pelvis first
PARENTS = np.array([2, 16, 2, 3, 4, 2, 6, 7, 15, 9, 10, 15, 12, 13, 15, 15, 2]) - 1
TRAVERSAL = np.array([16, 2, 1, 17, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]) - 1
MATCHING = np.arange(1, 14)  # neck to ankles
PELVIS = 14
SCORED = 14  # head top to ankles
ANKLES = [10, 13]
MATCH_PX = 40
PCK_MM = 150
AUC_MM = np.arange(0, 151, 5)
FPS = 30  # the rate of every temporal measure
CHUNK = 100  # frames of a W-MPJPE100 chunk
# MHR70 keypoints standing in for the matching joints on raw detections
# (neck = mid-shoulders): shoulders, elbows, wrists, hips, knees, ankles.
MHR_MATCHING = {
    2: 6, 3: 8, 4: 41, 5: 5, 6: 7, 7: 62,
    8: 10, 9: 12, 10: 14, 11: 9, 12: 11, 13: 13,
}  # fmt: skip
TEMPORAL = (
    "MPJVE_rel (mm/frame)",
    "MPJVE_abs (mm/frame)",
    "MPJVE_rel, native frames (mm/frame)",
    "MPJVE_abs, native frames (mm/frame)",
    "Accel (m/s^2)",
    "Jitter (10 m/s^3)",
    "Jitter of the ground truth (10 m/s^3)",
    "Foot sliding, ankles (mm)",
    "W-MPJPE100 (mm)",
    "WA-MPJPE100 (mm)",
    "RTE (%)",
)


def unpickle_numpy(path: Path):
    """Load a pickle that may only rebuild numpy arrays and scalars."""
    allowed = {"scalar", "_reconstruct", "dtype", "ndarray"}

    class Restricted(pickle.Unpickler):
        def find_class(self, module, name):
            if module.split(".")[0] == "numpy" and name in allowed:
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"refusing {module}.{name}")

    with path.open("rb") as handle:
        return Restricted(handle).load()


class Joints:
    """Human3.6M joints of MHR meshes, through the SMPL topology."""

    def __init__(self, model: BodyModel, mapping: Path, regressor: Path):
        with np.load(mapping) as m:
            triangles = model.faces[m["triangle_ids"]]
            bary = m["baryc_coords"]
        h36m = np.load(regressor)  # (17, 6890)
        weights = np.zeros((17, model.faces.max() + 1))
        for corner in range(3):
            np.add.at(weights.T, triangles[:, corner], (h36m * bary[:, corner]).T)
        self.columns = np.flatnonzero(np.abs(weights).sum(axis=0) > 0)
        self.weights = weights[:, self.columns]
        self.model = model

    def from_vertices(self, vertices: np.ndarray) -> np.ndarray:
        return np.einsum(
            "jv,...vc->...jc", self.weights, vertices[..., self.columns, :]
        )

    def from_states(self, states: np.ndarray, rest: np.ndarray) -> np.ndarray:
        """(N, 17, 3) joints of world joint states (N, 127, 8) skinning ``rest``."""
        joints, weights = self.model.skinning
        transforms = quat.compose(states, self.model.inverse_bind)
        cols = self.columns
        verts = np.zeros((len(states), len(cols), 3))
        for slot in range(4):
            moved = quat.apply(transforms[:, joints[cols, slot]], rest[cols][None])
            verts += weights[cols, slot][None, :, None] * moved
        return np.einsum("jv,nvc->njc", self.weights, verts)


# -- predictions ------------------------------------------------------------------


def project(joints: np.ndarray, focal, centre: np.ndarray) -> np.ndarray:
    """Pixels of camera-frame points (..., 3) seen by a pinhole camera."""
    return focal * joints[..., :2] / joints[..., 2:] + centre


def body_box(points: np.ndarray) -> np.ndarray:
    """``[x0, y0, x1, y1]`` around a body's 2D joints, 10% wider on each side:
    how MuPoTS-3D's tracking boxes are drawn around its joints, hidden ones
    included."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    pad = 0.1 * (hi - lo)
    return np.concatenate([lo - pad, hi + pad])


def scene_people(folder: Path, joints: Joints) -> list[dict]:
    """Each scene person's frames, camera-frame joints (m), 2D joints, and the
    boxes Kinesia shows them in (its video overlay: who is where, frame by
    frame, including frames whose 3D body comes from the frames around)."""
    scene = json.loads((folder / "scene" / "scene.json").read_text())
    raw = (folder / "scene" / scene["people_file"]).read_bytes()
    enc = scene["encoding"]
    x, y, z, w = scene["camera"]["rotation"]
    camera_to_world = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip
    position = np.asarray(scene["camera"]["position"], dtype=np.float64)
    focal = float(scene["camera"]["focal"])
    centre = np.array([scene["width"], scene["height"]]) / 2.0
    overlay = json.loads((folder / "scene" / "overlay.json").read_text())["frames"]
    shown: list[dict[int, np.ndarray]] = [{} for _ in scene["people"]]
    for frame, entries in enumerate(overlay):
        for entry in entries:
            shown[entry[0]][frame] = np.asarray(entry[1:5], dtype=np.float64)
    people = []
    for person in scene["people"]:

        def section(name, layout=person["layout"]):
            d = layout[name]
            count = int(np.prod(d["shape"]))
            flat = np.frombuffer(raw, dtype=d["type"], count=count, offset=d["offset"])
            return flat.reshape(d["shape"])

        states = motion._world_joints(
            joints.model,
            section("pelvis").astype(np.float64),
            section("local_t").astype(np.float64) * enc["local_t_unit"],
            section("local_q").astype(np.float64) / enc["quat_scale"],
            section("joint_scales").astype(np.float64),
        )
        world = joints.from_states(states, section("rest_vertices").astype(np.float64))
        camera = (world - position) @ camera_to_world  # world -> camera axes
        people.append({
            "frames": section("frames").astype(int),
            "joints": camera,
            "uv": project(camera, focal, centre)[:, H36M_TO_MUPOTS],
            "boxes": shown[len(people)],
        })  # fmt: skip
    return people


def raw_detections(folder: Path, model: BodyModel, joints: Joints) -> dict:
    """SAM 3D Body's own estimate of every detection, in camera axes."""
    with np.load(folder / "raw" / "bodies.npz") as data:
        rows = {key: data[key] for key in data.files}
    out = np.empty((len(rows["frame"]), 17, 3))
    for i in range(len(out)):
        verts = model.reference_vertices(
            rows["model_params"][i], rows["shape"][i], correctives=True
        )
        verts = verts / 100.0 * np.array([1.0, -1.0, -1.0])  # MHR axes -> camera
        out[i] = joints.from_vertices(verts) + rows["cam_t"][i]
    uv = np.zeros((len(out), 17, 2))
    kp2d = rows["kp2d"].astype(np.float64)
    for joint, keypoint in MHR_MATCHING.items():
        uv[:, joint] = kp2d[:, keypoint]
    uv[:, 1] = kp2d[:, [5, 6]].mean(axis=1)
    box = rows["box"].astype(np.float64)
    return {
        "frame": rows["frame"],
        "track": rows["track"],
        "box": box,
        "joints": out,
        "uv": uv,
    }


def per_frame(
    people: list[dict], step: int, frames: int, scale: float, mode: str
) -> list[list[dict]]:
    """Poses at every source frame: ``[{id, joints, uv, body_box}]``.

    ``step`` source frames per analysed frame; with ``mode == "all"``, the
    source frames in between are interpolated from the analysed neighbours.
    """
    out: list[list[dict]] = [[] for _ in range(frames)]

    def add(frame, pid, joints, uv):
        uv = uv * scale
        box = body_box(uv)
        out[frame].append({"id": pid, "joints": joints, "uv": uv, "body_box": box})

    for pid, person in enumerate(people):
        index = {f: i for i, f in enumerate(person["frames"])}
        for f, i in index.items():
            source = f * step
            if source < frames:
                add(source, pid, person["joints"][i], person["uv"][i])
            if mode != "all" or f + 1 not in index:
                continue
            j = index[f + 1]
            for k in range(1, min(step, frames - source)):
                a = k / step
                joints = (1 - a) * person["joints"][i] + a * person["joints"][j]
                uv = (1 - a) * person["uv"][i] + a * person["uv"][j]
                add(source + k, pid, joints, uv)
    return out


def boxes_per_frame(
    people: list[dict], step: int, frames: int, scale: float, mode: str
) -> list[list[dict]]:
    """Kinesia's boxes at every source frame: ``[{id, box}]``, interpolated
    between analysed frames like the poses."""
    out: list[list[dict]] = [[] for _ in range(frames)]
    for pid, person in enumerate(people):
        for f, box in person["boxes"].items():
            source = f * step
            if source < frames:
                out[source].append({"id": pid, "box": box * scale})
            if mode != "all" or step == 1 or f + 1 not in person["boxes"]:
                continue
            for k in range(1, min(step, frames - source)):
                a = k / step
                between = (1 - a) * box + a * person["boxes"][f + 1]
                out[source + k].append({"id": pid, "box": between * scale})
    return out


def raw_per_frame(
    raw: dict, camera: np.ndarray, step: int, frames: int, scale: float
) -> list[list[dict]]:
    """SAM 3D Body's detections at their source frames; ``camera`` is the
    intrinsic matrix it was given, which draws the box around its joints."""
    out: list[list[dict]] = [[] for _ in range(frames)]
    seen = project(raw["joints"], camera[0, 0], camera[:2, 2]) * scale
    for i, f in enumerate(raw["frame"]):
        if f * step < frames:
            out[f * step].append({
                "id": int(raw["track"][i]),
                "joints": raw["joints"][i],
                "uv": raw["uv"][i] * scale,
                "box": raw["box"][i] * scale,
                "body_box": body_box(seen[i]),
            })  # fmt: skip
    return out


def with_boxes(predictions: list[list[dict]], key: str) -> list[list[dict]]:
    return [[{**p, "box": p[key]} for p in frame] for frame in predictions]


# -- 3D pose: the official protocol ----------------------------------------------


def identity_matching(
    gt_2d: list[np.ndarray], pred_2d: list[np.ndarray], pred_visible: list[np.ndarray]
) -> list[int]:
    """``mpii_multiperson_get_identity_matching``: greedy, in annotation order."""
    taken = np.zeros(len(pred_2d), dtype=bool)
    matching = []
    for gt in gt_2d:
        scores = np.zeros(len(pred_2d))
        for j, pred in enumerate(pred_2d):
            if taken[j]:
                continue
            close = np.all(np.abs(gt - pred) < MATCH_PX, axis=0)
            scores[j] = np.sum(close & pred_visible[j])
        best = int(np.argmax(scores)) if len(scores) else -1
        if best >= 0 and scores[best] > 0:
            matching.append(best)
            taken[best] = True
        else:
            matching.append(-1)
    return matching


def to_gt_bone_lengths(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """``mpii_map_to_gt_bone_lengths`` (joints as rows)."""
    out = pred.copy()
    for idx in TRAVERSAL:
        parent = PARENTS[idx]
        bone = pred[idx] - pred[parent]
        length = np.linalg.norm(gt[idx] - gt[parent])
        out[idx] = out[parent] + bone * length / np.linalg.norm(bone).clip(1e-9)
    return out


def align(target: np.ndarray, source: np.ndarray, scale: bool = True):
    """The similarity transform that best moves the points ``source`` (..., 3)
    onto ``target``, or the best rigid one without ``scale`` (Umeyama, as
    WHAM's ``align_pcl``), as a function of points."""
    mt, ms = target.reshape(-1, 3).mean(axis=0), source.reshape(-1, 3).mean(axis=0)
    a, b = (target - mt).reshape(-1, 3), (source - ms).reshape(-1, 3)
    u, d, vt = np.linalg.svd(a.T @ b)
    mirrored = np.linalg.det(u) * np.linalg.det(vt) < 0
    flip = np.array([1.0, 1.0, -1.0 if mirrored else 1.0])
    rotation = (u * flip) @ vt
    s = (d * flip).sum() / (b**2).sum() if scale else 1.0
    return lambda points: s * (points - ms) @ rotation.T + mt


def field(annotation, name: str) -> np.ndarray:
    """One field of a person's annotation in a frame."""
    return np.asarray(annotation[name][0, 0])


def pose_errors(
    annotations: np.ndarray,
    occlusion: np.ndarray,
    predictions: list[list[dict]],
    step: int = 1,
) -> dict:
    """Every measure of one sequence, people matched as the official script does.

    Per annotated person ("all" protocol): ``errors`` (n, 17), the official
    relative errors (pelvis-centred, true bone lengths, universal skeleton);
    ``absolute`` (n, 17), the same with ``is_relative=0``: the bones are laid
    from the predicted pelvis, in camera coordinates; ``matched``; ``hidden``,
    the dataset's per-joint occlusion labels.
    Per matched person: ``mpjpe`` and ``pa_mpjpe`` (mm, 14 joints, ``annot3``,
    pelvis-centred, no rescaling) and ``root``, the distance between the
    predicted and the true pelvis (mm). Per pair of matched people in a
    frame: ``order``, whether SMAP's ``cal_ordinal`` accepts their order in
    depth. And the temporal and world-frame measures of ``motion_errors``,
    ``step`` frames here being 1/30 s.
    """
    per_person = ("errors", "absolute", "matched", "hidden")
    per_match = ("mpjpe", "pa_mpjpe", "root", "order")
    out: dict[str, list] = {key: [] for key in per_person + per_match}
    runs: dict[int, list] = {}
    annotated = undetected = 0
    for i, row in enumerate(annotations):
        annotated_here = [field(person, "isValidFrame").item() for person in row]
        valid = [k for k, there in enumerate(annotated_here) if there]
        annotated += len(valid)
        if not valid:
            continue
        preds = predictions[i] if i < len(predictions) else []
        gt_2d = [field(row[k], "annot2")[:, MATCHING] for k in valid]
        pred_2d = [p["uv"][MATCHING].T for p in preds]
        visible = [~((p[0] == 0) & (p[1] == 0)) for p in pred_2d]
        matching = identity_matching(gt_2d, pred_2d, visible)
        depths = []
        for k, m in zip(valid, matching):
            placed = field(row[k], "univ_annot3").T  # (17, 3) mm, camera frame
            universal = placed - placed[PELVIS]
            metric = field(row[k], "annot3").T  # (17, 3) mm, camera frame
            out["hidden"].append(np.asarray(occlusion[i, k]).reshape(17).astype(bool))
            if m < 0:
                undetected += 1
                out["errors"].append(np.full(17, 1e5))
                out["absolute"].append(np.full(17, 1e5))
                out["matched"].append(False)
                continue
            pred = 1000.0 * preds[m]["joints"][H36M_TO_MUPOTS]
            root = pred[PELVIS]
            scaled = to_gt_bone_lengths(pred - root, universal)
            out["errors"].append(np.linalg.norm(scaled - universal, axis=1))
            out["absolute"].append(np.linalg.norm(root + scaled - placed, axis=1))
            out["matched"].append(True)
            body, truth = (pred - root)[:SCORED], (metric - metric[PELVIS])[:SCORED]
            aligned = align(truth, body)(body)
            out["mpjpe"].append(np.linalg.norm(body - truth, axis=1).mean())
            out["pa_mpjpe"].append(np.linalg.norm(aligned - truth, axis=1).mean())
            out["root"].append(np.linalg.norm(root - metric[PELVIS]))
            depths.append((root[2], placed[PELVIS, 2]))
            runs.setdefault(k, []).append((i, pred, metric))
        for a in range(len(depths)):
            for b in range(a + 1, len(depths)):
                gap, true_gap = depths[b][0] - depths[a][0], depths[b][1] - depths[a][1]
                close = abs(gap) < 300 and abs(true_gap) < 300
                out["order"].append(gap * true_gap > 0 or close)
    result = {k: np.array(v) for k, v in out.items()}
    for key in ("errors", "absolute", "hidden"):
        result[key] = result[key].reshape(-1, 17)
    result["matched"] = result["matched"].astype(bool)
    result["annotated"], result["undetected"] = annotated, undetected
    result["scaled_root"] = scale_free_roots(runs)
    tracks = [tuple(np.array(column) for column in zip(*run)) for run in runs.values()]
    return result | motion_errors(tracks, step)


def scale_free_roots(runs: dict[int, list]) -> np.ndarray:
    """Pelvis errors (mm) once the sequence's predictions are rescaled by one
    factor, the least-squares fit of all their joints to the truth: N-MRPE,
    as ``optimal_scaling`` and ``mrpe`` in Veges and Lorincz's
    ``training/callbacks.py`` compute it."""
    poses = [(pred, truth) for run in runs.values() for _, pred, truth in run]
    if not poses:
        return np.zeros(0)
    pred, truth = (np.stack(side) for side in zip(*poses))
    scale = np.sum(pred * truth) / np.sum(pred * pred)
    return np.linalg.norm(scale * pred[:, PELVIS] - truth[:, PELVIS], axis=1)


def differences(frames: np.ndarray, values: np.ndarray, order: int) -> np.ndarray:
    """Finite differences of ``values`` of the given order, over the runs of
    ``order + 1`` successive ``frames`` only."""
    stop = max(len(frames) - order, 0)
    start = np.flatnonzero(frames[order:] - frames[:stop] == order)
    signs = [(-1) ** (order - j) * math.comb(order, j) for j in range(order + 1)]
    return sum(c * values[start + j] for j, c in enumerate(signs))


def per_frame_mean(vectors: np.ndarray) -> np.ndarray:
    """Mean over joints of the length of (n, joints, 3) vectors."""
    return np.linalg.norm(vectors, axis=2).mean(axis=1)


def motion_errors(tracks: list[tuple], step: int = 1) -> dict:
    """Temporal and world-frame measures of one sequence (see ``TEMPORAL``).

    ``tracks`` holds, for each annotated person, the frames where a prediction
    was matched to them, and there the predicted and the true joints
    (n, 17, 3), absolute, in mm. Measures are taken on every ``step``-th
    frame, 1/30 s apart, except the two on native frames. One sample per
    frame or run of frames, as the reference functions return them.
    """
    out: dict[str, list] = {key: [] for key in TEMPORAL}
    jerk = FPS**3 / 1e4  # mm per frame^3 in 10 m/s^3

    def add(key, frames, joints, order, unit=1.0):
        out[key].extend(per_frame_mean(differences(frames, joints, order)) * unit)

    for native, pred, truth in tracks:
        gap = pred[:, :SCORED] - truth[:, :SCORED]
        centred = gap - (pred[:, [PELVIS]] - truth[:, [PELVIS]])  # each on its pelvis
        add("MPJVE_rel, native frames (mm/frame)", native, centred, 1)
        add("MPJVE_abs, native frames (mm/frame)", native, gap, 1)
        kept = native % step == 0
        frames, pred, truth = native[kept] // step, pred[kept], truth[kept]
        gap, centred = gap[kept], centred[kept]
        body, true_body = pred[:, :SCORED], truth[:, :SCORED]
        add("MPJVE_rel (mm/frame)", frames, centred, 1)
        add("MPJVE_abs (mm/frame)", frames, gap, 1)
        add("Accel (m/s^2)", frames, centred, 2, FPS**2 / 1000)
        add("Jitter (10 m/s^3)", frames, body, 3, jerk)
        add("Jitter of the ground truth (10 m/s^3)", frames, true_body, 3, jerk)
        moved = np.linalg.norm(differences(frames, pred[:, ANKLES], 1), axis=2)
        still = np.linalg.norm(differences(frames, truth[:, ANKLES], 1), axis=2) < 10.0
        out["Foot sliding, ankles (mm)"].extend(moved[still])
        for start in range(0, len(frames), CHUNK):
            a, b = body[start : start + CHUNK], true_body[start : start + CHUNK]
            out["W-MPJPE100 (mm)"].extend(per_frame_mean(align(b[:2], a[:2])(a) - b))
            out["WA-MPJPE100 (mm)"].extend(per_frame_mean(align(b, a)(a) - b))
        root, true_root = pred[:, PELVIS], truth[:, PELVIS]
        path = np.linalg.norm(np.diff(true_root, axis=0), axis=1).sum()
        if path > 0:
            moved = align(true_root, root, scale=False)(root)
            error = np.linalg.norm(moved - true_root, axis=1)
            out["RTE (%)"].extend(100.0 * error / path)
    return {key: np.array(values) for key, values in out.items()}


def share(mask: np.ndarray) -> float | None:
    """Percentage of true entries, ``None`` of nothing."""
    return 100.0 * float(np.mean(mask)) if mask.size else None


def mean(values) -> float | None:
    """Mean of the values that exist, ``None`` if there is none."""
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if len(values) else None


def pck(errors: np.ndarray) -> float | None:
    """3DPCK over the 14 scored joints (``mpii_compute_3d_pck``)."""
    return share(errors[:, :SCORED] < PCK_MM)


def auc(errors: np.ndarray) -> float | None:
    """Mean of 3DPCK over 0, 5, ..., 150 mm (``mpii_compute_3d_pck``)."""
    return mean([share(errors[:, :SCORED] < t) for t in AUC_MM])


def pck_masked(errors: np.ndarray, mask: np.ndarray) -> float | None:
    """3DPCK over the joints ``mask`` selects
    (``mpii_evaluate_multiperson_errors_visibility_mask``)."""
    return share(errors[:, :SCORED][mask[:, :SCORED]] <= PCK_MM)


def sequence_scores(r: dict, native: bool) -> dict:
    """One sequence's value of every measure, from its ``pose_errors``."""
    found = r["matched"]
    errors, hidden = r["errors"][found], r["hidden"][found]
    return {
        "3DPCK_rel all": pck(r["errors"]),
        "3DPCK_rel matched": pck(errors),
        "AUC_rel all": auc(r["errors"]),
        "AUC_rel matched": auc(errors),
        "3DPCK_rel all, occluded joints": pck_masked(r["errors"], r["hidden"]),
        "3DPCK_rel all, visible joints": pck_masked(r["errors"], ~r["hidden"]),
        "3DPCK_rel matched, occluded joints": pck_masked(errors, hidden),
        "3DPCK_rel matched, visible joints": pck_masked(errors, ~hidden),
        "3DPCK_abs all": pck(r["absolute"]),
        "3DPCK_abs matched": pck(r["absolute"][found]),
        "PCK_root, 15 cm": share(r["root"] <= PCK_MM),
        "PCK_root, 25 cm": share(r["root"] <= 250),
        "MRPE (mm)": mean(r["root"]),
        "N-MRPE (mm)": mean(r["scaled_root"]),
        "PCOD": share(r["order"]),
        "MPJPE (mm)": mean(r["mpjpe"]),
        "PA-MPJPE (mm)": mean(r["pa_mpjpe"]),
        **{key: mean(r[key]) for key in TEMPORAL if native or "native" not in key},
        "detection recall": share(found),
    }


# -- tracking: the T3DP / PHALP protocol ------------------------------------------


def _xywh(boxes) -> np.ndarray:
    """(n, 4) ``x, y, width, height`` of ``x0, y0, x1, y1`` boxes."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], axis=1)


def _frame(key: str) -> int:
    return int(re.search(r"(\d+)", key).group(1))


def annotated_only(gt: dict, predictions: list[list[dict]], mm) -> list[list[dict]]:
    """Leave out the tracks of people MuPoTS does not annotate.

    Not everyone in the picture is annotated (bystanders, a third person
    indoors), and tracking them counts as false positives. As TRACE (CVPR
    2023) does for its baselines, a track is kept only if its box covers an
    annotated person (IoU >= 0.5) in at least half of the annotated frames
    where it appears.
    """
    seen: dict[int, int] = {}
    covering: dict[int, int] = {}
    for key, (_, _, gt_boxes, gt_new) in gt.items():
        frame = _frame(key)
        if not len(gt_new) or frame >= len(predictions):
            continue
        preds = [p for p in predictions[frame] if np.all(np.isfinite(p["box"]))]
        if not preds:
            continue
        truth = np.asarray(gt_boxes, dtype=float).reshape(-1, 4)
        cost = mm.distances.iou_matrix(
            truth, _xywh([p["box"] for p in preds]), max_iou=1.0
        )
        iou = 1.0 - np.nan_to_num(cost, nan=1.0)
        for j, p in enumerate(preds):
            seen[p["id"]] = seen.get(p["id"], 0) + 1
            covering[p["id"]] = covering.get(p["id"], 0) + int(iou[:, j].max() >= 0.5)
    kept = {pid for pid, n in seen.items() if covering[pid] >= 0.5 * n}
    return [[p for p in frame if p["id"] in kept] for frame in predictions]


def tracking(
    sequences: dict[int, tuple[dict, list[list[dict]]]],
    filtered: bool = False,
    max_iou: float = 0.99,
) -> dict:
    """IDs, MOTA and IDF1 over all sequences (py-motmetrics) and HOTA, DetA and
    AssA (TrackEval), combined over sequences and averaged per sequence;
    ``sequences`` holds each sequence's ``(tracking gt, per-frame boxes)``.
    ``max_iou`` is py-motmetrics' largest matching distance, 1 - IoU (T3DP's
    MuPoTS protocol keeps 0.99)."""
    import motmetrics as mm

    # TrackEval still uses the removed numpy aliases, and py-motmetrics 1.4
    # does not run on NumPy 2 without ``asfarray``.
    for alias in ("float", "int", "bool"):
        if not hasattr(np, alias):
            setattr(np, alias, {"float": float, "int": int, "bool": bool}[alias])
    if not hasattr(np, "asfarray"):
        np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)
    import trackeval

    hota = trackeval.metrics.HOTA()
    names = [f"TS{seq}" for seq in sequences]
    accumulators, results = [], {}
    for name, (gt, predictions) in zip(names, sequences.values()):
        if filtered:
            predictions = annotated_only(gt, predictions, mm)
        acc = mm.MOTAccumulator(auto_id=True)
        accumulators.append(acc)
        finite = [
            [p for p in frame if np.all(np.isfinite(p["box"]))] for frame in predictions
        ]
        ids = sorted({p["id"] for frame in finite for p in frame})
        column = {pid: c for c, pid in enumerate(ids)}
        gt_ids = sorted({g for frame in gt.values() for g in frame[3]})
        gt_col = {g: c for c, g in enumerate(gt_ids)}
        gt_present, pr_present, similarity = [], [], []
        for key in sorted(gt):
            frame = _frame(key)
            _, _, gt_boxes, gt_new = gt[key]
            if not len(gt_new):
                continue
            preds = finite[frame] if frame < len(finite) else []
            truth = np.asarray(gt_boxes, dtype=float).reshape(-1, 4)
            boxes = _xywh([p["box"] for p in preds])
            pids = [column[p["id"]] for p in preds]
            cost = mm.distances.iou_matrix(truth, boxes, max_iou=max_iou)
            acc.update(list(gt_new), pids, cost)
            # HOTA sweeps its own IoU thresholds (0.05 to 0.95) over plain IoU
            cost = mm.distances.iou_matrix(truth, boxes, max_iou=1.0)
            cost = np.nan_to_num(cost, nan=1.0)
            g = np.zeros(len(gt_ids), dtype=bool)
            p = np.zeros(len(ids), dtype=bool)
            s = np.zeros((len(gt_ids), len(ids)))
            for a, gid in enumerate(gt_new):
                g[gt_col[gid]] = True
                for b, pid in enumerate(pids):
                    p[pid] = True
                    s[gt_col[gid], pid] = 1.0 - cost[a, b]
            gt_present.append(g)
            pr_present.append(p)
            similarity.append(s)
        gp = np.array(gt_present)
        pp = np.array(pr_present).reshape(len(gp), len(ids))
        results[name] = hota.eval_sequence({
            "num_timesteps": len(gp),
            "num_gt_ids": int(np.sum(gp.any(axis=0))),
            "num_tracker_ids": int(np.sum(pp.any(axis=0))),
            "num_gt_dets": int(gp.sum()),
            "num_tracker_dets": int(pp.sum()),
            "gt_ids": [np.flatnonzero(row) for row in gp],
            "tracker_ids": [np.flatnonzero(row) for row in pp],
            "similarity_scores": [s[np.flatnonzero(g)][:, np.flatnonzero(p)] for s, g, p in zip(similarity, gp, pp)],
        })  # fmt: skip
    counts = ["num_switches", "mota", "idf1", "precision", "recall"]
    summary = mm.metrics.create().compute_many(
        accumulators, metrics=counts, names=names, generate_overall=True
    )
    overall = summary.loc["OVERALL"]
    combined = hota.combine_sequences(results)
    # HOTA, DetA and AssA are means over TrackEval's 19 localisation thresholds.
    parts = ("HOTA", "DetA", "AssA")
    per_sequence = {
        name: {
            "IDs": int(summary.loc[name, "num_switches"]),
            "MOTA": 100.0 * float(summary.loc[name, "mota"]),
            "IDF1": 100.0 * float(summary.loc[name, "idf1"]),
            **{part: 100.0 * float(np.mean(results[name][part])) for part in parts},
        }
        for name in names
    }
    pooled = {part: 100.0 * float(np.mean(combined[part])) for part in parts}
    averaged = {
        part: mean(scores[part] for scores in per_sequence.values()) for part in parts
    }
    return {
        "IDs": int(overall["num_switches"]),
        "MOTA": 100.0 * float(overall["mota"]),
        "IDF1": 100.0 * float(overall["idf1"]),
        **{f"{part}, combined over sequences": value for part, value in pooled.items()},
        **{f"{part}, mean of sequences": value for part, value in averaged.items()},
        "precision": 100.0 * float(overall["precision"]),
        "recall": 100.0 * float(overall["recall"]),
        "per sequence": per_sequence,
    }


# -- driver -----------------------------------------------------------------------


def summarise(rows: dict[int, dict], tracks: dict[int, tuple], native: bool) -> dict:
    """One method's table: ``rows`` the ``pose_errors`` of each sequence,
    ``tracks`` each sequence's ``(tracking gt, per-frame boxes)``. Every
    measure is the mean over sequences of ``sequence_scores``, kept under
    "per sequence" for confidence intervals; ``native`` adds the measures
    taken on the dataset's own frames."""
    seqs = sorted(rows)
    tracks = {s: tracks[s] for s in seqs}
    per_sequence = {f"TS{s}": sequence_scores(rows[s], native) for s in seqs}
    scores = per_sequence.values()
    return {
        **{key: mean(s[key] for s in scores) for key in next(iter(scores))},
        "sequences": len(seqs),
        "per sequence": per_sequence,
        "tracking": tracking(tracks),
        "tracking, annotated people only": tracking(tracks, filtered=True),
    }


def for_json(value, per_sequence: bool = True):
    """``value`` with ``None`` for every number that does not exist, and
    without the per-sequence scores if they are not wanted."""
    if isinstance(value, dict):
        return {
            k: for_json(v, per_sequence)
            for k, v in value.items()
            if per_sequence or k != "per sequence"
        }
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def report(table: dict, path: Path | None) -> None:
    """Print the table without its per-sequence scores, and write all of it."""
    print(json.dumps(for_json(table, per_sequence=False), indent=1))
    if path:
        path.write_text(json.dumps(for_json(table), indent=1, allow_nan=False))


def main() -> int:
    from scipy.io import loadmat

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "dataset",
        type=Path,
        help="MultiPersonTestSet folder (TS1..TS20 with annot.mat)",
    )
    parser.add_argument("tracking_gt", type=Path, help="T3DP's _DATA/mupots_gt.pickle")
    parser.add_argument(
        "mapping",
        type=Path,
        help="MHR's tools/mhr_smpl_conversion/assets/mhr2smpl_mapping.npz",
    )
    parser.add_argument("regressor", type=Path, help="SPIN's data/J_regressor_h36m.npy")
    parser.add_argument("runs", nargs="+", help="analysis ids, one per sequence")
    parser.add_argument("--frames", choices=("all", "analysed"), default="all")
    parser.add_argument(
        "--boxes",
        choices=("body", "mask"),
        default="body",
        help="tracking boxes: around each body's projected joints, as MuPoTS draws its own (default), or around its mask",
    )
    parser.add_argument("--json", type=Path)
    parser.add_argument(
        "--cache",
        type=Path,
        help="folder keeping SAM 3D Body's own estimates between runs of this script",
    )
    args = parser.parse_args()

    load_local_env()
    model = BodyModel(model_files()["SAM3D_BODY_DIR"])
    joints = Joints(model, args.mapping, args.regressor)
    tracking_gt = unpickle_numpy(args.tracking_gt)
    rows: dict[str, dict] = {"sam3d": {}, "kinesia": {}}
    tracks: dict[str, dict] = {"sam3d": {}, "kinesia": {}}
    for run in args.runs:
        folder = run_dir(run)
        meta = json.loads((folder / "run.json").read_text())
        seq = int(re.search(r"ts(\d+)", meta["original_name"].lower()).group(1))
        truth = args.dataset / f"TS{seq}"
        annotations = loadmat(truth / "annot.mat")["annotations"]
        occlusion = loadmat(truth / "occlusion.mat")["occlusion_labels"]
        frames = annotations.shape[0]
        source = probe(folder / meta["source"])
        step = round(source.fps / meta["video"]["fps"])
        scale = source.width / meta["video"]["width"]
        people = scene_people(folder, joints)
        ours = per_frame(people, step, frames, scale, args.frames)
        our_boxes = boxes_per_frame(people, step, frames, scale, args.frames)
        cached = args.cache / f"{run}.npz" if args.cache else None
        if cached and cached.is_file():
            with np.load(cached) as data:
                raw = {key: data[key] for key in data.files}
        else:
            raw = raw_detections(folder, model, joints)
            if cached:
                cached.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cached, **raw)
        camera = np.array(json.loads((folder / "raw" / "camera.json").read_text())["K"])
        theirs = raw_per_frame(raw, camera, step, frames, scale)
        gt = tracking_gt[f"TS{seq}"]
        keep = np.ones(frames, dtype=bool)
        if args.frames == "analysed":  # only the annotations of analysed frames
            keep = np.arange(frames) % step == 0
            gt = {k: v for k, v in gt.items() if _frame(k) % step == 0}
        # scored frames per 1/30 s
        per_30 = round(source.fps / FPS) if args.frames == "all" else 1
        truth = annotations[keep], occlusion[keep]
        for name, predictions in (("sam3d", theirs), ("kinesia", ours)):
            scored = [p for i, p in enumerate(predictions) if keep[i]]
            rows[name][seq] = pose_errors(*truth, scored, per_30)
            if args.boxes == "body":
                tracks[name][seq] = (gt, with_boxes(predictions, "body_box"))
            else:
                tracks[name][seq] = (gt, predictions if name == "sam3d" else our_boxes)
        r, k = rows["sam3d"][seq], rows["kinesia"][seq]
        print(f"TS{seq:<3d} {annotations.shape[1]} people  "
              f"3DPCK_rel all {pck(r['errors']):5.1f} -> {pck(k['errors']):5.1f}  "
              f"missed {r['undetected']}/{r['annotated']} -> {k['undetected']}/{k['annotated']}")  # fmt: skip

    native = args.frames == "all"
    table: dict = {name: summarise(rows[name], tracks[name], native) for name in rows}
    table["frames"] = args.frames
    report(table, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
