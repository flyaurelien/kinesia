"""Score Kinesia on BEDLAM, on the subset MaQ (CVPR 2025) and DETRAM evaluate.

BEDLAM (CVPR 2023) renders SMPL-X bodies in Unreal Engine with exact ground
truth. Its test labels are not public; MaQ evaluates on "a 6fps subset of
the BEDLAM dataset ... 250 videos, each featuring 3 to 8 individuals" (its
supplementary, section B), which is the validation scene
``20221018_3-8_250_batch01hand`` (static cameras, 1280x720, 6 fps), and DETRAM
follows MaQ. Neither paper releases its evaluation code, so what follows is
the standard reading of their measures; the details that are ours are named.

Ground truth: the scene's validation labels (``all_npz_12_validation``), one
row per person and frame. A person is a run of rows of one sequence with the
same body shape. Each row is posed with the neutral SMPL-X model (11 shape
coefficients, as the labels are made); the camera-frame body is checked
against the 2D joints the labels carry before anything is scored.

Predictions: the people of Kinesia's built scene. Their MHR meshes are carried
onto the SMPL-X topology by Meta's barycentric map
(``mhr2smplx_mapping.npz``, from facebookresearch/MHR), so both sides go
through the same SMPL-X joint regressor.

Tracking: IDs, MOTA and IDF1 (py-motmetrics) and HOTA (TrackEval), with boxes
around each body's projected mesh, clipped to the picture, on both sides, and
IoU matching at 0.5. The labels leave out people the picture cuts off near
its edges (a head and shoulders at the bottom, someone crouching in a
corner), whom Kinesia follows; so the measures are also given with the
tracks of unlabelled people removed, as TRACE (CVPR 2023) does on MuPoTS-3D.

Pose, on the person-frames the tracking matched (IoU >= 0.5, one-to-one per
frame), as SMPLer-X evaluates BEDLAM (``data/humandata.py``, ``evaluate``; its
detector + SMPLer-X + ByteTrack is MaQ's first baseline): PVE on the 10,475
SMPL-X vertices after moving both pelves to the same point; PA-MPJPE on the 14
joints of ExPose's ``SMPLX_to_J14`` regressor after the best similarity
transform; MPJPE on the same 14 joints after moving the pelves together (MaQ
does not say how; SMPLer-X reports no MPJPE). The 22 SMPL-X body joints, feet
and spine included, are given as well. In mm. As in the published tables,
missed people do not count in these errors (their count is reported).

Usage:
  uv run --no-sync --with scipy --with motmetrics --with smplx \\
    --with "trackeval @ git+https://github.com/JonathonLuiten/TrackEval.git" \\
    python scripts/benchmark_bedlam.py <labels.npz> <models dir with smplx/> \\
    <mhr2smplx_mapping.npz> <SMPLX_to_J14.npy> <run id>... [--json out.json]

Each run must be an analysis of one sequence's images as a 6 fps video named
``bedlam-seq_NNNNNN.mp4``, with its scene built.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_mupots import align, mean, report, tracking

from kinesia.paths import run_dir
from kinesia.scene import motion, quat
from kinesia.scene.body_model import BodyModel
from kinesia.settings import load_local_env, model_files
from kinesia.video import probe

WIDTH, HEIGHT = 1280, 720
BODY_JOINTS = 22  # pelvis first
STEP = 5  # the labels' frames are every fifth rendered frame (30 -> 6 fps)
MATCH_IOU = 0.5
MEASURES = ("MPJPE", "PA-MPJPE", "PVE", "MPJPE, 22 joints", "PA-MPJPE, 22 joints")


# -- ground truth -------------------------------------------------------------------


def smplx_model(models: Path, flat_hand: bool):
    import smplx
    import torch

    return smplx.create(
        str(models), model_type="smplx", gender="neutral", num_betas=11,
        use_pca=False, flat_hand_mean=flat_hand, ext="npz",
    ), torch  # fmt: skip


def label_people(labels: Path) -> dict[str, list[dict]]:
    """Each sequence's people: frames, SMPL-X parameters in camera axes."""
    d = np.load(labels)
    names = d["imgname"]
    seq = np.array([n.split("/")[0] for n in names])
    frame = np.array(
        [int(re.search(r"_(\d+)\.png$", n).group(1)) // STEP for n in names]
    )
    shape = d["shape"]
    new = np.r_[
        True, (seq[1:] != seq[:-1]) | (np.abs(shape[1:] - shape[:-1]).sum(1) > 1e-6)
    ]
    person = np.cumsum(new) - 1
    trans = d["trans_cam"] + d["cam_ext"][:, :3, 3]
    out: dict[str, list[dict]] = {}
    for p in range(person.max() + 1):
        rows = np.flatnonzero(person == p)
        out.setdefault(seq[rows[0]], []).append({
            "frames": frame[rows],
            "pose": d["pose_cam"][rows].astype(np.float32),
            "shape": shape[rows].astype(np.float32),
            "transl": trans[rows].astype(np.float32),
            "kp2d": d["gtkps"][rows, :, :2],
            "K": d["cam_int"][rows[0]],
        })  # fmt: skip
    return out


def pose_smplx(model, torch, person: dict) -> tuple[np.ndarray, np.ndarray]:
    """(N, 10475, 3) vertices and (N, 127, 3) joints in camera axes, metres."""
    p = torch.from_numpy(person["pose"])
    n = len(p)
    with torch.no_grad():
        out = model(
            global_orient=p[:, :3], body_pose=p[:, 3:66], jaw_pose=p[:, 66:69],
            leye_pose=p[:, 69:72], reye_pose=p[:, 72:75],
            left_hand_pose=p[:, 75:120], right_hand_pose=p[:, 120:165],
            betas=torch.from_numpy(person["shape"]), transl=torch.from_numpy(person["transl"]),
            expression=torch.zeros(n, 10),
        )  # fmt: skip
    return out.vertices.numpy().astype(np.float64), out.joints.numpy().astype(
        np.float64
    )


def project(points: np.ndarray, K: np.ndarray) -> np.ndarray:
    return points[..., :2] / points[..., 2:] * K[[0, 1], [0, 1]] + K[:2, 2]


def mesh_box(vertices: np.ndarray, K: np.ndarray) -> np.ndarray:
    """``[x, y, w, h]`` around a mesh's projection, clipped to the picture."""
    uv = project(vertices, K)
    lo = np.clip(uv.min(axis=0), 0, [WIDTH, HEIGHT])
    hi = np.clip(uv.max(axis=0), 0, [WIDTH, HEIGHT])
    return np.concatenate([lo, hi - lo])


# -- predictions --------------------------------------------------------------------


class SmplxTopology:
    """MHR meshes as SMPL-X meshes, by Meta's barycentric map."""

    def __init__(self, model: BodyModel, mapping: Path):
        with np.load(mapping) as m:
            triangles = model.faces[m["triangle_ids"]]  # (10475, 3) MHR vertices
            self.bary = m["baryc_coords"]
        self.columns, self.corners = np.unique(triangles, return_inverse=True)
        self.corners = self.corners.reshape(triangles.shape)
        self.model = model

    def from_states(self, states: np.ndarray, rest: np.ndarray) -> np.ndarray:
        """(N, 10475, 3) SMPL-X vertices of world joint states (N, 127, 8)."""
        joints, weights = self.model.skinning
        transforms = quat.compose(states, self.model.inverse_bind)
        cols = self.columns
        verts = np.zeros((len(states), len(cols), 3))
        for slot in range(4):
            moved = quat.apply(transforms[:, joints[cols, slot]], rest[cols][None])
            verts += weights[cols, slot][None, :, None] * moved
        return np.einsum("vc,nvcd->nvd", self.bary, verts[:, self.corners])


def scene_people(folder: Path, topology: SmplxTopology) -> list[dict]:
    """Each scene person's analysed frames and SMPL-X vertices in camera axes."""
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
    people = []
    for person in scene["people"]:

        def section(name, layout=person["layout"]):
            d = layout[name]
            count = int(np.prod(d["shape"]))
            flat = np.frombuffer(raw, dtype=d["type"], count=count, offset=d["offset"])
            return flat.reshape(d["shape"])

        states = motion._world_joints(
            topology.model,
            section("pelvis").astype(np.float64),
            section("local_t").astype(np.float64) * enc["local_t_unit"],
            section("local_q").astype(np.float64) / enc["quat_scale"],
            section("joint_scales").astype(np.float64),
        )
        world = topology.from_states(
            states, section("rest_vertices").astype(np.float64)
        )
        people.append({
            "frames": section("frames").astype(int),
            "vertices": (world - position) @ camera_to_world,
            "focal": float(scene["camera"]["focal"]),
            "size": (scene["width"], scene["height"]),
        })  # fmt: skip
    return people


# -- scoring ------------------------------------------------------------------------


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of ``[x, y, w, h]`` boxes, (n, m)."""
    a0, a1 = a[:, None, :2], a[:, None, :2] + a[:, None, 2:]
    b0, b1 = b[None, :, :2], b[None, :, :2] + b[None, :, 2:]
    inter = np.prod(np.clip(np.minimum(a1, b1) - np.maximum(a0, b0), 0, None), axis=-1)
    union = np.prod(a[:, None, 2:], -1) + np.prod(b[None, :, 2:], -1) - inter
    return inter / np.maximum(union, 1e-9)


def score_sequence(
    truth: list[dict],
    ours: list[dict],
    regressor: np.ndarray,
    j14: np.ndarray,
    frames: int,
):
    """Tracking ground truth and boxes, and the pose errors of matched pairs."""
    from scipy.optimize import linear_sum_assignment

    gt_frames: dict[int, list] = {f: [] for f in range(frames)}
    for gid, person in enumerate(truth):
        for i, f in enumerate(person["frames"]):
            gt_frames[f].append(
                (gid, person["boxes"][i], person["vertices"][i], person["joints"][i])
            )
    pred_frames: list[list[dict]] = [[] for _ in range(frames)]
    for pid, person in enumerate(ours):
        for i, f in enumerate(person["frames"]):
            if f < frames:
                pred_frames[f].append(
                    {
                        "id": pid,
                        "box": person["boxes"][i],
                        "vertices": person["vertices"][i],
                    }
                )
    errors = {key: [] for key in MEASURES}
    annotated = matched = 0
    for f in range(frames):
        gts, preds = gt_frames[f], pred_frames[f]
        annotated += len(gts)
        if not gts or not preds:
            continue
        overlap = iou(
            np.array([g[1] for g in gts]), np.array([_xywh(p["box"]) for p in preds])
        )
        rows, cols = linear_sum_assignment(-overlap)
        for r, c in zip(rows, cols):
            if overlap[r, c] < MATCH_IOU:
                continue
            matched += 1
            gv, gj = gts[r][2], gts[r][3][:BODY_JOINTS]
            pv = preds[c]["vertices"]
            pj = (regressor @ pv)[:BODY_JOINTS]
            p14, g14 = j14 @ pv - pj[0], j14 @ gv - gj[0]  # pelves at the origin
            errors["MPJPE"].append(np.linalg.norm(p14 - g14, axis=-1).mean())
            errors["PA-MPJPE"].append(
                np.linalg.norm(align(g14, p14)(p14) - g14, axis=-1).mean()
            )
            errors["PVE"].append(
                np.linalg.norm((pv - pj[0]) - (gv - gj[0]), axis=-1).mean()
            )
            errors["MPJPE, 22 joints"].append(
                np.linalg.norm((pj - pj[0]) - (gj - gj[0]), axis=-1).mean()
            )
            errors["PA-MPJPE, 22 joints"].append(
                np.linalg.norm(align(gj, pj)(pj) - gj, axis=-1).mean()
            )
    gt = {
        str(f): (
            None,
            None,
            np.array([g[1] for g in gt_frames[f]]).reshape(-1, 4),
            [g[0] for g in gt_frames[f]],
        )
        for f in range(frames)
    }
    boxes = [[{"id": p["id"], "box": p["box"]} for p in frame] for frame in pred_frames]
    return gt, boxes, errors, annotated, matched


def _xywh(box: np.ndarray) -> np.ndarray:
    return np.concatenate([box[:2], box[2:] - box[:2]])


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "labels", type=Path, help="20221018_3-8_250_batch01hand_6fps.npz"
    )
    parser.add_argument(
        "models", type=Path, help="folder holding smplx/SMPLX_NEUTRAL.npz"
    )
    parser.add_argument("mapping", type=Path, help="MHR's mhr2smplx_mapping.npz")
    parser.add_argument(
        "j14", type=Path, help="SMPLer-X's SMPLX_to_J14.pkl, saved as a .npy array"
    )
    parser.add_argument("runs", nargs="*", help="analysis ids, one per sequence")
    parser.add_argument(
        "--check",
        action="store_true",
        help="only check the ground truth against its 2D joints",
    )
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    labels = label_people(args.labels)
    model, torch = smplx_model(args.models, flat_hand=True)
    regressor = model.J_regressor.numpy().astype(np.float64)  # (55, 10475)
    j14 = np.load(args.j14)  # (14, 10475)

    def ground_truth(seq: str) -> list[dict]:
        people = []
        for person in labels[seq]:
            verts, joints = pose_smplx(model, torch, person)
            boxes = np.array([mesh_box(v, person["K"]) for v in verts])
            people.append(
                {**person, "vertices": verts, "joints": joints, "boxes": boxes}
            )
        return people

    if args.check:
        for seq in sorted(labels)[:5]:
            for person in ground_truth(seq):
                gap = np.linalg.norm(
                    project(person["joints"], person["K"]) - person["kp2d"], axis=-1
                )
                print(
                    f"{seq} body {np.median(gap[:, :22]):.3f} px, hands {np.median(gap[:, 25:55]):.3f} px"
                )
        return 0

    load_local_env()
    topology = SmplxTopology(BodyModel(model_files()["SAM3D_BODY_DIR"]), args.mapping)
    sequences, pooled = {}, {key: [] for key in MEASURES}
    annotated = matched = 0
    for run in args.runs:
        folder = run_dir(run)
        meta = json.loads((folder / "run.json").read_text())
        seq = re.search(r"(seq_\d+)", meta["original_name"]).group(1)
        truth = ground_truth(seq)
        source = probe(folder / meta["source"])
        frames = max(source.frames, *(int(p["frames"].max()) + 1 for p in truth))
        ours = scene_people(folder, topology)
        scale = source.width / meta["video"]["width"]
        for person in ours:
            # the scene's own camera draws the box; the picture is the source's
            w, h = person["size"]
            k = np.array(
                [[person["focal"], 0, w / 2], [0, person["focal"], h / 2], [0, 0, 1]]
            )
            uv = project(person["vertices"], k) * scale
            lo = np.clip(uv.min(axis=1), 0, [WIDTH, HEIGHT])
            hi = np.clip(uv.max(axis=1), 0, [WIDTH, HEIGHT])
            person["boxes"] = np.concatenate([lo, hi], axis=1)
        gt, boxes, errors, a, m = score_sequence(truth, ours, regressor, j14, frames)
        sequences[seq] = (gt, boxes)
        for key in pooled:
            pooled[key] += errors[key]
        annotated, matched = annotated + a, matched + m
        print(
            f"{seq} {len(truth)} people  matched {m}/{a}  MPJPE {1000 * mean(errors['MPJPE']) if errors['MPJPE'] else float('nan'):.1f}"
        )

    table = {
        "sequences": len(sequences),
        "person-frames": annotated,
        "matched": matched,
        **{f"{k} (mm)": 1000.0 * float(np.mean(v)) for k, v in pooled.items()},
        "tracking": tracking(sequences, max_iou=1 - MATCH_IOU),
        "tracking, annotated people only": tracking(
            sequences, filtered=True, max_iou=1 - MATCH_IOU
        ),
    }
    report(table, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
