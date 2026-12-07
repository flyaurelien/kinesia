"""Score Kinesia on the MPI-INF-3DHP test set with the measures published on it.

MPI-INF-3DHP's test set (Mehta et al., 3DV 2017) films one person per
sequence with one fixed camera: TS1-TS4 in a studio (2048 x 2048, 25 fps,
TS1-TS2 with a green screen), TS5-TS6 outdoors (1920 x 1080, 50 fps). Its
``annot_data.mat`` gives each frame's true joints and marks the frames to
score (``valid_frame``, 2,929 frames in all).

The measures are FMPose3D's (``3dhp_test/lib/eval_cal.py`` and
``lib/dataset_3dhp.py`` at github.com/AdaptiveMotorControlLab/FMPose3D,
commit cdf9159), the protocol of the lifting papers it is compared with:
the 17 joints of ``univ_annot3`` (the universal skeleton, in mm) centred on
the pelvis, against the predicted joints centred on theirs, with no
rescaling. PCK is the share of joints within 150 mm, AUC the mean of PCK
over 0, 5, ..., 150 mm, MPJPE the mean joint error and PA-MPJPE the same
after the best similarity transform, all pooled over every valid frame of
the six sequences (FMPose3D labels the whole test set as one action). The
pelvis is one of the 17 joints and is always within the threshold. The
three scene settings of the test set's README (studio with and without a
green screen, outdoors) are the same measures pooled per setting.

FMPose3D lifts the true 2D joints. Kinesia sees only the video: on each
valid frame, the person whose projected joints are nearest the true 2D
joints is scored (Kinesia's people and SAM 3D Body's detections alike); a
valid frame with nobody within 40 px on half the joints (the MuPoTS-3D
matching distance) counts as missed. "All" scores a missed frame as every
joint wrong (PCK and AUC 0, no MPJPE); "matched" leaves it out.

Joints come from the body mesh as on MuPoTS-3D: the MHR mesh onto the SMPL
topology (``mhr2smpl_mapping.npz``), then SPIN's Human3.6M regressor.

Two rows, as on MuPoTS-3D: ``sam3d`` (SAM 3D Body on each analysed frame,
Kinesia without its video stage) and ``kinesia`` (the built scene).

The videos are made from each sequence's images at its frame rate. TS1-TS4
(about 6,000 frames each) are analysed in four consecutive parts of at most
1,600 frames (``3dhp-ts<N>-p1.mp4`` to ``-p4.mp4``), which a 40 GB GPU can
track; TS5 and TS6 as one video each (``3dhp-ts<N>.mp4``), analysed at
25 fps, their frames in between interpolated as ``--frames all`` on
MuPoTS-3D.

Usage:
  uv run --no-sync --with scipy --with h5py python scripts/benchmark_3dhp.py \\
    <mpi_inf_3dhp_test_set> <mhr2smpl_mapping.npz> <J_regressor_h36m.npy> \\
    <run id>... [--json out.json]

``mpi_inf_3dhp_test_set`` holds TS1..TS6, each with ``annot_data.mat``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_mupots import (
    H36M_TO_MUPOTS,
    PELVIS,
    Joints,
    align,
    per_frame,
    raw_detections,
    raw_per_frame,
    report,
    scene_people,
)

from kinesia.paths import run_dir
from kinesia.scene.body_model import BodyModel
from kinesia.settings import load_local_env, model_files
from kinesia.video import probe

PCK_M = 0.150
AUC_M = np.arange(0, 151, 5) / 1000.0
MATCH_PX = 40  # MuPoTS-3D's 2D matching distance
SETTINGS = {
    "studio, green screen (TS1-2)": (1, 2),
    "studio, no green screen (TS3-4)": (3, 4),
    "outdoors (TS5-6)": (5, 6),
}


def truth(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``valid`` (n,), 2D joints (n, 17, 2) px and pelvis-centred universal
    joints (n, 17, 3) m, in the dataset's 17-joint order (MuPoTS-3D's)."""
    import h5py

    with h5py.File(folder / "annot_data.mat", "r") as data:
        valid = np.asarray(data["valid_frame"][()]).reshape(-1).astype(bool)
        pixels = np.asarray(data["annot2"][()]).reshape(len(valid), 17, 2)
        joints = np.asarray(data["univ_annot3"][()]).reshape(len(valid), 17, 3) / 1000.0
    return valid, pixels, joints - joints[:, PELVIS : PELVIS + 1]


def nearest(pixels: np.ndarray, people: list[dict]) -> dict | None:
    """The prediction whose 2D joints are nearest the true ones, if at least
    half of them lie within ``MATCH_PX``."""
    best, score = None, 0
    for p in people:
        close = np.all(np.abs(p["uv"] - pixels) < MATCH_PX, axis=1).sum()
        if close > score:
            best, score = p, close
    return best if score >= 17 / 2 else None


def errors(pred: np.ndarray, true: np.ndarray) -> tuple[np.ndarray, float]:
    """Per-joint errors (17,) m of the pelvis-centred prediction, and its PA-MPJPE (m)."""
    body = pred - pred[PELVIS]
    aligned = align(true, body)(body)
    return np.linalg.norm(body - true, axis=1), float(np.linalg.norm(aligned - true, axis=1).mean())


def score(rows: list[dict]) -> dict:
    """FMPose3D's measures pooled over the given frames."""
    hit = [r for r in rows if r["errors"] is not None]
    joint_errors = np.stack([r["errors"] for r in hit]) if hit else np.zeros((0, 17))
    pck = (joint_errors < PCK_M).mean(axis=1) if hit else np.zeros(0)
    auc = (joint_errors[None] < AUC_M[:, None, None]).mean(axis=(0, 2)) if hit else np.zeros(0)
    n = len(rows)
    out = {
        "frames": n,
        "detected (%)": 100.0 * len(hit) / n if n else None,
        "PCK all": 100.0 * pck.sum() / n if n else None,
        "AUC all": 100.0 * auc.sum() / n if n else None,
        "PCK matched": 100.0 * pck.mean() if hit else None,
        "AUC matched": 100.0 * auc.mean() if hit else None,
        "MPJPE (mm)": 1000.0 * joint_errors.mean() if hit else None,
        "PA-MPJPE (mm)": 1000.0 * np.mean([r["pa"] for r in hit]) if hit else None,
    }
    return out


def sequence_rows(folder: Path, predictions: list[list[dict]]) -> list[dict]:
    valid, pixels, joints = truth(folder)
    rows = []
    for i in np.flatnonzero(valid):
        found = nearest(pixels[i], predictions[i] if i < len(predictions) else [])
        if found is None:
            rows.append({"errors": None})
            continue
        e, pa = errors(found["joints"][H36M_TO_MUPOTS], joints[i])
        rows.append({"errors": e, "pa": pa})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dataset", type=Path, help="folder with TS1..TS6/annot_data.mat")
    parser.add_argument("mapping", type=Path, help="MHR's mhr2smpl_mapping.npz")
    parser.add_argument("regressor", type=Path, help="SPIN's data/J_regressor_h36m.npy")
    parser.add_argument("runs", nargs="+", help="analysis ids of the 3dhp-ts<N>[-p<K>] videos")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    load_local_env()
    model = BodyModel(model_files()["SAM3D_BODY_DIR"])
    joints = Joints(model, args.mapping, args.regressor)
    # per sequence: frame offset of each part -> its predictions
    parts: dict[str, dict[int, dict[int, list]]] = {"sam3d": {}, "kinesia": {}}
    metas = {run: json.loads((run_dir(run) / "run.json").read_text()) for run in args.runs}
    sources = {run: probe(run_dir(run) / meta["source"], count_frames=True) for run, meta in metas.items()}
    places = {}  # run -> (sequence, part)
    for run, meta in metas.items():
        found = re.search(r"ts(\d)(?:-p(\d))?", meta["original_name"].lower())
        places[run] = (int(found.group(1)), int(found.group(2) or 1))
    for run, meta in metas.items():
        folder = run_dir(run)
        seq, part = places[run]
        source = sources[run]
        # a part starts after the frames of the sequence's earlier parts
        offset = sum(sources[r].frames for r, (s, p) in places.items() if s == seq and p < part)
        step = round(source.fps / meta["video"]["fps"])
        scale = source.width / meta["video"]["width"]
        frames = source.frames
        people = scene_people(folder, joints)
        ours = per_frame(people, step, frames, scale, "all")
        raw = raw_detections(folder, model, joints)
        camera = np.array(json.loads((folder / "raw" / "camera.json").read_text())["K"])
        theirs = raw_per_frame(raw, camera, step, frames, scale)
        for name, predictions in (("sam3d", theirs), ("kinesia", ours)):
            parts[name].setdefault(seq, {})[offset] = predictions

    table: dict = {}
    for name, sequences in parts.items():
        rows: dict[int, list[dict]] = {}
        for seq, pieces in sorted(sequences.items()):
            predictions: list[list[dict]] = []
            for offset in sorted(pieces):
                predictions += [[] for _ in range(offset - len(predictions))]
                predictions += pieces[offset]
            rows[seq] = sequence_rows(args.dataset / f"TS{seq}", predictions)
        pooled = [r for seq in rows for r in rows[seq]]
        table[name] = {
            "all six sequences": score(pooled),
            **{
                label: score([r for s in members if s in rows for r in rows[s]])
                for label, members in SETTINGS.items()
            },
            "per sequence": {f"TS{s}": score(r) for s, r in rows.items()},
        }
        overall = table[name]["all six sequences"]
        print(
            f"{name:8s} {overall['frames']} frames  PCK {overall['PCK all']:.1f}  "
            f"AUC {overall['AUC all']:.1f}  MPJPE {overall['MPJPE (mm)']:.1f} mm  "
            f"detected {overall['detected (%)']:.1f}%"
        )
    report(table, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
