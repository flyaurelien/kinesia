"""Score Multi-HMR 2 on MuPoTS-3D and CMU Panoptic with Kinesia's evaluators.

Multi-HMR 2 (Fiche, Weinzaepfel, Brégier and Baradel, arXiv 2606.14841,
github.com/naver/multi-hmr2) detects every person in one image, recovers each
one's Anny mesh in the camera's frame together with the camera's field of view,
and gives each person a feature its online tracker follows across frames. It is
scored here with every measure of Kinesia's tables: pose, placement and, on
MuPoTS-3D, tracking.

Its released video pipeline is run unchanged, frame by frame: the
``multihmr2.pt`` checkpoint (Multi-HMR 2.b), the full-resolution Anny model,
its default detection threshold (0.4) and 3D non-maximum suppression (0.25 m),
and ``FeatPelvisTracker`` fed as ``infer_video`` feeds it. Frames are read with
OpenCV instead of being written to PNG files first.

Joints come from the mesh as for the other systems: Anny's barycentric map onto
the SMPL topology (``anny2smpl.pth`` from Anny's non-commercial data, the map
its paper uses for SMPL-based benchmarks), then SPIN's Human3.6M regressor.
Pixels are those joints projected with its own camera, carried from its
768-pixel input back to the video's pixels.

Two steps:

  run    in an environment with ``multihmr2`` (GPU), any number of videos:
           python benchmark_multihmr2.py run <out folder> <multihmr2.pt> \\
             <anny2smpl.pth> <J_regressor_h36m.npy> <video>...
         writes ``<video stem>.npz`` per video: frame, person (track id),
         joints (17, 3) m in the camera's frame and pixels (17, 2), both in the
         evaluators' Human3.6M order, and the focal length (px) of each frame.
  score  here:
           uv run --no-sync --with scipy --with motmetrics \\
             --with "trackeval @ git+https://github.com/JonathonLuiten/TrackEval.git" \\
             python scripts/benchmark_multihmr2.py score mupots <MultiPersonTestSet> \\
             <mupots_gt.pickle> <npz>... --json <out.json>
           ... score panoptic <panoptic_annot> <panoptic raw> <npz>... --json <out.json>

The npz files are named after the videos: ``mupots-ts<N>`` and
``panoptic-<sequence>-<camera>-<first frame>``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

MULTIHMR2_COMMIT = "f066532d096034700e5ba8b7b1ca655729d3ea6e"
ANNY_VERSION = "0.6.0"


# -- run: Multi-HMR 2's video pipeline, joints through the SMPL topology ----------------


def h36m_weights(mapping: Path, regressor: Path) -> np.ndarray:
    """(17, Anny vertices) weights giving the evaluators' Human3.6M joints of an
    Anny mesh: the SMPL regressor composed with Anny's barycentric SMPL map."""
    import torch

    m = torch.load(mapping, map_location="cpu", weights_only=True)
    corners = m["anny2dst_vertex_indices"].numpy()  # (6890, 3) Anny vertices
    bary = np.stack([np.asarray(b) for b in m["anny2dst_barycentric_coordinates"]], 1)
    h36m = np.load(regressor)  # (17, 6890)
    weights = np.zeros((17, len(m["anny_vertex_mask"])))
    for corner in range(3):
        np.add.at(weights.T, corners[:, corner], (h36m * bary[:, corner]).T)
    return weights


def run(out: Path, checkpoint: Path, mapping: Path, regressor: Path, videos: list[Path]) -> None:
    import cv2
    import torch
    from multihmr2.api import InferenceSession
    from multihmr2.tracker.featpelvis import FeatPelvisTracker

    out.mkdir(parents=True, exist_ok=True)
    session = InferenceSession(checkpoint)
    weights = torch.from_numpy(h36m_weights(mapping, regressor)).float()
    for video in videos:
        capture = cv2.VideoCapture(str(video))
        rows = {key: [] for key in ("frame", "person", "joints", "pixels", "focal", "root_gap")}
        tracker = FeatPelvisTracker()
        tracker.reset()
        index, size, started = 0, np.zeros(2, dtype=int), time.monotonic()
        geometry = None
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            size = np.array([rgb.shape[1], rgb.shape[0]])
            if geometry is None:  # the model's input: longest side 768, centred padding
                resized = session.preprocessor._tf(np.zeros_like(rgb)).shape[-2:]
                padded = session.preprocessor(np.zeros_like(rgb)).shape[-2:]
                rh, rw = resized
                offset = np.array([(padded[1] - rw) // 2, (padded[0] - rh) // 2])
                scale = np.array([size[0] / rw, size[1] / rh])
                geometry = (offset, scale)
            pred = session(rgb)
            people = pred.persons
            if len(pred) > 0:  # as multihmr2.api.infer_video feeds its tracker
                pelvis = people.transl_pelvis.clone().float()
                ijn = torch.cat(
                    [
                        people.j2d[:, 0] / session.img_size,
                        torch.log(1 / pelvis[:, 2:3].clamp_min(1e-5)),
                    ],
                    dim=-1,
                ).float()
                ids = tracker.track_next_frame(
                    index,
                    people.trackfeat.clone().float(),
                    pelvis,
                    ijn,
                    people.bone_poses[:, 0, :3, :3].clone().float(),
                )
                if people.v3d.shape[1] != weights.shape[1]:
                    raise SystemExit(
                        f"mesh of {people.v3d.shape[1]} vertices, SMPL map for {weights.shape[1]}"
                    )
                joints = torch.einsum("jv,nvc->njc", weights, people.v3d.float()).numpy()
                K = pred.K.float().numpy()
                seen = K[[0, 1], [0, 1]] * joints[..., :2] / joints[..., 2:] + K[:2, 2]
                pixels = (seen - geometry[0]) * geometry[1]
                anny_root = people.j3d[:, 0].float().numpy()
                for p in range(len(pred)):
                    rows["frame"].append(index)
                    rows["person"].append(int(ids[p]))
                    rows["joints"].append(joints[p])
                    rows["pixels"].append(pixels[p])
                    rows["focal"].append(float(K[0, 0] * geometry[1][0]))
                    rows["root_gap"].append(float(np.linalg.norm(joints[p, 0] - anny_root[p])))
            index += 1
        capture.release()
        np.savez(
            out / f"{video.stem}.npz",
            **{key: np.asarray(value) for key, value in rows.items()},
            frames=index,
            size=size,
        )
        gap = np.median(rows["root_gap"]) * 1000 if rows["root_gap"] else float("nan")
        print(
            f"{video.stem}: {index} frames, {len(rows['frame'])} people, "
            f"{len(set(rows['person']))} tracks, pelvis to Anny root {gap:.0f} mm, "
            f"{time.monotonic() - started:.0f} s",
            flush=True,
        )


# -- score: Kinesia's evaluators on Multi-HMR 2's people ---------------------------------


def people(path: Path) -> tuple[list[list[dict]], int]:
    """Per-frame ``[{id, joints, uv, pixels, box, body_box}]``: camera-frame joints
    (m) and pixels in the evaluators' Human3.6M order, uv in MuPoTS's."""
    from benchmark_mupots import H36M_TO_MUPOTS, body_box

    with np.load(path) as data:
        rows = {key: data[key] for key in data.files}
    frames = int(rows["frames"])
    out: list[list[dict]] = [[] for _ in range(frames)]
    for frame, person, joints, pixels in zip(
        rows["frame"], rows["person"], rows["joints"], rows["pixels"]
    ):
        pixels = pixels.astype(np.float64)
        uv = pixels[H36M_TO_MUPOTS]
        box = body_box(uv)
        out[int(frame)].append({
            "id": int(person),
            "joints": joints.astype(np.float64),
            "uv": uv,
            "pixels": pixels,
            "box": box,
            "body_box": box,
        })  # fmt: skip
    return out, frames


def focal(path: Path) -> float:
    """The clip's median focal length (px), as Multi-HMR 2 predicts it per frame."""
    with np.load(path) as data:
        return float(np.median(data["focal"]))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="step", required=True)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("checkpoint", type=Path, help="multihmr2.pt (downloaded if missing)")
    r.add_argument("mapping", type=Path, help="Anny's noncommercial/anny2smpl.pth")
    r.add_argument("regressor", type=Path, help="SPIN's data/J_regressor_h36m.npy")
    r.add_argument("videos", type=Path, nargs="+")
    s = sub.add_parser("score")
    benchmark = s.add_subparsers(dest="benchmark", required=True)
    m = benchmark.add_parser("mupots")
    m.add_argument("dataset", type=Path, help="MultiPersonTestSet (TS1..TS20)")
    m.add_argument("tracking_gt", type=Path, help="T3DP's _DATA/mupots_gt.pickle")
    m.add_argument("npz", type=Path, nargs="+")
    m.add_argument("--json", type=Path)
    p = benchmark.add_parser("panoptic")
    p.add_argument("annotations", type=Path, help="CRMH's panoptic_annot folder")
    p.add_argument("raw", type=Path, help="Panoptic's calibrations and hdPose3d_stage1")
    p.add_argument("npz", type=Path, nargs="+")
    p.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.step == "run":
        run(args.out, args.checkpoint, args.mapping, args.regressor, args.videos)
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from benchmark_fmpose3d import score_mupots, score_panoptic
    from benchmark_mupots import report

    if args.benchmark == "mupots":
        table = score_mupots(args, load=people, name="multihmr2", keys=None)
    else:
        table = score_panoptic(args, load=people, name="multihmr2", keys=None, focal=focal)
    report(table, args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
