"""Score FMPose3D on MuPoTS-3D and CMU Panoptic with Kinesia's evaluators.

FMPose3D (Wang, Yu and Mathis, CVPR 2026, arXiv 2602.05755,
github.com/AdaptiveMotorControlLab/FMPose3D; DeepLabCut's ``fmpose3d_humans``)
lifts one person's 2D keypoints to the 17 Human3.6M joints, relative to the
pelvis, with flow matching. Its human model is trained on Human3.6M only. It
has no tracking, no position in the scene and no mesh, so it is scored on the
measures of the pose relative to the pelvis only: 3DPCK, MPJPE and PA-MPJPE on
MuPoTS-3D; the CRMH and BEV MPJPE, PA-MPJPE and person detection on Panoptic.

Its own human pipeline is run unchanged per person: YOLOv3 finds the people
(input 416 px, confidence 0.30, FMPose3D's defaults), HRNet-W48 gives each one
COCO keypoints, ``coco_h36m`` turns them into Human3.6M ones, and the lifter
(3 integration steps, flip test-time augmentation) lifts each person. Its
pipeline function keeps one person per frame (DeepLabCut's integration too),
and its multi-person path needs at least as many tracks as people asked for,
so the same calls are made here for every detected person, frame by frame.

Two steps:

  run    in an environment with ``fmpose3d`` (GPU), any number of videos:
           python benchmark_fmpose3d.py run <out folder> <video>...
         writes ``<video stem>.npz`` per video: frame, person, keypoints
         (17, 2) px and pose (17, 3) m, both in FMPose3D's joint order.
  score  here:
           uv run --no-sync --with scipy --with motmetrics \\
             --with "trackeval @ git+https://github.com/JonathonLuiten/TrackEval.git" \\
             python scripts/benchmark_fmpose3d.py score mupots <MultiPersonTestSet> \\
             <mupots_gt.pickle> <npz>... --json <out.json>
           ... score panoptic <panoptic_annot> <panoptic raw> <npz>... --json <out.json>

The npz files are named after the videos: ``mupots-ts<N>`` and
``panoptic-<sequence>-<camera>-<first frame>``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

# FMPose3D's Human3.6M order (VideoPose3D's) has the right leg at 1-3 and the
# left at 4-6 (``coco_h36m`` puts COCO's right hip at 1); the Human3.6M
# regressor the evaluators use has them the other way round. Arms agree.
TO_EVALUATOR = np.array([0, 4, 5, 6, 1, 2, 3, *range(7, 17)])
FMPOSE3D_COMMIT = "cdf915922836250906729c32722b61c06f7fadd1"
MUPOTS_KEYS = (
    "3DPCK_rel all",
    "3DPCK_rel matched",
    "AUC_rel all",
    "AUC_rel matched",
    "MPJPE (mm)",
    "PA-MPJPE (mm)",
)
PANOPTIC_OTHER_KEYS = (
    "detection precision",
    "detection recall",
    "detection F1",
    "PA-MPJPE (mm)",
)


# -- run: FMPose3D's human pipeline on every detected person ------------------------


def run(out: Path, videos: list[Path]) -> None:
    import cv2
    import torch
    from fmpose3d import FMPose3DConfig, FMPose3DInference
    from fmpose3d.lib.hrnet.hrnet import HRNetPose2d
    from fmpose3d.lib.hrnet.lib.utils.inference import get_final_preds
    from fmpose3d.lib.hrnet.lib.utils.utilitys import PreProcess
    from fmpose3d.lib.preprocess import coco_h36m
    from fmpose3d.lib.yolov3.human_detector import yolo_human_det

    out.mkdir(parents=True, exist_ok=True)
    detector = HRNetPose2d(det_dim=416, num_persons=1, thred_score=0.30).setup()
    lifter = FMPose3DInference(FMPose3DConfig(model_type="fmpose3d_humans"))
    lifter.setup_runtime()
    device = next(detector._pose_model.parameters()).device
    for video in videos:
        rows = {"frame": [], "person": [], "keypoints": [], "scores": [], "pose": []}
        capture = cv2.VideoCapture(str(video))
        index, size = 0, np.zeros(2, dtype=int)
        while True:
            ok, frame = capture.read()  # BGR, as FMPose3D's demo reads it
            if not ok:
                break
            size = np.array([frame.shape[1], frame.shape[0]])
            boxes, _ = yolo_human_det(
                frame, detector._human_model, reso=416, confidence=0.30
            )
            if boxes is not None and len(boxes):
                boxes = [[round(v, 2) for v in box] for box in boxes]
                with torch.no_grad():
                    inputs, _, centre, scale = PreProcess(
                        frame, boxes, detector._hrnet_cfg, len(boxes)
                    )
                    heatmaps = detector._pose_model(inputs[:, [2, 1, 0]].to(device))
                    coco, scores = get_final_preds(
                        detector._hrnet_cfg,
                        heatmaps.clone().cpu().numpy(),
                        np.asarray(centre),
                        np.asarray(scale),
                    )
                keypoints, _ = coco_h36m(np.asarray(coco, dtype=np.float32))
                # one "frame" per person: the lifter sees one pose at a time
                lifted = lifter.pose_3d(
                    keypoints, (frame.shape[0], frame.shape[1]), camera_rotation=None, seed=0
                )
                for person in range(len(boxes)):
                    rows["frame"].append(index)
                    rows["person"].append(person)
                    rows["keypoints"].append(keypoints[person])
                    rows["scores"].append(np.asarray(scores[person]).reshape(17))
                    rows["pose"].append(lifted.poses_3d[person])
            index += 1
        capture.release()
        np.savez(
            out / f"{video.stem}.npz",
            **{key: np.asarray(value) for key, value in rows.items()},
            frames=index,
            size=size,
        )
        print(f"{video.stem}: {index} frames, {len(rows['frame'])} people", flush=True)


# -- score: Kinesia's evaluators on FMPose3D's poses --------------------------------


def people(path: Path) -> tuple[list[list[dict]], int]:
    """Per-frame ``[{id, joints, uv, pixels, box, body_box}]``: joints (17, 3) m in
    the evaluators' Human3.6M order, centred on the pelvis; uv in MuPoTS's order
    and pixels in the Human3.6M order, both from FMPose3D's own 2D keypoints."""
    from benchmark_mupots import H36M_TO_MUPOTS, body_box

    with np.load(path) as data:
        rows = {key: data[key] for key in data.files}
    frames = int(rows["frames"])
    out: list[list[dict]] = [[] for _ in range(frames)]
    for frame, person, keypoints, pose in zip(
        rows["frame"], rows["person"], rows["keypoints"], rows["pose"]
    ):
        pixels = keypoints[TO_EVALUATOR].astype(np.float64)
        uv = pixels[H36M_TO_MUPOTS]
        box = body_box(uv)
        out[int(frame)].append({
            "id": int(person),
            "joints": pose[TO_EVALUATOR].astype(np.float64),
            "uv": uv,
            "pixels": pixels,
            "box": box,
            "body_box": box,
        })  # fmt: skip
    return out, frames


def score_mupots(args, load=people, name="fmpose3d", keys=MUPOTS_KEYS) -> dict:
    """MuPoTS-3D table of ``load``'s predictions; ``keys=None`` keeps every measure."""
    from benchmark_mupots import pose_errors, summarise, unpickle_numpy
    from scipy.io import loadmat

    tracking_gt = unpickle_numpy(args.tracking_gt)
    rows, tracks = {}, {}
    for path in args.npz:
        seq = int(re.search(r"ts(\d+)", path.stem).group(1))
        annotations = loadmat(args.dataset / f"TS{seq}" / "annot.mat")["annotations"]
        occlusion = loadmat(args.dataset / f"TS{seq}" / "occlusion.mat")[
            "occlusion_labels"
        ]
        preds, frames = load(path)
        if frames != annotations.shape[0]:
            raise SystemExit(f"{path.name}: {frames} frames, {annotations.shape[0]} annotated")
        per_30 = 1 if seq <= 5 else 2  # source frames per 1/30 s
        rows[seq] = pose_errors(annotations, occlusion, preds, per_30)
        tracks[seq] = (tracking_gt[f"TS{seq}"], preds)
        r = rows[seq]
        print(f"TS{seq:<3d} missed {r['undetected']}/{r['annotated']}")
    table = summarise(rows, tracks, native=True)
    if keys is None:
        return {name: table}
    keep = {key: table[key] for key in keys}
    keep["per sequence"] = {
        seq: {key: scores[key] for key in keys}
        for seq, scores in table["per sequence"].items()
    }
    return {name: keep}


def score_panoptic(
    args, load=people, name="fmpose3d", keys=PANOPTIC_OTHER_KEYS, focal=None
) -> dict:
    """Panoptic table of ``load``'s predictions; ``keys=None`` keeps every
    measure; ``focal(path)`` is the focal length (px) the predictions were made
    with, for the MRPE at the calibrated focal length."""
    from benchmark_panoptic import (
        BLOCKS,
        SEQUENCES,
        Studio,
        clip_truth,
        frame_alignment,
        load_annotations,
        score_clip,
        summarise,
    )

    clips, alignment, annotations, studios = {}, {}, {}, {}
    for path in args.npz:
        found = re.match(r"panoptic-([a-z0-9]+)-(\d+)-(\d+)$", path.stem)
        if not found or found.group(1) not in SEQUENCES:
            raise SystemExit(f"{path.name}: not named panoptic-<sequence>-<camera>-<first frame>")
        sequence, camera, start = found.group(1), found.group(2), int(found.group(3))
        if start not in BLOCKS[sequence]:
            raise SystemExit(f"{path.name}: not a block of the test set")
        if sequence not in annotations:
            annotations[sequence] = load_annotations(args.annotations, sequence)
            studios[sequence] = Studio(args.raw, sequence)
        truth = clip_truth(annotations[sequence], studios[sequence], sequence, camera, start)
        preds, frames = load(path)
        if frames != len(truth):
            raise SystemExit(f"{path.name}: {frames} frames, {len(truth)} annotated")
        with np.load(path) as data:
            width = int(data["size"][0])
        if width != 1920:  # the evaluators take pixels of Panoptic's HD frames
            raise SystemExit(f"{path.name}: run on a {width}-px-wide video, not the 1920-px original")
        key = (sequence, camera, start)
        alignment["-".join(map(str, key))] = frame_alignment(truth, preds)
        calibrated = studios[sequence].focals[f"00_{camera}"]
        refocus = calibrated / focal(path) if focal else 1.0
        clips[key] = score_clip(truth, preds, 29.97, refocus)
        print(path.stem, "BEV protocol people missed", clips[key]["missed"])
    table = summarise(clips)
    if keys is None:
        return {name: table, "frame alignment (px)": alignment}
    others = table["outside the published protocols"]
    keep = {
        "CRMH protocol": table["CRMH protocol"],
        "BEV protocol": table["BEV protocol"],
        "outside the published protocols": {k: others[k] for k in keys},
        "per sequence": {
            s: {k: v for k, v in row.items() if "protocol" in k or k in keys}
            for s, row in table["per sequence"].items()
        },
    }
    return {name: keep, "frame alignment (px)": alignment}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="step", required=True)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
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
        run(args.out, args.videos)
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from benchmark_mupots import report

    table = score_mupots(args) if args.benchmark == "mupots" else score_panoptic(args)
    report(table, args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
