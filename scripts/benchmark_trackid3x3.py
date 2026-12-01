"""Score Kinesia on TrackID3x3 Indoor with the dataset's own protocol.

TrackID3x3 (Yamada et al., MMSports 2025, arXiv 2503.18282) films 3x3
basketball with one fixed camera; the task is to give, at every frame, the
court position of the six players on court and who each one is. Indoor has 42
clips (1280x720), each annotated with the court position (cm) and the identity
label of every player: offence or defence, and the pair it starts in (top,
left or right).

The protocol is the dataset's baseline with Kinesia's tracks in place of
CAMELTrack's (``script/Indoor/rule-based_heuristic_methods.ipynb``,
``add_attributes_pred.ipynb`` and ``compute_TI-HOTA.ipynb`` of
https://github.com/open-starlab/TrackID3x3, reimplemented here):

1. Court position: the bottom centre of each person's box in the image,
   through the homography the dataset fits on the four court corners of
   ``ground_truth/Indoor/court_keypoints/Indoor.ndjson``, as the ground truth
   is made.
2. Clean-up: a track is kept if it stays on court for 10 frames in a row and
   spends at most half its frames beyond the baseline or outside the paint
   extension; detections more than 3 m off court are dropped; tracks that
   start after the first frame are merged into the first-frame track they
   overlap least (fewer than 10 shared frames), then every track is
   interpolated over the gaps and extrapolated at its end, and at most six
   detections are kept per frame (those with the fewest frames on court go
   first).
3. Identity labels: on the first frame, the closest pairs of players form
   up to three pairs; the player nearer the basket (0, 752.5) is the
   defender; pairs are named right, top and left by the mean of their y.
4. TI-HOTA (tau = 1 m): a prediction matches a player if their labels are
   equal, with a location similarity exp(ln 0.05 d^2 / tau^2); Hungarian
   matching per frame, DetA and the dataset's AssA (one per label) for alpha
   0.05 ... 0.95, TI-HOTA the mean of sqrt(DetA AssA); scores per clip, then
   the mean and standard deviation (ddof 0) over the 42 clips.

Kinesia's box is the one its video overlay shows, the box of the person's
mask, at the video's own frames. Mask boxes are tighter than the dataset's,
which were made by correcting a detector's boxes: ``--learn-margin`` lowers
the bottom of each box by the median gap between Kinesia's and the
ground-truth boxes (a share of the box height), learnt on the other clips
only, to measure what this convention costs. It is a diagnostic, not the
protocol.

Usage:
  uv run --no-sync --with scipy python scripts/benchmark_trackid3x3.py \\
      <TrackID3x3 repo> <run id>... [--no-merge] [--json out.json]

Each run is ``kinesia new`` on one Indoor clip, named after it
(``basket_S1T1_pre.mp4``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from kinesia.paths import run_dir

CORNERS = {  # Indoor court keypoints (Labelbox names) -> court position (cm)
    "key_1_tokoha": (0.0, 0.0),
    "key_6_tokoha": (0.0, 1505.0),
    "key_9_tokoha": (950.0, 0.0),
    "key_12_tokoha": (950.0, 1505.0),
}
COURT = (0.0, 1050.0, 0.0, 1505.0)  # x range with 1 m beyond the end, y range
PAINT_X, PAINT_Y = 1002.5, (502.5, 1002.5)
BASKET = np.array([0.0, 752.5])
TAU = 100.0
ALPHAS = np.arange(0.05, 1.0, 0.05)
PLAYERS = 6


def homography(repo: Path) -> np.ndarray:
    """Image -> court homography from the four annotated court corners (DLT)."""
    data = [
        json.loads(line)
        for line in (repo / "ground_truth/Indoor/court_keypoints/Indoor.ndjson")
        .read_text()
        .splitlines()
        if line.strip()
    ]
    labels = next(iter(data[0]["projects"].values()))["labels"][0]["annotations"][
        "objects"
    ]
    image, court = [], []
    for obj in labels:
        if obj["value"] in CORNERS:
            image.append((obj["point"]["x"], obj["point"]["y"]))
            court.append(CORNERS[obj["value"]])
    rows = []
    for (x, y), (u, v) in zip(image, court):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


def to_court(h: np.ndarray, points: np.ndarray) -> np.ndarray:
    p = np.c_[points, np.ones(len(points))] @ h.T
    return p[:, :2] / p[:, 2:]


def kinesia_rows(
    run: str,
) -> tuple[str, list[tuple[int, int, float, float, float, float]]]:
    """``(clip name, [(frame 1-based, track, x0, y0, x1, y1)])`` at the source
    video's resolution and frames."""
    folder = run_dir(run)
    meta = json.loads((folder / "run.json").read_text())
    clip = Path(meta["original_name"]).stem
    overlay = json.loads((folder / "scene" / "overlay.json").read_text())["frames"]
    from kinesia.video import probe

    source = probe(folder / meta["source"])
    scale = source.width / meta["video"]["width"]
    step = round(source.fps / meta["video"]["fps"])
    if step != 1:
        raise SystemExit(
            f"{run}: {source.fps} fps analysed at {meta['video']['fps']}; this script needs every frame"
        )
    rows = []
    for frame, entries in enumerate(overlay):
        for entry in entries:
            x0, y0, x1, y1 = (float(v) * scale for v in entry[1:5])
            rows.append((frame + 1, int(entry[0]), x0, y0, x1, y1))
    return clip, rows


def mot_rows(
    path: Path,
) -> tuple[str, list[tuple[int, int, float, float, float, float]]]:
    rows = []
    for line in path.read_text().splitlines():
        p = line.strip().split(",")
        if len(p) >= 6:
            x, y, w, hh = map(float, p[2:6])
            rows.append((int(float(p[0])), int(float(p[1])), x, y, x + w, y + hh))
    return path.stem, rows


def box_margin(rows: list[tuple], repo: Path, clip: str) -> float:
    """Median gap between the bottom of the ground-truth boxes and of these
    boxes, as a share of these boxes' height, over people matched by box
    centre (within 40 px) frame by frame."""
    from scipy.optimize import linear_sum_assignment

    _, truth = mot_rows(repo / "ground_truth/Indoor/MOT" / f"{clip}.txt")
    ours: dict[int, list] = {}
    theirs: dict[int, list] = {}
    for f, _t, *box in rows:
        ours.setdefault(f, []).append(box)
    for f, _t, *box in truth:
        theirs.setdefault(f, []).append(box)
    gaps = []
    for f, gts in theirs.items():
        if f not in ours:
            continue
        g, p = np.array(gts), np.array(ours[f])
        cost = np.linalg.norm(
            (g[:, None, :2] + g[:, None, 2:]) / 2
            - (p[None, :, :2] + p[None, :, 2:]) / 2,
            axis=2,
        )
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] < 40:
                gaps.append((g[i, 3] - p[j, 3]) / (p[j, 3] - p[j, 1]))
    return float(np.median(gaps))


def clean(
    rows: list[tuple], h: np.ndarray, merge: bool
) -> dict[int, dict[int, np.ndarray]]:
    """The baseline's clean-up: ``{track: {frame: court xy}}``."""
    if not rows:
        return {}
    frame = np.array([r[0] for r in rows])
    track = np.array([r[1] for r in rows])
    boxes = np.array([r[2:] for r in rows], dtype=np.float64)
    feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
    court = to_court(h, feet)
    x, y = court[:, 0], court[:, 1]
    x0, x1, y0, y1 = COURT
    on = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    keep_tracks = []
    for t in np.unique(track):
        mine = track == t
        total = len(np.unique(frame[mine]))
        inside = np.unique(frame[mine & on])
        run = best = 0
        for i, f in enumerate(inside):
            run = run + 1 if i and f == inside[i - 1] + 1 else 1
            best = max(best, run)
        behind = (mine & (x >= -300) & (x <= 100) & (y >= 0) & (y <= 1505)).sum()
        wide = (mine & (x > PAINT_X) & ((y < PAINT_Y[0]) | (y > PAINT_Y[1]))).sum()
        if best >= 10 and behind <= total / 2 and wide <= total / 2:
            keep_tracks.append(t)
    near = (x >= x0 - 300) & (x <= x1 + 300) & (y >= y0 - 300) & (y <= y1 + 300)
    keep = np.isin(track, keep_tracks) & near
    tracks: dict[int, dict[int, np.ndarray]] = {}
    for f, t, xy in zip(frame[keep], track[keep], court[keep]):
        tracks.setdefault(int(t), {}).setdefault(int(f), xy)
    if not tracks:
        return {}
    first = min(min(fs) for fs in tracks.values())
    last = max(max(fs) for fs in tracks.values())
    if merge:
        tracks = merge_switches(tracks, first, last)
    return cap(fill(tracks, first, last))


def on_court(xy: np.ndarray) -> bool:
    x0, x1, y0, y1 = COURT
    return x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1


def merge_switches(tracks: dict, first: int, last: int) -> dict:
    """Give each track that starts after the first frame to the first-frame
    track it overlaps least on court, if they share fewer than 10 frames."""
    originals = [t for t, fs in tracks.items() if first in fs]
    for new in sorted(t for t in tracks if t not in originals):
        frames = tracks[new]
        if min(frames) <= first:
            del tracks[new]
            continue
        inside_new = {f for f, xy in frames.items() if on_court(xy)}
        best = None
        for orig in originals:
            inside_orig = {f for f, xy in tracks[orig].items() if on_court(xy)}
            overlap = len(inside_orig & inside_new)
            if overlap >= 10:
                continue
            cost = overlap + (last - len(inside_orig | inside_new))
            if best is None or cost < best[1]:
                best = (orig, cost)
        if best is not None:
            for f, xy in tracks.pop(new).items():
                tracks[best[0]].setdefault(f, xy)  # shared frames keep the first track
    return tracks


def fill(tracks: dict, first: int, last: int) -> dict:
    """Linear interpolation over gaps (and before a track's first frame, as
    pandas' ``limit_direction="both"``), linear extrapolation after its last."""
    out = {}
    for t, frames in tracks.items():
        fs = np.array(sorted(frames))
        xy = np.array([frames[f] for f in fs])
        grid = np.arange(first, last + 1)
        filled = np.c_[np.interp(grid, fs, xy[:, 0]), np.interp(grid, fs, xy[:, 1])]
        end = fs[-1] - first  # index of the track's last frame on the grid
        if end >= 1 and fs[-1] < last:  # the step between its last two (filled) frames
            step = filled[end] - filled[end - 1]
            filled[end + 1 :] = (
                filled[end] + step * np.arange(1, len(grid) - end)[:, None]
            )
        out[t] = dict(zip(grid.tolist(), filled))
    return out


def cap(tracks: dict) -> dict:
    """At most six detections per frame; the tracks with the fewest frames on
    court go first, then the higher ids. The baseline counts frames on a court
    of zero width (a typo, ``between(min_y, min_y)``), which leaves every count
    at 0 and drops by id only; this follows it."""
    frames = sorted({f for fs in tracks.values() for f in fs})
    for f in frames:
        here = sorted((t for t in tracks if f in tracks[t]), reverse=True)
        for t in here[: max(0, len(here) - PLAYERS)]:
            del tracks[t][f]
    return tracks


def labels(tracks: dict) -> dict[int, str]:
    """The baseline's identity labels from the players' places on frame 1."""
    start = [(t, fs[1]) for t, fs in tracks.items() if 1 in fs]
    if len(start) < 2:
        return {}
    pairs_wanted = max(1, min(3, len(start) // 2))
    coords = np.array([xy for _, xy in start])
    dist = np.linalg.norm(coords[:, None] - coords[None], axis=2)
    np.fill_diagonal(dist, np.inf)
    pairs = []
    for _ in range(pairs_wanted):
        i, j = np.unravel_index(np.argmin(dist), dist.shape)
        pairs.append((i, j))
        dist[[i, j], :] = np.inf
        dist[:, [i, j]] = np.inf
    named = []
    for i, j in pairs:
        di, dj = (np.linalg.norm(coords[k] - BASKET) for k in (i, j))
        defender, attacker = (i, j) if di < dj else (j, i)
        named.append(((coords[i, 1] + coords[j, 1]) / 2, defender, attacker))
    out = {}
    for place, (_, defender, attacker) in zip(
        ("right", "top", "left"), sorted(named, reverse=True)
    ):
        out[start[defender][0]] = f"D_{place}"
        out[start[attacker][0]] = f"O_{place}"
    return out


def read_truth(path: Path) -> dict[int, list[tuple[np.ndarray, str]]]:
    frames: dict[int, list] = {}
    for line in path.read_text().splitlines():
        parts = line.strip().split(",")
        if len(parts) >= 5:
            frames.setdefault(int(parts[0]), []).append(
                (np.array([float(parts[2]), float(parts[3])]), parts[4])
            )
    return frames


def ti_hota(truth: dict, predicted: dict) -> dict:
    """TI-HOTA, TI-DetA and TI-AssA of one clip (``compute_TI-HOTA.ipynb``)."""
    from scipy.optimize import linear_sum_assignment

    frames = sorted(set(truth) | set(predicted))
    hota, det, ass = [], [], []
    for alpha in ALPHAS:
        tp = fp = fn = 0
        counts: dict[str, list[int]] = {}
        extra: dict[str, int] = {}
        for f in frames:
            gts, preds = truth.get(f, []), predicted.get(f, [])
            sim = np.zeros((len(gts), len(preds)))
            for i, (g, gl) in enumerate(gts):
                for j, (p, pl) in enumerate(preds):
                    if gl == pl:
                        sim[i, j] = np.exp(np.log(0.05) * np.sum((p - g) ** 2) / TAU**2)
            cost = 1 - sim
            cost[sim < alpha] = 1e6
            matched = {}
            if gts and preds:
                for i, j in zip(*linear_sum_assignment(cost)):
                    if sim[i, j] >= alpha:
                        matched[i] = j
            tp += len(matched)
            fp += len(preds) - len(matched)
            fn += len(gts) - len(matched)
            for i, (_, gl) in enumerate(gts):
                c = counts.setdefault(gl, [0, 0])
                c[0 if i in matched else 1] += 1
            used = set(matched.values())
            for j, (_, pl) in enumerate(preds):
                if j not in used:
                    extra[pl] = extra.get(pl, 0) + 1
        d = tp / (tp + fp + fn) if tp + fp + fn else 0.0
        scores = [
            c[0] / (c[0] + c[1] + extra.get(gl, 0))
            for gl, c in counts.items()
            if c[0] + c[1] + extra.get(gl, 0)
        ]
        a = float(np.mean(scores)) if scores else 0.0
        det.append(d)
        ass.append(a)
        hota.append(np.sqrt(d * a))
    return {
        "TI-HOTA": float(np.mean(hota)),
        "TI-DetA": float(np.mean(det)),
        "TI-AssA": float(np.mean(ass)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "repo", type=Path, help="clone of github.com/open-starlab/TrackID3x3"
    )
    parser.add_argument("runs", nargs="*", help="Kinesia analyses, one per clip")
    parser.add_argument(
        "--mot",
        type=Path,
        help="score MOT-format tracks instead (one <clip>.txt per clip, frame,id,x,y,w,h,...), "
        "e.g. the baseline's released CAMELTrack outputs, to check this port against its published scores",
    )
    parser.add_argument(
        "--no-merge", action="store_true", help="skip the baseline's ID-switch merging"
    )
    parser.add_argument(
        "--learn-margin",
        action="store_true",
        help="diagnostic: lower each box bottom by the box margin of the ground truth, learnt leaving the clip out",
    )
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    h = homography(args.repo)
    truth_dir = args.repo / "ground_truth/Indoor/transformed_MOT_with_attributes"
    per_clip = {}
    loaded = [kinesia_rows(run) for run in args.runs]
    if args.mot:
        loaded += [mot_rows(path) for path in sorted(args.mot.glob("*.txt"))]
    margins = (
        {clip: box_margin(rows, args.repo, clip) for clip, rows in loaded}
        if args.learn_margin
        else {}
    )
    for clip, rows in loaded:
        if margins:
            pad = float(np.median([m for c, m in margins.items() if c != clip]))
            rows = [
                (f, t, x0, y0, x1, y1 + pad * (y1 - y0))
                for f, t, x0, y0, x1, y1 in rows
            ]
        tracks = clean(rows, h, merge=not args.no_merge)
        named = labels(tracks)
        predicted: dict[int, list] = {}
        for t, frames in tracks.items():
            for f, xy in frames.items():
                predicted.setdefault(f, []).append(
                    (np.asarray(xy), named.get(t, "nan_nan"))
                )
        score = ti_hota(read_truth(truth_dir / f"{clip}.txt"), predicted)
        per_clip[clip] = score
        print(
            f"{clip:22s} " + "  ".join(f"{k} {100 * v:5.1f}" for k, v in score.items())
        )
    summary = {
        key: {
            "mean": 100 * float(np.mean([s[key] for s in per_clip.values()])),
            "std": 100 * float(np.std([s[key] for s in per_clip.values()])),
        }
        for key in ("TI-HOTA", "TI-DetA", "TI-AssA")
    }
    print(
        f"{len(per_clip)} clips: "
        + "  ".join(f"{k} {v['mean']:.2f} ± {v['std']:.2f}" for k, v in summary.items())
    )
    if args.json:
        out = {
            "merge": not args.no_merge,
            "learnt margin": bool(margins),
            "summary": summary,
            "per clip": per_clip,
        }
        if margins:
            out["margin per clip"] = margins
        args.json.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
