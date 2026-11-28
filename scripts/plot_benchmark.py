"""Draw the benchmark figures of the README from the score files.

    uv run --no-sync --with matplotlib python scripts/plot_benchmark.py \\
        <kinesia.json> <sambody4d.json> <kinesia-analysed.json> \\
        <sambody4d-analysed.json> [--calibrated <kinesia-calibrated-analysed.json>] \\
        [--panoptic <panoptic.json>] [--out docs]

The first two files are written by ``benchmark_mupots.py --json`` (rows
``sam3d`` and ``kinesia``) and ``benchmark_mupots_sambody4d.py score --json``;
the last two by the same commands with ``--frames analysed``. Kinesia and
SAM-Body4D are scored for pose on every frame; the row without the video
stage and all motion measures on the frames Kinesia analyses, 30 per second.
Each file keeps every sequence's own scores, so every interval below is a 95%
bootstrap interval over the 20 sequences (10,000 resamples, sequences drawn
with replacement, the same draw for the methods being compared).

Writes ``benchmark-pose.png`` (3DPCK against published methods) and
``benchmark-motion.png`` (change of each motion measure against Kinesia
without its video stage, which is SAM 3D Body on each frame), and prints the
numbers behind them. The motion figure also marks where the jitter of the
ground truth itself stands on the same scale.

``--calibrated`` takes the analysed-frame scores of the runs created with
``kinesia new --focal`` and prints the placement measures with both focal
lengths, with the paired differences the README quotes; it draws nothing.

``--panoptic`` takes the scores of ``benchmark_panoptic.py --json`` and adds
``benchmark-panoptic.png``: MPJPE on CMU Panoptic under each of the two
published scoring codes, next to the methods whose papers name that code
(the others are grouped apart), and the change of each temporal measure
against the row without the video stage, with 95% bootstrap intervals over
the 16 clips (means over clips). It also prints the paired difference in HOTA.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 3DPCK_rel "All" on MuPoTS-3D as published (see the README's protocol for
# sources; CRMH: arXiv 2006.08586, Table 3; POTR-3D: arXiv 2309.08644, Table 1;
# Veges and Lorincz: arXiv 2011.00250, Table 1; InterMesh: arXiv 2605.04554,
# Table I).
PUBLISHED = {
    "LCR-Net": 53.8,
    "Mehta et al. 2018": 65.0,
    "CRMH": 69.1,
    "ROMP": 69.9,
    "BEV": 70.2,
    "3DCrowdNet": 72.7,
    "SMAP": 73.5,
    "Moon et al.": 81.8,
    "POTR-3D": 83.7,
    "Multi-HMR": 85.0,
    "Veges & Lorincz": 85.3,
    "SAT-HMR": 89.0,
    "InterMesh": 89.9,
}
BASELINE = "Kinesia without its video stage"
RUN_HERE = {
    "sambody4d": "SAM-Body4D (SAM 3.1)",
    "sam3d": f"{BASELINE}\n(SAM 3D Body on each frame)",
    "kinesia": "Kinesia",
}
POSE = "3DPCK_rel all"
MOTION = {  # measure in the score files: label; all are errors, lower is better
    "Foot sliding, ankles (mm)": "Foot sliding (ankles)",
    "Accel (m/s^2)": "Accel error",
    "MPJVE_rel (mm/frame)": "MPJVE_rel",
    "Jitter (10 m/s^3)": "Jitter",
    "W-MPJPE100 (mm)": "W-MPJPE100",
    "WA-MPJPE100 (mm)": "WA-MPJPE100",
    "RTE (%)": "RTE",
    "MPJPE (mm)": "MPJPE",
    "PA-MPJPE (mm)": "PA-MPJPE",
}
JITTER = "Jitter (10 m/s^3)"
TRUTH_JITTER = "Jitter of the ground truth (10 m/s^3)"
PLACEMENT = ("3DPCK_abs matched", "PCK_root, 15 cm", "MRPE (mm)", "PCOD")
# MPJPE (mm) on the CMU Panoptic test set as published (see the README's
# protocol for sources), under the scoring code the paper names: CRMH and
# 3DCrowdNet name CRMH's, BEV its own. The papers of the last group name
# neither: ROMP has code of its own, PSVT and SAT-HMR cite earlier papers
# that do not share one code, Multi-HMR and InterMesh state no matching rule.
PANOPTIC_PUBLISHED = {
    "CRMH protocol": {"CRMH": 143.2, "3DCrowdNet": 127.6},
    "BEV protocol": {"BEV": 109.5},
    "Scoring code not named": {
        "ROMP": 128.2,
        "PSVT": 105.7,
        "SAT-HMR": 84.2,
        "Multi-HMR": 77.3,
        "InterMesh": 75.9,
    },
}
PANOPTIC_SCORE = {  # protocol: the summary each paper prints
    "CRMH protocol": "MPJPE, mean of sequences (mm)",
    "BEV protocol": "MPJPE, all people (mm)",
}
PANOPTIC_MOTION = {
    key: label
    for key, label in MOTION.items()
    if key != "MPJPE (mm)"  # not kept per clip
}
BLUE, ORANGE, GREY, INK, MUTED, SURFACE = (
    "#2a78d6",
    "#eb6834",
    "#b9b8b2",
    "#0b0b0b",
    "#52514e",
    "#fcfcfb",
)
RESAMPLES = 10_000


def per_clip(table: dict, key: str, clips: list[str]) -> np.ndarray:
    """One value per CMU Panoptic clip, in the order given."""
    return np.array([table["per clip"][clip][key] for clip in clips], dtype=float)


def per_sequence(table: dict, key: str) -> np.ndarray:
    """One value per sequence, in sequence order."""
    rows = table["per sequence"]
    return np.array(
        [rows[name][key] for name in sorted(rows, key=lambda n: int(n[2:]))],
        dtype=float,
    )


def draws(count: int) -> np.ndarray:
    """Bootstrap draws of indices, the same for every measure and method."""
    return np.random.default_rng(0).integers(0, count, size=(RESAMPLES, count))


def interval(values: np.ndarray, picks: np.ndarray) -> tuple[float, float, float]:
    """Mean over sequences or clips and its 95% bootstrap interval."""
    means = np.nanmean(values[picks], axis=1)
    return (
        float(np.nanmean(values)),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    )


def change(
    method: np.ndarray, baseline: np.ndarray, picks: np.ndarray
) -> tuple[float, float, float]:
    """Relative change (%) of the mean, paired by sequence or clip, with its interval."""

    def ratio(m, b):
        return 100.0 * (np.nanmean(m, axis=-1) / np.nanmean(b, axis=-1) - 1.0)

    resampled = ratio(method[picks], baseline[picks])
    return (
        float(ratio(method, baseline)),
        float(np.percentile(resampled, 2.5)),
        float(np.percentile(resampled, 97.5)),
    )


def spread(mean: float, low: float, high: float, sign: str = "") -> str:
    """A mean and its interval as text; ``sign="+"`` for differences."""
    return f"{mean:{sign}7.1f}  [{low:{sign}6.1f}, {high:{sign}6.1f}]"


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GREY)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.xaxis.grid(True, color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_pose(tables: dict[str, dict], picks: np.ndarray, out: Path) -> None:
    rows = [(name, value, None) for name, value in PUBLISHED.items()]
    for key, label in RUN_HERE.items():
        mean, low, high = interval(per_sequence(tables[key], POSE), picks)
        rows.append((label, mean, (low, high)))
        print(f"{POSE}  {label.splitlines()[0]:26s}", spread(mean, low, high))
    fig, ax = plt.subplots(figsize=(7.6, 5.6), dpi=200, facecolor=SURFACE)
    style(ax)
    for y, (label, value, ci) in enumerate(rows):
        ours = label == "Kinesia"
        ax.barh(y, value, height=0.62, color=BLUE if ours else GREY)
        if ci:
            ax.plot(ci, [y, y], color=INK, linewidth=1.4, solid_capstyle="butt")
        ax.text(max(value, ci[1] if ci else value) + 1.0, y, f"{value:.1f}", va="center", fontsize=9,
                color=INK, fontweight="bold" if ours else "normal")  # fmt: skip
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    for tick, row in zip(ax.get_yticklabels(), rows):
        tick.set_color(INK)
        tick.set_fontweight("bold" if row[0] == "Kinesia" else "normal")
    ax.axhline(len(PUBLISHED) - 0.5, color=GREY, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.set_xlim(0, 104)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel(
        "3DPCK, all annotated people (%), higher is better", color=MUTED, fontsize=9
    )
    ax.set_title(
        "MuPoTS-3D: multi-person 3D pose",
        loc="left",
        color=INK,
        fontsize=11,
        fontweight="bold",
        pad=22,
    )
    ax.text(0, 1.02, "Above the dashed line: run here, 95% intervals over the 20 sequences. Below: as published.",
            transform=ax.transAxes, fontsize=7.5, color=MUTED, va="bottom")  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "benchmark-pose.png")
    plt.close(fig)


def mark_truth(ax, value: float, y: float, label: str) -> None:
    """Where the ground truth's own jitter stands on the jitter row."""
    ax.plot(value, y, "D", color=MUTED, markersize=5, markeredgecolor=SURFACE)
    ax.text(value + 3, y, label, va="center", fontsize=7.5, color=MUTED, linespacing=1.1)  # fmt: skip


def plot_motion(tables: dict[str, dict], picks: np.ndarray, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=200, facecolor=SURFACE)
    style(ax)
    series = (
        ("kinesia", "Kinesia", BLUE, "o", 0.16),
        ("sambody4d", "SAM-Body4D (SAM 3.1)", ORANGE, "s", -0.16),
    )
    for y, (key, label) in enumerate(MOTION.items()):
        baseline = per_sequence(tables["sam3d"], key)
        print(f"{key:26s} {BASELINE:26s}", spread(*interval(baseline, picks)))
        for name, title, colour, marker, shift in series:
            values = per_sequence(tables[name], key)
            mean, low, high = change(values, baseline, picks)
            scores = spread(*interval(values, picks))
            moved = spread(mean, low, high, "+")
            print(f"{'':26s} {title:26s} {scores}   change (%) {moved}")
            ax.plot([low, high], [y + shift] * 2, color=colour, linewidth=2, solid_capstyle="butt")  # fmt: skip
            ax.plot(mean, y + shift, marker, color=colour, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.2,
                    label=title if y == 0 else None)  # fmt: skip
            ax.text(high + 2.5 if mean >= 0 else low - 2.5, y + shift, f"{round(mean) or 0:+d}%", va="center",
                    ha="left" if mean >= 0 else "right", fontsize=8.5, color=INK)  # fmt: skip
    truth, _, _ = change(
        per_sequence(tables["sam3d"], TRUTH_JITTER),
        per_sequence(tables["sam3d"], JITTER),
        picks,
    )
    print(f"{TRUTH_JITTER}: change (%) {truth:+.1f}")
    mark_truth(ax, truth, list(MOTION).index(JITTER), "ground truth's\nown jitter")
    ax.axvline(0, color=INK, linewidth=1)
    ax.set_yticks(range(len(MOTION)), list(MOTION.values()))
    for tick in ax.get_yticklabels():
        tick.set_color(INK)
    ax.set_ylim(-0.6, len(MOTION) - 0.4)
    ax.invert_yaxis()
    low, high = ax.get_xlim()
    ax.set_xlim(low - 16, high + 14)
    ax.set_xlabel(
        f"Change against {BASELINE} (%), lower is better",
        color=MUTED,
        fontsize=9,
    )
    ax.set_title(
        "MuPoTS-3D: what the video stage changes",
        loc="left",
        color=INK,
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out / "benchmark-motion.png")
    plt.close(fig)


def print_placement(estimated: dict, calibrated: dict, picks: np.ndarray) -> None:
    """Placement with the estimated and the calibrated focal length, and the
    paired differences between rows and between focal lengths."""
    for key in PLACEMENT:
        rows = {
            (focal, row): per_sequence(table[row], key)
            for focal, table in (("estimated", estimated), ("calibrated", calibrated))
            for row in ("sam3d", "kinesia")
        }
        for (focal, row), values in rows.items():
            print(f"{key:18s} {focal:10s} {row:8s}", spread(*interval(values, picks)))
        for focal in ("estimated", "calibrated"):
            stage = rows[focal, "kinesia"] - rows[focal, "sam3d"]
            print(f"{'':18s} {focal:10s} kinesia - sam3d    ", spread(*interval(stage, picks), "+"))  # fmt: skip
        gain = rows["calibrated", "kinesia"] - rows["estimated", "kinesia"]
        print(f"{'':18s} kinesia, calibrated - estimated", spread(*interval(gain, picks), "+"))  # fmt: skip


def plot_panoptic(scores: dict, out: Path) -> None:
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(7.6, 8.4), dpi=200, facecolor=SURFACE, height_ratios=(14, 8)
    )
    style(top)
    rows = []  # label, value, colour, bold
    for protocol, published in PANOPTIC_PUBLISHED.items():
        rows.append((protocol, None, None, True))
        rows += [(name, value, GREY, False) for name, value in published.items()]
        if protocol in PANOPTIC_SCORE:
            key = PANOPTIC_SCORE[protocol]
            for row, label, colour in (
                ("sam3d", BASELINE, ORANGE),
                ("kinesia", "Kinesia", BLUE),
            ):
                value = scores[row][protocol][key]
                rows.append((label, value, colour, row == "kinesia"))
                print(f"{protocol:14s} {label:32s} {value:6.1f}")
    for y, (label, value, colour, bold) in enumerate(rows):
        if value is None:
            continue
        top.barh(y, value, height=0.62, color=colour)
        top.text(value + 1.5, y, f"{value:.1f}", va="center", fontsize=9, color=INK,
                 fontweight="bold" if bold else "normal")  # fmt: skip
    top.set_yticks(range(len(rows)), [row[0] for row in rows])
    for tick, row in zip(top.get_yticklabels(), rows):
        tick.set_color(MUTED if row[1] is None else INK)
        tick.set_fontweight("bold" if row[3] else "normal")
    top.set_xlim(0, 160)
    top.set_ylim(-0.6, len(rows) - 0.4)
    top.invert_yaxis()
    top.set_xlabel("MPJPE (mm), lower is better", color=MUTED, fontsize=9)
    top.set_title("CMU Panoptic: 3D pose under each published scoring code", loc="left",
                  color=INK, fontsize=11, fontweight="bold", pad=22)  # fmt: skip
    top.text(0, 1.02, "Grey: as published. Colour: run here, same detections.",
             transform=top.transAxes, fontsize=7.5, color=MUTED, va="bottom")  # fmt: skip

    style(bottom)
    clips = list(scores["kinesia"]["per clip"])
    count = len(clips)
    picks = draws(count)
    for y, (key, label) in enumerate(PANOPTIC_MOTION.items()):
        baseline = per_clip(scores["sam3d"], key, clips)
        values = per_clip(scores["kinesia"], key, clips)
        mean, low, high = change(values, baseline, picks)
        print(f"{key:26s} {BASELINE:32s}", spread(*interval(baseline, picks)))
        print(f"{'':26s} {'Kinesia':32s} {spread(*interval(values, picks))}"
              f"   change (%) {spread(mean, low, high, '+')}")  # fmt: skip
        bottom.plot([low, high], [y, y], color=BLUE, linewidth=2, solid_capstyle="butt")
        bottom.plot(mean, y, "o", color=BLUE, markersize=7, markeredgecolor=SURFACE,
                    markeredgewidth=1.2)  # fmt: skip
        bottom.text(high + 2.5 if mean >= 0 else low - 2.5, y, f"{round(mean) or 0:+d}%",
                    va="center", ha="left" if mean >= 0 else "right", fontsize=8.5,
                    color=INK)  # fmt: skip
    truth, _, _ = change(
        per_clip(scores["sam3d"], TRUTH_JITTER, clips),
        per_clip(scores["sam3d"], JITTER, clips),
        picks,
    )
    print(f"{TRUTH_JITTER}: change (%) {truth:+.1f}")
    hota = per_clip(scores["kinesia"]["tracking"], "HOTA", clips) - per_clip(
        scores["sam3d"]["tracking"], "HOTA", clips
    )
    print("HOTA, mean of clips, Kinesia - baseline", spread(*interval(hota, picks), "+"))  # fmt: skip
    mark_truth(
        bottom,
        truth,
        list(PANOPTIC_MOTION).index(JITTER) - 0.4,
        "ground truth's own jitter",
    )
    bottom.axvline(0, color=INK, linewidth=1)
    bottom.set_yticks(range(len(PANOPTIC_MOTION)), list(PANOPTIC_MOTION.values()))
    for tick in bottom.get_yticklabels():
        tick.set_color(INK)
    bottom.set_ylim(-0.7, len(PANOPTIC_MOTION) - 0.4)
    bottom.invert_yaxis()
    low, high = bottom.get_xlim()
    bottom.set_xlim(min(low, -100) - 6, high + 10)
    bottom.set_xlabel(
        f"Change against {BASELINE} (%), lower is better", color=MUTED, fontsize=9
    )
    bottom.set_title("CMU Panoptic: what the video stage changes", loc="left",
                     color=INK, fontsize=11, fontweight="bold", pad=22)  # fmt: skip
    bottom.text(0, 1.02, f"Means over the {count} clips, 95% bootstrap intervals.",
                transform=bottom.transAxes, fontsize=7.5, color=MUTED, va="bottom")  # fmt: skip
    fig.tight_layout(h_pad=2.0)
    fig.savefig(out / "benchmark-panoptic.png")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "kinesia", type=Path, help="scores of benchmark_mupots.py --json"
    )
    parser.add_argument(
        "sambody4d",
        type=Path,
        help="scores of benchmark_mupots_sambody4d.py score --json",
    )
    parser.add_argument(
        "kinesia_analysed", type=Path, help="the same with --frames analysed"
    )
    parser.add_argument(
        "sambody4d_analysed", type=Path, help="the same with --frames analysed"
    )
    parser.add_argument(
        "--calibrated",
        type=Path,
        help="analysed-frame scores of the runs given --focal: print placement",
    )
    parser.add_argument(
        "--panoptic",
        type=Path,
        help="scores of benchmark_panoptic.py --json: also draw the Panoptic figure",
    )
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "docs"
    )
    args = parser.parse_args()
    analysed = json.loads(args.kinesia_analysed.read_text())
    analysed["sambody4d"] = json.loads(args.sambody4d_analysed.read_text())["sambody4d"]
    every = {
        "kinesia": json.loads(args.kinesia.read_text())["kinesia"],
        "sambody4d": json.loads(args.sambody4d.read_text())["sambody4d"],
        "sam3d": analysed["sam3d"],  # it has no frames between the analysed ones
    }
    picks = draws(len(analysed["kinesia"]["per sequence"]))
    plot_pose(every, picks, args.out)
    plot_motion(analysed, picks, args.out)
    if args.calibrated:
        print_placement(analysed, json.loads(args.calibrated.read_text()), picks)
    if args.panoptic:
        plot_panoptic(json.loads(args.panoptic.read_text()), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
