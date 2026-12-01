"""Draw the benchmark figures of the README from the score files.

    uv run --no-sync --with matplotlib python scripts/plot_benchmark.py \\
        <kinesia-all.json> <sambody4d-all.json> \\
        <kinesia-analysed.json> <sambody4d-analysed.json> <panoptic.json> [--out docs]

The first four files are written by ``benchmark_mupots.py --json`` and
``benchmark_mupots_sambody4d.py score --json`` (``--frames all``, then
``--frames analysed``); the last by ``benchmark_panoptic.py --json``. The
figures set Kinesia beside the published values (``PUBLISHED_*`` below, each
with its source) and beside SAM-Body4D, run here with the same scoring code:

    benchmark-mupots.png    3DPCK (a), tracking HOTA (b) and IDF1 (c) on MuPoTS-3D
    benchmark-motion.png    temporal measures on MuPoTS-3D against SAM-Body4D,
                            with the ground truth's own jitter
    benchmark-panoptic.png  MPJPE on CMU Panoptic, grouped by scoring code

Values are means over the 20 sequences or 16 clips, as the tables of the
README give them; no interval is drawn, since the published values have none.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# MuPoTS-3D, 3DPCK "All" (missed people count as wrong), as published.
# Mehta et al. 2018 Table 1 (also LCR-Net); Moon et al. via SMAP Table 2;
# CRMH Table 3; ROMP, BEV and Multi-HMR (ViT-L, 896) Multi-HMR Table 5a;
# 3DCrowdNet Table 6; SMAP Table 2; Veges and Lorincz Table 1; POTR-3D
# Table 1; SAT-HMR Table 2; MUG (IJCV 2026) Table 3; DGG-HMR (ICML 2026)
# Table 1, 896 px; MA-HMR (CVPR 2026 Findings) Table 2, trained on
# DTO-Humans; InterMesh (arXiv 2605.04554) Table I.
PUBLISHED_3DPCK = {
    "LCR-Net": 53.8,
    "Mehta et al.": 65.0,
    "CRMH": 69.1,
    "ROMP": 69.9,
    "BEV": 70.2,
    "3DCrowdNet": 72.7,
    "SMAP": 73.5,
    "MUG": 78.0,
    "Moon et al.": 81.8,
    "POTR-3D": 83.7,
    "Multi-HMR": 85.0,
    "Veges & Lorincz": 85.3,
    "DGG-HMR": 86.2,
    "MA-HMR": 87.0,
    "SAT-HMR": 89.0,
    "InterMesh": 89.9,
}

# MuPoTS-3D tracking HOTA and IDF1, one figure for the dataset, as DETRAM's
# Table 1b prints them (arXiv 2607.09089; ByteTrack and TRACE from TRACE's Table 2,
# where unannotated people are left out; T3DP and PHALP from PHALP's
# Table 2, counting everyone).
PUBLISHED_HOTA = {
    "T3DP": 59.2,
    "PHALP": 59.4,
    "ByteTrack": 63.5,
    "TRACE": 65.3,
    "CoMotion": 69.2,
    "DETRAM": 71.3,
}
PUBLISHED_IDF1 = {
    "T3DP": 79.1,
    "PHALP": 81.4,
    "ByteTrack": 84.6,
    "TRACE": 93.4,
    "CoMotion": 95.9,
    "DETRAM": 97.4,
}

# CMU Panoptic MPJPE (mm), as published, by the scoring code the paper names.
# CRMH Table 2; 3DCrowdNet Table 7; BEV Table 2; the others name no code:
# ROMP via Multi-HMR Table 5a (HRNet-32); PSVT Table 3; Multi-HMR Table 5a;
# SAT-HMR Table 3; MUG Table 4; MoPO (arXiv 2605.09856) Table 2; Liu and
# Zhang (arXiv 2604.21712) Table 5; CoMHR (arXiv 2605.13854) Table I; SIAM
# (WACV 2026) Table 6, HRNet-W48; DGG-HMR Table 1, 896 px; MA-HMR Table 2,
# fine-tuned; InterMesh Table II.
PUBLISHED_PANOPTIC = {
    "CRMH code": {"CRMH": 143.2, "3DCrowdNet": 127.6},
    "BEV code": {"BEV": 109.5},
    "Code not named": {
        "ROMP": 128.2,
        "MUG": 117.2,
        "MoPO": 108.4,
        "PSVT": 105.7,
        "Liu & Zhang": 105.2,
        "CoMHR": 104.2,
        "SAT-HMR": 84.2,
        "SIAM": 80.6,
        "DGG-HMR": 79.2,
        "Multi-HMR": 77.3,
        "MA-HMR": 76.3,
        "InterMesh": 75.9,
    },
}

OURS = "#1f3f6e"  # Kinesia
RUN_HERE = "#8c8c8c"  # SAM-Body4D, run here
OTHERS = "#d0d0d0"  # published
TEXT = "#000000"


def paper_style() -> None:
    """Serif type, thin black axes, ticks inside: the look of a figure in a paper."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 2.5,
        "ytick.major.size": 0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })  # fmt: skip


def bars(
    ax,
    rows: list[tuple[str, float, str]],
    unit: str,
    lower_better: bool,
    slots: int = 0,
) -> None:
    """Horizontal bars, one per method, best at the top, value at the end;
    ``slots`` keeps the bar height of a panel with that many rows."""
    rows = sorted(rows, key=lambda r: r[1], reverse=lower_better)
    names = [r[0] for r in rows]
    values = [r[1] for r in rows]
    colours = [r[2] for r in rows]
    y = range(len(rows))
    ax.barh(y, values, height=0.68, color=colours, edgecolor="black", linewidth=0.4)
    ax.set_yticks(list(y), names)
    for tick, colour in zip(ax.get_yticklabels(), colours):
        if colour == OURS:
            tick.set_fontweight("bold")
    span = max(values)
    for i, value in enumerate(values):
        ax.text(value + span * 0.01, i, f"{value:.1f}", va="center", fontsize=6.5,
                fontweight="bold" if colours[i] == OURS else "normal")  # fmt: skip
    ax.set_xlim(0, span * 1.12)
    ax.set_ylim(len(rows) - 0.4 - max(slots, len(rows)), len(rows) - 0.4)
    ax.set_xlabel(unit)


def panel(ax, label: str) -> None:
    ax.text(
        -0.02, 1.01, label, transform=ax.transAxes, ha="right", va="bottom", fontsize=9
    )


def plot_mupots(kinesia: dict, sambody4d: dict, out: Path) -> None:
    fig, axes = plt.subplot_mosaic([["a", "b"], ["a", "c"]], figsize=(6.9, 3.6),
                                   gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.55, "hspace": 0.55})  # fmt: skip
    pose = [(name, value, OTHERS) for name, value in PUBLISHED_3DPCK.items()]
    pose += [
        ("SAM-Body4D", sambody4d["sambody4d"]["3DPCK_rel all"], RUN_HERE),
        ("Kinesia", kinesia["kinesia"]["3DPCK_rel all"], OURS),
    ]
    bars(
        axes["a"],
        pose,
        "3DPCK, all annotated people (%) $\\uparrow$",
        lower_better=False,
    )
    panel(axes["a"], "(a)")
    filtered = "tracking, annotated people only"
    for key, published, measure, label in (
        ("b", PUBLISHED_HOTA, "HOTA, combined over sequences", "HOTA (%) $\\uparrow$"),
        ("c", PUBLISHED_IDF1, "IDF1", "IDF1 (%) $\\uparrow$"),
    ):
        rows = [(name, value, OTHERS) for name, value in published.items()]
        rows += [
            ("SAM-Body4D", sambody4d["sambody4d"][filtered][measure], RUN_HERE),
            ("Kinesia", kinesia["kinesia"][filtered][measure], OURS),
        ]
        bars(axes[key], rows, label, lower_better=False)
        axes[key].set_xlim(0, 112)
        panel(axes[key], f"({key})")
    fig.savefig(out / "benchmark-mupots.png")
    plt.close(fig)


def plot_motion(kinesia: dict, sambody4d: dict, out: Path) -> None:
    measures = [
        ("Jitter (10 m/s^3)", "Jitter (10 m s$^{-3}$) $\\downarrow$"),
        ("Accel (m/s^2)", "Accel error (m s$^{-2}$) $\\downarrow$"),
        ("Foot sliding, ankles (mm)", "Foot sliding (mm) $\\downarrow$"),
        ("W-MPJPE100 (mm)", "W-MPJPE$_{100}$ (mm) $\\downarrow$"),
    ]
    fig, axes = plt.subplots(
        1, len(measures), figsize=(6.9, 1.55), gridspec_kw={"wspace": 0.35}
    )
    systems = [
        ("SAM-Body4D", sambody4d["sambody4d"], RUN_HERE),
        ("Kinesia", kinesia["kinesia"], OURS),
    ]
    for (key, label), ax, letter in zip(measures, axes, "abcd"):
        values = [table[key] for _, table, _ in systems]
        ax.bar(
            range(len(systems)),
            values,
            width=0.6,
            color=[c for *_, c in systems],
            edgecolor="black",
            linewidth=0.4,
        )
        ax.set_xticks(range(len(systems)), [name for name, *_ in systems])
        for tick, (_, _, colour) in zip(ax.get_xticklabels(), systems):
            if colour == OURS:
                tick.set_fontweight("bold")
        top = max(values)
        if key.startswith("Jitter"):
            truth = kinesia["kinesia"]["Jitter of the ground truth (10 m/s^3)"]
            ax.axhline(truth, color="black", linewidth=0.6, linestyle=(0, (3, 2)))
            ax.text(
                0.5,
                truth + top * 0.02,
                "ground truth",
                va="bottom",
                ha="center",
                fontsize=6,
            )
        for i, value in enumerate(values):
            ax.text(
                i,
                value + top * 0.02,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
            )
        ax.set_ylim(0, top * 1.18)
        ax.set_xlim(-0.6, 1.6)
        ax.tick_params(axis="y", length=2.5)
        ax.set_title(label, fontsize=7.5, pad=4)
        ax.text(
            -0.3, 1.02, f"({letter})", transform=ax.transAxes, fontsize=8.5, va="bottom"
        )
    fig.savefig(out / "benchmark-motion.png")
    plt.close(fig)


def plot_panoptic(scores: dict, out: Path) -> None:
    """One panel: the methods grouped by the scoring code their paper names."""
    ours = scores["kinesia"]
    kinesia = {
        "CRMH code": ours["CRMH protocol"]["MPJPE, mean of sequences (mm)"],
        "BEV code": ours["BEV protocol"]["MPJPE, all people (mm)"],
    }
    labels, values, colours, headers = [], [], [], []
    for group, published in PUBLISHED_PANOPTIC.items():
        rows = [(name, value, OTHERS) for name, value in published.items()]
        if group in kinesia:
            rows.append(("Kinesia", kinesia[group], OURS))
        headers.append((len(labels), group))
        labels.append("")
        values.append(0.0)
        colours.append("none")
        for name, value, colour in sorted(rows, key=lambda r: r[1]):
            labels.append(name)
            values.append(value)
            colours.append(colour)
    fig, ax = plt.subplots(figsize=(3.4, 4.1))
    y = [-i for i in range(len(labels))]
    ax.barh(y, values, height=0.68, color=colours, edgecolor=["none" if c == "none" else "black" for c in colours],
            linewidth=0.4)  # fmt: skip
    ax.set_yticks(y, labels)
    for tick, colour in zip(ax.get_yticklabels(), colours):
        if colour == OURS:
            tick.set_fontweight("bold")
    for yi, value, colour in zip(y, values, colours):
        if colour != "none":
            ax.text(value + 1.5, yi, f"{value:.1f}", va="center", fontsize=6.5,
                    fontweight="bold" if colour == OURS else "normal")  # fmt: skip
    for row, group in headers:
        ax.text(
            -2,
            -row,
            group,
            ha="right",
            va="center",
            fontsize=7,
            style="italic",
            transform=ax.transData,
        )
        if row:
            ax.axhline(
                -row + 0.5, color="black", linewidth=0.4, linestyle=(0, (1, 1.5))
            )
    ax.set_xlim(0, 160)
    ax.set_ylim(-len(labels) + 0.4, 0.6)
    ax.set_xlabel("MPJPE (mm) $\\downarrow$")
    fig.savefig(out / "benchmark-panoptic.png")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("kinesia_all", type=Path)
    parser.add_argument("sambody4d_all", type=Path)
    parser.add_argument("kinesia_analysed", type=Path)
    parser.add_argument("sambody4d_analysed", type=Path)
    parser.add_argument("panoptic", type=Path)
    parser.add_argument("--out", type=Path, default=Path("docs"))
    args = parser.parse_args()
    load = lambda path: json.loads(path.read_text())
    paper_style()
    plot_mupots(load(args.kinesia_all), load(args.sambody4d_all), args.out)
    plot_motion(load(args.kinesia_analysed), load(args.sambody4d_analysed), args.out)
    plot_panoptic(load(args.panoptic), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
