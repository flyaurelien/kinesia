"""Draw the benchmark figure of the README from the score files.

    uv run --no-sync --with matplotlib python scripts/plot_benchmark.py \\
        docs/benchmark/kinesia-all.json docs/benchmark/sambody4d-all.json \\
        docs/benchmark/kinesia-analysed.json docs/benchmark/sambody4d-analysed.json \\
        docs/benchmark/panoptic.json docs/benchmark/trackid3x3.json \\
        docs/benchmark/bedlam.json docs/benchmark/fmpose3d-mupots.json \\
        docs/benchmark/fmpose3d-panoptic.json docs/benchmark/multihmr2-mupots.json \\
        docs/benchmark/multihmr2-panoptic.json [--out docs]

The score files are written by the ``benchmark_*.py`` scripts with ``--json``.
Kinesia's values are read from them; published values are copied from the
papers (``PUBLISHED_*`` below, each with its source). One figure,
``benchmark.png``, one panel per headline measure; each value is one run over
the whole test set, as the papers report it.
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
# DTO-Humans; InterMesh (arXiv 2605.04554) Table I;
# Luvizon et al. (arXiv 2301.05175) Table 1, universal ground truth.
PUBLISHED_3DPCK = {
    "LCR-Net": 53.8,
    "Mehta et al.": 65.0,
    "CRMH": 69.1,
    "ROMP": 69.9,
    "BEV": 70.2,
    "3DCrowdNet": 72.7,
    "SMAP": 73.5,
    "MUG": 78.0,
    "Luvizon et al.": 78.9,
    "Moon et al.": 81.8,
    "POTR-3D": 83.7,
    "Multi-HMR": 85.0,
    "Veges & Lorincz": 85.3,
    "DGG-HMR": 86.2,
    "MA-HMR": 87.0,
    "SAT-HMR": 89.0,
    "InterMesh": 89.9,
}

# MuPoTS-3D tracking IDF1, as DETRAM's
# Table 1b prints them (arXiv 2607.09089; ByteTrack and TRACE from TRACE's Table 2,
# where unannotated people are left out; T3DP and PHALP from PHALP's
# Table 2, counting everyone).
PUBLISHED_IDF1 = {
    "T3DP": 79.1,
    "PHALP": 81.4,
    "ByteTrack": 84.6,
    "TRACE": 93.4,
    "CoMotion": 95.9,
    "DETRAM": 97.4,
}

# CMU Panoptic MPJPE (mm) under CRMH's scoring code: CRMH Table 2, 3DCrowdNet
# Table 7; BEV's released predictions scored here with the same code.
PANOPTIC_CRMH_CODE = {"CRMH": 143.2, "3DCrowdNet": 127.6}
PANOPTIC_BEV_RESCORED = 127.5

# TrackID3x3 Indoor TI-HOTA: the dataset paper's Table 3 (CAMELTrack + rules)
# and RAM (arXiv 2603.19929) Table 2 (also CoMotion and 4DHumans).
PUBLISHED_TI_HOTA = {
    "4DHumans": 5.2,
    "CoMotion": 42.2,
    "RAM": 75.1,
    "CAMELTrack + rules": 85.5,
}

# BEDLAM, MaQ's 250-video 6 fps subset: MaQ (CVPR 2025) Table 2 (also SMPLer-X
# and Multi-HMR with ByteTrack); DETRAM (arXiv 2607.09089) Table 2 (also CoMotion).
PUBLISHED_BEDLAM_IDS = {
    "SMPLer-X + ByteTrack": 1660,
    "Multi-HMR + ByteTrack": 515,
    "MaQ": 128,
    "CoMotion": 885,
    "DETRAM": 37,
}
PUBLISHED_BEDLAM_MPJPE = {
    "SMPLer-X + ByteTrack": 119.2,
    "Multi-HMR + ByteTrack": 81.6,
    "MaQ": 79.9,
    "CoMotion": 55.4,
    "DETRAM": 48.7,
}

OURS = "#1f3f6e"  # Kinesia
RUN_HERE = "#8c8c8c"  # SAM-Body4D, Multi-HMR 2, FMPose3D and BEV's predictions, run here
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


def bars(ax, rows, unit, lower_better, slots=0, fmt="{:.1f}", log=False, title=""):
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
    if log:
        ax.set_xscale("log")
        ax.set_xlim(5, span * 6)
        at = lambda v: v * 1.15
    else:
        ax.set_xlim(0, span * 1.2)
        at = lambda v: v + span * 0.015
    for i, value in enumerate(values):
        ax.text(at(value), i, fmt.format(value), va="center", fontsize=6.5,
                fontweight="bold" if colours[i] == OURS else "normal")  # fmt: skip
    ax.set_ylim(len(rows) - 0.4 - max(slots, len(rows)), len(rows) - 0.4)
    ax.set_xlabel(unit)
    if title:
        ax.set_title(title, fontsize=7.5, loc="left", pad=3, style="italic")


def panel(ax, label: str) -> None:
    ax.text(-0.02, 1.01, label, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9, fontweight="bold")  # fmt: skip


def published(table: dict) -> list:
    return [(name, value, OTHERS) for name, value in table.items()]


def plot(scores: dict, out: Path) -> None:
    kinesia, sambody4d = (
        scores["kinesia_all"]["kinesia"],
        scores["sambody4d_all"]["sambody4d"],
    )
    motion, motion4d = (
        scores["kinesia_analysed"]["kinesia"],
        scores["sambody4d_analysed"]["sambody4d"],
    )
    panoptic = scores["panoptic"]["kinesia"]
    multihmr2 = scores["multihmr2_mupots"]["multihmr2"]
    bedlam = scores["bedlam"]
    filtered = "tracking, annotated people only"
    fig, axes = plt.subplot_mosaic(
        [["a", "b", "c"], ["a", "d", "e"], ["a", "f", "g"]],
        figsize=(7.2, 5.6),
        gridspec_kw={"width_ratios": [1.05, 1, 1], "wspace": 0.95, "hspace": 0.95},
    )
    bars(axes["a"], published(PUBLISHED_3DPCK) + [
        ("FMPose3D", scores["fmpose3d_mupots"]["fmpose3d"]["3DPCK_rel all"], RUN_HERE),
        ("Multi-HMR 2", multihmr2["3DPCK_rel all"], RUN_HERE),
        ("SAM-Body4D", sambody4d["3DPCK_rel all"], RUN_HERE),
        ("Kinesia", kinesia["3DPCK_rel all"], OURS),
    ], "3DPCK, all annotated people (%) $\\uparrow$", lower_better=False,
        title="MuPoTS-3D, 3D pose")  # fmt: skip
    axes["a"].set_xlim(0, 108)
    bars(axes["b"], published(PUBLISHED_IDF1) + [
        ("Multi-HMR 2", multihmr2[filtered]["IDF1"], RUN_HERE),
        ("SAM-Body4D", sambody4d[filtered]["IDF1"], RUN_HERE),
        ("Kinesia", kinesia[filtered]["IDF1"], OURS),
    ], "IDF1 (%) $\\uparrow$", lower_better=False, title="MuPoTS-3D, tracking")  # fmt: skip
    axes["b"].set_xlim(0, 118)
    bars(axes["c"], [
        ("Multi-HMR 2", multihmr2["Jitter (10 m/s^3)"], RUN_HERE),
        ("SAM-Body4D", motion4d["Jitter (10 m/s^3)"], RUN_HERE),
        ("Kinesia", motion["Jitter (10 m/s^3)"], OURS),
    ], "Jitter (10 m s$^{-3}$) $\\downarrow$", lower_better=True, slots=4,
        title="MuPoTS-3D, motion")  # fmt: skip
    truth = motion["Jitter of the ground truth (10 m/s^3)"]
    axes["c"].axvline(truth, color="black", linewidth=0.6, linestyle=(0, (3, 2)))
    axes["c"].text(truth, -1.4, " ground truth", fontsize=6.5, va="center")
    bars(axes["d"], published(PANOPTIC_CRMH_CODE) + [
        ("BEV", PANOPTIC_BEV_RESCORED, RUN_HERE),
        ("FMPose3D", scores["fmpose3d_panoptic"]["fmpose3d"]["CRMH protocol"][
            "MPJPE, mean of sequences (mm)"], RUN_HERE),
        ("Multi-HMR 2", scores["multihmr2_panoptic"]["multihmr2"]["CRMH protocol"][
            "MPJPE, mean of sequences (mm)"], RUN_HERE),
        ("Kinesia", panoptic["CRMH protocol"]["MPJPE, mean of sequences (mm)"], OURS),
    ], "MPJPE, CRMH code (mm) $\\downarrow$", lower_better=True, slots=6,
        title="CMU Panoptic, 3D pose")  # fmt: skip
    bars(axes["e"], published(PUBLISHED_TI_HOTA) + [
        ("Kinesia", scores["trackid3x3"]["summary"]["TI-HOTA"]["mean"], OURS),
    ], "TI-HOTA (%) $\\uparrow$", lower_better=False, slots=5,
        title="TrackID3x3, identity on court")  # fmt: skip
    bars(axes["f"], published(PUBLISHED_BEDLAM_IDS) + [
        ("Kinesia", bedlam[filtered]["IDs"], OURS),
    ], "ID switches, 250 videos (log) $\\downarrow$", lower_better=True, fmt="{:.0f}",
        log=True, title="BEDLAM, tracking")  # fmt: skip
    bars(axes["g"], published(PUBLISHED_BEDLAM_MPJPE) + [
        ("Kinesia", bedlam["MPJPE (mm)"], OURS),
    ], "MPJPE (mm) $\\downarrow$", lower_better=True, title="BEDLAM, 3D pose")  # fmt: skip
    for key in "abcdefg":
        panel(axes[key], f"({key})")
    fig.savefig(out / "benchmark.png")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    names = ("kinesia_all", "sambody4d_all", "kinesia_analysed", "sambody4d_analysed",
             "panoptic", "trackid3x3", "bedlam", "fmpose3d_mupots", "fmpose3d_panoptic",
             "multihmr2_mupots", "multihmr2_panoptic")  # fmt: skip
    for name in names:
        parser.add_argument(name, type=Path)
    parser.add_argument("--out", type=Path, default=Path("docs"))
    args = parser.parse_args()
    scores = {name: json.loads(getattr(args, name).read_text()) for name in names}
    paper_style()
    plot(scores, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
