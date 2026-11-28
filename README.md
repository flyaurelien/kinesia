<h1 align="center">Kinesia</h1>

<p align="center"><b>Multi-person 3D motion capture from a single, fixed-camera video.</b></p>

<p align="center">
  <a href="https://github.com/flyaurelien/kinesia/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/flyaurelien/kinesia/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: CC0-1.0" src="https://img.shields.io/badge/license-CC0--1.0-lightgrey.svg"></a>
  <a href="#4-evaluation"><img alt="MuPoTS-3D: 3DPCK 93.4" src="https://img.shields.io/badge/MuPoTS--3D-3DPCK%2093.4-2b7bba.svg"></a>
</p>

<p align="center">
  <img src="docs/demo.webp" width="100%" alt="Left: a night streetball game in which every player's mask is outlined and numbered. Right: the same players reconstructed as 3D bodies in one scene, in the same colours, while the camera slowly orbits.">
</p>

<p align="center"><sub>
One fixed camera, 18 s at 1080p, up to 13 players at a time, each rebuilt in 3D on one shared floor.
Source video by Khanh Hoang Minh on
<a href="https://www.pexels.com/video/a-group-of-people-playing-basketball-at-night-19570048/">Pexels</a>.
</sub></p>

## Abstract

Recent foundation models reconstruct a 3D human body from one image
([SAM 3D Body](https://github.com/facebookresearch/sam-3d-body)) and follow
objects through a video ([SAM 3.1](https://github.com/facebookresearch/sam3)),
but neither gives motion capture: bodies jitter from frame to frame, feet
slide, every person floats at their own guessed depth, and identities are
lost when people cross. Kinesia is an open-source pipeline that turns these
per-image models into a video system. It follows everyone in a clip, keeps
one identity per person through occlusions, places all bodies on one shared
floor, and solves each trajectory under foot contact and gravity. No model is
trained or fine-tuned.

On **MuPoTS-3D** and **CMU Panoptic**, scored with published measures
against the same analysis without its video stage, per-frame accuracy stays
that of the body model (93.4 3DPCK on MuPoTS-3D with a missed person counted
as wrong; best published on that count: 89.9) while acceleration error falls
by 23% and 51%, jitter by 83% and 81% and foot sliding by 77% and 73%.
Absolute placement is the weak point: it depends on an estimated focal
length, and the video stage makes it slightly worse (3DPCK_abs −3 points,
MRPE +29 mm on MuPoTS-3D). Analysis takes about 0.8 s per frame on one NVIDIA
A100 with four people in the picture. The result opens in a web viewer with
per-person distance, speed, jumps and joint angles, exported as CSV or JSON.

## Contents

1. [Examples](#1-examples)
2. [Quick start](#2-quick-start)
3. [Method](#3-method)
4. [Evaluation](#4-evaluation)
5. [Compute](#5-compute)
6. [Using Kinesia](#6-using-kinesia)
7. [Limitations](#7-limitations)
8. [Models, citation and license](#8-models-citation-and-license)

## 1. Examples

<table>
<tr>
<td width="50%"><img src="docs/dance-solo.webp" width="100%" alt="A dancer on a basketball court at night (left) and her 3D body orbiting (right)."></td>
<td width="50%"><img src="docs/dance-group.webp" width="100%" alt="Five dancers on a court at night (left) and their five 3D bodies in their own colours (right)."></td>
</tr>
<tr>
<td><sub><b>Street dance, solo.</b> Fast turns and kicks; the figures painted on the wall are left out.</sub></td>
<td><sub><b>Street dance, five dancers.</b> Each keeps one identity for the whole clip.</sub></td>
</tr>
<tr>
<td><img src="docs/football.webp" width="100%" alt="An amateur football game with about fifteen players in bibs (left) and the players as 3D bodies (right)."></td>
<td><img src="docs/cooking.webp" width="100%" alt="A cook mixing a batter behind a kitchen counter (left) and his full 3D body, legs included (right)."></td>
</tr>
<tr>
<td><sub><b>Amateur football, about fifteen players</b> crossing, hiding each other and leaving the picture.</sub></td>
<td><sub><b>Cooking.</b> The counter hides the legs: the body model predicts them.</sub></td>
</tr>
<tr>
<td><img src="docs/sprint-start.webp" width="100%" alt="Two sprinters leaving the starting position on a track (left) and their two 3D bodies (right)."></td>
<td><img src="docs/squat-coaching.webp" width="100%" alt="A woman squatting with a barbell while her coach watches from behind (left) and both 3D bodies (right)."></td>
</tr>
<tr>
<td><sub><b>Sprint start.</b> Two athletes, each with their own joint angles and speed.</sub></td>
<td><sub><b>Barbell squat.</b> Knee and hip flexion through every repetition; the coach is half hidden.</sub></td>
</tr>
</table>

<sub>Source videos from Mixkit and Pexels; credits in [section 8](#8-models-citation-and-license).</sub>

## 2. Quick start

After cloning, three commands, the same on Linux, Windows and macOS. Setup looks at the
machine and installs what it can run:

```bash
git clone https://github.com/flyaurelien/kinesia.git && cd kinesia
uv sync --frozen        # Python 3.12 virtual environment in .venv, from the lock file
uv run kinesia setup    # models, GPU packages when a CUDA GPU is found, web app; ends with a report
uv run kinesia app      # http://127.0.0.1:4001
```

| Machine | View analyses, build 3D scenes | Analyse a new video |
| --- | :---: | :---: |
| Linux, NVIDIA GPU with 32 GB or more | yes | yes (tested: A100 40 GB) |
| Windows, NVIDIA GPU with 32 GB or more | yes | expected, not yet tested; WSL2 is the safer route |
| macOS, or any machine without an NVIDIA GPU | yes | no |

Analysing a video needs CUDA: SAM 3.1's tracker and SAM 3D Body's body model
do not run on Apple's Metal backend today (MoGe-2 and DINOv3 do). On such a
machine `kinesia setup` installs the viewer and the scene build only, and
`kinesia doctor` says so; analyses made on a GPU machine can be copied into
`output/` and opened there.

**Requirements:** [`uv`](https://docs.astral.sh/uv/), `git`, `ffmpeg` and
Node.js 24 on the `PATH`. SAM 3.1 and SAM 3D Body are gated: accept their
licenses on Hugging Face ([facebook/sam3.1](https://huggingface.co/facebook/sam3.1),
[facebook/sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3))
and run `uv run hf auth login` before `kinesia setup`.

Choose **New analysis**, drop a video, and the page follows the analysis
(prepare, tracking, camera, bodies, appearance, 3D scene) and opens the
viewer when it is ready. The same from the command line:

```bash
uv run kinesia new input/match.mp4 --name "Sunday match"   # prints the run id
uv run kinesia process <run-id>                            # GPU stages, then the 3D scene
```

## 3. Method

```mermaid
flowchart LR
    A[Video] --> B["SAM 3.1<br/>masks of everyone,<br/>followed through the clip"]
    B --> C["MoGe-2<br/>focal length"]
    C --> D["SAM 3D Body<br/>one body per person<br/>and frame"]
    D --> E["DINOv3<br/>appearance"]
    E --> F["Scene build (CPU)<br/>identities · floor · contact and flight · foot lock"]
    F --> G["Web viewer<br/>and measurements"]
```

The four models run once, in that order, on the GPU. Everything Kinesia adds
is in the scene build, which is deterministic and needs only the CPU:

1. **Identities.** SAM 3.1 follows each mask with its video memory. Masks
   that slide onto someone else during an occlusion are cut where they
   change; pieces are joined again by appearance (DINOv3 features of head,
   torso and legs, and clothing colours), with a score calibrated on each
   video: the same mask seconds apart is one person, two people seen together
   are two. Never two people seen at once, never faster than a sprint.
2. **One body shape per person**, the median over their clearest views, and
   joint rotations filtered without lag (One Euro filter).
3. **One shared floor.** A single camera judges depth poorly. One floor is
   fitted under everybody's feet and each person is slid along their camera
   ray until their feet meet it: their image does not move, only the depth
   error goes away.
4. **Contact and flight.** Each person's path is solved once for the whole
   clip, as a least-squares problem: close to the image, planted feet held
   still, constant velocity across the floor and free fall while airborne.
5. **Foot lock.** Legs are bent by inverse kinematics so that planted feet
   hold one spot and never sink into the floor.
6. **Cleaning.** Spectators whose feet never reach the floor, figures painted
   on walls and masks that swallow a neighbour are left out.

## 4. Evaluation

### 4.1 What is compared, and how

Kinesia is SAM 3D Body plus a video stage (the scene build of section 3), so
the evaluation asks what that stage adds. Three systems are run here, end to
end on the raw videos, without ground-truth boxes or tuning, and scored by
the same code: Kinesia itself and two others.

- **Kinesia without its video stage (SAM 3D Body on each frame)**: the same
  detections and focal length, each analysed frame on its own. It is an
  ablation that isolates what the video stage adds, not a published
  baseline: Meta publishes no MuPoTS-3D, CMU Panoptic or temporal number for
  SAM 3D Body. Tables call it *no video stage*.
- **SAM-Body4D** ([Gao et al., 2025](https://arxiv.org/abs/2512.08406),
  MuPoTS-3D only): the closest open-source pipeline on the same models. Its
  authors publish no numbers; SAM 3.1 stands in for its gated SAM 3 checkpoint.

Every measure is one that published papers report, ported from its reference
implementation (protocol below). Intervals are 95% bootstrap intervals over
the 20 sequences of MuPoTS-3D or the 16 clips of CMU Panoptic (10,000
resamples); differences are paired. Kinesia analyses at most 30 frames per
second and interpolates in between: on MuPoTS-3D, pose and tracking are
scored on every frame, the *no video stage* rows, placement and all temporal
measures on the analysed frames (scored that way, Kinesia gets 93.5 3DPCK).

### 4.2 Main results

All the measures in one place, each as its source paper defines it;
sections 4.3 and 4.4 give the intervals and the detail. "–": not published,
or not applicable. Bold: best value in the column; values marked c, f or h
are counted on a different set of people or joints and are left out of
that choice.

**Table 1. MuPoTS-3D** (20 sequences, 2 or 3 annotated people).

| Method | 3DPCK ↑ | 3DPCK matched ↑ | MPJPE ↓ | PA-MPJPE ↓ | 3DPCK_abs ↑ | MRPE ↓ | N-MRPE ↓ | PCOD ↑ | Accel ↓ | Jitter ↓ | Foot sliding ↓ | IDs ↓ | MOTA ↑ | IDF1 ↑ | HOTA ↑ᵍ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Published, pose and placement* | | | | | | | | | | | | | | | |
| LCR-Net | 53.8 | 62.4 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| Mehta et al. | 65.0 | 69.8 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| CRMH | 69.1 | 72.2 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| ROMP | 69.9 | 72.2 | – | – | – | 1688 | – | 91.2 | – | – | – | – | – | – | – |
| BEV | 70.2 | 75.2 | – | – | – | 1884 | – | 91.3 | – | – | – | – | – | – | – |
| 3DCrowdNet | 72.7 | 73.3 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| SMAP | 73.5 | 80.5 | – | – | 38.7 | – | – | 97.0 | – | – | – | – | – | – | – |
| Moon et al. | 81.8 | 82.5 | – | – | 31.8 | – | – | 92.6 | – | – | – | – | – | – | – |
| POTR-3D | 83.7 | – | – | – | **50.9**ᵃ | – | – | – | – | – | – | – | – | – | – |
| Multi-HMR | 85.0 | 89.3 | – | – | – | 1125ᵇ | – | 95.1ᵇ | – | – | – | – | – | – | – |
| Veges & Lorincz | 85.3ᶠ | – | 103ᶠ | – | – | 252ᶠ | 221ᶠ | – | – | – | – | – | – | – | – |
| Luvizon et al. | – | – | – | – | – | **266** | – | – | – | – | – | – | – | – | – |
| SAT-HMR | 89.0 | 90.1 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| InterMesh | 89.9 | 90.3 | – | – | – | – | – | – | – | – | – | – | – | – | – |
| NLF-L | – | **95.5** | 54.9ʰ | – | – | – | – | – | – | – | – | – | – | – | – |
| *Published, tracking* | | | | | | | | | | | | | | | |
| T3DPᶜ | – | – | – | – | – | – | – | – | – | – | – | 38 | 62.1 | 79.1 | 59.2 |
| PHALPᶜ | – | – | – | – | – | – | – | – | – | – | – | 22 | 66.2 | 81.4 | 59.4 |
| ByteTrack | – | – | – | – | – | – | – | – | – | – | – | 15 | 73.3 | 84.6 | 63.5 |
| TRACE | – | – | – | – | – | – | – | – | – | – | – | **0** | 86.9 | 93.4 | 65.3 |
| *Run here* | | | | | | | | | | | | | | | |
| SAM-Body4D (SAM 3.1) | 92.9 | 93.8 | 94.3 | 63.3 | 5.0 | 384 | 212 | 99.3 | 22.5 | 222 | 28.2 | **0** | 98.3 | 99.2 | 80.7 |
| SAM 3D Body, each frameᵈ | **93.6** | 93.7 | **93.1** | **62.2** | 10.9 | 374 | **199** | **99.4** | 19.8 | 123 | 17.0 | **0** | **99.8** | **99.9** | **82.4** |
| **Kinesia** | 93.4 | 93.6 | 94.2 | 63.7 | 7.9 | 404ʲ | 212ʲ | **99.4** | **15.3** | **21** | **3.8** | **0** | **99.8** | **99.9** | 82.1 |
| *Ground truth's own jitter* | | | | | | | | | | 61 | | | | | |

Units: 3DPCK and 3DPCK_abs in % of joints within 150 mm (3DPCK counts a
missed person as wrong, "matched" only the detected ones); MPJPE, PA-MPJPE,
MRPE, N-MRPE and foot sliding in mm; PCOD in %; Accel in m/s²; Jitter in 10 m/s³.
Placement and 3DPCK_abs on matched people. Tracking follows TRACE, which
leaves out the unannotated bystanders "for a fair comparison": a track
counts if its box covers an annotated person (IoU ≥ 0.5) in at least half
of its frames, against the boxes of T3DP and PHALP.

ᵃ All people, a stricter count than matched people.

ᵇ Without the camera; 514 and 97.9 with it. ROMP and BEV are without it.

ᶜ All the people in the picture, the unannotated bystanders counted as
false positives. Counted that way, Kinesia scores 0, 42.9, 77.8 and 66.0
and SAM-Body4D 0, 60.3, 83.2 and 69.1.

ᵈ Kinesia without its video stage: SAM 3D Body on each analysed frame,
with the same detections, scored on the analysed frames.

ʲ Focal length estimated from the image, as Kinesia runs by default. Given
the camera's focal length (`--focal`), Kinesia scores 22.2 on 3DPCK_abs,
248 on MRPE and 188 on N-MRPE (section 4.3).

ᶠ All poses, the occluded ones included; on detected poses only: 86.8, 100
and 225, and N-MRPE 189 on visible poses.

ᵍ One figure for the whole dataset, as published; section 4.3 gives the
mean of sequences with intervals. Published values are on each system's own
boxes, the rows run here on boxes drawn the same way for all, a choice that
moved HOTA by 4 to 5.5 points here.

ʰ NLF-L predicts the benchmark's own joints; this gap includes the
difference in joint definitions.

**Table 2. CMU Panoptic** (4 sequences, 16 clips, 3 to 7 people).

| Method | MPJPE, CRMH code ↓ | MPJPE, BEV code ↓ | MPJPE, code not named ↓ | PA-MPJPE ↓ | MRPE ↓ | PCOD ↑ | Accel ↓ | Jitter ↓ | Foot sliding ↓ | IDs ↓ | MOTA ↑ | IDF1 ↑ | HOTA ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Published* | | | | | | | | | | | | | |
| CRMH | 143.2 | – | – | – | – | – | – | – | – | – | – | – | – |
| ROMP | – | – | 128.2ⁱ | – | 679 | 97.1 | – | – | – | – | – | – | – |
| 3DCrowdNet | 127.6 | – | – | – | – | – | – | – | – | – | – | – | – |
| BEV | 127.5ᵉ | 109.5 | – | – | 673 | 91.2 | – | – | – | – | – | – | – |
| PSVT | – | – | 105.7 | – | – | – | – | – | – | – | – | – | – |
| SAT-HMR | – | – | 84.2 | – | – | – | – | – | – | – | – | – | – |
| Multi-HMR | – | – | 77.3 | – | 355ᵇ | 98.5ᵇ | – | – | – | – | – | – | – |
| InterMesh | – | – | **75.9** | – | – | – | – | – | – | – | – | – | – |
| *Run here* | | | | | | | | | | | | | |
| SAM 3D Body, each frameᵈ | **92.6** | **72.2** | – | **55.0** | **294** | 99.5 | 8.6 | 80.5 | 12.9 | 10 | 98.1 | 98.9 | **85.3** |
| **Kinesia** | 93.8 | 73.4 | – | 55.9 | 302 | **99.8** | **4.2** | **15.0** | **3.4** | **1** | **98.2** | **99.1** | 84.2 |
| *Ground truth's own jitter* | | | | | | | | 11.0 | | | | | |

MPJPE under CRMH's code is the mean of the four sequences, under BEV's the
mean over all people (a miss costs 150 mm). PA-MPJPE, the temporal measures
and tracking are scored here only; no paper publishes them on this test set.

ᵇ Without the camera; 110 and 99.5 with it. ROMP and BEV are without it.

ᵈ Kinesia without its video stage: SAM 3D Body on each analysed frame,
with the same detections.

ᵉ BEV's released predictions, scored here with CRMH's code.

ⁱ ROMP with its HRNet-32 backbone, the value BEV and Multi-HMR quote.

### 4.3 MuPoTS-3D

[MuPoTS-3D](https://vcai.mpi-inf.mpg.de/projects/SingleShotMultiPerson/)
(Mehta et al., 3DV 2018): 20 sequences from one camera, 2 or 3 annotated
people who hide each other, 8,370 frames, markerless multi-view ground truth.

<p align="center"><img src="docs/benchmark-pose.png" width="80%" alt="Bar chart of 3DPCK on MuPoTS-3D. Run here: Kinesia 93.4, Kinesia without its video stage 93.6, SAM-Body4D 92.9. Published: InterMesh 89.9, SAT-HMR 89.0, Veges and Lorincz 85.3, Multi-HMR 85.0, POTR-3D 83.7, Moon et al. 81.8, SMAP 73.5, 3DCrowdNet 72.7, BEV 70.2, ROMP 69.9, CRMH 69.1, Mehta et al. 65.0, LCR-Net 53.8."></p>

**Pose** (official protocol, joints within 15 cm; "All" counts a missed person as wrong).

| Method | 3DPCK All ↑ | Matched ↑ | Hidden joints ↑ | MPJPE ↓ (mm) | PA-MPJPE ↓ (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| SAT-HMR | 89.0 | 90.1 | – | – | – |
| InterMesh | 89.9 | 90.3 | – | – | – |
| NLF-L | – | 95.5 | – | 54.9 | – |
| SAM-Body4D (SAM 3.1) | 92.9 [90.6, 94.7] | 93.8 | 87.2 | 94.3 | 63.3 |
| *No video stage* | 93.6 [92.3, 94.8] | 93.7 | 89.1 | 93.1 | 62.2 |
| **Kinesia** | 93.4 [92.2, 94.6] | 93.6 | 89.7 | 94.2 | 63.7 |

The three rows built on SAM 3D Body are within each other's intervals and
3.0 to 3.7 points above the best published "All" value. NLF-L, trained on
MuCo-3DHP and predicting the benchmark's own joints, is ahead on detected
people (95.5) and by 39 mm on MPJPE, a gap that includes the difference in
joint definitions. Against *no video stage*, Kinesia moves 3DPCK by −0.10
point [−0.38, +0.20], MPJPE by +1.1 mm [−0.1, +2.3], PA-MPJPE by +1.5 mm
[+1.1, +1.8] and hidden joints by +0.7 point [+0.3, +1.1]. It finds 99.8% of
the annotated people.

<p align="center"><img src="docs/benchmark-motion.png" width="80%" alt="Change of each measure on MuPoTS-3D against Kinesia without its video stage, with 95% intervals. Kinesia: foot sliding minus 77%, Accel minus 23%, MPJVE minus 13%, jitter minus 83%, W-MPJPE100 plus 4%, WA-MPJPE100 minus 2%, RTE plus 9%, MPJPE plus 1%, PA-MPJPE plus 2%. SAM-Body4D: plus 66%, plus 13%, plus 8%, plus 80%, plus 12%, plus 10%, plus 27%, plus 1%, plus 2%. The ground truth's own jitter stands at minus 51%."></p>

**Temporal quality** (30 fps; mean over sequences [95% interval]).

| Measure ↓ | *No video stage* | SAM-Body4D | **Kinesia** | Kinesia − *no video stage* |
| --- | ---: | ---: | ---: | ---: |
| Accel (m/s²) | 19.8 [17.0, 22.6] | 22.5 [19.4, 25.6] | 15.3 [12.6, 18.0] | −4.6 [−5.5, −3.7] |
| MPJVE, pelvis-centred (mm/frame) | 18.1 [15.8, 20.4] | 19.5 [17.1, 21.9] | 15.8 [13.6, 18.0] | −2.3 [−2.7, −1.8] |
| Jitter (10 m/s³) | 123 [96, 155] | 222 [177, 277] | 21 [18, 25] | −102 [−132, −77] |
| Foot sliding, ankles (mm) | 17.0 [12.8, 22.1] | 28.2 [19.8, 38.6] | 3.8 [3.1, 4.8] | −13.1 [−17.9, −9.4] |
| W-MPJPE100 (mm) | 122 [107, 138] | 137 [118, 161] | 127 [115, 142] | +5 [−10, +19] |

Accel falls by 23%, MPJVE by 13%, foot sliding by 77% and jitter by 83%;
W-MPJPE100 and RTE (figure) are not improved. The ground truth, a markerless
capture, has a jitter of 61 [51, 71] on the same frames: Kinesia's 21 is
below it, so part of that gain is smoothing below the annotation's noise.

**Absolute placement** (matched people, analysed frames; focal length estimated from the image, or each sequence's own, fitted from its annotations and given through `--focal`).

| Method | 3DPCK_abs ↑ | PCK_root, 15 cm ↑ | MRPE ↓ (mm) | N-MRPE ↓ (mm) | PCOD ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| SMAP | 38.7 | 45.5 | – | – | 97.0 |
| POTR-3D (all people) | 50.9 | – | – | – | – |
| Multi-HMR, no camera · camera given | – | – | 1125 · 514 | – | 95.1 · 97.9 |
| Luvizon et al. | – | – | 266 | – | – |
| Veges & Lorincz, all · detected poses | – | – | 252 · 225 | 221 · – | – |
| *estimated focal:* | | | | | |
| SAM-Body4D (SAM 3.1) | 5.0 [2.3, 8.2] | 5.1 [2.3, 8.5] | 384 [326, 448] | 212 [178, 246] | 99.3 |
| *No video stage* | 10.9 [4.7, 18.2] | 13.6 [6.1, 22.2] | 374 [296, 459] | 199 [169, 232] | 99.4 |
| **Kinesia** | 7.9 [3.2, 14.1] | 8.2 [3.5, 13.6] | 404 [322, 491] | 212 [179, 248] | 99.4 |
| *calibrated focal:* | | | | | |
| *No video stage* | 30.5 [19.7, 42.5] | 33.6 [21.1, 47.5] | 220 [187, 253] | 173 [142, 203] | 99.4 |
| **Kinesia** | 22.2 [13.5, 32.4] | 23.3 [13.8, 34.7] | 248 [210, 285] | 188 [157, 220] | 99.3 |

With the estimated focal, Kinesia's 3DPCK_abs is a fifth of SMAP's, and its
MRPE is behind Veges & Lorincz and Luvizon et al., ahead of Multi-HMR. The
calibrated focal takes 156 mm off MRPE [−230, −87], to the level of the best
published values, and leaves pose and temporal measures unchanged; Kinesia's
3DPCK_abs stays below half of POTR-3D's. Against its per-frame input, the
video stage lowers 3DPCK_abs in both blocks (−3.0 points [−6.3, −0.2]; −8.3
[−15.4, −2.4]) and raises MRPE with the estimated focal (+29 mm [+6, +55]);
with the calibrated one the difference, +28 mm [−5, +64], is not significant.
N-MRPE rescales each sequence by one factor, the scale a single image
cannot give: Kinesia's 212 mm, with the estimated focal, is then at the
level of Veges & Lorincz's 221, which lies inside its interval. About half of
the placement error is therefore one scale per scene, from the focal length and
depth estimated from the image, rather than people misplaced against each
other, which PCOD (99.4%) also shows.

**Tracking** (protocol and ground-truth boxes of T3DP and PHALP; same boxes for every system run here; HOTA: mean over sequences).

| Method | IDs ↓ | MOTA ↑ | IDF1 ↑ | HOTA ↑ |
| --- | ---: | ---: | ---: | ---: |
| T3DP | 38 | 62.1 | 79.1 | 59.2 |
| PHALP | 22 | 66.2 | 81.4 | 59.4 |
| SAM-Body4D (SAM 3.1) | 0 | 60.3 | 83.2 | 69.3 [65.4, 73.2] |
| **Kinesia** | 0 | 42.9 | 77.8 | 67.5 [63.9, 71.0] |
| **Kinesia**, `--first-people` | 0 | 56.2 | 82.0 | 69.8 [66.4, 73.3] |
| ByteTrack, annotated people only (TRACE) | 15 | 73.3 | 84.6 | 63.5 |
| TRACE, annotated people only | 0 | 86.9 | 93.4 | 65.3 |
| SAM-Body4D, annotated people only | 0 | 98.3 | 99.2 | 80.4 [77.9, 82.4] |
| **Kinesia**, annotated people only | 0 | 99.8 | 99.9 | 81.7 [80.3, 83.1] |

No system run here swaps two identities, and no HOTA difference between them
is significant (Kinesia − SAM-Body4D: −1.8 [−4.8, +1.5]; annotated people
only: +1.4 [−0.1, +3.4]; *no video stage* scores 67.0 and 82.0). Published
HOTA values are single figures for the dataset, on each system's own boxes:
computed that way ours are 66.0 (Kinesia), 68.9 (`--first-people`) and 69.1
(SAM-Body4D), and box drawing alone moved HOTA by 4 to 5.5 points here, so
the gap to T3DP and PHALP is indicative only. Kinesia follows everyone in
the picture and the protocol counts the unannotated as false positives
(precision 64%), which puts its MOTA and IDF1 below T3DP, PHALP and
SAM-Body4D. `--first-people`, like SAM-Body4D, follows only the people of
the first frame (precision 70%).

### 4.4 CMU Panoptic

The multi-person test set of the
[Panoptic studio](https://github.com/CMU-Perceptual-Computing-Lab/panoptic-toolbox)
(Zanfir et al., CVPR 2018): four social scenes, 3 to 7 people, two fixed HD
cameras, 16 clips of 600 frames. Two published scoring codes give different
numbers: CRMH's gives each annotated person the nearest prediction in 3D, at
no cost for a miss; BEV's matches people in 2D and counts a miss as 150 mm.
Both are ported: BEV's released predictions score its published 109.5 mm
under its own code and 127.5 mm under CRMH's. Only CRMH and 3DCrowdNet
(CRMH's code) and BEV (its own) name the code behind their numbers.

<p align="center"><img src="docs/benchmark-panoptic.png" width="80%" alt="Top: MPJPE on CMU Panoptic. CRMH protocol: CRMH 143.2, 3DCrowdNet 127.6, Kinesia without its video stage 92.6, Kinesia 93.8. BEV protocol: BEV 109.5, Kinesia without its video stage 72.2, Kinesia 73.4. Scoring code not named: ROMP 128.2, PSVT 105.7, SAT-HMR 84.2, Multi-HMR 77.3, InterMesh 75.9. Bottom: change against Kinesia without its video stage over the 16 clips: foot sliding minus 73%, Accel minus 51%, MPJVE minus 36%, jitter minus 81% with the ground truth's own jitter at minus 86%, W-MPJPE100 plus 11%, WA-MPJPE100 minus 1%, RTE plus 5%, PA-MPJPE plus 2%."></p>

MPJPE is 93.8 mm under CRMH's code (mean of the four sequences) and 73.4 mm
under BEV's (mean over all people): 1.1 and 1.2 mm worse than *no video
stage*, 34 mm ahead of 3DCrowdNet and 36 mm ahead of BEV. The three best
published values (InterMesh 75.9, Multi-HMR 77.3, SAT-HMR 84.2) come from
papers that do not name their scoring code: Kinesia is 9.6 to 17.9 mm behind
them if they were scored the CRMH way, 2.5 to 10.8 mm ahead if the BEV way.

| Mean of the four sequences | *No video stage* | **Kinesia** | Change over the 16 clips |
| --- | ---: | ---: | ---: |
| Accel (m/s²) ↓ | 8.6 | 4.2 | −51% [−54, −48] |
| MPJVE, pelvis-centred (mm/frame) ↓ | 6.7 | 4.3 | −36% [−39, −33] |
| Jitter (10 m/s³) ↓ | 80.5 | 15.0 | −81% [−84, −79] |
| Foot sliding, ankles (mm) ↓ | 12.9 | 3.4 | −73% [−76, −71] |
| W-MPJPE100 (mm) ↓ | 99.2 | 110.9 | +11% [−9, +38] |

No paper publishes temporal or tracking numbers on this test set, so these
compare the two rows only. The ground truth comes from 480 views and its own
jitter is 11.0: Kinesia comes close to that level and stays above it.
W-MPJPE100 is worse on average because of one clip (136 → 329 mm). Identity
switches fall from 10 (8 of them in one clip) to 1, MOTA and IDF1 move from
98.1 and 98.9 to 98.2 and 99.1, and HOTA (mean of clips) from 85.3 to 84.2
(−1.1 [−1.7, −0.5]). MRPE is 302 mm (*no video stage*: 294), about a third
of it from the estimated focal; Multi-HMR reports 355 mm without the camera,
110 with it.

### 4.5 What the numbers say

- **Per-frame accuracy is the body model's.** Kinesia keeps it within about
  1 mm of MPJPE and 0.1 point of 3DPCK; PA-MPJPE is 0.9 to 1.5 mm worse.
- **The video stage improves temporal quality** on both benchmarks, hidden
  joints on MuPoTS-3D, and identity switches on Panoptic (10 to 1, for 1
  point of HOTA).
- **Part of the jitter gain on MuPoTS-3D is smoothing below annotation
  noise**; on Panoptic it stops just above the ground truth's level.
- **Absolute placement is the weak point, and the video stage makes it
  slightly worse.** About half of MRPE is one scale per scene: with it
  removed (N-MRPE) or the focal length given, Kinesia reaches published
  levels; 3DPCK_abs stays below them, and W-MPJPE100 and RTE are not
  improved.
- **Tracking on MuPoTS-3D does not separate the systems run here.** With
  the unannotated bystanders left out, as TRACE does, none of them swaps an
  identity and all are ahead of the published values; counted as false
  positives, the bystanders Kinesia follows lower its MOTA and IDF1.
- **On Panoptic, the rank against the best published methods depends on a
  scoring code their papers do not name.**

<details>
<summary><b>Protocol and sources</b></summary>

- **MuPoTS-3D pose**: 17 joints from the body mesh as for SMPL-based methods
  (Meta's MHR-to-SMPL map, then SPIN's Human3.6M regressor). Port of the
  official `mpii_mupots_multiperson_eval.m` (2D matching at 40 px, bones
  rescaled to the true lengths, 14 joints, 150 mm; 3DPCK_abs with
  `is_relative=0`). MPJPE and PA-MPJPE: metric skeleton, matched people, no
  rescaling. PCK_root and PCOD follow SMAP's `mupots_smap.m` and
  `cal_ordinal.m`; MRPE is Moon et al.'s eq. 5; N-MRPE is Veges & Lorincz's
  `optimal_scaling` over all the joints of a sequence, then MRPE.
- **Temporal measures**: Accel, Jitter, foot sliding, W-/WA-MPJPE100 and RTE
  are ports of WHAM's and GVHMR's `eval_utils.py`; MPJVE is POTR-3D's eq. 2 as a
  first difference (VideoPose3D). Deviations forced by the datasets: the 14
  annotated joints stand for the 24 SMPL joints, the ankles for the foot
  vertices, and scores are averaged per sequence. A difference never spans a
  frame where the person is missed. POTR-3D's MPJVE (10.9, no frame rate
  stated) and Luvizon et al.'s jitter (7.5 mm, formula not printed) are not
  set beside these values.
- **Tracking**: py-motmetrics (IoU matching) for IDs, MOTA and IDF1,
  TrackEval for HOTA; every box spans the person's 17 projected joints, 10%
  wider. "Annotated people only" keeps a track whose box covers an annotated
  person (IoU ≥ 0.5) in at least half of its frames; TRACE keeps, for each
  annotated person, the track of highest IoU, and applies the same filter
  to ByteTrack.
- **CMU Panoptic**: ports of CRMH's `PanopticEvalHandler` (17 joints, mean
  of the four sequences) and BEV's `eval_cmu_panoptic.py` (14 joints, mean
  over all people), on the annotations released with CRMH. 3DCrowdNet's
  appendix names CRMH's code; SAT-HMR cites PSVT, ROMP and BEV for its
  protocol, PSVT cites VIBE, ROMP and BEV. The other measures use Panoptic's
  own joints and person ids.
- **SAM-Body4D** ([code](https://github.com/gaomingqi/sam-body4d), commit
  21af102): automatic mode, every frame, NVIDIA H100 (80 GB) GPUs, occlusion
  refiner off as its authors advise, SAM 3.1 in place of SAM 3, same boxes.
- **Published numbers**: [InterMesh](https://arxiv.org/abs/2605.04554) Tables
  I and II; [SAT-HMR](https://arxiv.org/abs/2411.19824) Tables 2 and 3;
  [PSVT](https://arxiv.org/abs/2303.09187) Table 3;
  [Multi-HMR](https://arxiv.org/abs/2402.14654) Tables 5a and 6a (also ROMP
  and BEV on MuPoTS-3D); [NLF](https://arxiv.org/abs/2407.07532) Table 6;
  [POTR-3D](https://arxiv.org/abs/2309.08644) Table 1; [Veges &
  Lorincz](https://arxiv.org/abs/2011.00250) Tables 1 to 3; [Luvizon et
  al.](https://arxiv.org/abs/2301.05175) Table 1;
  [SMAP](https://arxiv.org/abs/2008.11469) Table 2; [Moon et
  al.](https://arxiv.org/abs/1907.11346) Tables 5 and 6;
  [3DCrowdNet](https://arxiv.org/abs/2104.07300) Tables 6 and 7;
  [CRMH](https://arxiv.org/abs/2006.08586) Tables 2 and 3; [Mehta et
  al.](https://arxiv.org/abs/1712.03453) Table 1 (also LCR-Net);
  [ROMP](https://arxiv.org/abs/2008.12272) Table 4;
  [BEV](https://arxiv.org/abs/2112.08274) Table 2;
  [T3DP](https://arxiv.org/abs/2111.07868) Table 3, its HOTA and PHALP from
  [PHALP](https://arxiv.org/abs/2112.04477) Table 2;
  [TRACE](https://arxiv.org/abs/2306.02850) Table 2.
- **Reproduce.** The scores are in `docs/benchmark/`, per sequence or clip;
  each script's header lists the data and packages it needs.
  `kinesia-first-people` and `kinesia-calibrated-*` are the first command on
  runs created with `--first-people` and with `--focal` set to the values of
  `mupots-focal.json` (least-squares pinhole fit to each sequence's 2D and 3D
  annotations).
  ```bash
  python scripts/benchmark_mupots.py <MultiPersonTestSet> <mupots_gt.pickle> <mhr2smpl_mapping.npz> <J_regressor_h36m.npy> <run id>... [--frames analysed] --json <kinesia.json>
  python scripts/benchmark_mupots_sambody4d.py score <MultiPersonTestSet> <mupots_gt.pickle> <mhr2smpl_mapping.npz> <J_regressor_h36m.npy> <ts folder>... --json <sambody4d.json>
  python scripts/benchmark_panoptic.py <panoptic_annot> <panoptic raw> <mhr2smpl_mapping.npz> <J_regressor_h36m.npy> <run id>... --check-bev <cmu_panoptic_predictions.npz> --json <panoptic.json>
  python scripts/plot_benchmark.py <kinesia.json> <sambody4d.json> <kinesia-analysed.json> <sambody4d-analysed.json> --calibrated <kinesia-calibrated-analysed.json> --panoptic <panoptic.json>
  ```

</details>

## 5. Compute

Measured on the MuPoTS-3D runs above: one **NVIDIA A100 (40 GB)** per
sequence, 1080p-class video, 4.0 people per frame on average (annotated or
not), 4,899 analysed frames in total. The 16 CMU Panoptic clips (9,600
frames, 4.3 people per frame) took 0.58 s per frame on the same GPU.

| Stage | Device | Time |
| --- | --- | ---: |
| SAM 3.1 tracking | GPU | 0.15 s per frame |
| SAM 3D Body | GPU | 0.06 s per person and frame (0.24 s per frame) |
| DINOv3 appearance | GPU | 0.05 s per frame |
| Whole GPU job, model loading included | GPU | 0.81 s per frame |
| Scene build | CPU (laptop) | 0.03 s per frame |

- **GPU memory**: 24 to 30 GB peak on the benchmark clips (63 to 600
  analysed frames). SAM 3.1's tracking state grows with every frame and every
  person: about 20 MB per frame on the streetball clip above; a 1,261-frame
  volleyball clip held 48 GB of state and needed an NVIDIA H100 (80 GB). A
  clip too long for the GPU stops in the first minutes, with the reason.
- **Not real time**: Kinesia is an offline method, about 25 times slower than
  the video for four people.
- The models run in bfloat16, which needs an NVIDIA GPU of the Ampere
  generation (RTX 30 series, A100) or newer.

## 6. Using Kinesia

```bash
uv run kinesia new <video> [--name NAME] [--moving-camera] [--focal PIXELS] [--first-people]
uv run kinesia process <run-id>     # GPU stages, then the 3D scene; resumes where it stopped
uv run kinesia cancel <run-id>      # stop it; the GPU is freed
uv run kinesia scene <run-id>       # rebuild the 3D scene only
uv run kinesia doctor               # what can run on this machine
```

| Option | Use it when |
| --- | --- |
| `--focal PIXELS` | the camera is calibrated: its focal length replaces the estimate (on MuPoTS-3D, mean pelvis error 404 → 248 mm) |
| `--first-people` | only the people in the picture at the start matter (a patient and a therapist, an athlete and a coach) |
| `--moving-camera` | the camera pans or is hand-held: tracking, identities and smoothing are kept; floor, contact and gravity are skipped |

Each analysis lives in `output/<run-id>/`: the normalised `video.mp4`, the
raw model outputs in `raw/`, the viewer files in `scene/`. Model files can
live elsewhere: see `local.env.example`.

**Viewer.**

| Control | |
| --- | --- |
| Space · ← → · Shift+← → | play/pause · one frame · one second |
| O · F · T · C | orbit · follow the selected person · top view · through the recording camera, over the video |
| Click a body, a list row, a lane or an outline in the video | select that person |
| Double-click a name | rename |

The toolbar toggles body meshes, skeletons, motion trails, name tags and the
source video. The motion panel gives distance, speed, jumps and joint angles
for the selected person, with CSV and JSON export.

**Repository.**

```text
src/kinesia/
  cli.py, pipeline.py   commands; the steps of an analysis and the runner that carries them out
  inference/            GPU stages: SAM 3.1 tracking, lens, SAM 3D Body, appearance
  scene/                identities, floor, trajectories, foot lock, metrics, export
web-viewer/             Next.js app: library, processing status, 3D viewer
scripts/                benchmark scoring and figures
vendor/                 SAM 3D Body code (the GPU stages import it)
tests/                  backend tests
```

```bash
uv run python -m unittest discover -s tests              # backend
cd web-viewer && npx tsc --noEmit && npm test && npm run build   # stop `kinesia app` first: both write web-viewer/.next
```

## 7. Limitations

- **The camera must be fixed** for the full pipeline: a few degrees of
  panning slide everyone sideways in 3D. `--moving-camera` is the fallback.
- **People should be seen whole, feet included**, and at least 50 pixels
  tall. The floor is found from the feet: if they never show, the analysis
  stops and says so.
- **Absolute position and size are estimates.** With the focal length
  estimated from the image, the mean pelvis error is 40 cm on MuPoTS-3D and
  30 cm on CMU Panoptic (section 4); give `--focal` when the camera is
  calibrated. Body size comes from the model's human prior: estimated sizes
  are compressed about 8 times towards its mean, so 10 cm of true height
  difference reads as about 1.2 cm. Distances and speeds are best compared
  between people of one clip.
- **Joint angles carry the body model's bias**: a person standing straight
  reads about 15° of knee flexion. Compare angles over time or between
  people, not to zero.
- **Identity uses appearance only**; shirt numbers are not read. The
  failures seen are view flips (back, then front) rather than similar kits.
  Body proportions as a second cue, tested on MuPoTS-3D, the streetball clip
  and a same-kit volleyball clip, add nothing measurable.
- **Not evaluated**: RICH and 3DPW under their standard protocols.
- **Clip length is bounded by GPU memory** (section 5): about 2,500 frames
  with 20 people on an 80 GB GPU.
- Kinesia is a research tool. It is not a medical device and is not validated
  against marker-based motion capture.

## 8. Models, citation and license

All model weights come from their publishers; none are redistributed here.

| Model | Role | Paper | Weights | License |
| --- | --- | --- | --- | --- |
| SAM 3.1 (Object Multiplex) | detection, segmentation and tracking | [arXiv:2511.16719](https://arxiv.org/abs/2511.16719) | [facebook/sam3.1](https://huggingface.co/facebook/sam3.1) | SAM License (gated) |
| SAM 3D Body | 3D body per person ([MHR](https://github.com/facebookresearch/MHR)) | [arXiv:2602.15989](https://arxiv.org/abs/2602.15989) | [facebook/sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3) | SAM License (gated) |
| DINOv3 ViT-H+ | appearance of each person | [arXiv:2508.10104](https://arxiv.org/abs/2508.10104) | [timm/vit_huge_plus_patch16_dinov3.lvd1689m](https://huggingface.co/timm/vit_huge_plus_patch16_dinov3.lvd1689m) | DINOv3 License |
| MoGe-2 | focal length from one image | [arXiv:2507.02546](https://arxiv.org/abs/2507.02546) | [Ruicheng/moge-2-vitl-normal](https://huggingface.co/Ruicheng/moge-2-vitl-normal) | MIT (code) |

To cite Kinesia:

```bibtex
@software{kinesia2026,
  title  = {Kinesia: Multi-Person 3D Motion Capture from a Single Fixed-Camera Video},
  author = {{Kinesia contributors}},
  year   = {2026},
  url    = {https://github.com/flyaurelien/kinesia}
}
```

Please also cite the models it is built on:
[SAM 3](https://arxiv.org/abs/2511.16719) (Carion et al., 2025),
[SAM 3D Body](https://arxiv.org/abs/2602.15989) (Yang et al., 2026),
[DINOv3](https://arxiv.org/abs/2508.10104) (Siméoni et al., 2025) and
[MoGe-2](https://arxiv.org/abs/2507.02546) (Wang et al., 2025).

**License.** Kinesia's own code is dedicated to the public domain under
[CC0 1.0 Universal](LICENSE). The vendored `vendor/sam-3d-body-main` keeps
Meta's SAM License. Model weights remain under their own terms. MuPoTS-3D and
CMU Panoptic are not redistributed.

**Example videos.** Street dance by Mixkit
([solo](https://mixkit.co/free-stock-video/a-young-woman-wearing-urban-trendy-clothes-dances-on-the-51323/),
[group](https://mixkit.co/free-stock-video/a-group-of-trendy-urban-young-people-dancing-on-a-51294/),
[Mixkit license](https://mixkit.co/license/#videoFree)); on Pexels
([license](https://www.pexels.com/license/)): streetball by Khanh Hoang Minh,
[football](https://www.pexels.com/video/31370180/) by Usman AbdulrasheedGambo,
[cooking](https://www.pexels.com/video/8779935/) by Gustavo Fring,
[sprint](https://www.pexels.com/video/8691728/) by Yaroslav Shuraev,
[squat](https://www.pexels.com/video/4859747/) by Ketut Subiyanto.
