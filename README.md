<h1 align="center">Kinesia</h1>

<p align="center"><b>Multi-person 3D motion capture from a single, fixed-camera video.</b></p>

<p align="center">
  <a href="https://github.com/flyaurelien/kinesia/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/flyaurelien/kinesia/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: CC0-1.0" src="https://img.shields.io/badge/license-CC0--1.0-lightgrey.svg"></a>
  <a href="#4-evaluation"><img alt="MuPoTS-3D: 3DPCK 93.4" src="https://img.shields.io/badge/MuPoTS--3D-3DPCK%2093.4-2b7bba.svg"></a>
  <a href="#4-evaluation"><img alt="MuPoTS-3D: HOTA 82.4" src="https://img.shields.io/badge/MuPoTS--3D-HOTA%2082.4-2b7bba.svg"></a>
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
against 29 published methods and against SAM-Body4D run with the same code,
Kinesia has the highest 3DPCK published on MuPoTS-3D with a missed person
counted as wrong (93.4; next 89.9) and keeps every identity through its
occlusions (IDF1 99.9, HOTA 82.4, unannotated bystanders left out as TRACE
does; best published 97.4 and 71.3). On **BEDLAM** it switches identities
least (15 in 250 videos; DETRAM 37), and its pose trails the methods
trained on BEDLAM's renders (MPJPE 66.6 mm; DETRAM 48.7).
Against SAM-Body4D, built on the same models, it jitters ten times less and
its feet slide seven times less. Absolute placement is the weak point: about half
of the root error is one scale per scene, which a focal length estimated
from the image cannot fix. Analysis takes about 0.8 s per frame on
one NVIDIA A100 with four people in the picture. The result opens in a web viewer with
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

### 4.1 Setup

Kinesia is scored as it runs by default: end to end on the raw videos, with
the focal length estimated from the image, no ground-truth boxes and no
tuning on the benchmarks. Three multi-person benchmarks with 3D ground truth
are used: **MuPoTS-3D** (Mehta et al., 3DV 2018; 20 sequences from one fixed
camera, 2 or 3 annotated people who hide each other, 8,370 frames), **CMU
Panoptic** (Joo et al.; four social scenes, 3 to 7 people, 16 clips of 600
frames from two fixed HD cameras) and **BEDLAM** (Black et al., CVPR 2023;
250 rendered videos of 1 to 8 people, static cameras). **TrackID3x3** adds
player identities on a basketball court.

Every measure is one that published papers report, ported from its reference
implementation (protocol below), and published values are copied from the
papers' tables. **SAM-Body4D** ([Gao et al., 2025](https://arxiv.org/abs/2512.08406)),
the closest open-source video pipeline built on the same models, is run here
with the same scoring code; its authors publish no numbers, and SAM 3.1
stands in for its gated SAM 3 checkpoint. Tables give means over sequences
or clips, as papers do; the 95% bootstrap intervals behind them (10,000
resamples, paired) are in `docs/benchmark/` and quoted where a conclusion
rests on one. Kinesia analyses at most 30 frames per second and interpolates
in between: pose and tracking are scored on every frame, placement and
motion on the analysed frames. Best value in bold; values marked with a
letter are counted differently and left out of that choice, except ᵃ, a
stricter count.

### 4.2 MuPoTS-3D

<p align="center"><img src="docs/benchmark-mupots.png" width="100%" alt="Three bar charts on MuPoTS-3D. (a) 3DPCK with a missed person counted as wrong: Kinesia 93.4, SAM-Body4D 92.9, InterMesh 89.9, SAT-HMR 89.0, MA-HMR 87.0, DGG-HMR 86.2, Veges and Lorincz 85.3, Multi-HMR 85.0, POTR-3D 83.7, Moon et al. 81.8, MUG 78.0, SMAP 73.5, 3DCrowdNet 72.7, BEV 70.2, ROMP 69.9, CRMH 69.1, Mehta et al. 65.0, LCR-Net 53.8. (b) Tracking HOTA: Kinesia 82.4, SAM-Body4D 80.7, DETRAM 71.3, CoMotion 69.2, TRACE 65.3, ByteTrack 63.5, PHALP 59.4, T3DP 59.2. (c) IDF1: Kinesia 99.9, SAM-Body4D 99.2, DETRAM 97.4, CoMotion 95.9, TRACE 93.4, ByteTrack 84.6, PHALP 81.4, T3DP 79.1."></p>

<p align="center"><sub><b>Figure 1.</b> MuPoTS-3D. (a) 3DPCK, a missed person counted as wrong. (b, c) Tracking HOTA and IDF1. Dark: Kinesia; mid grey: SAM-Body4D, run here; light grey: as published. Kinesia and SAM-Body4D leave unannotated bystanders out, as TRACE does (Table 2).</sub></p>

**Table 1. Pose and placement on MuPoTS-3D.** 3DPCK and 3DPCK_abs: % of
joints within 150 mm; MPJPE, PA-MPJPE, MRPE and N-MRPE in mm; PCOD in %.

| Method | Venue | 3DPCK ↑ | 3DPCK matched ↑ | MPJPE ↓ | PA-MPJPE ↓ | 3DPCK_abs ↑ | MRPE ↓ | N-MRPE ↓ | PCOD ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LCR-Net | CVPR'17 | 53.8 | 62.4 | – | – | – | – | – | – |
| Mehta et al. | 3DV'18 | 65.0 | 69.8 | – | – | – | – | – | – |
| Moon et al. | ICCV'19 | 81.8 | 82.5 | – | – | 31.8 | – | – | 92.6 |
| CRMH | CVPR'20 | 69.1 | 72.2 | – | – | – | – | – | – |
| SMAP | ECCV'20 | 73.5 | 80.5 | – | – | 38.7 | – | – | 97.0 |
| Veges & Lorincz | ICONIP'20 | 85.3ᶠ | – | 103ᶠ | – | – | 252ᶠ | 221ᶠ | – |
| ROMP | ICCV'21 | 69.9 | 72.2 | – | – | – | 1688 | – | 91.2 |
| 3DCrowdNet | CVPR'22 | 72.7 | 73.3 | – | – | – | – | – | – |
| BEV | CVPR'22 | 70.2 | 75.2 | – | – | – | 1884 | – | 91.3 |
| Luvizon et al. | CGF'23 | – | – | – | – | – | **266** | – | – |
| POTR-3D | ICCV'23 | 83.7 | – | – | – | **50.9**ᵃ | – | – | – |
| Multi-HMR | ECCV'24 | 85.0 | 89.3 | – | – | – | 1125ᵇ | – | 95.1ᵇ |
| NLF-L | NeurIPS'24 | – | **95.5** | 54.9ʰ | – | – | – | – | – |
| SAT-HMR | CVPR'25 | 89.0 | 90.1 | – | – | – | – | – | – |
| MA-HMR | CVPR-F'26 | 87.0 | 89.8 | – | – | – | – | – | – |
| DGG-HMR | ICML'26 | 86.2 | 90.1 | – | – | – | – | – | – |
| MUG | IJCV'26 | 78.0 | 78.9 | – | – | – | – | – | – |
| InterMesh | arXiv'26 | 89.9 | 90.3 | – | – | – | – | – | – |
| SAM-Body4D, run here | arXiv'25 | 92.9 | 93.8 | 94.3 | **63.3** | 5.0 | 384 | **212** | 99.3 |
| **Kinesia**ʲ | | **93.4** | 93.6 | **94.0** | 63.7 | 7.8 | 405 | 213 | **99.6** |

ᵃ All people, a stricter count than matched people.
ᵇ Without the camera; 514 and 97.9 with it. ROMP and BEV are without it.
ᶠ All poses, the occluded ones included; on detected poses only 86.8, 100 and 225, and N-MRPE 189 on visible poses.
ʰ NLF-L predicts the benchmark's own joints, so this gap includes the difference in joint definitions.
ʲ Focal length estimated from the image, as for SAM-Body4D; given the camera's (`--focal`), Kinesia scores 22.1 on 3DPCK_abs, 249 on MRPE and 189 on N-MRPE.
DETRAM (ECCV'26) states 97.8 3DPCK@150 in the text of an ablation, without saying whether missed people count and without a table; it is left out.

Kinesia has the highest 3DPCK published with missed people counted as
wrong: 3.5 points above InterMesh and 6.4 above MA-HMR. This accuracy comes
from SAM 3D Body: SAM-Body4D, on the same model, is not significantly lower
(Kinesia − SAM-Body4D: +0.5 [−0.4, +1.9]).
NLF-L, trained on MuCo-3DHP, is ahead on the people it finds. Absolute
placement is the weak point: 3DPCK_abs is far below POTR-3D and SMAP, and
MRPE behind Veges & Lorincz and Luvizon et al. N-MRPE, which rescales each
sequence by one factor, the scale a single image cannot give, brings
Kinesia to the level of Veges & Lorincz (213 [179, 250] against 221): about
half of the root error is one scale per scene, not people misplaced against
each other, as PCOD also shows.

**Table 2. Tracking on MuPoTS-3D.** Boxes and identities of T3DP and PHALP;
HOTA is one figure for the dataset.

| Method | Venue | Unannotated people | IDs ↓ | MOTA ↑ | IDF1 ↑ | HOTA ↑ |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| T3DP | NeurIPS'21 | not stated | 38 | 62.1 | 79.1 | 59.2 |
| PHALP | CVPR'22 | not stated | 22 | 66.2 | 81.4 | 59.4 |
| ByteTrack | ECCV'22 | left out | 15 | 73.3 | 84.6 | 63.5 |
| TRACE | CVPR'23 | left out | **0** | 86.9 | 93.4 | 65.3 |
| CoMotion | ICLR'25 | not stated | **0** | 92.1 | 95.9 | 69.2 |
| DETRAM | ECCV'26 | not stated | **0** | 95.9 | 97.4 | 71.3 |
| SAM-Body4D, run here | arXiv'25 | left out | **0** | 98.3 | 99.2 | 80.7 |
| **Kinesia** | | left out | **0** | **99.8** | **99.9** | **82.4** |

Unannotated bystanders are left out as TRACE does "for a fair comparison"
(TRACE applies the same filter to ByteTrack): Kinesia follows everyone in
the picture, and MuPoTS-3D annotates only 2 or 3 of them. Kinesia keeps
every identity through the occlusions of the 20 sequences, and is ahead of
the best published tracker (DETRAM) by 2.5 IDF1 and 11.1 HOTA points; its
lead over SAM-Body4D is small (HOTA, mean of sequences: +1.6
[+0.1, +3.5]). Identities come from SAM 3.1's video tracking, which Kinesia
keeps. Published HOTA is measured on each system's own boxes, the rows run
here on boxes drawn from the projected joints. Counting the bystanders as
errors, Kinesia scores 0, 43.8, 78.0 and 66.4: below T3DP and PHALP on MOTA
and IDF1, above them on HOTA.

**Table 3. Motion on MuPoTS-3D** (30 fps). No paper publishes these
measures on MuPoTS-3D, so Kinesia is set beside SAM-Body4D, run here, and
the ground truth's own jitter.

| Measure ↓ | SAM-Body4D | **Kinesia** | Kinesia − SAM-Body4D [95% interval] |
| --- | ---: | ---: | ---: |
| Jitter (10 m/s³); ground truth 61 | 222 | **21** | −201 [−254, −156] |
| Accel error (m/s²) | 22.5 | **15.3** | −7.2 [−8.3, −6.1] |
| MPJVE, pelvis-centred (mm/frame) | 19.5 | **15.8** | −3.7 [−4.3, −3.1] |
| Foot sliding, ankles (mm) | 28.2 | **3.9** | −24.4 [−34.4, −16.3] |
| WA-MPJPE100 (mm) | 96.6 | **85.7** | −10.9 [−20.7, −2.3] |
| W-MPJPE100 (mm) | 137 | **128** | −9 [−31, +9] |
| RTE (%) | 2.5 | **2.1** | −0.4 [−0.9, +0.1] |

<p align="center"><img src="docs/benchmark-motion.png" width="100%" alt="Four bar charts on MuPoTS-3D, SAM-Body4D against Kinesia: jitter 222.4 against 21.3, with the ground truth's own jitter at 60.8; acceleration error 22.5 against 15.3; foot sliding 28.2 against 3.9 mm; W-MPJPE100 137.3 against 128.2 mm."></p>

<p align="center"><sub><b>Figure 2.</b> Motion on MuPoTS-3D, Kinesia against SAM-Body4D on the same model. Dashed: the ground truth's own jitter.</sub></p>

Kinesia jitters ten times less than SAM-Body4D and its feet slide seven
times less; acceleration error falls by a third. Its jitter is below the
ground truth's own, a markerless capture, so part of that gain is smoothing
below the annotation's noise. The trajectory in the world frame is better
once aligned over each 100-frame chunk (WA-MPJPE100); aligned on the first
two frames only (W-MPJPE100) and over the whole clip (RTE), the differences
are not significant.

### 4.3 CMU Panoptic

<p align="center"><img src="docs/benchmark-panoptic.png" width="55%" alt="Bar chart of MPJPE on CMU Panoptic, grouped by scoring code. CRMH code: Kinesia 94.0, 3DCrowdNet 127.6, CRMH 143.2. BEV code: Kinesia 73.6, BEV 109.5. Code not named: InterMesh 75.9, MA-HMR 76.3, Multi-HMR 77.3, DGG-HMR 79.2, SIAM 80.6, SAT-HMR 84.2, CoMHR 104.2, Liu and Zhang 105.2, PSVT 105.7, MoPO 108.4, MUG 117.2, ROMP 128.2."></p>

<p align="center"><sub><b>Figure 3.</b> MPJPE on CMU Panoptic, grouped by the scoring code each paper names.</sub></p>

Two published scoring codes give different numbers on this test set. CRMH's
gives each annotated person the nearest prediction in 3D, at no cost for a
miss; BEV's matches people in 2D and counts a miss as 150 mm. Both are
ported: BEV's released predictions score its published 109.5 mm under its
own code and 127.5 mm under CRMH's. Only CRMH, 3DCrowdNet (CRMH's code) and
BEV name the code behind their numbers.

**Table 4. CMU Panoptic.** MPJPE and MRPE in mm, PCOD in %.

| Method | Venue | MPJPE, CRMH code ↓ | MPJPE, BEV code ↓ | MPJPE, code not named ↓ | MRPE ↓ | PCOD ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CRMH | CVPR'20 | 143.2 | – | – | – | – |
| ROMP | ICCV'21 | – | – | 128.2ⁱ | 679 | 97.1 |
| 3DCrowdNet | CVPR'22 | 127.6 | – | – | – | – |
| BEV | CVPR'22 | 127.5ᵉ | 109.5 | – | 673 | 91.2 |
| PSVT | CVPR'23 | – | – | 105.7 | – | – |
| Multi-HMR | ECCV'24 | – | – | 77.3 | 355ᵇ | 98.5ᵇ |
| SAT-HMR | CVPR'25 | – | – | 84.2 | – | – |
| SIAM | WACV'26 | – | – | 80.6 | – | – |
| MA-HMR | CVPR-F'26 | – | – | 76.3 | – | – |
| DGG-HMR | ICML'26 | – | – | 79.2 | – | – |
| MUG | IJCV'26 | – | – | 117.2 | – | – |
| MoPO | arXiv'26 | – | – | 108.4 | – | – |
| Liu & Zhang | arXiv'26 | – | – | 105.2 | – | – |
| CoMHR | arXiv'26 | – | – | 104.2 | – | – |
| InterMesh | arXiv'26 | – | – | **75.9** | – | – |
| **Kinesia** | | **94.0** | **73.6** | – | **307** | **99.8** |

ᵇ Without the camera; 110 and 99.5 with it.
ᵉ BEV's released predictions, scored here with CRMH's code.
ⁱ ROMP with its HRNet-32 backbone, the value BEV and Multi-HMR quote.
Multi-HMR 2 (2026) reports MPJPE divided by detection F1 (81.5) and MuPPet (2026) three sequences only; SMAP (root error 85.5, PCOD 98.4) trains on Panoptic and Luvizon et al. report three sequences (MRPE 217.1). None is comparable.

Kinesia is 34 mm ahead of 3DCrowdNet under CRMH's code and 36 mm ahead of
BEV under BEV's. Its rank among the papers that do not name their code
depends on that code: scored BEV's way it is ahead of all of them, scored
CRMH's way it is behind six (InterMesh to SAT-HMR, 75.9 to 84.2 mm) and
ahead of the other six. Panoptic annotates every person in the dome, so
tracking needs no filter.

**Table 5. Kinesia's other measures on CMU Panoptic** (16 clips; no paper
publishes them on this test set).

| PA-MPJPE (mm) | Accel (m/s²) | MPJVE (mm/frame) | Jitter (10 m/s³) | Foot sliding (mm) | W-MPJPE100 (mm) | WA-MPJPE100 (mm) | RTE (%) | IDs | MOTA | IDF1 | HOTA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 55.9 | 4.2 | 4.3 | 14.9 (ground truth 11.0) | 3.4 | 111.1 | 68.3 | 2.0 | 1 | 98.2 | 99.1 | 83.4 |

One identity switch in 16 clips of 3 to 7 people. Jitter stays above the
ground truth's own (14.9 against 11.0), which comes from 480 views.

### 4.4 TrackID3x3

[TrackID3x3](https://arxiv.org/abs/2503.18282) (Yamada et al., MMSports
2025) films 3x3 basketball from one fixed camera and asks, at every frame,
for the court position of the six players and which player each one is
(offence or defence, and the pair it starts in). Indoor has 42 clips; the
dataset scores them with TI-HOTA (τ = 1 m), which counts a prediction only
if it carries the player's label. Kinesia's tracks go through the dataset
baseline's own steps, in place of its CAMELTrack tracks: the bottom centre
of each box through the court homography, the baseline's clean-up and
first-frame labelling, then the official TI-HOTA. Outdoor, which needs
jersey numbers read, is not run.

**Table 6. TrackID3x3 Indoor** (42 clips, mean ± standard deviation over clips).

| Method | Venue | TI-HOTA ↑ | TI-DetA ↑ | TI-AssA ↑ |
| --- | --- | ---: | ---: | ---: |
| 4DHumans | ICCV'23 | 5.2 | 4.9 | 5.5 |
| CoMotion | ICLR'25 | 42.2 | 32.9 | 54.1 |
| RAM | CVPR'26 | 75.1 | 62.9 | **89.7** |
| CAMELTrack + rules (dataset baseline)ᵏ | MMSports'25 | **85.5** ± 7.1 | **84.9** | 86.2 |
| **Kinesia** + the baseline's rules | | 72.0 ± 6.5 | 71.1 | 72.9 |
| *Kinesia, box margin of the annotations*ᵐ | | *83.9 ± 6.1* | *83.3* | *84.6* |

RAM's and CoMotion's rows are RAM's Table 2, which does not say how court
positions and labels were obtained.
ᵏ Its YOLOX detector is the one whose boxes were corrected into the ground truth.
ᵐ Diagnostic, not the protocol: each box bottom lowered by the margin of the ground-truth boxes (3.4% of the box height), measured on the other 41 clips.
Without the baseline's ID-switch merging: baseline 84.5, Kinesia 71.8.

Kinesia keeps the right player in every track: six tracks per clip, and
every first-frame player it matches labelled right (249 of 252). What it loses is position: its box is the
person's mask, tighter than the annotated boxes, whose bottom sits about
3 pixels lower, some 20 cm on the court for a player at the far end. With
that margin, learnt on the other clips, Kinesia scores 83.9, next to the
baseline whose detector made the annotations, and ahead of RAM. RAM's
SAM 2-only ablation scores 54.2; Kinesia, on SAM 3.1, 72.0 without any
adjustment.

### 4.5 BEDLAM

[BEDLAM](https://bedlam.is.tue.mpg.de) (Black et al., CVPR 2023) renders
SMPL-X bodies in Unreal Engine, so its ground truth is exact. Its test labels
are not public. MaQ (CVPR 2025) evaluates on "a 6fps subset of the BEDLAM
dataset … 250 videos, each featuring 3 to 8 individuals" (its supplementary,
B): the validation scene `20221018_3-8_250_batch01hand`, static cameras,
1280×720, 30,201 annotated person-frames. DETRAM follows MaQ. Neither
releases its scoring code, so pose is scored the way SMPLer-X, MaQ's first
baseline, scores BEDLAM, and tracking as on MuPoTS-3D, on boxes around each
projected body (protocol below). BEDLAM is not in SAM 3D Body's training
data; MaQ, CoMotion and DETRAM train on it.

**Table 7. BEDLAM**, 250 videos at 6 fps. MPJPE, PA-MPJPE and PVE in mm.

| Method | Venue | IDs ↓ | MOTA ↑ | IDF1 ↑ | HOTA ↑ | MPJPE ↓ | PA-MPJPE ↓ | PVE ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Faster R-CNN + SMPLer-X + ByteTrack | | 1660 | 78.8 | 81.1 | 70.4ⁿ | 119.2 | 52.6 | 129.2 |
| Multi-HMR + ByteTrack | | 515 | 91.4 | 92.5 | 84.6ⁿ | 81.6 | 42.9 | 88.9 |
| MaQ | CVPR'25 | 128 | 95.2 | 97.0 | 97.7ⁿ | 79.9 | 45.6 | 86.4 |
| CoMotion | ICLR'25 | 885 | 95.2 | 97.4 | 70.9ⁿ | 55.4 | **24.5** | 62.2 |
| DETRAM | ECCV'26 | 37 | **99.2** | **99.4** | 95.9ⁿ | **48.7** | 31.2 | **56.3** |
| **Kinesia** | | **15** | 90.8 | 95.4 | 84.8 | 66.6 | 48.2 | 64.4 |

ⁿ MaQ's HOTA is above its own MOTA and IDF1, and CoMotion's is 70.9 with an IDF1 of 97.4: the papers do not say how boxes are compared for HOTA, so these values are not set beside Kinesia's.
Unlabelled people are left out, as on MuPoTS-3D: the labels omit people the picture cuts off at its edges (a head and shoulders at the bottom, someone crouching in a corner), whom Kinesia follows. Counting them as errors, Kinesia scores 34, 79.6, 90.4 and 80.7.

Kinesia switches identities least: 15 times in 250 videos, against 37 for
DETRAM. It finds 96.6% of the annotated person-frames; three in four of
those it misses are less than a tenth visible, behind someone nearer. On
pose it is ahead of MaQ, Multi-HMR and SMPLer-X on MPJPE and PVE, and
behind CoMotion and DETRAM, which train on BEDLAM's renders. That accuracy is SAM 3D Body's: its estimate on each
frame scores the same (PA-MPJPE on the 22 SMPL-X body joints 42.4 mm, against
43.7 for the scene, on six videos). Three causes were measured. The 19% of
joints that fall outside the picture err by 70.7 mm, against 41.3 inside.
MoGe-2 reads these renders' focal length 28-38% too short (1,097 to 1,285
pixels against 1,778); given the true one (`--focal`, six videos), MPJPE
falls from 69.4 to 64.6 mm and PVE from 69.7 to 62.0. And the bodies come
out 4% too small (median size ratio 0.96).

### 4.6 What the numbers say

- **Pose**: the highest 3DPCK published on MuPoTS-3D with missed people
  counted (93.4); the accuracy is SAM 3D Body's, which Kinesia keeps.
- **Tracking**: no identity switch on MuPoTS-3D and one on CMU Panoptic;
  on MuPoTS-3D, IDF1 99.9 and HOTA 82.4, ahead of every published tracker
  with bystanders left out as TRACE does. The identities come from SAM 3.1.
- **Motion**: ten times less jitter and seven times less foot sliding than
  SAM-Body4D on the same model, with jitter below the ground truth's own
  (21 against 61).
- **CMU Panoptic**: ahead of CRMH, 3DCrowdNet and BEV, the methods that name
  their scoring code; among the others the rank depends on that code.
- **TrackID3x3**: every player's identity right; 72.0 TI-HOTA, ahead of
  CoMotion and 4DHumans and behind RAM and the dataset's baseline, a gap
  that comes from box convention (83.9 with the annotations' margin).
- **BEDLAM**: the fewest identity switches (15 in 250 videos, DETRAM 37);
  MPJPE and PVE ahead of MaQ and Multi-HMR, behind CoMotion and DETRAM,
  which train on BEDLAM's renders; per-frame pose is SAM 3D Body's.
- **Weak point, absolute placement**: about half of the root error is one
  scale per scene; 3DPCK_abs stays far below the methods built for it.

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
  TrackEval for HOTA (combined over sequences, as published); every box
  spans the person's 17 projected joints, 10% wider. A track counts if its
  box covers an annotated person (IoU ≥ 0.5) in at least half of its frames;
  TRACE keeps, for each annotated person, the track of highest IoU.
- **CMU Panoptic**: ports of CRMH's `PanopticEvalHandler` (17 joints, mean
  of the four sequences) and BEV's `eval_cmu_panoptic.py` (14 joints, mean
  over all people), on the annotations released with CRMH. 3DCrowdNet's
  appendix names CRMH's code. SAT-HMR cites PSVT, ROMP and BEV for its
  protocol, PSVT cites VIBE, ROMP and BEV, SIAM cites 3DCrowdNet, CRMH and
  ROMP, MoPO cites DPMesh and 3DCrowdNet, CoMHR cites GroupRec, MUG cites
  Zanfir et al., MA-HMR cites Multi-HMR and SAT-HMR. The other measures use
  Panoptic's own joints and person ids.
- **TrackID3x3**: reimplementation of the baseline's
  `rule-based_heuristic_methods.ipynb`, `add_attributes_pred.ipynb` and
  `compute_TI-HOTA.ipynb`; fed the ground-truth boxes, it reproduces the
  ground-truth positions to 0.0001 cm and scores 99.98 TI-HOTA. The
  released baseline outputs hold no track files, so its 85.5 is not
  re-scored here.
- **BEDLAM**: the validation labels `all_npz_12_validation` of the scene,
  posed with the neutral SMPL-X model (11 shape coefficients); they reproject
  onto their own 2D joints to 0.000 pixels. A person is a run of rows with one
  shape. Kinesia's MHR meshes are carried onto SMPL-X by Meta's
  `mhr2smplx_mapping.npz`. Pose follows SMPLer-X's `humandata.py`
  `evaluate`: PVE on all vertices with the pelves together, PA-MPJPE on the 14
  joints of `SMPLX_to_J14` (from SMPLer-X's release), MPJPE on the same
  joints with the pelves together (MaQ does not state its own); matched
  people only, as in the published tables. Tracking: py-motmetrics and
  TrackEval, boxes around each projected mesh clipped to the picture, IoU
  0.5, unlabelled tracks left out as on MuPoTS-3D.
- **SAM-Body4D** ([code](https://github.com/gaomingqi/sam-body4d), commit
  21af102): automatic mode, every frame, NVIDIA H100 (80 GB) GPUs, occlusion
  refiner off (it multiplies memory and time), SAM 3.1 in place of SAM 3, same boxes.
- **Published numbers**: [InterMesh](https://arxiv.org/abs/2605.04554) Tables
  I and II; [DETRAM](https://arxiv.org/abs/2607.09089) Table 1b (also
  CoMotion) and Sec. 4.4; [MA-HMR](https://arxiv.org/abs/2511.13282) Table 2;
  [DGG-HMR](https://openreview.net/forum?id=mJr1VDMOf2) Table 1;
  [MUG](https://doi.org/10.1007/s11263-026-02942-9) Tables 3 and 4;
  [SIAM](https://openaccess.thecvf.com/content/WACV2026/papers/Ahmad_SIAM_Synchronous_Interaction_Attention_for_Human_Mesh_Recovery_WACV_2026_paper.pdf)
  Table 6; [MoPO](https://arxiv.org/abs/2605.09856) Table 2; [Liu &
  Zhang](https://arxiv.org/abs/2604.21712) Table 5;
  [CoMHR](https://arxiv.org/abs/2605.13854) Table I; [Multi-HMR
  2](https://arxiv.org/abs/2606.14841) Table 3;
  [MuPPet](https://arxiv.org/abs/2604.09715) Table 2;
  [SAT-HMR](https://arxiv.org/abs/2411.19824) Tables 2 and 3;
  [PSVT](https://arxiv.org/abs/2303.09187) Table 3;
  [Multi-HMR](https://arxiv.org/abs/2402.14654) Tables 5a and 6a (also ROMP
  and BEV); [NLF](https://arxiv.org/abs/2407.07532) Table 6;
  [POTR-3D](https://arxiv.org/abs/2309.08644) Table 1; [Veges &
  Lorincz](https://arxiv.org/abs/2011.00250) Tables 1 to 3; [Luvizon et
  al.](https://arxiv.org/abs/2301.05175) Table 1;
  [SMAP](https://arxiv.org/abs/2008.11469) Table 2 (also Moon et al.);
  [3DCrowdNet](https://arxiv.org/abs/2104.07300) Tables 6 and 7;
  [CRMH](https://arxiv.org/abs/2006.08586) Tables 2 and 3; [Mehta et
  al.](https://arxiv.org/abs/1712.03453) Table 1 (also LCR-Net);
  [BEV](https://arxiv.org/abs/2112.08274) Table 2;
  [T3DP](https://arxiv.org/abs/2111.07868) Table 3, its HOTA and PHALP from
  [PHALP](https://arxiv.org/abs/2112.04477) Table 2;
  [TRACE](https://arxiv.org/abs/2306.02850) Table 2 (also ByteTrack);
  [TrackID3x3](https://arxiv.org/abs/2503.18282) Table 3;
  [MaQ](https://openaccess.thecvf.com/content/CVPR2025/papers/Liu_Motions_as_Queries_One-Stage_Multi-Person_Holistic_Human_Motion_Capture_CVPR_2025_paper.pdf)
  Table 2 (also SMPLer-X and Multi-HMR with ByteTrack) and supplementary B;
  [DETRAM](https://arxiv.org/abs/2607.09089) Table 2 (also CoMotion) for BEDLAM;
  training sets: MaQ Sec. 4.1, [CoMotion](https://arxiv.org/abs/2504.12186) Sec. 4, DETRAM Sec. 4.1;
  [RAM](https://arxiv.org/abs/2603.19929) Table 2 (also CoMotion and
  4DHumans).
- **Reproduce.** The scores are in `docs/benchmark/`, per sequence or clip;
  each script's header lists the data and packages it needs. The files also
  hold a `sam3d` row, SAM 3D Body on each analysed frame, which this section
  does not use. `kinesia-first-people` and `kinesia-calibrated-*` are the
  first command on runs created with `--first-people` and with `--focal` set
  to the values of `mupots-focal.json` (least-squares pinhole fit to each
  sequence's 2D and 3D annotations).
  ```bash
  python scripts/benchmark_mupots.py <MultiPersonTestSet> <mupots_gt.pickle> <mhr2smpl_mapping.npz> <J_regressor_h36m.npy> <run id>... [--frames analysed] --json <kinesia.json>
  python scripts/benchmark_mupots_sambody4d.py score <MultiPersonTestSet> <mupots_gt.pickle> <mhr2smpl_mapping.npz> <J_regressor_h36m.npy> <ts folder>... [--frames analysed] --json <sambody4d.json>
  python scripts/benchmark_panoptic.py <panoptic_annot> <panoptic raw> <mhr2smpl_mapping.npz> <J_regressor_h36m.npy> <run id>... --check-bev <cmu_panoptic_predictions.npz> --json <panoptic.json>
  python scripts/benchmark_trackid3x3.py <TrackID3x3 repo> <run id>... [--no-merge | --learn-margin] --json <trackid3x3.json>
  python scripts/benchmark_bedlam.py <20221018_3-8_250_batch01hand_6fps.npz> <SMPL-X models> <mhr2smplx_mapping.npz> <SMPLX_to_J14.npy> <run id>... --json <bedlam.json>
  python scripts/plot_benchmark.py <kinesia-all.json> <sambody4d-all.json> <kinesia-analysed.json> <sambody4d-analysed.json> <panoptic.json>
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
| `--focal PIXELS` | the camera is calibrated: its focal length replaces the estimate (on MuPoTS-3D, mean pelvis error 405 → 249 mm) |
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
