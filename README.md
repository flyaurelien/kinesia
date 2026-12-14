<h1 align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/logo/wordmark-dark.svg">
  <img src="docs/logo/wordmark.svg" width="640" alt="Kinesia: open-source, multi-person, markerless motion capture and 3D reconstruction from monocular video">
</picture></h1>

<p align="center"><sub>3D human pose estimation · human mesh recovery · markerless motion capture · multi-person tracking · re-identification · motion retargeting in Blender · no training</sub></p>

<p align="center">
  <a href="https://github.com/flyaurelien/kinesia/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/flyaurelien/kinesia/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: CC0-1.0" src="https://img.shields.io/badge/license-CC0--1.0-lightgrey.svg"></a>
  <a href="#2-results"><img alt="MuPoTS-3D: 3DPCK 93.3" src="https://img.shields.io/badge/MuPoTS--3D-3DPCK%2093.3-2b7bba.svg"></a>
  <a href="#2-results"><img alt="MuPoTS-3D: HOTA 82.3" src="https://img.shields.io/badge/MuPoTS--3D-HOTA%2082.3-2b7bba.svg"></a>
  <a href="#2-results"><img alt="BEDLAM: 13 ID switches" src="https://img.shields.io/badge/BEDLAM-13%20ID%20switches-2b7bba.svg"></a>
</p>

<!-- Safari plays long animated WebPs in slow motion. Only Safari accepts video/mp4 in <picture>, so this type gives it the GIF. -->
<p align="center">
  <picture><source type="video/mp4" srcset="docs/mocap-dance.gif"><img src="docs/mocap-dance.webp" width="100%" alt="Top: four dancers in a garage, the input video. Bottom left: the same dancers reconstructed as coloured 3D bodies on one floor. Bottom right: their motion retargeted in Blender onto Einstein, Freud, Socrates and a Tesla robot."></picture>
</p>

<p align="center"><sub>
Input video, 3D scene reconstruction and avatar retargeting in Blender (<code>/kinesia-mocap</code>): 15 s, four dancers, analysed on an Apple M4 Max.
Source video from <a href="https://mixkit.co/free-stock-video/full-shot-of-a-group-of-friends-dancing-40356/">Mixkit</a>.
Characters on Sketchfab by gb.prof.69
(<a href="https://sketchfab.com/3d-models/einstein-a5d3e96caa5242edbc355bb7b6f46ee7">Einstein</a>,
<a href="https://sketchfab.com/3d-models/freud-bbb42149df4043c4a264d75f01a8c58b">Freud</a> and
<a href="https://sketchfab.com/3d-models/socrate-9d46837c95b841ce83a93eecc70d3225">Socrates</a>, the last two CC BY 4.0)
and donalleniii (<a href="https://sketchfab.com/3d-models/tesla-bot-a65fe7cd17814149936912300fb8620b">Tesla Bot</a>, CC BY-NC 4.0);
lighting from <a href="https://polyhaven.com/a/studio_small_09">Poly Haven</a> (CC0).
</sub></p>

<p align="center">
  <picture><source type="video/mp4" srcset="docs/demo.gif"><img src="docs/demo.webp" width="100%" alt="Left: a night streetball game in which every player's mask is outlined and numbered. Right: the same players reconstructed as 3D bodies in one scene, in the same colours, while the camera slowly orbits."></picture>
</p>

<p align="center"><sub>
One fixed camera, 16 s at 1080p (shown at 12 frames per second), up to 13 players at a time, each rebuilt in 3D on one shared floor.
Source video by Khanh Hoang Minh on
<a href="https://www.pexels.com/video/a-group-of-people-playing-basketball-at-night-19570048/">Pexels</a>.
</sub></p>

## Abstract

Per-image foundation models reconstruct a 3D body from one image
([SAM 3D Body](https://github.com/facebookresearch/sam-3d-body)) and follow
objects through a video ([SAM 3.1](https://github.com/facebookresearch/sam3)),
but their output is not motion capture: bodies jitter, feet slide, each person
sits at their own guessed depth, and identities break when people cross.
Kinesia turns them into a video system: one identity per person through
occlusions, all bodies on one shared floor, and each trajectory solved under
foot contact and gravity. No model is trained or fine-tuned.

Scored end to end on five benchmarks with their published measures, against
41 published methods (the best other method's value in brackets), Kinesia
reaches 3DPCK 93.3 on MuPoTS-3D 3D pose (92.9, within the 95 % confidence
interval), IDF1 99.9 and HOTA 82.3 on MuPoTS-3D tracking (99.2 and 80.7),
MPJPE 94.9 and 74.3 mm on CMU Panoptic under its two published scoring codes
(123.1 and 98.3 mm, Multi-HMR 2), and 13 identity switches on BEDLAM (37). Methods trained
on the test domain do better on BEDLAM pose (MPJPE 48.7 against 64.9 mm) and
TrackID3x3 (TI-HOTA 85.5 against 72.0), and Kinesia is behind in absolute
placement on MuPoTS-3D (MRPE 342 mm against 252, third of 8; 3DPCK_abs 5.5
against 50.9, fifth of 6). On
MPI-INF-3DHP, from the video alone, Kinesia reaches PCK 92.5 (86.4, FMPose3D
given the true 2D joints) but AUC 53.3 (54.6): its scene stage, made for
people standing on a floor, mostly turns seated bodies away from SAM 3D Body's own,
better pose.

## Contents

1. [Examples](#1-examples)
2. [Results](#2-results)
3. [Method](#3-method)
4. [Installation and use](#4-installation-and-use)
5. [Compute](#5-compute)
6. [Limitations](#6-limitations)
7. [Models, citation and license](#7-models-citation-and-license)

## 1. Examples

<table>
<tr>
<td width="50%"><img src="docs/dance-solo.webp" width="100%" alt="A dancer on a basketball court at night (left) and her 3D body orbiting (right)."></td>
<td width="50%"><img src="docs/dance-group.webp" width="100%" alt="Five dancers on a court at night (left) and their five 3D bodies in their own colours (right)."></td>
</tr>
<tr>
<td><sub><b>Street dance, solo.</b> Fast turns and kicks; figures painted on the wall are left out.</sub></td>
<td><sub><b>Street dance, five dancers.</b> One identity each for the whole clip.</sub></td>
</tr>
<tr>
<td><picture><source type="video/mp4" srcset="docs/football.gif"><img src="docs/football.webp" width="100%" alt="An amateur football game with about fifteen players in bibs (left) and the players as 3D bodies (right)."></picture></td>
<td><img src="docs/cooking.webp" width="100%" alt="A cook mixing a batter behind a kitchen counter (left) and his full 3D body, legs included (right)."></td>
</tr>
<tr>
<td><sub><b>Amateur football,</b> about fifteen players crossing and leaving the picture.</sub></td>
<td><sub><b>Cooking.</b> The counter hides the legs; the body model predicts them.</sub></td>
</tr>
<tr>
<td><picture><source type="video/mp4" srcset="docs/sprint-start.gif"><img src="docs/sprint-start.webp" width="100%" alt="Two sprinters leaving the starting position on a track (left) and their two 3D bodies (right)."></picture></td>
<td><img src="docs/squat-coaching.webp" width="100%" alt="A woman squatting with a barbell while her coach watches from behind (left) and both 3D bodies (right)."></td>
</tr>
<tr>
<td><sub><b>Sprint start.</b> Two athletes, each with joint angles and speed.</sub></td>
<td><sub><b>Barbell squat.</b> Knee and hip flexion per repetition; the coach is half hidden.</sub></td>
</tr>
</table>

<sub>Source videos from Mixkit and Pexels; credits in [section 7](#7-models-citation-and-license).</sub>

## 2. Results

**Setup.** Kinesia runs in its default configuration on the raw test videos:
focal length estimated from the image, no ground-truth boxes, no tuning on any
benchmark. The focal length comes from AnyCalib by default; extra rows or
columns show the same pipeline with MoGe-2, the estimator SAM 3D Body's
authors use (`--focal-model moge-2`), and, where the benchmark gives the
camera's calibration, with the camera's own focal length (`--focal`). AnyCalib
is the default because it reads these benchmarks' calibrated cameras more
closely: its mean error is 6.0% on MuPoTS-3D, 3.3% on CMU Panoptic and 21.8% on
BEDLAM, against 8.1%, 11.1% and 33.8% for MoGe-2. Neither model was trained or
adjusted.
Each value is one run over the whole test set, scored with the published
measure ported from its reference code; published values are copied from the
papers' tables. SAM-Body4D ([Gao et al., 2025](https://arxiv.org/abs/2512.08406)),
the open-source video pipeline built on the same models, publishes no numbers
and is run here with the same scoring code.

<p align="center"><img src="docs/benchmark.png" width="100%" alt="Seven bar charts. (a) MuPoTS-3D 3DPCK, all people: Kinesia 93.3, SAM-Body4D 92.9, InterMesh 89.9, SAT-HMR 89.0, Multi-HMR 2 87.9, down to FMPose3D 56.7 and LCR-Net 53.8. (b) MuPoTS-3D IDF1: Kinesia 99.9, SAM-Body4D 99.2, DETRAM 97.4, Multi-HMR 2 96.6, CoMotion 95.9, TRACE 93.4, ByteTrack 84.6, PHALP 81.4, T3DP 79.1. (c) MuPoTS-3D jitter: Kinesia 21.3, SAM-Body4D 222.4, Multi-HMR 2 391.3, ground truth 60.8. (d) CMU Panoptic MPJPE with CRMH's code: Kinesia 94.9, Multi-HMR 2 123.1, BEV 127.5, 3DCrowdNet 127.6, CRMH 143.2, FMPose3D 230.8. (e) TrackID3x3 TI-HOTA: CAMELTrack with rules 85.5, RAM 75.1, Kinesia 72.0, CoMotion 42.2, 4DHumans 5.2. (f) BEDLAM ID switches, log scale: Kinesia 13, DETRAM 37, MaQ 128, Multi-HMR with ByteTrack 515, CoMotion 885, SMPLer-X with ByteTrack 1660. (g) BEDLAM MPJPE: DETRAM 48.7, CoMotion 55.4, Kinesia 64.9, MaQ 79.9, Multi-HMR with ByteTrack 81.6, SMPLer-X with ByteTrack 119.2."></p>

<p align="center"><sub><b>Figure 1.</b> One panel per headline measure, best at the top. Dark blue: Kinesia; mid grey: run here with the same scoring code; light grey: as published.</sub></p>

**Table 1. All results.** Rank: Kinesia's place among the methods that report
the measure on that benchmark, Kinesia and SAM-Body4D included; ties share a
rank. † run here; * trained on the benchmark's own data or domain. The
second and third columns give Kinesia MoGe-2's focal length and, where the
benchmark has one, the camera's calibrated focal length; ranks are those of
the first column. None of these five benchmarks is in the training data of a
model Kinesia runs: SAM 3D Body ([arXiv:2602.15989](https://arxiv.org/abs/2602.15989),
Table 1), SAM 3 ([arXiv:2511.16719](https://arxiv.org/abs/2511.16719), §5 and
App. E.1; its videos come from SA-V, YouTube-1B and SA-FARI), DINOv3
(self-supervised on web images, [arXiv:2508.10104](https://arxiv.org/abs/2508.10104)),
AnyCalib (panoramas, [arXiv:2503.12701](https://arxiv.org/abs/2503.12701)) and
MoGe-2 ([arXiv:2507.02546](https://arxiv.org/abs/2507.02546), Table A.1).

| Benchmark | Measure | Kinesia, AnyCalib (default) | Kinesia, MoGe-2 | Kinesia, camera's focal length | Best other method | Rank |
| --- | --- | ---: | ---: | ---: | --- | :---: |
| **MuPoTS-3D**<br><sub>20 sequences, 2–3 annotated people</sub> | 3DPCK, all annotated people (%) ↑ | **93.3** | 93.4 | 93.4 | 92.9 SAM-Body4D†; 89.9 InterMesh | **1 / 21** |
| | 3DPCK, matched people (%) ↑ | 93.4 | 93.6 | 93.6 | 95.5 NLF-L* | 3 / 19 |
| | MPJPE (mm) ↓ | **94.1** | 94.0 | 94.0 | 94.3 SAM-Body4D† | **1 / 4** |
| | PCOD, depth order (%) ↑ | **99.6** | 99.6 | 99.6 | 99.3 SAM-Body4D†; 98.8 Multi-HMR 2† | **1 / 8** |
| | MRPE, root position (mm) ↓ | 342 | 405 | 249 | 252 Veges & Lorincz | 3 / 8 |
| | 3DPCK_abs (%) ↑ | 5.5 | 7.8 | 22.1 | 50.9 POTR-3D | 5 / 6 |
| | PCK_root, 25 cm (%) ↑ | 29.4 | 35.7 | 60.4 | 62.3 Luvizon et al. | 6 / 6 |
| | IDF1 (%) ↑ | **99.9** | 99.9 | 99.9 | 99.2 SAM-Body4D†; 97.4 DETRAM | **1 / 9** |
| | HOTA (%) ↑ | **82.3** | 82.4 | 82.4 | 80.7 SAM-Body4D†; 78.2 Multi-HMR 2† | **1 / 9** |
| | ID switches ↓ | **0** | 0 | 0 | 0 TRACE, CoMotion, DETRAM, SAM-Body4D† | **1 / 9** |
| | Jitter (10 m/s³) ↓ | **21** | 21 | 21 | 222 SAM-Body4D† | **1 / 3** |
| | Foot sliding (mm) ↓ | **3.9** | 3.9 | 3.8 | 28.2 SAM-Body4D† | **1 / 3** |
| **CMU Panoptic**<br><sub>16 clips, 3–7 people</sub> | MPJPE, CRMH's code (mm) ↓ | **94.9** | 94.0 | 94.7 | 123.1 Multi-HMR 2†; 127.5 BEV† | **1 / 6** |
| | MPJPE, BEV's code (mm) ↓ | **74.3** | 73.6 | 74.3 | 98.3 Multi-HMR 2†; 109.5 BEV | **1 / 4** |
| | MPJPE, code not named (mm) ↓ | 74.3–94.9 | 73.6–94.0 | 74.3–94.7 | 75.9 InterMesh | 1–7 / 13 |
| | MRPE (mm) ↓ | **201** | 307 | 168 | 257 Multi-HMR 2†; 355 Multi-HMR | **1 / 5** |
| | PCOD (%) ↑ | **99.4** | 99.8 | 99.4 | 98.5 Multi-HMR | **1 / 5** |
| **TrackID3x3 Indoor**<br><sub>42 basketball clips, 6 players</sub> | TI-HOTA (%) ↑ | 72.0 | 72.0 | – | 85.5 CAMELTrack + rules* | 3 / 5 |
| **BEDLAM**<br><sub>250 rendered videos, 3–8 people</sub> | ID switches ↓ | **13** | 15 | 20 | 37 DETRAM* | **1 / 6** |
| | IDF1 (%) ↑ | 95.7 | 95.4 | 95.8 | 99.4 DETRAM* | 4 / 6 |
| | MOTA (%) ↑ | 91.4 | 90.8 | 91.5 | 99.2 DETRAM* | 4 / 6 |
| | MPJPE (mm) ↓ | 64.9 | 66.6 | 64.4 | 48.7 DETRAM* | 3 / 6 |
| | PA-MPJPE (mm) ↓ | 47.9 | 48.2 | 47.7 | 24.5 CoMotion* | 5 / 6 |
| | PVE, vertices (mm) ↓ | 61.8 | 64.4 | 60.2 | 56.3 DETRAM* | 2 / 6 |
| **MPI-INF-3DHP**<br><sub>6 sequences, 1 person, 2,875 scored frames</sub> | PCK (%) ↑ | **92.5** | – | – | 86.4 FMPose3D, true 2D | **1 / 9** |
| | AUC (%) ↑ | 53.3 | – | – | 54.6 FMPose3D, true 2D | 3 / 8 |

<sub>
MuPoTS-3D and BEDLAM tracking leave unannotated people out, as TRACE does; BEDLAM's labels omit people cut off at the picture's edges.
MuPoTS-3D MPJPE: the published values are not comparable (NLF-L predicts the benchmark's own joints; Veges & Lorincz count occluded poses).
MRPE on MuPoTS-3D: Veges & Lorincz count every pose, the occluded ones included.
Panoptic, code not named: Kinesia's two values bracket the twelve papers that do not say which scoring code they use.
Multi-HMR's MRPE and PCOD are without the camera, like Kinesia's first two columns; with it, 110 mm and 99.5.
TrackID3x3: the baseline's detector produced the annotated boxes; with the annotations' box margin, learnt on the other clips, Kinesia scores 83.9.
BEDLAM: DETRAM, CoMotion and MaQ train on BEDLAM; SAM 3D Body does not.
FMPose3D†, DeepLabCut's 3D model, lifts each person's 2D keypoints to a pose relative to the pelvis (trained on Human3.6M only); it enters the pose rows of MuPoTS-3D and Panoptic only.
Multi-HMR 2† runs its released checkpoint, detector and tracker on every frame; it trains on BEDLAM, so it does not enter the BEDLAM rows.
MPI-INF-3DHP: the other methods are the lifters of FMPose3D's Table 2, trained on Human3.6M and given the true 2D joints; Kinesia sees only the video. Not run with MoGe-2's or the camera's focal length.
</sub>

**Where Kinesia is behind, measured causes.**

- **Absolute placement** (MuPoTS-3D MRPE 342 mm, 3DPCK_abs 5.5). AnyCalib
  misses the focal length by 6% on average (−6% to +13% per sequence; 3% on
  CMU Panoptic). With the camera's focal length, MRPE falls to 249 mm and
  3DPCK_abs rises to 22.1, so the estimate costs about 90 mm. Over the 20
  sequences MRPE follows the focal miss only loosely (r = 0.41) and is 341 mm
  even where the miss is under 5%.
- **BEDLAM pose** (PA-MPJPE 47.9, MPJPE 64.9 mm). BEDLAM frames its people
  tightly: in 91% of the matched person-frames at least one of the 14 joints
  is outside the picture (88% of ankles), and 18% are more than 60% covered by
  a nearer person. Joints outside the picture err by 74.0 mm against 40.4
  inside; people more than 60% covered by 62.8 mm. On people seen whole and
  uncovered, PA-MPJPE is 31.7 mm (DETRAM, all people: 31.2). The error is SAM
  3D Body's: its per-frame estimate is 1.2–1.8 mm better than the scene on
  30 videos. It is not a joint-definition offset (removing each joint's mean
  offset gains 2 mm). Bodies come out 5% small whatever the focal length.
  AnyCalib reads the renders' focal length 22% off on average, yet the true
  one only lowers MPJPE to 64.4 mm.
- **People sitting** (MPI-INF-3DHP AUC 53.3 against 54.6; MPJPE 71.3 mm,
  against 60.6 for SAM 3D Body's own estimate on the frames it analyses).
  The scene stage assumes people stand on the floor. On TS2, seated people
  score PCK 46.5 (SAM 3D Body alone: 87.2) and MPJPE 138 mm (93), with
  PA-MPJPE close to SAM 3D Body's (61 against 57 mm): the body's shape is
  kept, its orientation is lost. People lying on the floor score PCK 84.5
  (95.9). Standing and moving people are close in PCK (sports: 98.5 against
  99.0), but sitting does not explain all of the gap: MPJPE is higher than SAM
  3D Body's on all six sequences, by 4 to 20 mm (TS5–6 compare different
  frame sets).
- **TrackID3x3** (72.0 against 85.5). Every player keeps the right label (249
  of 252 first-frame matches); the loss is position. Kinesia's box is the
  person's mask, whose bottom sits about 3 px above the annotated box, some
  20 cm on the far side of the court.

<details>
<summary><b>Full tables</b></summary>

**Table 2. MuPoTS-3D, pose and placement.** 3DPCK and 3DPCK_abs: % of joints
within 150 mm; PCK_root: % of people whose root is within 250 mm; MPJPE, PA-MPJPE, MRPE and N-MRPE in mm; PCOD in %.

| Method | Venue | 3DPCK ↑ | 3DPCK matched ↑ | MPJPE ↓ | PA-MPJPE ↓ | 3DPCK_abs ↑ | PCK_root ↑ | MRPE ↓ | N-MRPE ↓ | PCOD ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LCR-Net | CVPR'17 | 53.8 | 62.4 | – | – | – | – | – | – | – |
| Mehta et al. | 3DV'18 | 65.0 | 69.8 | – | – | – | – | – | – | – |
| Moon et al. | ICCV'19 | 81.8 | 82.5 | – | – | 31.8 | 31.0 | – | – | 92.6 |
| CRMH | CVPR'20 | 69.1 | 72.2 | – | – | – | – | – | – | – |
| SMAP | ECCV'20 | 73.5 | 80.5 | – | – | 38.7 | 45.5 | – | – | 97.0 |
| Veges & Lorincz | ICONIP'20 | 85.3ᶠ | – | 103ᶠ | – | – | – | **252**ᶠ | 221ᶠ | – |
| ROMP | ICCV'21 | 69.9 | 72.2 | – | – | – | – | 1688 | – | 91.2 |
| 3DCrowdNet | CVPR'22 | 72.7 | 73.3 | – | – | – | – | – | – | – |
| BEV | CVPR'22 | 70.2 | 75.2 | – | – | – | – | 1884 | – | 91.3 |
| Luvizon et al. | CGF'23 | 78.9 | – | – | – | – | **62.3** | 266 | – | – |
| POTR-3D | ICCV'23 | 83.7 | – | – | – | **50.9**ᵃ | – | – | – | – |
| Multi-HMR | ECCV'24 | 85.0 | 89.3 | – | – | – | – | 1125ᵇ | – | 95.1ᵇ |
| NLF-L | NeurIPS'24 | – | **95.5** | 54.9ʰ | – | – | – | – | – | – |
| SAT-HMR | CVPR'25 | 89.0 | 90.1 | – | – | – | – | – | – | – |
| MA-HMR | CVPR-F'26 | 87.0 | 89.8 | – | – | – | – | – | – | – |
| DGG-HMR | ICML'26 | 86.2 | 90.1 | – | – | – | – | – | – | – |
| MUG | IJCV'26 | 78.0 | 78.9 | – | – | – | – | – | – | – |
| InterMesh | arXiv'26 | 89.9 | 90.3 | – | – | – | – | – | – | – |
| FMPose3D, run hereᵖ | CVPR'26 | 56.7 | 61.3 | 193.5 | 133.4 | – | – | – | – | – |
| Multi-HMR 2, run hereᵛ | arXiv'26 | 87.9 | 90.0 | 106.5 | 71.7 | 9.1 | 35.3 | 346 | 247 | 98.8 |
| SAM-Body4D, run here | arXiv'25 | 92.9 | 93.8 | 94.3 | **63.3** | 5.0 | 32.5 | 383 | 210 | 99.3 |
| **Kinesia** | | **93.3** | 93.4 | **94.1** | 63.7 | 5.5 | 29.4 | 342 | **193** | **99.6** |
| *Kinesia, MoGe-2 focal length*ᵍ | | *93.4* | *93.6* | *94.0* | *63.7* | *7.8* | *35.7* | *405* | *213* | *99.6* |
| *Kinesia, camera's focal length*ʲ | | *93.4* | *93.6* | *94.0* | *63.7* | *22.1* | *60.4* | *249* | *189* | *99.6* |

ᵃ All people, a stricter count than matched people.
PCK_root: Luvizon et al.'s Table 1 also gives XNect, 31.6, a method not listed here.
ᵇ Without the camera; 514 and 97.9 with it. ROMP and BEV are without it.
ᶠ All poses, the occluded ones included; on detected poses only 86.8, 100 and 225, and N-MRPE 189 on visible poses.
ʰ NLF-L predicts the benchmark's own joints.
ᵍ `--focal-model moge-2`; not ranked.
ᵖ Its own human pipeline on every person: YOLOv3, HRNet-W48 keypoints, then the lifter trained on Human3.6M; no position in the scene, no tracking.
ʲ `--focal` set to each sequence's focal length fitted to its 2D and 3D annotations (`mupots-focal.json`); not ranked.
ᵛ Its released checkpoint (Multi-HMR 2.b), detector, predicted camera and tracker on every frame; joints from its Anny mesh through Anny's SMPL map and the same regressor.
DETRAM (ECCV'26) states 97.8 3DPCK@150 in an ablation without saying whether missed people count; left out.

**Table 3. MuPoTS-3D, tracking.** Boxes and identities of T3DP and PHALP;
HOTA is one figure for the dataset.

| Method | Venue | Unannotated people | IDs ↓ | MOTA ↑ | IDF1 ↑ | HOTA ↑ |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| T3DP | NeurIPS'21 | not stated | 38 | 62.1 | 79.1 | 59.2 |
| PHALP | CVPR'22 | not stated | 22 | 66.2 | 81.4 | 59.4 |
| ByteTrack | ECCV'22 | left out | 15 | 73.3 | 84.6 | 63.5 |
| TRACE | CVPR'23 | left out | **0** | 86.9 | 93.4 | 65.3 |
| CoMotion | ICLR'25 | not stated | **0** | 92.1 | 95.9 | 69.2 |
| DETRAM | ECCV'26 | not stated | **0** | 95.9 | 97.4 | 71.3 |
| Multi-HMR 2, run here | arXiv'26 | left out | 7 | 96.6 | 96.6 | 78.2 |
| SAM-Body4D, run here | arXiv'25 | left out | **0** | 98.3 | 99.2 | 80.7 |
| **Kinesia** | | left out | **0** | **99.8** | **99.9** | **82.3** |

Published HOTA is measured on each system's own boxes; the rows run here on
boxes around the projected joints. Counting unannotated bystanders as errors,
Kinesia scores 0, 43.8, 78.0 and 66.3.

**Table 4. MuPoTS-3D, motion** (30 fps). No published value on MuPoTS-3D is
comparable (see Protocol).

| Measure ↓ | Multi-HMR 2, run here | SAM-Body4D, run here | **Kinesia** |
| --- | ---: | ---: | ---: |
| Jitter (10 m/s³); ground truth 61 | 391 | 222 | **21** |
| Accel error (m/s²) | 26.4 | 22.5 | **15.3** |
| MPJVE, pelvis-centred (mm/frame) | 22.5 | 19.5 | **15.8** |
| Foot sliding, ankles (mm) | 53.8 | 28.2 | **3.9** |
| WA-MPJPE100 (mm) | 143.5 | 96.6 | **84.2** |
| W-MPJPE100 (mm) | 216 | 137 | **123** |
| RTE (%) | 4.2 | 2.5 | **2.0** |

Kinesia's jitter is below the ground truth's own (a markerless capture), so
part of the gain is smoothing below the annotation's noise.

**Table 5. CMU Panoptic.** MPJPE and MRPE in mm, PCOD in %. CRMH's code gives
each annotated person the nearest prediction in 3D, at no cost for a miss;
BEV's matches in 2D and counts a miss as 150 mm.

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
| FMPose3D, run hereᵖ | CVPR'26 | 230.8 | 240.8 | – | – | – |
| Multi-HMR 2, run hereᵛ | arXiv'26 | 123.1 | 98.3 | – | 257 | 95.3 |
| **Kinesia** | | **94.9** | **74.3** | – | **201** | **99.4** |
| *Kinesia, MoGe-2 focal length*ᵍ | | *94.0* | *73.6* | – | *307* | *99.8* |
| *Kinesia, camera's focal length*ʲ | | *94.7* | *74.3* | – | *168* | *99.4* |

ᵇ Without the camera; 110 and 99.5 with it.
ᵉ BEV's released predictions, scored here with CRMH's code.
ⁱ ROMP with its HRNet-32 backbone, the value BEV and Multi-HMR quote.
ᵖ As in Table 2: YOLOv3, HRNet-W48, then the lifter, on every person; its PA-MPJPE here is 194 mm.
ᵛ As in Table 2; MRPE and PCOD with the camera it predicts; its PA-MPJPE here is 68.1 mm.
ᵍ `--focal-model moge-2`; not ranked.
ʲ `--focal` set to the focal length in each camera's calibration file; not ranked.
Multi-HMR 2's published values divide MPJPE by detection F1; the row above is its run here. Not comparable: MuPPet and Luvizon et al. (three sequences), SMAP (trains on Panoptic).

**Table 6. CMU Panoptic, Kinesia's other measures** (no paper publishes them on this test set).

| PA-MPJPE (mm) | Accel (m/s²) | MPJVE (mm/frame) | Jitter (10 m/s³) | Foot sliding (mm) | W-MPJPE100 (mm) | WA-MPJPE100 (mm) | RTE (%) | IDs | MOTA | IDF1 | HOTA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 56.1 | 4.2 | 4.3 | 14.7 (ground truth 11.0) | 3.5 | 108.9 | 68.2 | 2.0 | 2 | 98.2 | 99.0 | 84.0 |

**Table 7. TrackID3x3 Indoor** (42 clips). TI-HOTA counts a court position
(τ = 1 m) only if it carries the player's label. Kinesia's tracks replace the
baseline's CAMELTrack tracks in the dataset's own pipeline (box bottom through
the court homography, the baseline's rules, official TI-HOTA). Outdoor, which
needs jersey numbers read, is not run.

| Method | Venue | TI-HOTA ↑ | TI-DetA ↑ | TI-AssA ↑ |
| --- | --- | ---: | ---: | ---: |
| 4DHumans | ICCV'23 | 5.2 | 4.9 | 5.5 |
| CoMotion | ICLR'25 | 42.2 | 32.9 | 54.1 |
| RAM | CVPR'26 | 75.1 | 62.9 | **89.7** |
| CAMELTrack + rules (dataset baseline)ᵏ | MMSports'25 | **85.5** | **84.9** | 86.2 |
| **Kinesia** + the baseline's rules | | 72.0 | 71.1 | 72.9 |
| *Kinesia, box margin of the annotations*ᵐ | | *83.9* | *83.3* | *84.6* |

ᵏ Its YOLOX detector is the one whose boxes were corrected into the ground truth.
ᵐ Diagnostic, not the protocol: each box bottom lowered by the ground-truth boxes' margin (3.4% of box height), measured on the other 41 clips.
With MoGe-2's focal length (`--focal-model moge-2`) Kinesia also scores 72.0.
The 4DHumans, CoMotion and RAM rows are RAM's Table 2, which does not say how court positions and labels were obtained; they are not rerun here (4DHumans and CoMotion need the SMPL model, which is behind a registration).

**Table 8. BEDLAM**, MaQ's 250-video 6 fps subset (30,201 annotated person-frames). MPJPE, PA-MPJPE and PVE in mm.

| Method | Venue | IDs ↓ | MOTA ↑ | IDF1 ↑ | HOTA ↑ | MPJPE ↓ | PA-MPJPE ↓ | PVE ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Faster R-CNN + SMPLer-X + ByteTrack | | 1660 | 78.8 | 81.1 | 70.4ⁿ | 119.2 | 52.6 | 129.2 |
| Multi-HMR + ByteTrack | | 515 | 91.4 | 92.5 | 84.6ⁿ | 81.6 | 42.9 | 88.9 |
| MaQ | CVPR'25 | 128 | 95.2 | 97.0 | 97.7ⁿ | 79.9 | 45.6 | 86.4 |
| CoMotion | ICLR'25 | 885 | 95.2 | 97.4 | 70.9ⁿ | 55.4 | **24.5** | 62.2 |
| DETRAM | ECCV'26 | 37 | **99.2** | **99.4** | 95.9ⁿ | **48.7** | 31.2 | **56.3** |
| **Kinesia** | | **13** | 91.4 | 95.7 | 85.0 | 64.9 | 47.9 | 61.8 |
| *Kinesia, MoGe-2 focal length*ᵍ | | *15* | *90.8* | *95.4* | *84.8* | *66.6* | *48.2* | *64.4* |
| *Kinesia, camera's focal length*ʲ | | *20* | *91.5* | *95.8* | *85.1* | *64.4* | *47.7* | *60.2* |

ⁿ The papers do not say how boxes are compared for HOTA (MaQ's HOTA is above its own MOTA and IDF1); not set beside Kinesia's.
ᵍ `--focal-model moge-2`; not ranked.
ʲ `--focal` set to the renders' focal length, 1777.8 px, from the labels; not ranked.
Kinesia finds 96.9% of the annotated person-frames; nearly half (46%) of those it misses are less than a tenth visible.
Counting people the labels omit as errors, Kinesia scores 28, 80.3, 90.7 and 80.9.

**Table 9. MPI-INF-3DHP**, the six test sequences (2,875 frames marked
valid in the test set's `annot_data.mat`; its README's weights add up to
2,929). PCK: % of the 17 joints within 150 mm of `univ_annot3`, both centred
on the pelvis, no rescaling; AUC over 0–150 mm; pooled over every frame, as
FMPose3D's evaluation code. GS: studio with green screen (TS1–2); noGS:
studio without (TS3–4); outdoors: TS5–6.

| Method | Venue | 2D input | GS ↑ | noGS ↑ | Outdoors ↑ | PCK ↑ | AUC ↑ | MPJPE ↓ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SimpleBaseline | | true | 49.8 | 42.5 | 31.2 | 42.5 | 17.0 | – |
| GraFormer | | true | 80.1 | 77.9 | 74.1 | 79.0 | 43.8 | – |
| GraphSH | | true | 81.5 | 81.7 | 75.2 | 80.1 | 45.8 | – |
| PerturbPE | | true | 80.0 | 79.0 | 84.0 | 82.0 | – | – |
| Zeng et al. | | true | – | – | 84.6 | 82.1 | 46.2 | – |
| UGRN | | true | 86.2 | 84.7 | 81.9 | 84.1 | 53.7 | – |
| ProPose | | true | 83.9 | 85.5 | 83.4 | 84.4 | 52.1 | – |
| FMPose3D | CVPR'26 | true | 86.1 | 87.1 | 86.5 | 86.4 | **54.6** | – |
| SAM 3D Body alone, matched framesˢ | | video | 97.3 | 97.7 | 98.0 | 97.5 | 59.9 | 60.6 |
| **Kinesia** | | video | **90.9** | **92.5** | **95.1** | **92.5** | 53.3 | 71.3 |
| *Kinesia, matched frames* | | video | *91.5* | *95.6* | *95.4* | *93.9* | *54.1* | *71.3* |

The published rows are FMPose3D's Table 2; all are trained on Human3.6M and
lift the true 2D joints, which never miss a frame. Kinesia counts a frame
where it finds nobody within 40 px of the true 2D joints as every joint
wrong (1.5% of frames); "matched frames" leaves them out.
ˢ Kinesia's own SAM 3D Body pass, on the frames it analyses and finds the
person (85.8% of frames: TS5–6 are filmed at 50 fps and analysed at 25);
not ranked, as it is a part of Kinesia scored on fewer frames.

</details>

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
- **MPI-INF-3DHP**: the test set's six sequences made into videos at their
  frame rates (TS1–4 at 25 fps, the studio rate of the dataset's
  `mpii_get_sequence_info.m`; TS5–6 at 50 fps, the test videos [Einfalt et
  al.](https://arxiv.org/abs/2210.06110), Sec. 4.1, find at 50 Hz). Tracking
  3,000 frames needs about 45 GB, more than the 40 GB GPU used, so each
  studio sequence is analysed as four consecutive videos of at most 1,600
  frames.
  Measures as FMPose3D's `3dhp_test/lib/eval_cal.py` and
  `lib/dataset_3dhp.py` (commit cdf9159); on each valid frame the person
  whose projected joints lie within 40 px of at least half the true ones is
  scored. Checked: the true joints given as a prediction score PCK 100, AUC
  96.8 (the 0 mm threshold counts nothing) and MPJPE 0.
- **FMPose3D** ([arXiv:2602.05755](https://arxiv.org/abs/2602.05755),
  [code](https://github.com/AdaptiveMotorControlLab/FMPose3D), commit
  cdf9159; DeepLabCut's `fmpose3d_humans`): its human pipeline, run for
  every person YOLOv3 finds (its own pipeline and DeepLabCut's keep one
  person per frame), every frame, flip test-time augmentation, 3
  integration steps; joints in its Human3.6M order, legs swapped to the
  regressor's. Checked: on a single-person crop the same calls match its
  `predict` within 0.1 mm.
- **Multi-HMR 2** ([arXiv:2606.14841](https://arxiv.org/abs/2606.14841),
  [code](https://github.com/naver/multi-hmr2), commit f066532; NAVER's
  non-commercial license): its released `multihmr2.pt` (Multi-HMR 2.b), full
  Anny mesh, default detection threshold (0.4) and 3D suppression (0.25 m),
  and its `FeatPelvisTracker` fed as its `infer_video` feeds it, on every
  frame; its own camera. Joints: the Anny mesh carried onto SMPL by
  Anny's `anny2smpl.pth` (the map its paper uses), then SPIN's Human3.6M
  regressor. Checked on three frames of TS1: 2D joints within 23–40 px of
  the annotations on 2048-px frames.
- **SAM-Body4D** ([code](https://github.com/gaomingqi/sam-body4d), commit
  21af102): automatic mode, every frame, NVIDIA H100 (80 GB) GPUs, occlusion
  refiner off (it multiplies memory and time), SAM 3.1 in place of SAM 3, same boxes.
- **Published numbers**: [FMPose3D](https://arxiv.org/abs/2602.05755) Table 2
  (also the other MPI-INF-3DHP lifters); [InterMesh](https://arxiv.org/abs/2605.04554) Tables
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
  does not use. `kinesia-calibrated-*` is the
  first command on runs created with `--focal` set
  to the values of `mupots-focal.json` (least-squares pinhole fit to each
  sequence's 2D and 3D annotations). The `*-moge2` files are the same
  commands on runs created with `--focal-model moge-2`. `panoptic-calibrated` and
  `bedlam-calibrated` are the Panoptic and BEDLAM commands on runs created
  with `--focal` set to the focal length in each camera's calibration file
  and in BEDLAM's labels (1777.8 px).
  ```bash
  python scripts/benchmark_mupots.py <MultiPersonTestSet> <mupots_gt.pickle> <mhr2smpl_mapping.npz> <J_regressor_h36m.npy> <run id>... [--frames analysed] --json <kinesia.json>
  python scripts/benchmark_mupots_sambody4d.py score <MultiPersonTestSet> <mupots_gt.pickle> <mhr2smpl_mapping.npz> <J_regressor_h36m.npy> <ts folder>... [--frames analysed] --json <sambody4d.json>
  python scripts/benchmark_fmpose3d.py run <out> <video>...   # in FMPose3D's environment, GPU
  python scripts/benchmark_fmpose3d.py score mupots <MultiPersonTestSet> <mupots_gt.pickle> <npz>... --json <fmpose3d-mupots.json>
  python scripts/benchmark_fmpose3d.py score panoptic <panoptic_annot> <panoptic raw> <npz>... --json <fmpose3d-panoptic.json>
  python scripts/benchmark_multihmr2.py run <out> <multihmr2.pt> <anny2smpl.pth> <J_regressor_h36m.npy> <video>...   # with multihmr2 installed, GPU
  python scripts/benchmark_multihmr2.py score mupots <MultiPersonTestSet> <mupots_gt.pickle> <npz>... --json <multihmr2-mupots.json>
  python scripts/benchmark_multihmr2.py score panoptic <panoptic_annot> <panoptic raw> <npz>... --json <multihmr2-panoptic.json>
  python scripts/benchmark_panoptic.py <panoptic_annot> <panoptic raw> <mhr2smpl_mapping.npz> <J_regressor_h36m.npy> <run id>... --check-bev <cmu_panoptic_predictions.npz> --json <panoptic.json>
  python scripts/benchmark_trackid3x3.py <TrackID3x3 repo> <run id>... [--no-merge | --learn-margin] --json <trackid3x3.json>
  python scripts/benchmark_3dhp.py <mpi_inf_3dhp_test_set> <mhr2smpl_mapping.npz> <J_regressor_h36m.npy> <run id>... --json <3dhp.json>
  python scripts/benchmark_bedlam.py <20221018_3-8_250_batch01hand_6fps.npz> <SMPL-X models> <mhr2smplx_mapping.npz> <SMPLX_to_J14.npy> <run id>... --json <bedlam.json>
  python scripts/plot_benchmark.py <kinesia-all.json> <sambody4d-all.json> <kinesia-analysed.json> <sambody4d-analysed.json> <panoptic.json> <trackid3x3.json> <bedlam.json> <fmpose3d-mupots.json> <fmpose3d-panoptic.json> <multihmr2-mupots.json> <multihmr2-panoptic.json>
  ```

</details>

## 3. Method

```mermaid
flowchart LR
    A[Video] --> B["SAM 3.1<br/>masks of everyone,<br/>followed through the clip"]
    B --> C["AnyCalib or MoGe-2<br/>focal length"]
    C --> D["SAM 3D Body<br/>one body per person<br/>and frame"]
    D --> E["DINOv3<br/>appearance"]
    E --> F["Scene build (CPU)<br/>identities · floor · contact and flight · foot lock"]
    F --> G["Web viewer<br/>and measurements"]
```

The four models run once each on the GPU. Everything Kinesia adds is in the
scene build, which is deterministic and runs on the CPU:

1. **Identities.** A mask that slides onto someone else during an occlusion
   is cut where it changes; the pieces are joined again by appearance (DINOv3
   features of head, torso and legs, clothing colours), with a score
   calibrated on each video. Two people seen together are never one; no
   identity moves faster than a sprint.
2. **One body shape per person**, the median over their clearest views;
   joint rotations filtered without lag (One Euro filter).
3. **One shared floor**, fitted under everybody's feet. Each person slides
   along their camera ray until their feet meet it: the image does not move,
   only the depth error goes away.
4. **Contact and flight.** Each trajectory is one least-squares problem over
   the clip: close to the image, planted feet still, constant velocity on the
   floor, free fall in the air.
5. **Foot lock.** Inverse kinematics holds planted feet in place and above
   the floor.
6. **Cleaning.** Spectators whose feet never reach the floor, figures painted
   on walls and masks that swallow a neighbour are left out.

## 4. Installation and use

```bash
git clone https://github.com/flyaurelien/kinesia.git && cd kinesia
uv sync --frozen        # Python 3.12 environment from the lock file
uv run kinesia setup    # models, GPU packages when a CUDA GPU is found, web app
uv run kinesia app      # http://127.0.0.1:4001
```

With [Claude Code](https://code.claude.com/docs/en/overview), open the
cloned folder and use its skills:

- `/kinesia-setup` checks what the computer can run, installs it and starts
  the app. You still accept the model licenses and sign in to Hugging Face
  yourself.
- `/kinesia-analyze <path to a video or a folder>` asks where to run it (this
  computer or a GPU machine over SSH, each with its estimated time), opens its
  page in the app, shows a progress bar with the time spent, and gives you the
  link to the result in 3D.
- `/kinesia-mocap [run id] [characters and look]` turns an analysis into
  motion capture in [Blender](https://www.blender.org/) (installed if
  missing): the floor, the camera that filmed it, and each person driving a
  rigged character you give (`.glb` or `.fbx`, e.g. from Mixamo or Sketchfab)
  or the Kinesia body, feet on the floor. It renders a video, optionally with
  the camera slowly turning around the people, and keeps the Blender scene.

| Machine | View analyses, build 3D scenes | Analyse a new video |
| --- | :---: | :---: |
| Linux, NVIDIA GPU ≥ 32 GB | yes | yes (tested: A100 40 GB) |
| Windows, NVIDIA GPU ≥ 32 GB | yes | expected, not tested; WSL2 is safer |
| Mac with Apple silicon, 32 GB or more | yes | yes, slower (see below) |
| No NVIDIA GPU, Intel Mac | yes | no |

On Apple silicon, SAM 3D Body, AnyCalib and DINOv3 run on Metal (SAM 3D
Body's body model on the CPU), and SAM 3.1's detector runs through
[`mlx-vlm`](https://github.com/Blaizzy/mlx-vlm) with the
[`mlx-community/sam3.1-bf16`](https://huggingface.co/mlx-community/sam3.1-bf16)
conversion. Its people are detected on every frame and linked, without SAM
3.1's video tracker (`--tracker` and `--max-people` do not apply), and far
people can be missed. On the same tracks and focal length, its bodies match
the CUDA run within 2.3 mm (mean keypoint distance after aligning the pelvis,
48 people of one clip). The pipeline has not been benchmarked on a Mac.

**Requirements:** [`uv`](https://docs.astral.sh/uv/), `git`, `ffmpeg`,
Node.js 24. SAM 3.1 and SAM 3D Body are gated: accept their licenses on
Hugging Face ([facebook/sam3.1](https://huggingface.co/facebook/sam3.1),
[facebook/sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3))
and run `uv run hf auth login` before `kinesia setup`.

```bash
uv run kinesia new <video|folder> [--name NAME] [--focal PIXELS | --focal-model anycalib|moge-2] [--first-people] [--moving-camera] [--tracker video|roster] [--min-person-height PIXELS]
uv run kinesia process <run-id>     # GPU stages, then the 3D scene; resumes where it stopped
uv run kinesia progress <run-id>... # progress bar and time spent
uv run kinesia scene <run-id>       # rebuild the 3D scene only
uv run kinesia cancel <run-id>      # stop; the GPU is freed
uv run kinesia doctor               # what this machine can run
```

| Option | Use |
| --- | --- |
| `--focal PIXELS` | calibrated camera; replaces the estimated focal length (MuPoTS-3D MRPE 342 → 249 mm) |
| `--focal-model` | which model estimates the focal length: `anycalib` (default) or `moge-2` |
| `--first-people` | keep only the people present at the start (a patient and a therapist) |
| `--moving-camera` | panning or hand-held camera: tracking, identities and smoothing kept; floor, contact and gravity skipped |
| `--tracker roster` | crowds: every frame detected on its own (in tiles when people are small) and linked, with no limit on the number of people; GPU memory stays flat (a 20 s street clip: 10 GB, 106 people per frame) |
| `--min-person-height` | people shorter than this many pixels get no 3D body (default 48) |

Each analysis lives in `output/<run-id>/`: `video.mp4`, raw model outputs in
`raw/`, viewer files in `scene/`. The viewer shows bodies, skeletons, trails
and the source video; its motion panel gives each person's distance, speed,
jumps and joint angles, exported as CSV or JSON.

```text
src/kinesia/
  cli.py, pipeline.py   commands and the steps of an analysis
  inference/            GPU stages: SAM 3.1 tracking, lens, SAM 3D Body, appearance
  scene/                identities, floor, trajectories, foot lock, metrics, export
web-viewer/             Next.js app: library, processing status, 3D viewer
scripts/                benchmark scoring and the figure
vendor/                 SAM 3D Body code
tests/                  backend tests
```

```bash
uv run python -m unittest discover -s tests
cd web-viewer && npx tsc --noEmit && npm test && npm run build   # stop `kinesia app` first
```

## 5. Compute

One NVIDIA A100 (40 GB), MuPoTS-3D runs: 1080p-class video, 4.0 people per
frame, 4,899 analysed frames.

| Stage | Device | Time |
| --- | --- | ---: |
| SAM 3.1 tracking | GPU | 0.15 s / frame |
| SAM 3D Body | GPU | 0.06 s / person / frame |
| DINOv3 appearance | GPU | 0.05 s / frame |
| Whole GPU job, model loading included | GPU | 0.81 s / frame |
| Scene build | CPU (laptop) | 0.03 s / frame |

Peak GPU memory 24–30 GB on the benchmark clips. SAM 3.1's tracking state
grows with frames and people (about 20 MB per frame on the streetball clip):
about 2,500 frames with 20 people fit on an 80 GB GPU. The models run in
bfloat16 (NVIDIA Ampere or newer). Offline: about 25 times slower than the
video for four people.

## 6. Limitations

- **Fixed camera** for the full pipeline; `--moving-camera` is the fallback.
- **Feet must be seen** to measure the floor; people at least 50 px tall.
  Without a visible foot the floor is guessed and no foot is held on it.
- **Absolute position and size are estimates** (MRPE 34 cm on MuPoTS-3D, 20 cm
  on CMU Panoptic). Body size follows the model's prior: 10 cm of true height
  difference reads as about 1.2 cm. Compare distances and speeds between
  people of one clip.
- **Joint angles carry the body model's bias**: standing straight reads about
  15° of knee flexion. Compare over time or between people.
- **Identity uses appearance only**; shirt numbers are not read.
- **Not evaluated**: RICH; Human3.6M (its download needs an account, and
  registration was not open to us); 3DPW, EgoHumans and Harmony4D are in SAM
  3D Body's training data.
- Research tool; not a medical device, not validated against marker-based
  motion capture.

## 7. Models, citation and license

Model weights come from their publishers; none are redistributed here.

| Model | Role | Paper | Weights | License |
| --- | --- | --- | --- | --- |
| SAM 3.1 (Object Multiplex) | detection, segmentation, tracking | [arXiv:2511.16719](https://arxiv.org/abs/2511.16719) | [facebook/sam3.1](https://huggingface.co/facebook/sam3.1) | SAM License (gated) |
| SAM 3D Body | 3D body per person ([MHR](https://github.com/facebookresearch/MHR)) | [arXiv:2602.15989](https://arxiv.org/abs/2602.15989) | [facebook/sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3) | SAM License (gated) |
| DINOv3 ViT-H+ | appearance | [arXiv:2508.10104](https://arxiv.org/abs/2508.10104) | [timm/vit_huge_plus_patch16_dinov3.lvd1689m](https://huggingface.co/timm/vit_huge_plus_patch16_dinov3.lvd1689m) | DINOv3 License |
| AnyCalib | focal length | [arXiv:2503.12701](https://arxiv.org/abs/2503.12701) | [javrtg/AnyCalib](https://huggingface.co/javrtg/AnyCalib) (`anycalib_pinhole.pt`) | Apache-2.0 |
| MoGe-2 | focal length (`--focal-model moge-2`) | [arXiv:2507.02546](https://arxiv.org/abs/2507.02546) | [Ruicheng/moge-2-vitl-normal](https://huggingface.co/Ruicheng/moge-2-vitl-normal) | MIT (code) |

```bibtex
@software{kinesia2026,
  title  = {Kinesia: Open-Source, Multi-Person, Markerless Motion Capture and 3D Reconstruction from Monocular Video},
  author = {{Kinesia contributors}},
  year   = {2026},
  url    = {https://github.com/flyaurelien/kinesia}
}
```

Please also cite [SAM 3](https://arxiv.org/abs/2511.16719) (Carion et al.,
2025), [SAM 3D Body](https://arxiv.org/abs/2602.15989) (Yang et al., 2026),
[DINOv3](https://arxiv.org/abs/2508.10104) (Siméoni et al., 2025),
[AnyCalib](https://arxiv.org/abs/2503.12701) (Tirado-Garín and Civera, 2025)
and, with `--focal-model moge-2`, [MoGe-2](https://arxiv.org/abs/2507.02546)
(Wang et al., 2025).

**License.** Kinesia's code: [CC0 1.0 Universal](LICENSE). `vendor/sam-3d-body-main`
keeps Meta's SAM License; model weights keep their own terms. Benchmark data
is not redistributed.

**Example videos.** Street dance by Mixkit
([solo](https://mixkit.co/free-stock-video/a-young-woman-wearing-urban-trendy-clothes-dances-on-the-51323/),
[group](https://mixkit.co/free-stock-video/a-group-of-trendy-urban-young-people-dancing-on-a-51294/),
[license](https://mixkit.co/license/#videoFree)); on Pexels
([license](https://www.pexels.com/license/)): streetball by Khanh Hoang Minh,
[football](https://www.pexels.com/video/31370180/) by Usman AbdulrasheedGambo,
[cooking](https://www.pexels.com/video/8779935/) by Gustavo Fring,
[sprint](https://www.pexels.com/video/8691728/) by Yaroslav Shuraev,
[squat](https://www.pexels.com/video/4859747/) by Ketut Subiyanto.
