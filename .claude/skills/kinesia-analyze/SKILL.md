---
name: kinesia-analyze
description: Analyse a video file, or every video of a folder, with Kinesia and add it to the web app. Use when the person gives a video or a folder (a path or a file) and wants it analysed, processed or reconstructed in 3D. To install Kinesia first, use kinesia-setup.
argument-hint: <path to a video or a folder of videos> [options]
---

# Analyse videos

The video or folder: $ARGUMENTS

If no path was given, ask for it. Run every command from the repository root
and quote the path (it may hold spaces). The video itself is only read: the
analysis works on a copy in `output/<run-id>/`.

## 1. Can this computer do it?

```bash
uv run kinesia doctor
```

If it is not `ok`: when something is only missing (packages, models, ffmpeg),
follow `kinesia-setup` first, then come back here. When this computer cannot
analyse at all, stop and say why.

## 2. Create the analysis

```bash
uv run kinesia new "<video>"
```

It prints one run id per line: one for a file, one per video of a folder. Add an option only when the person's words call for it:

| They say | Option |
| --- | --- |
| a name for it | `--name "NAME"` |
| the camera pans or is hand-held | `--moving-camera` |
| only the people there at the start | `--first-people` |
| a crowd, dozens of people | `--tracker roster` |
| the focal length in pixels | `--focal PIXELS` |

## 3. Process and show progress

```bash
uv run kinesia process <run-id>
```

Run it in the background: it takes minutes. With several runs, process them one
after the other (they share the GPU). While it runs, about once a minute:

```bash
uv run kinesia progress <run-id> [<run-id> ...]
```

and paste its lines, as they are, in a code block in your reply: a progress bar,
the step and the time spent for each video. Say nothing else between two updates.

If a run fails, report the last lines of its output; running the same command
again resumes where it stopped. `uv run kinesia cancel <run-id>` stops it and
frees the GPU.

## 4. Open the result

When a run is done, if http://127.0.0.1:4001 does not answer, run
`uv run kinesia app` in the background (it stays running). Then give the person,
for each video: the link http://127.0.0.1:4001/runs/<run-id> (open it for them),
the inference time (the final `kinesia progress` line) and the number of people
(`people` in `output/<run-id>/scene/scene.json`).
