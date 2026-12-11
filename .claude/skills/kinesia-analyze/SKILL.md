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

## 1. What can run it?

```bash
uv run kinesia doctor
```

It names the machine the analysis would run on. When it names a runner of
`local.env` (`KINESIA_RUNNER`) rather than this computer's GPU, also run
`KINESIA_RUNNER= uv run kinesia doctor` to know whether this computer can run
it too. When something is only missing here (packages, models, ffmpeg), follow
`kinesia-setup` first, then come back.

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

Each video's frames are its duration times its frame rate:

```bash
ffprobe -v error -select_streams v:0 -show_entries format=duration:stream=avg_frame_rate -of default=nw=1 "output/<run-id>/source.mp4"
```

## 3. Ask where to run it, with the time it will take

Ask the person, in one question, where to run it. Offer only what exists:

- **This computer**, when step 1 found it can analyse.
- **The runner in `local.env`**, when one is set.
- **Another machine of theirs with an NVIDIA GPU** (a server or a cloud VM they
  reach over SSH): always offer it; they give the SSH host.

Give each choice its estimate, from the frames of all the videos and an assumed
4 people per frame (say it is an assumption; crowds take longer):

`T ≈ frames × (a + b × people)`

| Machine | a (s / frame) | b (s / person / frame) | Source |
| --- | ---: | ---: | --- |
| NVIDIA A100 40 GB | 0.6 | 0.06 | measured, MuPoTS-3D runs (README, Compute) |
| Apple M4 Max | 2.5 | 2.5 | measured once, 480 frames, machine under load |

Add about 1 min of model loading per video. For another GPU or another Apple
chip there is no measurement: give the closest row and say it is a rough
guess (a smaller Apple chip is slower). Example: 20 s at 24 fps (480 frames),
4 people: A100 about 8 min, M4 Max about 1 h 40 min.

## 4. Open the app

If http://127.0.0.1:4001 does not answer, run `uv run kinesia app` in the
background (it stays running) and wait until it answers. Then open
http://127.0.0.1:4001/runs/<run-id> for the person (`open` on macOS, `xdg-open`
on Linux, `start` on Windows); with several runs, open the first. The page
shows the video and the progress of each step, and turns into the 3D viewer
when the run is done.

## 5. Process and show progress

On the runner of `local.env`, or on this computer when no runner is set:

```bash
uv run kinesia process <run-id>
```

On this computer when a runner is set: `KINESIA_RUNNER= uv run kinesia process <run-id>`.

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

### On another machine over SSH

Kinesia must be set up there once: clone this repository there
(`git remote get-url origin` gives its address), then follow `kinesia-setup`
on it through `ssh <host>` (it needs `uv run hf auth login` there with the
person's own token: let them type it). Then:

1. Copy each run made in step 2 there, so it keeps its id:
   `rsync -a output/<run-id>/ <host>:<clone>/output/<run-id>/`.
2. Start `uv run kinesia process <run-id>` there with `nohup`, so it survives
   the SSH session, and follow it with `ssh <host>` and `uv run kinesia progress`,
   as above.
3. When it is done, copy the run back: `rsync -a <host>:<clone>/output/<run-id>/ output/<run-id>/`.
   The local app shows it at http://127.0.0.1:4001/runs/<run-id>; open it.

The local page shows the run only once it is copied back, so the progress is
the one in the chat.

## 6. Give the result

When a run is done, give the person, for each video: the link
http://127.0.0.1:4001/runs/<run-id>, the inference time (the final `kinesia
progress` line) and the number of people (`people` in
`output/<run-id>/scene/scene.json`).
