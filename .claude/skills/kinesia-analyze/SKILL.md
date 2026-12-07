---
name: kinesia-analyze
description: Analyse a video file on this computer with Kinesia and add it to the web app. Use when the person gives a video (a path or a file) and wants it analysed, processed or reconstructed in 3D. To install Kinesia first, use kinesia-setup.
argument-hint: <path to a video> [options]
---

# Analyse a video

The video: $ARGUMENTS

If no path was given, ask for it. Run every command from the repository root
and quote the path (it may hold spaces). The video itself is only read: the
analysis works on a copy in `output/<run-id>/`.

## 1. Can this computer do it?

```bash
uv run kinesia doctor
```

If it is not `ok`, stop and say why: `kinesia-setup` installs what is missing;
a computer without an NVIDIA GPU can only view analyses.

## 2. Create the analysis

```bash
uv run kinesia new "<video>"
```

It prints the run id. Add an option only when the person's words call for it:

| They say | Option |
| --- | --- |
| a name for it | `--name "NAME"` |
| the camera pans or is hand-held | `--moving-camera` |
| only the people there at the start | `--first-people` |
| a crowd, dozens of people | `--tracker roster` |
| the focal length in pixels | `--focal PIXELS` |

## 3. Open the app

If http://127.0.0.1:4001 does not answer, run `uv run kinesia app` in the
background (it stays running). Give the person
http://127.0.0.1:4001/runs/<run-id>: the analysis is already listed there.

## 4. Process it

```bash
uv run kinesia process <run-id>
```

Run it in the background: it takes minutes, and the page follows each step.
When it ends, say how many people were found (`people` in
`output/<run-id>/scene/scene.json`). If it fails, report the last lines of its
output; running the same command again resumes where it stopped.
`uv run kinesia cancel <run-id>` stops it and frees the GPU.
