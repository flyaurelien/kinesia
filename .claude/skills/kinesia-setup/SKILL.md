---
name: kinesia-setup
description: Set up Kinesia on this computer from a fresh clone and open the web app. Use when someone opens this repository for the first time or asks to install, set up or start Kinesia. To analyse a given video, use kinesia-analyze.
---

# Set up and start Kinesia

Goal: from a fresh clone to the web app open at http://127.0.0.1:4001, where
the person drops a video. Do every step yourself; stop only for what the
person must do themselves (a sign-in, a license, a system install they did
not approve). Say in one line what each step does before running it.

## 1. What this computer can do

Run `uname -s` and `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader`
(it fails without an NVIDIA GPU; that is an answer, not an error).

| Computer | What Kinesia can do here |
| --- | --- |
| Linux with an NVIDIA GPU of 32 GB or more | everything: analyse new videos and view them |
| Windows with such a GPU | expected to work, not tested; WSL2 is safer |
| Mac with Apple silicon, 32 GB or more | everything, slower than a recent NVIDIA GPU |
| No NVIDIA GPU, Intel Mac | view analyses and rebuild 3D scenes only |

Tell the person which row they are in before going on. On a smaller NVIDIA
GPU, say that long or crowded videos may run out of memory.

## 2. Tools

Check each with `command -v`: `uv`, `git`, `ffmpeg`, `node` (version 24:
`node --version`). For each one missing, give the install command for this
system and ask before running it, since it changes the system:

- macOS: `brew install uv git ffmpeg node@24`
- Debian or Ubuntu: `sudo apt-get install -y git ffmpeg`, then
  `curl -LsSf https://astral.sh/uv/install.sh | sh`, and Node.js 24 from
  https://nodejs.org or `nvm install 24`
- Windows: `winget install astral-sh.uv Git.Git Gyan.FFmpeg OpenJS.NodeJS`

## 3. Python environment

```bash
uv sync --frozen
```

## 4. Gated models (NVIDIA GPU or Apple silicon)

SAM 3.1 and SAM 3D Body are gated on Hugging Face. Check the sign-in with
`uv run hf auth whoami`. If it is not signed in, the person must, themselves:

1. accept the licenses on https://huggingface.co/facebook/sam3.1 and
   https://huggingface.co/facebook/sam-3d-body-dinov3;
2. run `uv run hf auth login` in their own terminal and paste their token.

Never ask for, type or read the token yourself. Wait until they say it is
done, then check `uv run hf auth whoami` again.

On a computer that can only view, skip this step: setup installs only what
the viewer needs. A Mac needs the same sign-in for SAM 3D Body; its copy of
SAM 3.1 comes from `mlx-community/sam3.1-bf16`.

## 5. Install

```bash
uv run kinesia setup
```

It installs the GPU packages and the model files (about 10 GB or more; run it in
the background and report progress) when a CUDA GPU or Apple silicon is found, the body model,
and the web app's packages. It ends with a summary of what this computer can
run; relay it. If it fails, read the last lines of its output, fix the cause
(a missing tool, a license not accepted, no disk space) and run it again: it
resumes. `uv run kinesia doctor` says what is still missing.

## 6. Start the app

Run `uv run kinesia app` in the background (it stays running) and wait until
it answers on http://127.0.0.1:4001. Open that address for the person, or
give it to them.

Then tell them, in their language, that `/kinesia-analyze <path to a video>`
analyses a video and adds it to the app, or that they can do it in the app:

- click **New analysis**, then drop a video on the box (or click it to
  choose one): a fixed camera (tripod or stand), MP4, MOV, M4V, AVI, MKV or
  WebM, up to about 3 minutes;
- **Start analysis**: the page follows each step; when it is done, the
  analysis opens in the 3D viewer, with each person's motion, speed and joint
  angles, exportable as CSV or JSON.

Without an NVIDIA GPU the dialog says analyses cannot run here: the app still
opens analyses made on another computer (copy their `output/<run-id>/`
folder).

## Rules

- Never type passwords, tokens or keys; the person does it in their terminal.
- Ask before installing anything outside this folder.
- Stop `kinesia app` before building the web app or running its tests.
- Do not change the code to get past an error: report the error and what it
  means.
