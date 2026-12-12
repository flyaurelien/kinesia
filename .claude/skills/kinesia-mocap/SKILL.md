---
name: kinesia-mocap
description: Turn a finished Kinesia analysis into motion capture in Blender and put characters on it (Einstein, a robot, a superhero, the person's own rigged character), with the floor and the camera that filmed it, then render the clip as a video, optionally with the camera slowly turning around the people. Installs Blender if needed. Use when the person wants their video in Blender, characters or avatars dancing their motion, mocap from a video, an animated version of a video, or a render. To analyse a video first, use kinesia-analyze.
argument-hint: [run id] [characters and what the scene should look like]
---

# Motion capture in Blender

The analysis and the wishes: $ARGUMENTS

Run shell commands from the repository root. Everything runs in Blender from the
shell (`blender -b`); the scripts are in `.claude/skills/kinesia-mocap/`. If the
Blender connector is connected, use it to show the scene or to make changes the
scripts do not cover; it is not required.

## 1. Blender

Run `blender --version` (on macOS also try
`/Applications/Blender.app/Contents/MacOS/Blender --version`). It needs
Blender 4.2 or newer. If it is missing or older, ask before installing it, then:

- macOS: `brew install --cask blender`, then use
  `/Applications/Blender.app/Contents/MacOS/Blender` if `blender` is not on the path;
- Windows: `winget install BlenderFoundation.Blender`;
- Linux: `sudo snap install blender --classic`, or the archive from
  https://www.blender.org/download/ unpacked anywhere.

Below, `blender` stands for the command that worked. `ffmpeg` is already there
from the Kinesia setup (`command -v ffmpeg`; if not, use kinesia-setup).

## 2. Which analysis?

If no run id was given, run `uv run kinesia list` and take the most recent one
that is done, or ask when several fit. It needs `output/<run-id>/scene/scene.json`
with a `"joints"` list in its `"mesh"` entry; if either is missing, run
`uv run kinesia scene <run-id>` first (a minute or two). Read `scene.json` for
the number of people, frames and the frame rate, and tell the person.

## 3. Ask what they want

Ask with your multiple-choice question tool, in one card, in the person's
language. Skip a question their words already answer.

- **Characters:** their own rigged characters (files they give); or only the
  Kinesia bodies (coloured mannequins).
- **Camera:** the camera that filmed the video; or the same, then slowly
  turning around the people (it shows that the scene is really 3D).
- **Length:** the whole clip; or cut at a time they give (useful to drop a
  moment where someone is hidden).
- **Quality:** a quick preview (Eevee, a few minutes); or the best quality
  (Cycles with a GPU: count 2 to 10 s a frame on a recent GPU, much longer on a
  CPU).

**Characters** must be rigged humanoids in `.glb`, `.gltf` or `.fbx`, one per
person, in the order Person 1, Person 2… They do not need any animation. The
person downloads them themselves (never download for them unasked), for example:

- https://www.mixamo.com (free, sign-in needed): pick a character, download as
  FBX in T-pose;
- https://sketchfab.com/search?type=models&features=downloadable&features=rigged
  (filter "Downloadable" and "Rigged", glTF format); many need a credit in the
  post (CC BY): note the author and the licence of each and give them back at
  the end.

Mixamo, Character Creator, Unreal-style and most game rigs work; the bones are
found by name. Put the files under `input/characters/` (git-ignored).

## 4. Build the scene

With characters:

```bash
blender -b --factory-startup --python .claude/skills/kinesia-mocap/characters.py -- \
  output/<run-id> output/<run-id>/blender/characters.blend <character 1> <character 2> ...
```

It rebuilds the camera and the floor, scales each character to its person
(leg length), drives every bone from the person's motion with the legs solved
so the feet land where the person's feet are, and checks the soles against the
Kinesia body. Its `REPORT` line gives, per person, the bones mapped (about 52
for a full rig) and `floor_fix_cm`, the sole correction it applied: a few
centimetres is normal. If it stops with "no bone found", the rig is not
humanoid or uses names it does not know: show the bone names it printed and
ask for another character.

Kinesia bodies only (also the mannequin version for side-by-side videos):

```bash
blender -b --factory-startup --python .claude/skills/kinesia-mocap/kinesia_scene.py -- output/<run-id>
```

This writes `output/<run-id>/blender/<run-id>.blend`: the floor, the camera,
and each person's body mesh on a 127-bone armature, moving exactly as in the
web app. People are hidden on the frames where the analysis has no pose for
them (someone fully hidden behind another): suggest cutting before such a
moment rather than inventing it.

## 5. Light, camera, length

```bash
blender -b <scene>.blend --python .claude/skills/kinesia-mocap/studio.py -- <scene>-studio.blend \
  [--orbit 20] [--hold 3] [--end <last frame>] [--samples 128] [--engine eevee] [--hdri <file.hdr>]
```

A grey studio with soft lights, the filmed camera, Cycles. `--orbit 20` holds
the filmed view for 3 s, then turns the camera 20° around the people over the
rest of the clip (more than about 30° can push people out of the frame).
`--end` is a frame number: seconds × frame rate. `--hdri` takes a studio HDRI
for nicer reflections (Poly Haven has free ones, CC0); without it three lights
do the job.

## 6. Check, estimate, render

Render the middle frame first and show it, with the time it took:

```bash
blender -b <scene>-studio.blend --python .claude/skills/kinesia-mocap/render.py -- output/<run-id>/blender/frames-<name> <f> <f>
```

The first frame also compiles shaders and loads textures (up to a few minutes),
so render a second one for the real time per frame. Check that the characters
stand where the people stand in the video (`output/<run-id>/video.mp4`) and
that their feet touch the floor. Then give the estimate (time per frame ×
frames) and render all of it with the same command without the frame numbers.
Rendered frames are kept: running it again resumes, and several machines can
share the clip by giving each a first-last range.

## 7. Videos

From the frames, at the analysis's frame rate (`fps` in `scene.json`), without
any text on the image:

```bash
ffmpeg -framerate <fps> -i output/<run-id>/blender/frames-<name>/f_%04d.png \
  -c:v libx264 -preset slow -profile:v high -b:v 25M -maxrate 28M -bufsize 50M \
  -pix_fmt yuv420p -movflags +faststart output/<run-id>/blender/<name>.mp4
```

For a comparison, cut the source video to the same frames
(`-frames:v <n>` on `output/<run-id>/video.mp4`) and stack it with the renders
(`hstack`/`vstack` filters). Social networks refuse very wide videos (LinkedIn:
aspect ratio between 1:2.4 and 2.4:1, at most 30 Mb/s): three 1080 × 608
panels stacked (1080 × 1824) suit phones, and the original above two half-size
renders (1920 × 1620) suits a computer. Give the paths of what was made, and
the credits of the characters used.
