---
name: kinesia-blender
description: Rebuild a finished Kinesia analysis in Blender and dress its people as characters (stylised figures, robots, cartoon characters, or the person's own rigged character), then render a still or a video. Use when the person wants an analysis in Blender, an animated or "anime" version of a video, characters on the motion, or a render. Needs the Blender connector. To analyse a video first, use kinesia-analyze.
argument-hint: [run id] [what the characters and the place should look like]
---

# Rebuild an analysis in Blender

The analysis and the wishes: $ARGUMENTS

Run shell commands from the repository root. Blender is driven through the
Blender connector (its `execute_blender_code` tool); code sent there runs in
Blender's own Python, which has numpy.

## 1. Which analysis?

If no run id was given, run `uv run kinesia list` and take the most recent one
that is done, or ask when several fit. It needs `output/<run-id>/scene/scene.json`;
if it is missing, run `uv run kinesia scene <run-id>`.

## 2. Is Blender connected?

Send `import bpy; result = {"version": bpy.app.version_string}` through the
connector. If it cannot connect, tell the person to open Blender (4.2 or newer)
with the Blender connector's add-on enabled and its server started, then try
again. Do not go on without it.

## 3. Build the scene

Send, with absolute paths:

```python
exec(open("<repo>/.claude/skills/kinesia-blender/kinesia_scene.py").read())
result = build("<repo>/output/<run-id>")
```

It replaces the open scene's objects (pass `clear=False` to keep them) and
makes, in the analysis's own world (metres, z up, floor at z = 0):

- `Floor`, a plane under everyone;
- `Kinesia camera`, the camera that filmed the video (position, rotation and
  focal length), with the video's resolution and frame rate;
- one collection per person, with an empty per keypoint (`<label> · left_wrist`,
  and so on) animated on every frame, and a simple figure on them: spheres at the
  joints, rods for the bones, in the person's colour from the web app. The
  figure is hidden on the frames where the person is not seen.

`result` lists each person's collection, empties and figure objects. Say how
many people and frames were built.

## 4. Ask what it should look like

Ask with your multiple-choice question tool, in one card, in the person's
language. Skip a question their words already answer.

- **Characters:** keep the keypoint figures; stylised characters built from
  shapes (rounded limbs, a head, simple clothes); robots; or their own rigged
  character (they give a `.blend`, `.fbx` or `.glb` file).
- **Place:** a clean studio floor; a stage with lights; a place they describe.
- **Output:** a still image; a video of the whole clip.

## 5. Dress the people

Build on the empties, never on the video: they carry the motion.

- Shapes: parent each part to the empty it follows; for a limb between two
  empties, give it a Copy Location constraint to one and a Damped Track to the
  other (stretch it with Stretch To when its length must follow). Head: around
  `nose` and `neck`. Torso: between the shoulders and the hips.
- Delete or hide the default figure of a person you dress (`result` lists its
  objects). Keep each person's colour unless asked otherwise.
- A rigged character: import it once per person, scale it to the person's height
  (the distance from the floor to `nose`, plus about 0.1 m), then constrain its
  hips bone to the hips' midpoint and its limb bones with Damped Track to the
  next empty (or IK to the wrists and ankles). Say it is an approximation: it
  follows the keypoints, not the full body shape.
- Place, materials and lights as asked. Keep the floor at z = 0.

## 6. Check, then render

Render a thumbnail from `Kinesia camera` at the first, middle and last frames
(the connector's thumbnail tool, to files in `output/<run-id>/blender/`) and
show them. From that camera, the characters should stand where the people stand
in the video: compare with the video's frames (`output/<run-id>/video.mp4`) and
fix what does not fit before rendering more.

For a video: Eevee, MP4 (H.264), the video's resolution or half of it, to
`output/<run-id>/blender/<name>.mp4`. Estimate the time from the thumbnail's
render time times the frame count, say it, and render. Save the file as
`output/<run-id>/blender/scene.blend`. Give the paths of what was made.
