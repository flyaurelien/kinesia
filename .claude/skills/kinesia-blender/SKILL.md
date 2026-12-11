---
name: kinesia-blender
description: Rebuild a finished Kinesia analysis in Blender (each person's body mesh on a 127-bone armature, the camera, the floor) and dress its people as characters (cartoon, animals, robots, or the person's own rigged character), then render a still or a video. Use when the person wants an analysis in Blender, an animated or "anime" version of a video, characters on the motion, or a render. Needs the Blender connector. To analyse a video first, use kinesia-analyze.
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
if it is missing, or has no `"joints"` list in its `"mesh"` entry (older
analyses: the bones then get numbers instead of names), run
`uv run kinesia scene <run-id>` first (it takes a minute or two).

## 2. Is Blender connected?

Send `import bpy; result = {"version": bpy.app.version_string}` through the
connector. If it cannot connect, tell the person to open Blender (4.4 or newer)
with the Blender connector's add-on enabled and its server started, then try
again. Without the connector, the same script still writes a `.blend` file from
a shell, which they can open themselves:

```bash
blender -b --factory-startup --python .claude/skills/kinesia-blender/kinesia_scene.py -- output/<run-id>
```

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
- one collection per person with:
  - `<label> body`: the body mesh (18,439 vertices, hands and feet included) in
    the person's colour from the web app, skinned to
  - `<label> armature`: 127 bones with MHR's names (`root`, `c_spine0`…`c_head`,
    `l_upleg`, `l_lowleg`, `l_foot`, `l_uparm`, `l_lowarm`, `l_wrist`, every
    finger joint such as `l_index1`…`l_index3`, `c_jaw`, the eyes), keyed on
    every frame. It deforms the body exactly as the web app does: `check_mm` in
    `result` is the largest gap, at the person's middle frame (a few hundredths
    of a millimetre);
  - an empty per main keypoint (`<label> · left_wrist`, and so on), to attach
    simple shapes.

The body is hidden on the frames where the person is not seen. `build(...,
figure=True)` adds the keypoint figure of spheres and rods. Say how many people,
frames and bones were built, and the largest `check_mm`.

## 4. Ask what it should look like

Ask with your multiple-choice question tool, in one card, in the person's
language. Skip a question their words already answer.

- **Characters:** keep the keypoint figures; stylised characters built from
  shapes (rounded limbs, a head, simple clothes); robots; or their own rigged
  character (they give a `.blend`, `.fbx` or `.glb` file).
- **Place:** a clean studio floor; a stage with lights; a place they describe.
- **Output:** a still image; a video of the whole clip.

## 5. Dress the people

Build on the armatures and the bodies, never on the video: they carry the motion.

- **Cartoon look**: on each body, a Diffuse BSDF into Shader to RGB, then a
  Color Ramp in constant mode (two or three tones of the colour) into an
  Emission; an outline with a Solidify modifier after the Armature one
  (thickness about 0.012 m, flipped normals, an almost black material with
  backface culling as its material offset).
- **Additions** (ears, a tail, a hat, a helmet, wings): place the object at the
  first frame from the keypoints (ears 3 and 4, nose 0, neck 69, hips 9 and 10
  in `scene.json`), then give it a Child Of constraint to the bone it rides
  (`c_head`, `root`, `l_wrist`…) with its inverse matrix set to that bone's
  world matrix at that frame. Animals: ears and a snout on `c_head`, a tail on
  `root`, fur colours on the body.
- **Shapes instead of the body** (robots, wooden mannequins): one part per bone,
  each with a Child Of constraint like above; hide the body (`hide_render`).
- **Their own rigged character**: import it once per person, scale it to the
  person's height (floor to `nose` plus about 0.1 m), and drive its bones from
  ours with Copy Rotation constraints by name (`l_upleg` to its left thigh, and
  so on; its hips also with Copy Location from `root`). Check a few frames:
  rest poses differ between rigs, so some bones need an offset.
- Keep each person's colour unless asked otherwise. Place, materials and lights
  as asked; keep the floor at z = 0.

## 6. Check, then render

Render a thumbnail from `Kinesia camera` at the first, middle and last frames
(the connector's thumbnail tool, to files in `output/<run-id>/blender/`) and
show them. From that camera, the characters should stand where the people stand
in the video: compare with the video's frames (`output/<run-id>/video.mp4`) and
fix what does not fit before rendering more.

For a video: Eevee, MP4 (H.264), the video's resolution or half of it, to
`output/<run-id>/blender/<name>.mp4`. Estimate the time from the thumbnail's
render time times the frame count (Eevee at half 1080p: about 0.3 s a frame
for four people on an Apple M4 Max), say it, and render. Save the file as
`output/<run-id>/blender/<run-id>.blend`. Give the paths of what was made.
