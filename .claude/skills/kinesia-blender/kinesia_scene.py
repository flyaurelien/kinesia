"""Rebuild a Kinesia analysis in Blender: floor, the recording camera, and each person's
animated keypoints with a simple figure on them (spheres at the joints, rods for the bones).

Run inside Blender (its Python has numpy):

    exec(open("<repo>/.claude/skills/kinesia-blender/kinesia_scene.py").read())
    result = build("<repo>/output/<run-id>")

The world is the analysis's own: metres, z up, the floor at z = 0. ``result["people"]``
names, for each person, the collection, the empties that carry the keypoints
(``<label> · <keypoint>``) and the figure's objects, so other shapes can be attached to
the empties (parent them, or use Copy Location and Damped Track constraints).
"""

import json
from pathlib import Path

import bpy
import numpy as np

# MHR70 keypoints used by the figure (indices into the 70 keypoints of scene.json).
KEYPOINTS = {
    "nose": 0, "left_shoulder": 5, "right_shoulder": 6, "left_elbow": 7, "right_elbow": 8,
    "left_hip": 9, "right_hip": 10, "left_knee": 11, "right_knee": 12, "left_ankle": 13,
    "right_ankle": 14, "left_big_toe": 15, "left_heel": 17, "right_big_toe": 18,
    "right_heel": 20, "right_wrist": 41, "left_wrist": 62, "neck": 69,
}  # fmt: skip
BONES = [
    ("left_ankle", "left_knee"), ("left_knee", "left_hip"), ("right_ankle", "right_knee"),
    ("right_knee", "right_hip"), ("left_hip", "right_hip"), ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"), ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"), ("right_shoulder", "right_elbow"),
    ("left_elbow", "left_wrist"), ("right_elbow", "right_wrist"), ("neck", "nose"),
    ("left_ankle", "left_heel"), ("left_ankle", "left_big_toe"),
    ("right_ankle", "right_heel"), ("right_ankle", "right_big_toe"),
]  # fmt: skip
LINEAR, CONSTANT = 1, 0  # keyframe interpolation enum values


def load(run_dir):
    """The scene's people as numpy arrays: frames (n,), keypoints (n, 70, 3) in metres."""
    scene_dir = Path(run_dir) / "scene"
    scene = json.loads((scene_dir / "scene.json").read_text())
    data = (scene_dir / scene["people_file"]).read_bytes()

    def section(entry):
        dtype = np.dtype(entry["type"]).newbyteorder("<")
        return np.frombuffer(data, dtype, int(np.prod(entry["shape"])), entry["offset"]).reshape(entry["shape"])

    unit = scene["encoding"]["keypoint_unit"]
    people = [
        {
            "label": p["label"],
            "color": p["color"],
            "frames": section(p["layout"]["frames"]).astype(int),
            "keypoints": section(p["layout"]["keypoints"]).astype(np.float64) * unit,
        }
        for p in scene["people"]
    ]
    return scene, people


def _fcurves(obj):
    action = obj.animation_data.action
    try:  # Blender 4.4+: actions have slots and channel bags
        from bpy_extras.anim_utils import action_get_channelbag_for_slot

        return action_get_channelbag_for_slot(action, obj.animation_data.action_slot).fcurves
    except ImportError:
        return action.fcurves


def _keys(obj, path, frames, values, interpolation=LINEAR):
    """Keyframe ``obj.<path>`` at ``frames`` (n,) with ``values`` (n, k), in one pass."""
    values = np.asarray(values, dtype=np.float64).reshape(len(frames), -1)
    for i in range(values.shape[1]):
        obj.keyframe_insert(path, index=i if values.shape[1] > 1 else -1, frame=float(frames[0]))
    curves = {(c.data_path, c.array_index): c for c in _fcurves(obj)}
    for i in range(values.shape[1]):
        points = curves[(path, i)].keyframe_points
        points.add(len(frames) - len(points))
        points.foreach_set("co", np.column_stack([frames, values[:, i]]).ravel().astype(np.float32))
        points.foreach_set("interpolation", [interpolation] * len(frames))
        curves[(path, i)].update()


def _rotation_to(direction):
    """Quaternions (w, x, y, z) turning +z onto each row of ``direction`` (n, 3)."""
    d = direction / np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
    q = np.column_stack([1 + d[:, 2], -d[:, 1], d[:, 0], np.zeros(len(d))])
    flipped = q[:, 0] < 1e-6  # pointing straight down: half turn about x
    q[flipped] = [0, 1, 0, 0]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _material(name, hex_color):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    rgb = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    mat.diffuse_color = (*[c**2.2 for c in rgb], 1)  # sRGB hex to linear
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = mat.diffuse_color
        bsdf.inputs["Roughness"].default_value = 0.45
    return mat


def _camera(scene, bl_scene):
    cam_data = bpy.data.cameras.new("Kinesia camera")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.lens = scene["camera"]["focal"] * 36.0 / scene["width"]
    cam = bpy.data.objects.new("Kinesia camera", cam_data)
    bl_scene.collection.objects.link(cam)
    x, y, z, w = scene["camera"]["rotation"]  # camera-to-world, OpenCV axes (x right, y down, z forward)
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = (-x, w, z, -y)  # times a half turn about x: Blender cameras look down -z, y up
    cam.location = scene["camera"]["position"]
    bl_scene.camera = cam
    bl_scene.render.resolution_x, bl_scene.render.resolution_y = scene["width"], scene["height"]
    return cam


def build(run_dir, figure=True, clear=True):
    """Build the analysis in the current Blender scene and describe what was made."""
    scene, people = load(run_dir)
    bl = bpy.context.scene
    if clear:
        for obj in list(bl.objects):
            bpy.data.objects.remove(obj, do_unlink=True)

    fps = scene["fps"]
    bl.render.fps = max(1, round(fps))
    bl.render.fps_base = bl.render.fps / fps
    bl.frame_start, bl.frame_end = 1, scene["frames"]
    all_frames = np.arange(1, scene["frames"] + 1)

    points = np.concatenate([p["keypoints"].reshape(-1, 3) for p in people])
    lo, hi = points[:, :2].min(0) - 2, points[:, :2].max(0) + 2
    bpy.ops.mesh.primitive_plane_add(size=1, location=(*(lo + hi) / 2, 0))
    floor = bpy.context.object
    floor.name = "Floor"
    floor.scale = (*(hi - lo), 1)
    _camera(scene, bl)

    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=24, ring_count=12)
    sphere = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object)
    bpy.ops.mesh.primitive_cylinder_add(radius=1, depth=1, vertices=16)
    rod = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object)
    for mesh in (sphere, rod):
        mesh.materials.append(None)  # one slot, filled per object below

    def paint(obj, mat):
        obj.material_slots[0].link = "OBJECT"  # the meshes are shared by everyone
        obj.material_slots[0].material = mat

    made = []
    for person in people:
        coll = bpy.data.collections.new(person["label"])
        bl.collection.children.link(coll)
        frames = person["frames"] + 1
        visible = np.isin(all_frames, frames).astype(float)
        mat = _material(person["label"], person["color"])
        empties, parts = {}, []

        def hide_outside(obj):
            _keys(obj, "hide_viewport", all_frames, 1 - visible, CONSTANT)
            _keys(obj, "hide_render", all_frames, 1 - visible, CONSTANT)

        for name, index in KEYPOINTS.items():
            empty = bpy.data.objects.new(f"{person['label']} · {name}", None)
            empty.empty_display_size = 0.04
            coll.objects.link(empty)
            _keys(empty, "location", frames, person["keypoints"][:, index])
            empties[name] = empty.name
            if figure:
                ball = bpy.data.objects.new(f"{person['label']} joint {name}", sphere)
                ball.scale = (0.085,) * 3 if name == "nose" else (0.035,) * 3
                ball.parent = empty
                coll.objects.link(ball)
                paint(ball, mat)
                hide_outside(ball)
                parts.append(ball.name)
        if figure:
            for a, b in BONES:
                pa, pb = person["keypoints"][:, KEYPOINTS[a]], person["keypoints"][:, KEYPOINTS[b]]
                obj = bpy.data.objects.new(f"{person['label']} bone {a}-{b}", rod)
                obj.rotation_mode = "QUATERNION"
                coll.objects.link(obj)
                paint(obj, mat)
                length = np.linalg.norm(pb - pa, axis=1)
                _keys(obj, "location", frames, (pa + pb) / 2)
                _keys(obj, "rotation_quaternion", frames, _rotation_to(pb - pa))
                _keys(obj, "scale", frames, np.column_stack([np.full_like(length, 0.022)] * 2 + [length]))
                hide_outside(obj)
                parts.append(obj.name)
        made.append({"label": person["label"], "collection": coll.name, "color": person["color"],
                     "frames": [int(frames.min()), int(frames.max())], "empties": empties, "figure": parts})

    bl.frame_set(1)
    return {"fps": fps, "frames": scene["frames"], "camera": "Kinesia camera", "floor": "Floor", "people": made}
