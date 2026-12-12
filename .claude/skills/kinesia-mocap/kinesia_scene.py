"""Rebuild a Kinesia analysis in Blender.

It makes the floor, the camera that filmed the video, and for each person:

* the body: the MHR mesh (18,439 vertices, fingers and feet included) skinned
  to a 127-bone armature animated on every frame, exactly as in the web app;
* an empty per main keypoint (``<label> · left_wrist`` ...), to attach shapes to;
* optionally a figure of spheres and rods on the keypoints.

Inside Blender (its Python has numpy):

    exec(open("<repo>/.claude/skills/kinesia-mocap/kinesia_scene.py").read())
    result = build("<repo>/output/<run-id>")

From a shell, to write ``output/<run-id>/blender/<run-id>.blend``:

    blender -b --factory-startup --python kinesia_scene.py -- output/<run-id>

The world is the analysis's own: metres, z up, the floor at z = 0.
"""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

# MHR70 keypoints carried by empties (indices into the 70 keypoints of scene.json).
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


# --- reading the analysis -------------------------------------------------------------


def load(run_dir):
    """The scene, the shared body topology and every person's arrays (numpy)."""
    scene_dir = Path(run_dir) / "scene"
    scene = json.loads((scene_dir / "scene.json").read_text())

    def reader(name):
        data = (scene_dir / name).read_bytes()

        def section(entry):
            dtype = np.dtype(entry["type"]).newbyteorder("<")
            return np.frombuffer(data, dtype, int(np.prod(entry["shape"])), entry["offset"]).reshape(entry["shape"])

        return section

    mesh_section, person_section = reader(scene["mesh"]["file"]), reader(scene["people_file"])
    mesh = {k: mesh_section(v) for k, v in scene["mesh"]["layout"].items()}
    joints = len(mesh["parents"])
    # Older scenes have no names: `uv run kinesia scene <run-id>` adds them.
    mesh["names"] = scene["mesh"].get("joints") or [f"joint_{j:03d}" for j in range(joints)]
    enc = scene["encoding"]
    people = []
    for p in scene["people"]:
        s = {k: person_section(v) for k, v in p["layout"].items()}
        people.append(
            {
                "label": p["label"],
                "color": p["color"],
                "frames": s["frames"].astype(int),
                "keypoints": s["keypoints"].astype(np.float64) * enc["keypoint_unit"],
                "rest_vertices": s["rest_vertices"].astype(np.float64),
                "joint_scales": s["joint_scales"].astype(np.float64),
                "pelvis": s["pelvis"].astype(np.float64),
                "local_q": s["local_q"].astype(np.float64) / enc["quat_scale"],
                "local_t": s["local_t"].astype(np.float64) * enc["local_t_unit"],
            }
        )
    return scene, mesh, people


# --- body maths, ported from web-viewer/lib/scene/skeleton.ts ----------------------------
# A joint state is [t(3), q(4, x y z w), s(1)]: a translation, a rotation and a uniform scale.


def _rotate(q, v):
    u, w = q[..., :3], q[..., 3:4]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _qmul(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack(
        [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
         aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)  # fmt: skip


def world_states(person, parents, pelvis_joint):
    """World joint states (n, J, 8) for every frame of a person (forward kinematics)."""
    n, joints = person["local_q"].shape[:2]
    out = np.zeros((n, joints, 8))
    out[:, 0, 6] = out[:, 0, 7] = 1  # joint 0: a fixed world root
    out[:, pelvis_joint] = person["pelvis"]
    for j in range(pelvis_joint + 1, joints):
        a = out[:, parents[j]]
        out[:, j, :3] = a[:, :3] + _rotate(a[:, 3:7], a[:, 7:8] * person["local_t"][:, j])
        out[:, j, 3:7] = _qmul(a[:, 3:7], person["local_q"][:, j])
        out[:, j, 7] = a[:, 7] * person["joint_scales"][j]
    return out


def _matrices(states):
    """4x4 matrices of joint states (..., 8)."""
    x, y, z, w = np.moveaxis(states[..., 3:7], -1, 0)
    r = np.stack(
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
         2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
         2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1,
    ).reshape(*states.shape[:-1], 3, 3)  # fmt: skip
    m = np.zeros((*states.shape[:-1], 4, 4))
    m[..., :3, :3] = r * states[..., 7, None, None]
    m[..., :3, 3] = states[..., :3]
    m[..., 3, 3] = 1
    return m


def skin(mesh, person, world):
    """Skinned vertices (V, 3) of one frame's world states (J, 8), as the web app draws them."""
    deform = _matrices(world) @ _matrices(mesh["inverse_bind"].astype(np.float64))
    rest = np.c_[person["rest_vertices"], np.ones(len(person["rest_vertices"]))]
    out = np.zeros((len(rest), 3))
    for k in range(mesh["skin_index"].shape[1]):
        m = deform[mesh["skin_index"][:, k]]
        out += mesh["skin_weight"][:, k, None] * np.einsum("vij,vj->vi", m[:, :3], rest)
    return out


def _quaternions(m):
    """Unit quaternions (w, x, y, z) of rotation matrices (..., 3, 3), largest-pivot method."""
    t = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    cands = np.stack(
        [np.stack([1 + t, m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]], -1),
         np.stack([m[..., 2, 1] - m[..., 1, 2], 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2], m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0]], -1),
         np.stack([m[..., 0, 2] - m[..., 2, 0], m[..., 0, 1] + m[..., 1, 0], 1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], m[..., 1, 2] + m[..., 2, 1]], -1),
         np.stack([m[..., 1, 0] - m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1], 1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]], -1)],
        -2,
    )  # fmt: skip
    norms = np.linalg.norm(cands, axis=-1)
    best = np.take_along_axis(cands, norms.argmax(-1)[..., None, None], -2)[..., 0, :]
    return best / np.linalg.norm(best, axis=-1, keepdims=True)


# --- Blender helpers ------------------------------------------------------------------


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
    q[q[:, 0] < 1e-6] = [0, 1, 0, 0]  # pointing straight down: half turn about x
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _material(name, hex_color):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    rgb = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    mat.diffuse_color = (*[c**2.2 for c in rgb], 1)  # sRGB hex to linear
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = mat.diffuse_color
        bsdf.inputs["Roughness"].default_value = 0.5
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


def _body(person, mesh, scene, coll, mat, frames):
    """The person's armature (127 bones) and skinned mesh; returns both objects and the world states."""
    label, names, parents = person["label"], mesh["names"], mesh["parents"].astype(int)
    world = world_states(person, parents, scene["encoding"]["pelvis_joint"])

    arm = bpy.data.objects.new(f"{label} armature", bpy.data.armatures.new(f"{label} armature"))
    coll.objects.link(arm)
    arm.data.display_type = "STICK"
    arm.show_in_front = True
    bind = np.linalg.inv(_matrices(mesh["inverse_bind"].astype(np.float64)))  # rest space: cm, y up
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    edit = []
    for j, name in enumerate(names):
        eb = arm.data.edit_bones.new(name)
        children = np.flatnonzero(parents == j)
        length = np.linalg.norm(bind[children[0], :3, 3] - bind[j, :3, 3]) if len(children) else 3.0
        eb.head, eb.tail = (0, 0, 0), (0, float(np.clip(length, 1.0, 20.0)), 0)
        eb.matrix = Matrix(bind[j].tolist())
        if parents[j] >= 0:
            eb.parent = edit[parents[j]]
        edit.append(eb)
    bpy.ops.object.mode_set(mode="OBJECT")
    rest = np.array([np.array(b.matrix_local) for b in arm.data.bones])  # as Blender stored them

    # Blender deforms by pose @ rest^-1; the web app by world @ inverse_bind.
    pose = _matrices(world) @ _matrices(mesh["inverse_bind"].astype(np.float64)) @ rest
    basis = np.empty_like(pose)
    for j in range(len(names)):
        if parents[j] < 0:
            basis[:, j] = np.linalg.inv(rest[j]) @ pose[:, j]
        else:
            p = parents[j]
            basis[:, j] = np.linalg.inv(rest[j]) @ rest[p] @ np.linalg.inv(pose[:, p]) @ pose[:, j]
    scale = np.cbrt(np.linalg.det(basis[..., :3, :3]))
    quat = _quaternions(basis[..., :3, :3] / scale[..., None, None])
    for i in range(1, len(quat)):  # keep each bone's quaternions on one hemisphere for interpolation
        quat[i] *= np.where((quat[i] * quat[i - 1]).sum(-1) < 0, -1, 1)[:, None]
    for j, name in enumerate(names):
        pb = arm.pose.bones[name]
        pb.rotation_mode = "QUATERNION"
        _keys(arm, f'pose.bones["{name}"].location', frames, basis[:, j, :3, 3])
        _keys(arm, f'pose.bones["{name}"].rotation_quaternion', frames, quat[:, j])
        _keys(arm, f'pose.bones["{name}"].scale', frames, np.repeat(scale[:, j, None], 3, 1))

    me = bpy.data.meshes.new(f"{label} body")
    me.from_pydata(person["rest_vertices"].tolist(), [], mesh["faces"].astype(int).tolist())
    me.shade_smooth()
    body = bpy.data.objects.new(f"{label} body", me)
    coll.objects.link(body)
    body.data.materials.append(mat)
    groups = [body.vertex_groups.new(name=n) for n in names]
    for k in range(mesh["skin_index"].shape[1]):
        for v, (j, w) in enumerate(zip(mesh["skin_index"][:, k], mesh["skin_weight"][:, k])):
            if w > 0:
                groups[j].add([v], float(w), "ADD")
    mod = body.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    body.parent = arm
    return arm, body, world


def _check(body, mesh, person, world, frame_index, frames):
    """Largest distance (mm) between Blender's deformed body and the web app's, at one frame."""
    bpy.context.scene.frame_set(int(frames[frame_index]))
    evaluated = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    got = np.array([evaluated.matrix_world @ v.co for v in evaluated.data.vertices])
    return float(np.abs(got - skin(mesh, person, world[frame_index])).max() * 1000)


# --- the scene ------------------------------------------------------------------------


def build(run_dir, body=True, figure=False, clear=True, check=True):
    """Build the analysis in the current Blender scene and describe what was made."""
    scene, mesh, people = load(run_dir)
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

    if figure:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=24, ring_count=12)
        sphere = bpy.context.object.data
        bpy.data.objects.remove(bpy.context.object)
        bpy.ops.mesh.primitive_cylinder_add(radius=1, depth=1, vertices=16)
        rod = bpy.context.object.data
        bpy.data.objects.remove(bpy.context.object)
        for shared in (sphere, rod):
            shared.materials.append(None)  # one slot, filled per object below

    def paint(obj, mat):
        obj.material_slots[0].link = "OBJECT"  # the figure's meshes are shared by everyone
        obj.material_slots[0].material = mat

    made = []
    for person in people:
        coll = bpy.data.collections.new(person["label"])
        bl.collection.children.link(coll)
        frames = person["frames"] + 1
        visible = np.isin(all_frames, frames).astype(float)
        mat = _material(person["label"], person["color"])
        entry = {"label": person["label"], "collection": coll.name, "color": person["color"],
                 "frames": [int(frames.min()), int(frames.max())], "empties": {}, "figure": []}  # fmt: skip

        def hide_outside(obj, visible=visible):
            _keys(obj, "hide_viewport", all_frames, 1 - visible, CONSTANT)
            _keys(obj, "hide_render", all_frames, 1 - visible, CONSTANT)

        if body:
            arm, body_obj, world = _body(person, mesh, scene, coll, mat, frames)
            hide_outside(body_obj)
            entry.update(armature=arm.name, body=body_obj.name, bones=len(mesh["names"]))
            if check:
                entry["check_mm"] = _check(body_obj, mesh, person, world, len(frames) // 2, frames)

        for name, index in KEYPOINTS.items():
            empty = bpy.data.objects.new(f"{person['label']} · {name}", None)
            empty.empty_display_size = 0.04
            coll.objects.link(empty)
            _keys(empty, "location", frames, person["keypoints"][:, index])
            entry["empties"][name] = empty.name
            if figure:
                ball = bpy.data.objects.new(f"{person['label']} joint {name}", sphere)
                ball.scale = (0.085,) * 3 if name == "nose" else (0.035,) * 3
                ball.parent = empty
                coll.objects.link(ball)
                paint(ball, mat)
                hide_outside(ball)
                entry["figure"].append(ball.name)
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
                entry["figure"].append(obj.name)
        made.append(entry)

    bl.frame_set(1)
    return {"fps": fps, "frames": scene["frames"], "camera": "Kinesia camera", "floor": "Floor", "people": made}


if "--" in sys.argv and any(a.endswith("kinesia_scene.py") for a in sys.argv):  # run as `blender --python kinesia_scene.py -- <run>`
    run = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    summary = build(run)
    out = run / "blender" / f"{run.name}.blend"
    out.parent.mkdir(exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0  # no .blend1 backup
    bpy.ops.wm.save_as_mainfile(filepath=str(out))
    print(json.dumps({**summary, "file": str(out)}))
