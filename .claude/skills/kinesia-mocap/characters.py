"""Put rigged characters (.glb, .gltf or .fbx) on a Kinesia analysis: each person's motion drives one character.

    blender -b --factory-startup --python characters.py -- <run_dir> <out.blend> <character 1> [<character 2> ...]

Characters are given in the order of the people (Person 1, Person 2 ...); people without one are left out.
Works with Mixamo, Character Creator, Unreal-style and similar humanoid rigs (bones found by name).

Per mapped bone b (MHR joint j, MHR end joint e):
    R_b(t) = rot(W_j(t) · IB_j) · Gᵀ · Rest_b      (delta rotation from MHR rest, G: MHR rest frame -> rig frame)
    then a swing turning the bone's rest segment onto P_e(t) - P_j(t).
The rig is scaled so its leg length equals the person's; its hips follow MHR `root`.
"""

import json
import re
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kinesia_scene import (
    CONSTANT,
    _keys,
    _matrices,
    _quaternions,
    build,
    load,
    skin,
    world_states,
)

# semantic key -> (MHR joint, MHR end joint or None, target end key or None), X = side
CHAIN = {
    "hips": ("root", None, None),
    "spine1": ("c_spine0", "c_spine2", "spine2"),
    "spine2": ("c_spine2", "c_spine3", "spine3"),
    "spine3": ("c_spine3", "c_neck", "neck"),
    "neck": ("c_neck", "c_head", "head"),
    "head": ("c_head", None, None),
    "X_clavicle": ("X_clavicle", "X_uparm", "X_uparm"),
    "X_uparm": ("X_uparm", "X_lowarm", "X_lowarm"),
    "X_lowarm": ("X_lowarm", "X_wrist", "X_hand"),
    "X_hand": ("X_wrist", "X_middle1", "X_middle1"),
    "X_upleg": ("X_upleg", "X_lowleg", "X_lowleg"),
    "X_lowleg": ("X_lowleg", "X_foot", "X_foot"),
    "X_foot": ("X_foot", "X_ball", "X_toe"),
    "X_toe": ("X_ball", None, None),
}
for f in ("thumb", "index", "middle", "ring", "pinky"):
    for k in (1, 2):
        CHAIN[f"X_{f}{k}"] = (f"X_{f}{k}", f"X_{f}{k + 1}", f"X_{f}{k + 1}")
    CHAIN[f"X_{f}3"] = (f"X_{f}3", None, None)

ALIASES = {  # normalized rig bone base name -> semantic key (first match in a rig wins, in this order)
    "hips": ["hips", "hip", "pelvis"],
    "spine1": ["spine_01", "waist", "spine"],
    "spine2": ["spine_02", "spine01", "spine1"],
    "spine3": ["spine_03", "spine02", "spine2"],
    "neck": ["neck_01", "necktwist01", "neck"],
    "head": ["head"],
    "clavicle": ["clavicle", "shoulder"],
    "uparm": ["upperarm", "arm"],
    "lowarm": ["lowerarm", "forearm"],
    "hand": ["hand"],
    "upleg": ["thigh", "upleg"],
    "lowleg": ["calf", "leg"],
    "foot": ["foot"],
    "toe": ["ball", "toebase"],
}
for f, short in (("thumb", "thumb"), ("index", "index"), ("middle", "mid"), ("ring", "ring"), ("pinky", "pinky")):
    for k in (1, 2, 3):
        ALIASES[f"{f}{k}"] = [f"{f}_0{k}", f"{short}{k}", f"{f}{k}", f"hand{f}{k}"]


def split(name):
    """(side or '', base) of a rig bone name, e.g. 'mixamorig_LeftForeArm_09' -> ('l', 'forearm')."""
    n = re.sub(r"_\d+$", "", name).replace("mixamorig_", "").replace("mixamorig:", "").replace("CC_Base_", "").lower()
    for side, pre, post in (("l", ("left", "l_"), "_l"), ("r", ("right", "r_"), "_r")):
        for p in pre:
            if n.startswith(p):
                return side, n[len(p):]
        if n.endswith(post):
            return side, n[: -len(post)]
    return "", n


def map_rig(bones):
    """semantic key ('l_uparm', 'hips' ...) -> rig bone name."""
    found = {}
    parts = {b: split(b) for b in bones}
    for key, names in ALIASES.items():
        sides = ("l", "r") if key not in ("hips", "spine1", "spine2", "spine3", "neck", "head") else ("",)
        for side in sides:
            for alias in names:
                hit = [b for b, (s, base) in parts.items() if s == side and base == alias and b not in found.values()]
                if hit:
                    found[f"{side}_{key}" if side else key] = hit[0]
                    break
    return found


def load_character(path, collection):
    """Import a character into ``collection``; returns (armature, meshes) with its T-pose as rest."""
    before, actions_before = set(bpy.data.objects), set(bpy.data.actions)
    if path.suffix.lower() == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    else:
        bpy.ops.import_scene.gltf(filepath=str(path))
    new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        for c in o.users_collection:
            c.objects.unlink(o)
        collection.objects.link(o)
    arm = next((o for o in new if o.type == "ARMATURE"), None)
    if arm is None:
        raise SystemExit(f"{path.name} has no armature: it needs a rigged character")
    meshes = [o for o in new if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)]
    for o in new:  # stray props (e.g. an icosphere at the origin) that no bone moves
        if o.type == "MESH" and o not in meshes:
            bpy.data.objects.remove(o, do_unlink=True)
    tpose = next((a for a in bpy.data.actions if a not in actions_before and "t-pose" in a.name.lower()), None)
    if tpose is not None:
        arm.animation_data.action = tpose
    if tpose is not None:  # the glTF rest can be degenerate: make the T-pose the rest pose
        bpy.context.scene.frame_set(int(tpose.frame_range[0]))
        bpy.context.view_layer.update()
        for m in meshes:
            if m.data.shape_keys:
                m.shape_key_clear()
            mod = next(x for x in m.modifiers if x.type == "ARMATURE")
            with bpy.context.temp_override(object=m, active_object=m, selected_objects=[m]):
                bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="POSE")
        bpy.ops.pose.armature_apply(selected=False)
        bpy.ops.object.mode_set(mode="OBJECT")
        for m in meshes:
            m.modifiers.new("Armature", "ARMATURE").object = arm
    if arm.animation_data:
        arm.animation_data_clear()
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    return arm, meshes


def retarget(person, mesh, scene, arm, meshes, frames):
    names = list(mesh["names"])
    jid = {n: i for i, n in enumerate(names)}
    parents = mesh["parents"].astype(int)
    world = world_states(person, parents, scene["encoding"]["pelvis_joint"])  # (n, J, 8), metres, z up
    W = _matrices(world)
    IB = _matrices(mesh["inverse_bind"].astype(np.float64))
    D = W @ IB  # MHR rest space (cm, y up) -> world, per joint and frame
    R_src = D[..., :3, :3] / np.cbrt(np.linalg.det(D[..., :3, :3]))[..., None, None]
    P = world[..., :3]
    bind = np.linalg.inv(IB)[:, :3, 3]

    rig = map_rig([b.name for b in arm.data.bones])
    missing = [k for k in ("hips", "head", "l_upleg", "r_upleg", "l_lowleg", "r_lowleg", "l_foot", "r_foot") if k not in rig]
    if missing:
        raise SystemExit(f"{arm.name}: no bone found for {', '.join(missing)} (bones: {', '.join(b.name for b in arm.data.bones[:20])} ...)")
    bones = list(arm.data.bones)
    order = sorted(range(len(bones)), key=lambda i: len(bones[i].parent_recursive))
    index = {b.name: i for i, b in enumerate(bones)}
    rest = np.array([np.array(b.matrix_local) for b in bones])  # armature space, after the T-pose fix
    head = rest[:, :3, 3]

    def frame(left, up):
        e1 = left / np.linalg.norm(left)
        e2 = up - up.dot(e1) * e1
        e2 /= np.linalg.norm(e2)
        return np.column_stack([e1, e2, np.cross(e1, e2)])

    F_src = frame(bind[jid["l_upleg"]] - bind[jid["r_upleg"]], bind[jid["c_head"]] - bind[jid["root"]])
    F_tgt = frame(head[index[rig["l_upleg"]]] - head[index[rig["r_upleg"]]], head[index[rig["head"]]] - head[index[rig["hips"]]])
    G = F_tgt @ F_src.T  # MHR rest frame -> rig armature frame

    leg_src = np.median(np.linalg.norm(P[:, jid["l_upleg"]] - P[:, jid["l_lowleg"]], axis=1) + np.linalg.norm(P[:, jid["l_lowleg"]] - P[:, jid["l_foot"]], axis=1))
    h = lambda k: head[index[rig[k]]]
    leg_tgt = np.linalg.norm(h("l_upleg") - h("l_lowleg")) + np.linalg.norm(h("l_lowleg") - h("l_foot"))
    k = leg_src / leg_tgt
    arm.matrix_world = Matrix.Diagonal((k, k, k, 1.0))  # armature space = world / k

    # Feet: the rig's soles must land where the MHR soles are. Ankle height above the sole,
    # rig at rest (world) versus the person's (lowest ankle height over the clip, a planted foot).
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    sole = min(min((o.matrix_world @ v.co).z for v in o.evaluated_get(deps).to_mesh().vertices) for o in meshes)
    ankle_tgt = k * min(h("l_foot")[2], h("r_foot")[2]) - sole
    ankle_src = np.percentile(np.minimum(P[:, jid["l_foot"], 2], P[:, jid["r_foot"], 2]), 2)
    lift = np.array([0.0, 0.0, ankle_tgt - ankle_src])
    direction = {}  # bone index -> desired segment direction (n, 3), from the leg IK below

    n = len(frames)
    pose = np.repeat(rest[None], n, 0).copy()  # (n, B, 4, 4) armature-space pose matrices
    mapped = {}
    for key, bone in rig.items():
        side = key.split("_")[0] if key[:2] in ("l_", "r_") else ""
        semantic = f"X_{key[2:]}" if side else key
        if semantic not in CHAIN:
            continue
        j, e, end_key = (s.replace("X_", f"{side}_") if s else None for s in CHAIN[semantic])
        mapped[index[bone]] = (jid[j], jid.get(e) if e else None, rig.get(end_key) if end_key else None)

    for i in order:
        b = bones[i]
        p = index[b.parent.name] if b.parent else None
        local_rest = np.linalg.inv(rest[p]) @ rest[i] if p is not None else rest[i]
        follow = pose[:, p] @ local_rest if p is not None else np.repeat(rest[i][None], n, 0)
        if i not in mapped:
            pose[:, i] = follow
            continue
        j, e, end_bone = mapped[i]
        for side in ("l", "r"):  # two-bone IK: thigh and shin of the rig's lengths, ankle on the MHR ankle
            if b.name == rig[f"{side}_upleg"]:
                hip = follow[:, :3, 3]
                ankle = (P[:, jid[f"{side}_foot"]] + lift) / k
                knee_src = P[:, jid[f"{side}_lowleg"]] / k
                L1 = np.linalg.norm(h(f"{side}_lowleg") - h(f"{side}_upleg"))
                L2 = np.linalg.norm(h(f"{side}_foot") - h(f"{side}_lowleg"))
                d = ankle - hip
                D = np.clip(np.linalg.norm(d, axis=1), abs(L1 - L2) + 1e-3, (L1 + L2) * 0.9999)
                dh = d / np.linalg.norm(d, axis=1, keepdims=True)
                bend = (knee_src - hip) - ((knee_src - hip) * dh).sum(1, keepdims=True) * dh
                bend /= np.maximum(np.linalg.norm(bend, axis=1, keepdims=True), 1e-9)
                a = (L1**2 - L2**2 + D**2) / (2 * D)
                knee = hip + a[:, None] * dh + np.sqrt(np.maximum(L1**2 - a**2, 0))[:, None] * bend
                direction[i] = knee - hip
                direction[index[rig[f"{side}_lowleg"]]] = hip + D[:, None] * dh - knee
        R = R_src[:, j] @ G.T @ rest[i, :3, :3]
        if e is not None and end_bone is not None:
            u = head[index[end_bone]] - head[i]
            u_local = rest[i, :3, :3].T @ (u / np.linalg.norm(u))
            v = R @ u_local
            d = direction.get(i, P[:, e] - P[:, j])
            d = d / np.linalg.norm(d, axis=1, keepdims=True)
            R = swing(v, d) @ R
        pose[:, i, :3, :3] = R
        pose[:, i, :3, 3] = P[:, jid["root"]] / k if bones[i].name == rig["hips"] else follow[:, :3, 3]

    basis = np.empty_like(pose)
    for i in range(len(bones)):
        b = bones[i]
        if b.parent:
            p = index[b.parent.name]
            basis[:, i] = np.linalg.inv(rest[i]) @ rest[p] @ np.linalg.inv(pose[:, p]) @ pose[:, i]
        else:
            basis[:, i] = np.linalg.inv(rest[i]) @ pose[:, i]
    quat = _quaternions(basis[..., :3, :3])
    for t in range(1, n):
        quat[t] *= np.where((quat[t] * quat[t - 1]).sum(-1) < 0, -1, 1)[:, None]
    for i, b in enumerate(bones):
        pb = arm.pose.bones[b.name]
        pb.rotation_mode = "QUATERNION"
        _keys(arm, f'pose.bones["{b.name}"].location', frames, basis[:, i, :3, 3])
        _keys(arm, f'pose.bones["{b.name}"].rotation_quaternion', frames, quat[:, i])
    return {"scale": float(k), "mapped": len(mapped), "rig": rig, "lift_cm": round(float(lift[2]) * 100, 1)}


def swing(v, d):
    """Rotations (n, 3, 3) taking unit vectors v (n, 3) onto d (n, 3) by the shortest arc."""
    axis = np.cross(v, d)
    s = np.linalg.norm(axis, axis=1)
    c = (v * d).sum(1)
    axis = axis / np.maximum(s, 1e-12)[:, None]
    K = np.zeros((len(v), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    K = K - K.transpose(0, 2, 1)
    return np.eye(3) + s[:, None, None] * K + (1 - c)[:, None, None] * (K @ K)


def main(run_dir, out, characters):
    build(run_dir, body=False)
    scene, mesh, people = load(run_dir)
    bl = bpy.context.scene
    for o in [o for o in bl.objects if o.type == "EMPTY"]:
        bpy.data.objects.remove(o, do_unlink=True)
    report = []
    all_frames = np.arange(1, scene["frames"] + 1)
    for person, path in zip(people, characters):
        coll = bpy.data.collections.get(person["label"])
        arm, meshes = load_character(Path(path), coll)
        arm.name = f"{person['label']} {Path(path).stem}"
        frames = person["frames"] + 1
        info = retarget(person, mesh, scene, arm, meshes, frames)
        # Residual sole height: lowest rig vertex versus lowest MHR vertex, median over sampled frames.
        world = world_states(person, mesh["parents"].astype(int), scene["encoding"]["pelvis_joint"])
        gap = []
        for t in range(0, len(frames), max(1, len(frames) // 24)):
            bpy.context.scene.frame_set(int(frames[t]))
            deps = bpy.context.evaluated_depsgraph_get()
            low = min(min((o.matrix_world @ v.co).z for v in o.evaluated_get(deps).to_mesh().vertices) for o in meshes)
            gap.append(low - skin(mesh, person, world[t])[:, 2].min())
        placed = arm.matrix_world.copy()  # the import may parent the armature to a rotated root
        placed.translation.z -= float(np.median(gap))
        arm.matrix_world = placed
        info["floor_fix_cm"] = round(float(np.median(gap)) * 100, 1)
        visible = np.isin(all_frames, frames).astype(float)
        for m in meshes:
            _keys(m, "hide_render", all_frames, 1 - visible, CONSTANT)
            _keys(m, "hide_viewport", all_frames, 1 - visible, CONSTANT)
        report.append({"person": person["label"], "character": Path(path).stem, "scale": round(info["scale"], 5), "mapped": info["mapped"], "lift_cm": info["lift_cm"], "floor_fix_cm": info["floor_fix_cm"]})
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(out))
    print("REPORT", json.dumps(report))


if __name__ == "__main__" and "--" in sys.argv:
    args = sys.argv[sys.argv.index("--") + 1 :]
    main(Path(args[0]).resolve(), Path(args[1]).resolve(), args[2:])
