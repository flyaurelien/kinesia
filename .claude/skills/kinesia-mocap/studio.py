"""Light a Kinesia Blender scene as a studio, optionally orbit the camera, and save it ready to render.

    blender -b <in.blend> --python studio.py -- <out.blend> [--hdri FILE] [--orbit DEG] [--hold SECONDS]
                                                 [--end FRAME] [--samples N] [--engine cycles|eevee]

--hdri    an equirectangular .hdr/.exr that lights the scene (the camera still sees a flat backdrop);
          without one, three area lights do it.
--orbit   turn the camera about the vertical axis through the middle of the people, by DEG degrees over
          the clip, after holding the filmed viewpoint for --hold seconds (default 3), with an ease in and out.
--end     last frame to keep (for example to cut the clip short).
"""

import argparse
import math
import sys

import bpy
from mathutils import Vector


def world(sc, hdri):
    w = sc.world or bpy.data.worlds.new("World")
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    flat = nt.nodes.new("ShaderNodeBackground")
    flat.inputs[0].default_value = (0.32, 0.33, 0.36, 1)
    out = nt.nodes.new("ShaderNodeOutputWorld")
    if not hdri:
        flat.inputs[1].default_value = 0.6
        nt.links.new(flat.outputs[0], out.inputs[0])
        return
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(hdri)
    light = nt.nodes.new("ShaderNodeBackground")
    light.inputs[1].default_value = 1.2
    path = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(env.outputs[0], light.inputs[0])
    nt.links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
    nt.links.new(light.outputs[0], mix.inputs[1])
    nt.links.new(flat.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])


def area(sc, name, offset, energy, size, target):
    """An area light placed at ``offset`` in the camera's frame, aimed at ``target``."""
    light = bpy.data.objects.new(name, bpy.data.lights.new(name, "AREA"))
    light.data.energy, light.data.size = energy, size
    cam = sc.camera
    light.location = cam.matrix_world.translation + cam.matrix_world.to_3x3() @ Vector(offset)
    sc.collection.objects.link(light)
    light.constraints.new("TRACK_TO").target = target


def look_point(cam):
    """Where the camera's view axis meets the floor (z = 0), or the origin if it looks up."""
    origin = cam.matrix_world.translation
    forward = cam.matrix_world.to_3x3() @ Vector((0, 0, -1))
    if forward.z > -1e-3:
        return Vector((0, 0, 0))
    return origin + forward * (-origin.z / forward.z)


def people_centre(sc):
    """Floor point under the middle of the skinned meshes (bodies or characters) at the first frame."""
    sc.frame_set(sc.frame_start)
    deps = bpy.context.evaluated_depsgraph_get()
    centres = []
    for o in sc.objects:
        if o.type == "MESH" and not o.hide_render and any(m.type == "ARMATURE" for m in o.modifiers):
            box = [o.matrix_world @ Vector(c) for c in o.evaluated_get(deps).bound_box]
            centres.append(sum(box, Vector()) / 8)
    if not centres:
        return look_point(sc.camera)
    c = sum(centres, Vector()) / len(centres)
    return Vector((c.x, c.y, 0))


def orbit(sc, degrees, hold):
    cam = sc.camera
    pivot = bpy.data.objects.new("Orbit pivot", None)
    pivot.location = people_centre(sc)
    sc.collection.objects.link(pivot)
    bpy.context.view_layer.update()
    cam.parent = pivot
    cam.matrix_parent_inverse = pivot.matrix_world.inverted()
    start = sc.frame_start + round(hold * sc.render.fps / sc.render.fps_base)
    pivot.rotation_euler.z = 0
    pivot.keyframe_insert("rotation_euler", index=2, frame=min(start, sc.frame_end - 1))
    pivot.rotation_euler.z = math.radians(degrees)
    pivot.keyframe_insert("rotation_euler", index=2, frame=sc.frame_end)
    return pivot  # Blender's default keyframe interpolation (Bézier) gives the ease in and out


def main(a):
    sc = bpy.context.scene
    if a.end:
        sc.frame_end = min(sc.frame_end, a.end)
    if a.engine == "eevee":
        sc.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items} else "BLENDER_EEVEE"
    else:
        sc.render.engine = "CYCLES"
        sc.cycles.device = "GPU"  # render.py picks the GPU backend; Cycles falls back to the CPU without one
        sc.cycles.samples = a.samples
        sc.cycles.use_adaptive_sampling, sc.cycles.adaptive_threshold = True, 0.02
        sc.cycles.use_denoising, sc.cycles.denoiser = True, "OPENIMAGEDENOISE"
        sc.cycles.max_bounces, sc.cycles.transparent_max_bounces = 6, 16
    sc.render.use_motion_blur, sc.render.motion_blur_shutter = True, 0.5
    sc.render.resolution_percentage = 100
    sc.render.use_persistent_data = True
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform, sc.view_settings.look = "AgX", "AgX - Medium High Contrast"

    world(sc, a.hdri)
    floor = bpy.data.objects.get("Floor")
    if floor:
        floor.scale = (60, 60, 1)
        m = bpy.data.materials.new("Studio floor")
        m.use_nodes = True
        bsdf = m.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (0.30, 0.31, 0.34, 1)
        bsdf.inputs["Roughness"].default_value = 0.35
        floor.data.materials.clear()
        floor.data.materials.append(m)
    for mat in bpy.data.materials:  # the Kinesia bodies: a soft satin
        bsdf = mat.node_tree.nodes.get("Principled BSDF") if mat.name.startswith("Person") and mat.use_nodes else None
        if bsdf:
            bsdf.inputs["Roughness"].default_value = 0.4
            bsdf.inputs["Coat Weight"].default_value = 0.3

    target = bpy.data.objects.new("Light target", None)
    target.location = look_point(sc.camera) + Vector((0, 0, 1))
    sc.collection.objects.link(target)
    area(sc, "Key", (3, 2, 0), 1500 if a.hdri else 2500, 4, target)
    if not a.hdri:
        area(sc, "Fill", (-4, 0.5, 1), 800, 6, target)
        area(sc, "Rim", (0, 4, -9), 1200, 3, target)
    if a.orbit:
        orbit(sc, a.orbit, a.hold)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=a.out)
    print("STUDIO", {"frames": [sc.frame_start, sc.frame_end], "engine": sc.render.engine, "orbit": a.orbit, "hdri": bool(a.hdri)})


if __name__ == "__main__" and "--" in sys.argv:
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--hdri")
    p.add_argument("--orbit", type=float, default=0)
    p.add_argument("--hold", type=float, default=3)
    p.add_argument("--end", type=int)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--engine", choices=("cycles", "eevee"), default="cycles")
    main(p.parse_args(sys.argv[sys.argv.index("--") + 1 :]))
