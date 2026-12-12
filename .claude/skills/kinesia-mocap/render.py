"""Render a saved scene to numbered PNGs on the best GPU Blender finds, resuming where it stopped.

    blender -b <scene.blend> --python render.py -- <frames dir> [first last]

Frames already on disk are skipped, so the same command resumes an interrupted render or splits
one across machines (each takes its own first-last range).
"""

import sys
from pathlib import Path

import bpy

args = sys.argv[sys.argv.index("--") + 1 :]
sc = bpy.context.scene
if sc.render.engine == "CYCLES":
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA", "METAL", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == backend]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == backend
            print("DEVICE", backend, [d.name for d in gpus])
            break
    else:
        sc.cycles.device = "CPU"
        print("DEVICE CPU")
out = Path(args[0]).resolve()
out.mkdir(parents=True, exist_ok=True)
for f in out.glob("f_*.png"):  # placeholders left by an interrupted render
    if f.stat().st_size == 0:
        f.unlink()
sc.render.filepath = str(out / "f_####")
sc.render.use_overwrite, sc.render.use_placeholder = False, True
if len(args) == 3:
    sc.frame_start, sc.frame_end = int(args[1]), int(args[2])
bpy.ops.render.render(animation=True)
