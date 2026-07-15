#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Render every LIBERO object in RoboLab at one fixed viewing angle and assemble a
labeled contact sheet — the RoboLab analog of LIBERO-PosVar's
``scripts/viz/visualize_first_frames.py``, for side-by-side asset comparison.

It renders:
  * all rigid objects under ``assets/objects/libero/<name>/<name>.usd``
    (imported from USD, textured), and
  * (optional) articulated objects from a directory of pre-extracted OBJs
    (``--articulated-dir``), rendered as static rest-pose geometry.

Rendering uses Blender's Eevee rasterizer through an EGL GPU context, so it runs
headless and does NOT touch Isaac Sim's RTX path (works even where RTX is
IOMMU-blocked).

────────────────────────────────────────────────────────────────────────────
FULL PIPELINE (this script is step 3; steps 1-2 are one-time prerequisites that
live in assets/objects/_utils/libero_import/):

  1. Convert rigid LIBERO objects → RoboLab USD:
       python assets/objects/_utils/libero_import/convert_rigid_to_usd.py     # needs pxr/USD env
  2. Extract articulated objects → OBJ (rest pose), via MuJoCo:
       conda run -n vab python \
         assets/objects/_utils/libero_import/extract_articulated_meshes.py     # writes /tmp/articulated/*.obj
  3. Render the sheet (this script):
       python examples/render_object_sheet.py
       python examples/render_object_sheet.py --articulated-dir /tmp/articulated \
           --cam-eye 0.42 -0.42 0.32 --cam-lens 70 --sheet robolab_object_sheet_all.png
────────────────────────────────────────────────────────────────────────────

Match LIBERO's angle: set --cam-eye / --cam-target / --cam-lens to LIBERO's
camera. Extract that from the loaded MuJoCo model, e.g.
    cid = env.sim.model.camera_name2id("agentview")
    env.sim.model.cam_pos[cid], cam_quat[cid], cam_fovy[cid]

Requires: bpy, Pillow   (uv pip install bpy pillow)
"""
import argparse
import glob
import os

import bpy
from mathutils import Vector

# ── CLI ───────────────────────────────────────────────────────────────────────
P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
P.add_argument("--objects-dir", default="assets/objects/libero",
               help="dir of <name>/<name>.usd rigid object assets")
P.add_argument("--articulated-dir", default="",
               help="dir of <name>.obj articulated meshes (optional; e.g. /tmp/articulated)")
P.add_argument("--frames-dir", default="output/object_sheet", help="where per-object PNGs go")
P.add_argument("--sheet", default="robolab_object_sheet.png", help="output contact-sheet path")
P.add_argument("--res", type=int, default=360, help="per-object render size (px)")
P.add_argument("--fit", type=float, default=0.22, help="normalize each object's longest dim to this (m)")
P.add_argument("--cols", type=int, default=7, help="columns in the contact sheet")
P.add_argument("--samples", type=int, default=48, help="Eevee TAA render samples")
# Camera — fixed 3/4 elevated view by default; override to match LIBERO.
P.add_argument("--cam-eye", type=float, nargs=3, default=[0.42, -0.42, 0.32])
P.add_argument("--cam-target", type=float, nargs=3, default=[0.0, 0.0, 0.02])
P.add_argument("--cam-lens", type=float, default=70.0, help="focal length (mm)")
args = P.parse_args()

W = H = args.res
os.makedirs(args.frames_dir, exist_ok=True)


# ── Blender scene ─────────────────────────────────────────────────────────────
def setup_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_EEVEE"            # GPU rasterizer via EGL
    sc.eevee.taa_render_samples = args.samples
    try:
        sc.eevee.use_gtao = True                  # ambient occlusion
    except Exception:
        pass
    sc.render.resolution_x = W
    sc.render.resolution_y = H
    sc.view_settings.view_transform = "Filmic"

    sc.world = bpy.data.worlds.new("W")
    sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.18, 0.18, 0.20, 1)
    bg.inputs["Strength"].default_value = 0.65

    for loc, e in [((1.5, -1.5, 2.0), 500), ((-1.2, -0.5, 1.5), 200), ((0.5, 1.5, 1.5), 200)]:
        light = bpy.data.lights.new("A", "AREA")
        light.energy = e
        light.size = 2.0
        o = bpy.data.objects.new("A", light)
        sc.collection.objects.link(o)
        o.location = loc
        o.rotation_euler = (-Vector(loc)).to_track_quat("-Z", "Y").to_euler()

    eye, tgt = Vector(args.cam_eye), Vector(args.cam_target)
    cam = bpy.data.cameras.new("C")
    cam.lens = args.cam_lens
    co = bpy.data.objects.new("C", cam)
    sc.collection.objects.link(co)
    sc.camera = co
    co.location = eye
    co.rotation_euler = (tgt - eye).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.mesh.primitive_plane_add(size=4)
    gm = bpy.data.materials.new("ground")
    gm.use_nodes = True
    gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.30, 0.30, 0.33, 1)
    bpy.context.active_object.data.materials.append(gm)


def tex_material(name, texpath):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(texpath)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.5
    return m


def solid_material(name, rgb, metallic=0.1, rough=0.5):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    return m


def frame_object(obj):
    """Normalize to a common apparent size, center on origin, sit on ground.
    Returns the object's true (pre-normalization) dims in metres."""
    bpy.context.view_layer.update()

    def bbox():
        cs = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        return (Vector(min(c[i] for c in cs) for i in range(3)),
                Vector(max(c[i] for c in cs) for i in range(3)))

    mn, mx = bbox()
    dims = mx - mn
    longest = max(dims)
    s = args.fit / longest if longest > 0 else 1.0
    obj.scale = (s, s, s)
    bpy.context.view_layer.update()
    mn, mx = bbox()
    ctr = (mn + mx) / 2
    obj.location -= Vector((ctr[0], ctr[1], mn[2]))
    return dims


def _join_active(new):
    bpy.context.view_layer.objects.active = new[0]
    for o in new:
        o.select_set(True)
    if len(new) > 1:
        bpy.ops.object.join()
    return bpy.context.view_layer.objects.active


def render_rigid_usd(name, usd, tex):
    before = set(bpy.data.objects)
    bpy.ops.wm.usd_import(filepath=usd)
    new = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    vis = [o for o in new if o.name.endswith("_vis")] or new
    for o in [o for o in new if o.name.endswith("_col")]:
        bpy.data.objects.remove(o, do_unlink=True)
    obj = _join_active(vis)
    obj.data.materials.clear()
    obj.data.materials.append(tex_material(name + "_m", tex) if tex
                              else solid_material(name + "_m", (0.7, 0.7, 0.72)))
    dims = frame_object(obj)
    bpy.context.scene.render.filepath = f"{args.frames_dir}/{name}.png"
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(obj, do_unlink=True)
    return dims


def render_obj_mesh(name, path):
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=path)
    new = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    obj = _join_active(new)
    obj.data.materials.clear()
    obj.data.materials.append(solid_material(name + "_m", (0.72, 0.70, 0.66), 0.2, 0.45))
    dims = frame_object(obj)
    bpy.context.scene.render.filepath = f"{args.frames_dir}/{name}.png"
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(obj, do_unlink=True)
    return dims


def build_sheet(info):
    from PIL import Image, ImageDraw, ImageFont
    info.sort(key=lambda x: (x[1] != "rigid", x[0]))   # rigid first, then articulated
    cols = args.cols
    rows = (len(info) + cols - 1) // cols
    lab = 30
    sheet = Image.new("RGB", (cols * W, rows * (H + lab)), (22, 22, 25))
    dr = ImageDraw.Draw(sheet)
    try:
        fb = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
        fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except Exception:
        fb = fs = ImageFont.load_default()
    for i, (name, cat, dm) in enumerate(info):
        r, c = divmod(i, cols)
        x, y = c * W, r * (H + lab)
        p = f"{args.frames_dir}/{name}.png"
        if os.path.exists(p):
            sheet.paste(Image.open(p).convert("RGB"), (x, y))
        dr.rectangle([x, y + H, x + W, y + H + lab],
                     fill=(15, 15, 18) if cat == "rigid" else (40, 30, 15))
        dr.text((x + 6, y + H + 3), name, fill=(235, 235, 235), font=fb)
        dr.text((x + 6, y + H + 16), f"{dm[0]}x{dm[1]}x{dm[2]}mm  [{cat}]",
                fill=(180, 180, 185), font=fs)
    sheet.save(args.sheet)
    return sheet.size


def main():
    setup_scene()
    info = []
    for d in sorted(glob.glob(f"{args.objects_dir}/*/")):
        name = os.path.basename(d.rstrip("/"))
        usd = os.path.join(d, f"{name}.usd")
        if not os.path.exists(usd):
            continue
        texs = glob.glob(os.path.join(d, "textures", "*.png"))
        dims = render_rigid_usd(name, usd, texs[0] if texs else None)
        info.append((name, "rigid", tuple(round(x * 1000) for x in dims)))
        print(f"[rigid]       {name}", flush=True)

    if args.articulated_dir and os.path.isdir(args.articulated_dir):
        for p in sorted(glob.glob(f"{args.articulated_dir}/*.obj")):
            name = os.path.basename(p)[:-4]
            dims = render_obj_mesh(name, p)
            info.append((name, "articulated", tuple(round(x * 1000) for x in dims)))
            print(f"[articulated] {name}", flush=True)

    size = build_sheet(info)
    n_rig = sum(1 for x in info if x[1] == "rigid")
    n_art = sum(1 for x in info if x[1] == "articulated")
    print(f"\nwrote {args.sheet}  ({size[0]}x{size[1]})  — {n_rig} rigid + {n_art} articulated = {len(info)} objects")


if __name__ == "__main__":
    main()
