#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render a RoboLab USD scene to PNG without Isaac Sim.

``generate_scene_screenshots.py`` is the normal path, but its Hydra-RTX
renderer requires an RTX-capable GPU (RT cores + DLSS) and hard-crashes on
data-center GPUs that lack them (A100, H100) -- see
``librtx.postprocessing.plugin.so: createDLSSContext error`` on startup, which
survives every attempt to switch DLSS off (``--/rtx/post/dlss/execMode=0``,
``--/rtx-transient/dlssg/enabled=false``, ``renderer: RayTracedLighting``).
Note that two unrelated failures mask that one and are worth clearing first, or
the GPU problem looks like something else entirely: ``import isaacsim`` blocks
on an interactive EULA prompt (set ``OMNI_KIT_ACCEPT_EULA=YES``), and a missing
``libGLU.so.1`` segfaults the MDL translator well before the renderer starts. This
is a rasterizer fallback for exactly that situation: it reads ``UsdGeom.Mesh``
prims (plus the ``Cube`` / ``Cylinder`` analytic gprims that the table fixtures
are modelled from) directly via ``pxr`` and rasterizes with ``pyrender`` (plain
OpenGL/EGL, no ray tracing), which is unaffected by the RTX/DLSS issue.

Limitations relative to the real thing: flat ``UsdPreviewSurface`` shading only
(no MDL materials), and every mesh is "unwelded" (one vertex per face-corner)
so ``faceVarying`` UVs/colors need no interpolation logic -- fine for a
doc/preview render, wasteful for anything downstream that wants a half-edge
mesh.

Usage (needs pxr, trimesh, pyrender, PyOpenGL -- all present in .venv-mujoco
after the mujoco/README.md setup, or install them there):

    PYOPENGL_PLATFORM=egl .venv-mujoco/bin/python \
        assets/scenes/_utils/render_usd_pyrender.py assets/scenes/vab/tool_sort_four_mujoco_usd.usda \
        --out-dir /tmp/renders
"""
import argparse
import os

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import trimesh
import pyrender
from PIL import Image
from pxr import Usd, UsdGeom


# Output brightening curve, applied to the rendered image rather than to the
# lights (see the exposure note in `render_views`). 1.0 disables it.
DISPLAY_GAMMA = 1.8

# Lighting rig. Ambient is orientation-independent and so carries no shape cue
# whatsoever; the overhead key is the only thing that makes a horizontal face
# read differently from a vertical one. These are tuned against the MuJoCo
# reference, where the sharps box's lid is 1.65x the luma of its walls; this
# rig measures 1.66, where the old ambient-dominated one managed 1.14.
#
# KEY_INTENSITY looks absurd next to the old 6.0 because pyrender tone-maps
# internally -- measured on an isolated box at ambient 0, object-mean response
# to intensity goes 1 -> 7, 10 -> 20, 100 -> 56, 1000 -> 159, roughly
# intensity^0.45. At 6.0 the directional term was ~13% of the image and the
# ambient swamped it, which is why raising it from 20 to 70 earlier moved the
# lid by 6%.
AMBIENT = 0.04
KEY_INTENSITY = 600.0
FILL_INTENSITY = 8.0

# `angled` camera placement, in the xy-plane and in units of the scene diagonal.
# The default azimuth looks from +x/-y, the robot's near-right; override it with
# --azimuth when the near prop hides the one behind it (the sharps box does this
# to the syringe on vab/syringe_in_sharps_box).
AZIMUTH_DEG = -53.6
AZIMUTH_RADIUS = 1.18

# Stand-in albedo for fixtures, which are shaded with MDL (`Oak`, `RustedMetal`)
# that this rasterizer cannot evaluate and carry no displayColor to fall back on.
# Any value here is invented, so it is chosen to be useful: a dark slate that
# matches the tone of robosuite's table in the MuJoCo reference renders, and that
# pale props read against. The previous mid-grey put the workbench at 179 and the
# syringe at 159 -- twenty levels apart, and the syringe disappeared into it.
# Values are this low because DISPLAY_GAMMA lifts the dark end hard -- a naive
# linear match to (67, 76, 84) renders at 118. They are solved per channel
# through the gamma curve instead, which also keeps the blue cast: matching the
# ratio in linear albedo loses it to 8-bit quantisation down here.
FIXTURE_COLOR = (0.0090, 0.0113, 0.0136)


def _world_matrix(prim):
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T


def _local_geometry(prim):
    """Triangulated (points, tris) for one gprim, in its own local frame.

    Returns None for prim types this rasterizer does not draw. ``Mesh`` covers
    every scanned asset, but fixtures are often modelled from USD's analytic
    gprims instead -- ``table_oak.usd``, on nearly every scene in this repo, is
    a ``Cube`` top on four ``Cylinder`` legs and would otherwise render as an
    empty room with the props floating in it.
    """
    type_name = prim.GetTypeName()

    if type_name == "Mesh":
        mesh = UsdGeom.Mesh(prim)
        pts = np.array(mesh.GetPointsAttr().Get(), dtype=float)
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
        idx = np.array(mesh.GetFaceVertexIndicesAttr().Get())
        if not np.all(counts == 3):
            return None  # generator only ever emits triangles; skip anything else defensively
        return pts, idx.reshape(-1, 3)

    if type_name == "Cube":
        # UsdGeom.Cube is always a cube of edge `size` centred on the origin;
        # non-cubic boxes come from a non-uniform xformOp:scale, which the
        # caller's world matrix already applies.
        size = UsdGeom.Cube(prim).GetSizeAttr().Get()
        box = trimesh.creation.box(extents=[size] * 3)
        return np.array(box.vertices, dtype=float), np.array(box.faces)

    if type_name == "Cylinder":
        cyl = UsdGeom.Cylinder(prim)
        tube = trimesh.creation.cylinder(
            radius=cyl.GetRadiusAttr().Get(), height=cyl.GetHeightAttr().Get(), sections=32
        )
        verts = np.array(tube.vertices, dtype=float)
        # trimesh builds along +Z; USD's `axis` may say otherwise.
        axis = cyl.GetAxisAttr().Get()
        if axis == "X":
            verts = verts[:, [2, 1, 0]]
        elif axis == "Y":
            verts = verts[:, [0, 2, 1]]
        return verts, np.array(tube.faces)

    return None


def gprim_mesh(prim, stage, scene_dir, transform):
    """One unwelded trimesh.Trimesh for a drawable gprim, or None if it is not one.

    `transform` is the 4x4 applied to the prim's local points. `load_parts`
    passes the prim's world matrix, which bakes the scene's rest pose in. A
    caller animating a body instead wants its geometry in that *body's* frame,
    so that a per-frame pose can be applied on top -- hence the parameter rather
    than a hardcoded ComputeLocalToWorldTransform. See
    render_traj_pyrender.py, which passes inv(body_world) @ prim_world.
    """
    imageable = UsdGeom.Imageable(prim)
    # `guide` is non-rendering by definition: object assets put their coarse
    # collision hull there, and scenes use it for ground planes. Drawing it
    # buries the visual mesh under the collider.
    if imageable.ComputePurpose() == UsdGeom.Tokens.guide:
        return None
    # Scenes hide the collision-only ground plane rather than marking it
    # guide; without this a 50 m quad swallows the frame. Cheap to check
    # here, and it matters more now that analytic gprims are drawn too.
    if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
        return None
    geom = _local_geometry(prim)
    if geom is None:
        return None
    pts, tris = geom

    pts_h = np.hstack([pts, np.ones((len(pts), 1))])
    pts_world = (pts_h @ np.asarray(transform, dtype=float).T)[:, :3]

    # Unweld: one vertex per face-corner, so faceVarying UVs need no interpolation.
    flat_idx = tris.reshape(-1)
    verts = pts_world[flat_idx]
    faces = np.arange(len(flat_idx)).reshape(-1, 3)

    # Analytic gprims are only ever fixtures here, so they take the dark
    # FIXTURE_COLOR while meshes keep the neutral prop default.
    default = np.array([0.7, 0.7, 0.7]) if prim.GetTypeName() == "Mesh" else np.array(FIXTURE_COLOR)
    color_attr = prim.GetAttribute("primvars:displayColor")
    authored = color_attr.Get() if color_attr else None
    color = np.array(authored[0]) if authored else default
    # `uniform` displayColor carries one value per face rather than one for
    # the whole mesh. The sharps box uses it to darken its cavity, which is
    # the only thing that makes its drop hole visible to this renderer, so
    # taking element 0 and discarding the rest would paint the box solid
    # yellow again. Vertices are already unwelded 3-per-face, so the per-face
    # colours expand straight onto them.
    per_face = np.repeat(np.array(authored), 3, axis=0) if (
        authored is not None and len(authored) == len(tris)) else None

    tex_path, uvs, tex_scale = None, None, None
    st_attr = prim.GetAttribute("primvars:st")
    if st_attr and st_attr.Get():
        # faceVarying: already one UV per face-corner, in the same order as
        # faceVertexIndices -- so it lines up with `verts` with no reindexing.
        uvs = np.array(st_attr.Get())
        rel = prim.GetRelationship("material:binding")
        targets = rel.GetTargets() if rel else []
        if targets:
            material = stage.GetPrimAtPath(targets[0])
            # Two material conventions live side by side in this repo, and
            # only checking the first left every Sketchfab-converted asset
            # untextured -- the syringe rendered flat grey while its 2048px
            # diffuse map sat unused on disk. mujoco_to_usd.py writes a
            # UsdUVTexture child named `Tex` holding `inputs:file`;
            # convert_sketchfab_to_usd.py writes an MDL `OmniPBR` shader
            # holding `inputs:diffuse_texture`.
            candidates = [stage.GetPrimAtPath(targets[0].AppendChild("Tex"))]
            candidates += material.GetChildren() if material else []
            for shader in candidates:
                if not (shader and shader.IsValid()):
                    continue
                for file_input, tint_input in (("inputs:file", "inputs:scale"),
                                               ("inputs:diffuse_texture", "inputs:diffuse_tint")):
                    file_attr = shader.GetAttribute(file_input)
                    if not (file_attr and file_attr.Get()):
                        continue
                    asset = file_attr.Get()
                    # `resolvedPath` is relative to the layer that authored
                    # it, which is the asset USD, not the scene -- joining
                    # against scene_dir only works for inlined geometry.
                    tex_path = asset.resolvedPath or os.path.normpath(
                        os.path.join(scene_dir, str(asset.path)))
                    tint_attr = shader.GetAttribute(tint_input)
                    if tint_attr and tint_attr.Get():
                        tex_scale = np.array(tint_attr.Get(), dtype=float)[:3]
                    break
                if tex_path:
                    break

    if uvs is not None and tex_path and os.path.exists(tex_path):
        img = Image.open(tex_path).convert("RGB")
        if tex_scale is not None:
            # UsdUVTexture:scale multiplies the sampled texel; bake it in,
            # since trimesh/pyrender has no equivalent input.
            arr = np.asarray(img, dtype=float) * tex_scale
            img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        visual = trimesh.visual.TextureVisuals(uv=uvs, image=img)
    else:
        vcolors = (np.hstack([per_face, np.ones((len(per_face), 1))])
                   if per_face is not None
                   else np.tile(np.append(color, 1.0), (len(verts), 1)))
        visual = trimesh.visual.ColorVisuals(vertex_colors=vcolors)

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, visual=visual, process=False)
    return mesh


def load_parts(usd_path):
    """Yield one unwelded trimesh.Trimesh per drawable gprim, already in world space."""
    stage = Usd.Stage.Open(usd_path)
    scene_dir = os.path.dirname(os.path.abspath(usd_path))
    parts = []
    for prim in stage.Traverse():
        mesh = gprim_mesh(prim, stage, scene_dir, _world_matrix(prim))
        if mesh is None:
            continue
        group = prim.GetPath().pathString.split("/")[2]  # e.g. "bin1", "hammer_0_main", "world"
        parts.append((mesh, group))
    return parts


def look_at(eye, target, up=(0, 0, 1)):
    eye, target, up = np.array(eye, float), np.array(target, float), np.array(up, float)
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    # camera looks down -Z in its own frame
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2] = r, u, -f
    pose[:3, 3] = eye
    return pose


def render_views(parts, out_dir, frame_groups=None, azimuth_deg=AZIMUTH_DEG):
    """`parts` is a list of (trimesh.Trimesh, group_name). Camera framing is
    computed from `frame_groups` only (default: everything but "world", which
    is the full workbench+legs prop and would force a needlessly wide/tall
    frame) -- but every part is still rendered regardless of framing group."""
    os.makedirs(out_dir, exist_ok=True)
    meshes = [m for m, _ in parts]
    frame_pts = np.concatenate([m.vertices for m, g in parts if frame_groups is None or g in frame_groups])
    lo, hi = frame_pts.min(0), frame_pts.max(0)
    center = (lo + hi) / 2
    diag = np.linalg.norm(hi - lo)

    # Exposure stays at a level where nothing clips; DISPLAY_GAMMA below does
    # the brightening on the output instead. Cranking ambient/intensity to
    # brighten works but is a linear scale, so it drags midtones to white and
    # flattens them out -- the steel-grey round nut (displayColor 0.55) went to
    # 245/255 that way, reading as an untextured white blob. A gamma curve lifts
    # the same midtones while approaching 255 asymptotically, so the nut holds
    # its grey at equivalent overall brightness.
    #
    # Ambient sits well below the directional key. Ambient is orientation-
    # independent, so a high ambient term flattens every face to one value: at
    # 0.55 the sharps box's lid rendered *darker* than its walls (top/side luma
    # ratio 0.92, against 1.65 in the MuJoCo reference), because the only light
    # sat at the camera, which in a 3/4 view is low to the horizon and rakes the
    # vertical faces while barely grazing the lid.
    scene = pyrender.Scene(bg_color=[245, 245, 245, 255], ambient_light=[AMBIENT] * 3)
    for mesh in meshes:
        pm = pyrender.Mesh.from_trimesh(mesh, smooth=False)
        for prim in pm.primitives:
            # trimesh's SimpleMaterial -> PBR conversion hands back
            # metallicFactor=1.0. Under the metallic-roughness model a fully
            # metallic surface has no diffuse term at all (diffuse scales with
            # 1 - metallic), so every directional light was contributing
            # essentially nothing and only the ambient term was visible -- the
            # scene rendered flat and dim regardless of light intensity. These
            # are wood, concrete, plastic and painted steel: all dielectric.
            prim.material.metallicFactor = 0.0
        scene.add(pm)

    margin = 1.15
    xmag, ymag = (hi[0] - lo[0]) / 2 * margin, (hi[1] - lo[1]) / 2 * margin
    birdseye_size = (1000, max(200, round(1000 * ymag / xmag)))

    views = {
        # top-down: orthographic and sized to the actual (x,y) footprint, so
        # nothing is cropped and there's no perspective distortion.
        "birdseye": {
            "eye": center + np.array([0, 0, diag]), "target": center, "up": (0, 1, 0),
            "camera": pyrender.OrthographicCamera(xmag=xmag, ymag=ymag, znear=0.05, zfar=diag * 3),
            "size": birdseye_size,
        },
        "angled": {
            "eye": center + diag * np.array([AZIMUTH_RADIUS * np.cos(np.radians(azimuth_deg)),
                                             AZIMUTH_RADIUS * np.sin(np.radians(azimuth_deg)),
                                             0.7]),
            "target": center, "up": (0, 0, 1),
            "camera": pyrender.PerspectiveCamera(yfov=np.pi / 4),
            "size": (1000, 1000),
        },
    }

    # Key light overhead and off to one side, fixed in world space rather than
    # riding the camera: this is what separates a horizontal face from a vertical
    # one, and it has to come from above for lids to read as lids. The camera-
    # mounted fill only keeps the faces turned away from the key off black.
    key = scene.add(pyrender.DirectionalLight(color=[1, 1, 1], intensity=KEY_INTENSITY),
                    pose=look_at(center + diag * np.array([0.45, -0.35, 1.0]), center))

    for name, v in views.items():
        pose = look_at(v["eye"], v["target"], v["up"])
        cam_node = scene.add(v["camera"], pose=pose)
        light_node = scene.add(pyrender.DirectionalLight(color=[1, 1, 1], intensity=FILL_INTENSITY),
                               pose=pose)
        r = pyrender.OffscreenRenderer(*v["size"])
        color, _ = r.render(scene)
        r.delete()
        color = (255.0 * np.power(color / 255.0, 1.0 / DISPLAY_GAMMA)).clip(0, 255).astype(np.uint8)
        img = Image.fromarray(color)
        if name == "birdseye":
            # bin1->bin2 is the long axis of the scene (world y), so the
            # unrotated shot is tall and awkward; rotate 90 deg CW to land on
            # a normal landscape frame, same convention render_tool_sort.py uses.
            img = img.transpose(Image.ROTATE_270)
        out_path = os.path.join(out_dir, f"{name}.png")
        img.save(out_path)
        print(f"{name:10s} -> {out_path}  {img.size[0]}x{img.size[1]}")
        scene.remove_node(cam_node)
        scene.remove_node(light_node)


def render_thumbnail(parts, out_path):
    """Render one object USD as a catalog thumbnail under `_images/<dataset>/`.

    Matches `generate_object_screenshots.py` on frame size and ground height so
    the output drops in beside the Isaac-rendered thumbnails. That script
    hardcodes `SimulationApp`, so on a machine without an RTX GPU this is the
    only way to refresh a thumbnail.

    Best on an asset carrying a `displayColor`. One left at the 0.7 fallback
    grey lands ~15 levels off the floor tone and reads washed out -- fine for
    the yellow sharps box, poor for the syringe, whose Isaac-rendered thumbnail
    is worth keeping until there is an RTX machine to redo it on.

    Three things it approximates. Isaac steps physics for 100 frames before
    capturing, so objects are photographed where they settle; here the object is
    simply lowered until its bounding box rests on the ground, which agrees for
    anything that lands the way it was authored and differs for something that
    topples. MDL materials still do not evaluate -- an asset shaded only by a
    material, with no `displayColor`, comes out flat grey. And the camera is
    render_preview.py's rather than Isaac's: Isaac's fixed 0.2 m standoff is
    tuned to objects around 0.1 m and crops anything bigger (the sharps box, at
    0.18 m tall, fills the frame edge to edge), and its near-frontal direction
    flattens a box to a single face. render_preview.py already solved this for
    the MJCF previews, and its 3/4 view is what the existing thumbnails show.
    """
    # Frame size and ground height from generate_object_screenshots.py.
    RESOLUTION, GROUND_Z = (240, 240), -0.05
    # render_stage_frame's PinholeCameraCfg defaults, in cm. The frame is square,
    # so the vertical aperture matches the horizontal one.
    FOCAL_LENGTH, APERTURE = 24.0, 20.955
    # render_preview.py's free-camera azimuth of 130 deg, converted from MuJoCo's
    # spherical convention to the eye offset look_at wants. Two of its numbers are
    # not reused. Its 2.2x-bounding-radius standoff only fits objects whose bbox
    # diagonal clears the frustum, and this box's does not, so distance is solved
    # from the field of view instead. And its -20 deg elevation barely clears the
    # rim of anything box-shaped: at that angle the sharps box's drop hole -- the
    # entire point of the asset -- is invisible, and a thumbnail of it is
    # indistinguishable from the sealed box it replaced. -35 shows the lid.
    MARGIN, AZ, EL = 1.15, np.radians(130), np.radians(-35)
    EYE_DIR = -np.array([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)])

    meshes = [m for m, _ in parts]
    drop = np.concatenate([m.vertices for m in meshes]).min(0)[2] - GROUND_Z
    for m in meshes:
        m.apply_translation([0, 0, -drop])

    verts = np.concatenate([m.vertices for m in meshes])
    lo, hi = verts.min(0), verts.max(0)
    target = (lo + hi) / 2
    yfov = 2 * np.arctan(APERTURE / (2 * FOCAL_LENGTH))
    eye = target + EYE_DIR * (np.linalg.norm(hi - lo) / 2) / np.sin(yfov / 2) * MARGIN

    scene = pyrender.Scene(bg_color=[245, 245, 245, 255], ambient_light=[AMBIENT] * 3)
    ground = trimesh.creation.box(extents=[4, 4, 0.001])
    ground.apply_translation([0, 0, GROUND_Z - 0.0005])
    # Near-white, close to the 245 background and to the backdrop the Isaac
    # thumbnails use. A mid-grey floor sits right on the 0.7 fallback tone that
    # untextured assets get, and the syringe disappears into it.
    ground.visual = trimesh.visual.ColorVisuals(
        vertex_colors=np.tile([0.93, 0.93, 0.93, 1.0], (len(ground.vertices), 1)))
    for mesh in meshes + [ground]:
        pm = pyrender.Mesh.from_trimesh(mesh, smooth=False)
        for prim in pm.primitives:
            prim.material.metallicFactor = 0.0  # see render_views
        scene.add(pm)

    pose = look_at(eye, target)
    scene.add(pyrender.PerspectiveCamera(yfov=yfov), pose=pose)
    # Same key-plus-fill rig as render_views, so a thumbnail and a scene shot of
    # the same object agree. There are still no cast shadows -- pyrender's
    # SHADOWS_DIRECTIONAL is a no-op in this build (measured at 0.02/255) -- so a
    # concave opening reads only via the darker albedo its interior is authored
    # with, not via shadow. See CAVITY_COLOR in make_sharps_box.py.
    scene.add(pyrender.DirectionalLight(color=[1, 1, 1], intensity=KEY_INTENSITY),
              pose=look_at(target + np.array([0.45, -0.35, 1.0]) * np.linalg.norm(eye - target), target))
    scene.add(pyrender.DirectionalLight(color=[1, 1, 1], intensity=FILL_INTENSITY), pose=pose)
    r = pyrender.OffscreenRenderer(*RESOLUTION)
    color, _ = r.render(scene)
    r.delete()
    color = (255.0 * np.power(color / 255.0, 1.0 / DISPLAY_GAMMA)).clip(0, 255).astype(np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    Image.fromarray(color).save(out_path)
    print(f"thumbnail  -> {out_path}  {RESOLUTION[0]}x{RESOLUTION[1]}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("usd_path")
    p.add_argument("--out-dir", default="/tmp/usd_render")
    p.add_argument("--azimuth", type=float, default=AZIMUTH_DEG,
                   help=f"`angled` camera azimuth in degrees about +z (default {AZIMUTH_DEG}).")
    p.add_argument("--thumbnail", metavar="OUT_PNG", default=None,
                   help="Render a single object USD as a 240x240 catalog thumbnail to OUT_PNG "
                        "instead of the scene views (see generate_object_screenshots.py).")
    args = p.parse_args()
    parts = load_parts(args.usd_path)
    print(f"loaded {len(parts)} mesh parts")
    if args.thumbnail:
        render_thumbnail(parts, args.thumbnail)
        return
    # Drawn but never framed on: the workbench props span far more than the
    # working area, so framing to them shrinks the manipulands to a few pixels.
    SCENERY = {"world", "table", "franka_table", "arena"}
    frame_groups = {g for _, g in parts if g not in SCENERY}
    render_views(parts, args.out_dir, frame_groups=frame_groups, azimuth_deg=args.azimuth)


if __name__ == "__main__":
    main()
