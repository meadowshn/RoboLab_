#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Extract the industrial arena -- concrete floor and scratched-steel walls --
from ``vab/tool_sort_four_mujoco_usd.usda`` into a reusable fixture.

That scene is a MuJoCo export (see mujoco_import/mujoco_to_usd.py) and carries
robosuite's arena inline, so any other scene wanting the same backdrop would
have to duplicate it. This pulls the floor and the six wall panels out once,
into ``assets/fixtures/industrial_arena.usd``, which scenes can payload.

Two things are fixed on the way out:

  * Texture paths. The source scene points at
    ``../../../.venv-mujoco/.../robosuite/models/assets/textures/*.png`` -- a
    path *inside a virtualenv*, which is not in git and does not exist for
    anyone who set the repo up differently or used a different venv name. The
    textures are copied into ``assets/fixtures/textures/`` and referenced
    relative to the fixture. robosuite is MIT-licensed, so redistributing them
    is fine provided the notice travels with them; see fixtures/LICENSE.

  * Frame. The arena is authored with its floor at z = 0 so a scene can place it
    with a single translate. Scenes here put the table top at z = 0 and the
    ground at z = -0.697, so that is the offset they pass -- not the arena's
    problem to know.

Usage: make_industrial_arena.py [--src <scene.usda>] [--out <fixture.usd>]
"""
import argparse
import os
import shutil

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), *([os.pardir] * 3)))
# floor first: the walls read as a room only once there is something to stand on.
PANELS = ["floor", "wall_leftcorner_visual", "wall_rightcorner_visual",
          "wall_left_visual", "wall_right_visual", "wall_rear_visual", "wall_front_visual"]


def copy_panel(src_stage, dst_stage, name, arena_path, tex_dir, seen):
    """Copy one arena mesh, its material and its texture into the fixture."""
    src = src_stage.GetPrimAtPath(f"/world/world/{name}")
    if not (src and src.IsValid()):
        return None
    src_mesh = UsdGeom.Mesh(src)

    # Bake the source's world transform into the points: the fixture is a flat
    # list of panels, so there is no hierarchy left to carry the transform.
    xf = np.array(UsdGeom.Xformable(src).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    pts = np.array(src_mesh.GetPointsAttr().Get(), dtype=float)
    pts = (np.hstack([pts, np.ones((len(pts), 1))]) @ xf.T)[:, :3]

    dst = UsdGeom.Mesh.Define(dst_stage, f"{arena_path}/{name}")
    dst.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
    dst.CreateFaceVertexIndicesAttr(src_mesh.GetFaceVertexIndicesAttr().Get())
    dst.CreateFaceVertexCountsAttr(src_mesh.GetFaceVertexCountsAttr().Get())
    dst.CreateSubdivisionSchemeAttr("none")
    dst.CreateDoubleSidedAttr(True)  # walls are seen from inside the room
    dst.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*pts.min(0)), Gf.Vec3f(*pts.max(0))]))
    for attr in ("primvars:displayColor", "primvars:st"):
        a = src.GetAttribute(attr)
        if a and a.Get() is not None:
            copy = dst.GetPrim().CreateAttribute(attr, a.GetTypeName())
            copy.Set(a.Get())
            if a.GetMetadata("interpolation"):
                copy.SetMetadata("interpolation", a.GetMetadata("interpolation"))

    rel = src.GetRelationship("material:binding")
    targets = rel.GetTargets() if rel else []
    if not targets:
        return dst
    src_tex = src_stage.GetPrimAtPath(str(targets[0]) + "/Tex")
    file_attr = src_tex.GetAttribute("inputs:file") if src_tex else None
    if not (file_attr and file_attr.Get()):
        return dst

    resolved = file_attr.Get().resolvedPath
    tex_name = os.path.basename(resolved)
    if tex_name not in seen:
        os.makedirs(tex_dir, exist_ok=True)
        shutil.copy2(resolved, os.path.join(tex_dir, tex_name))
        seen.add(tex_name)
        print(f"  texture {tex_name}  <- {resolved}")

    mat_path = f"{arena_path}/Looks/{name}_mat"
    UsdShade.Material.Define(dst_stage, mat_path)
    tex = UsdShade.Shader.Define(dst_stage, mat_path + "/Tex")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./textures/{tex_name}")
    for wrap in ("wrapS", "wrapT"):
        tex.CreateInput(wrap, Sdf.ValueTypeNames.Token).Set("repeat")
    scale = src_tex.GetAttribute("inputs:scale")
    if scale and scale.Get():
        # A tint multiplied into the sampled texel; robosuite uses it to knock
        # the plaster down to concrete grey. Dropping it makes the floor glow.
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(scale.Get())
    dst.GetPrim().CreateRelationship("material:binding").SetTargets([Sdf.Path(mat_path)])
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default=os.path.join(_REPO, "assets/scenes/vab/tool_sort_four_mujoco_usd.usda"))
    ap.add_argument("--out", default=os.path.join(_REPO, "assets/fixtures/industrial_arena.usd"))
    args = ap.parse_args()

    src_stage = Usd.Stage.Open(args.src)
    if os.path.exists(args.out):
        os.remove(args.out)  # CreateNew refuses an existing layer
    dst = Usd.Stage.CreateNew(args.out)
    UsdGeom.SetStageUpAxis(dst, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(dst, 1.0)

    arena_path = "/industrial_arena"
    root = UsdGeom.Xform.Define(dst, arena_path)
    dst.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(dst, arena_path + "/Looks")

    tex_dir = os.path.join(os.path.dirname(args.out), "textures")
    seen, n = set(), 0
    for name in PANELS:
        if copy_panel(src_stage, dst, name, arena_path, tex_dir, seen) is not None:
            n += 1
    dst.GetRootLayer().Save()
    print(f"{n} panels, {len(seen)} textures -> {args.out}")


if __name__ == "__main__":
    main()
