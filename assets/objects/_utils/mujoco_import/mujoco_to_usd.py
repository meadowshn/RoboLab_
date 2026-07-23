#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Convert a compiled MuJoCo / robosuite tool-sort scene into a single RoboLab USD.

This is the inverse of ``assets/objects/_utils/mujoco_export/usd_to_mjcf.py``.
Where that tool takes RoboLab USD *into* MuJoCo one object at a time, this one
takes the whole compiled ``ToolSortPickPlace`` scene *out of* MuJoCo -- bins,
table, tools and labels -- and writes it as one self-contained ``.usda``.

Everything is sourced from the compiled ``mjModel``, so nothing here reuses a
native RoboLab asset: the bins are robosuite's ``BinsArena`` boxes, the hammer
and round nut are robosuite's procedural primitives, and the drill and clamp are
the YCB meshes as MuJoCo has them. That is the point of this variant -- the
Isaac scene ``assets/scenes/vab/tool_sort_four.usda`` is built the other way,
from native RoboLab payloads.

How each MuJoCo geom becomes USD:

  * every geom is baked to a ``UsdGeom.Mesh`` (RoboLab's predicate reader,
    ``_read_local_mesh_points``, skips non-Mesh prims -- the same reason
    ``robosuite/round_nut/round_nut.usda`` is meshes not cubes). Boxes become 12
    triangles, cylinders are tessellated, mesh geoms are copied vertex-for-vertex.
  * only the *visual* geoms (MuJoCo group 1) are emitted, so the shape matches
    what the render shows; a ``convexHull`` MeshCollisionAPI is added so the
    scene is still physically usable -- and convex hull is exactly what MuJoCo
    itself uses for a mesh geom, so this loses nothing the MuJoCo scene had.
  * the eight tools become rigid bodies (``PhysicsRigidBodyAPI`` + baked
    ``physics:mass``) posed at their settled positions from a seeded reset, so
    the USD reproduces the actual pile; bins, table and labels are static.
  * appearance: mesh geoms with UVs (drill, clamp) reference their real texture;
    every other geom gets a flat ``displayColor`` equal to the mean colour of
    its MuJoCo material's texture, the same approximation the hand-authored Isaac
    scene already uses for its wood.

Run with the repo's MuJoCo venv (needs robosuite + mujoco + Pillow):

    MUJOCO_GL=egl .venv-mujoco/bin/python \
        assets/objects/_utils/mujoco_import/mujoco_to_usd.py \
        --out assets/scenes/vab/tool_sort_four_mujoco.usda --seed 0
"""
import argparse
import os
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", "..", ".."))

# Bodies whose geoms are the robot cell, not the tool-sort props.
_ROBOT_TOKENS = ("robot", "gripper", "mount", "panda", "hand", "finger", "base")
# Static (non-rigid-body) prop bodies. Everything else that survives the robot
# filter is a movable tool.
_STATIC_BODIES = {"world", "bin1", "bin2"}
# World geoms that are arena backdrop rather than the tabletop setup.
_SKIP_GEOMS = ("floor", "wall_")


def build_env(seed, settle_steps=800):
    import mujoco  # noqa: F401  (imported for side effect of GL backend)
    from robosuite.controllers import load_controller_config

    import sys

    sys.path.insert(0, os.path.join(_REPO, "mujoco"))
    from tool_sort_env import ToolSortPickPlace

    np.random.seed(seed)
    env = ToolSortPickPlace(
        robots="Panda",
        controller_configs=load_controller_config(default_controller="OSC_POSE"),
        settle_steps=settle_steps,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
    )
    env.reset()
    return env


# --------------------------------------------------------------------- colours
def material_table(env):
    """Parse the merged XML once: material name -> (texture file or None, flat RGB).

    RGB is the mean colour of the texture image, or the material's rgba tint, or
    grey -- the flat stand-in used for every non-mesh geom.
    """
    root = ET.fromstring(env.sim.model.get_xml())
    tex_file = {t.get("name"): t.get("file") for t in root.iter("texture")}
    table, cache = {}, {}
    for mat in root.iter("material"):
        name = mat.get("name")
        if name is None:
            continue
        f = tex_file.get(mat.get("texture"))
        if f and os.path.exists(f):
            if f not in cache:
                cache[f] = tuple(
                    np.asarray(Image.open(f).convert("RGB")).reshape(-1, 3).mean(0) / 255.0
                )
            table[name] = (f, cache[f])
        elif mat.get("rgba"):
            table[name] = (None, tuple(float(x) for x in mat.get("rgba").split()[:3]))
        else:
            table[name] = (None, (0.5, 0.5, 0.5))
    return table


# ---------------------------------------------------------------- geom baking
def box_mesh(half):
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    pts = s * half
    # 12 triangles, outward winding
    quads = [
        (0, 1, 3, 2), (4, 6, 7, 5), (0, 2, 6, 4),
        (1, 5, 7, 3), (0, 4, 5, 1), (2, 3, 7, 6),
    ]
    tris = []
    for a, b, c, d in quads:
        tris += [(a, b, c), (a, c, d)]
    return pts, np.array(tris)


def cylinder_mesh(radius, half_h, n=24):
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([np.cos(ang), np.sin(ang)], 1) * radius
    top = np.hstack([ring, np.full((n, 1), half_h)])
    bot = np.hstack([ring, np.full((n, 1), -half_h)])
    pts = np.vstack([top, bot, [0, 0, half_h], [0, 0, -half_h]])
    ct, cb = 2 * n, 2 * n + 1
    tris = []
    for i in range(n):
        j = (i + 1) % n
        tris += [(i, j, ct)]                       # top cap
        tris += [(n + j, n + i, cb)]               # bottom cap
        tris += [(i, n + i, n + j), (i, n + j, j)]  # side
    return pts, np.array(tris)


def mujoco_mesh(model, meshid):
    import mujoco  # noqa: F401

    va, vn = model.mesh_vertadr[meshid], model.mesh_vertnum[meshid]
    fa, fn = model.mesh_faceadr[meshid], model.mesh_facenum[meshid]
    verts = np.array(model.mesh_vert[va : va + vn], float)
    faces = np.array(model.mesh_face[fa : fa + fn], int)
    uvs = None
    if model.mesh_texcoordadr[meshid] >= 0:
        ta = model.mesh_texcoordadr[meshid]
        tc = np.array(model.mesh_texcoord[ta:], float)
        # face-vertex texcoord indices run parallel to mesh_face
        ftc = np.array(model.mesh_facetexcoord[fa : fa + fn], int)
        # gather per corner -> faceVarying, matching faces order
        n_tc = tc.shape[0] if tc.ndim == 2 else len(tc) // 2
        tc = tc.reshape(n_tc, 2)
        uvs = tc[ftc.reshape(-1)]
    return verts, faces, uvs


def geom_mesh(model, g):
    """Return (points, tris, uvs) for one geom in that geom's own local frame."""
    import mujoco

    gtype = int(model.geom_type[g])
    size = model.geom_size[g]
    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        pts, tris = box_mesh(size[:3])
        return pts, tris, None
    if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        pts, tris = cylinder_mesh(size[0], size[1])
        return pts, tris, None
    if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
        return mujoco_mesh(model, int(model.geom_dataid[g]))
    raise ValueError(f"unhandled geom type {gtype} for geom {g}")


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


# ------------------------------------------------------------- scene assembly
def body_name(model, b):
    import mujoco

    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""


def is_robot(name):
    return any(tok in name.lower() for tok in _ROBOT_TOKENS)


def collect(env):
    """Group visual geoms by body. Returns (movable, static) dicts of
    body_name -> list of baked parts, plus each movable body's world pose+mass."""
    import mujoco

    model, data = env.sim.model._model, env.sim.data._data
    mats = material_table(env)

    movable, static, pose, mass = {}, {}, {}, {}
    for g in range(model.ngeom):
        if model.geom_group[g] != 1:  # visual geoms only
            continue
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if any(gname.startswith(s) for s in _SKIP_GEOMS):
            continue
        b = model.geom_bodyid[g]
        bn = body_name(model, b)
        if is_robot(bn):
            continue

        pts, tris, uvs = geom_mesh(model, g)
        matid = int(model.geom_matid[g])
        matname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, matid) if matid >= 0 else None
        tex_file, color = mats.get(matname, (None, tuple(model.geom_rgba[g][:3])))
        # only mesh geoms with UVs carry a real texture; boxes/cylinders use flat colour
        tex = tex_file if (uvs is not None and tex_file) else None

        # geom pose relative to its body
        R = quat_to_mat(model.geom_quat[g])
        pts_body = model.geom_pos[g] + pts @ R.T

        part = {"name": gname, "points": pts_body, "tris": tris,
                "uvs": uvs, "color": color, "texture": tex}

        if bn in _STATIC_BODIES:
            # bake fully into world so static props need no transform
            Rb = quat_to_mat(data.xquat[b])
            part["points"] = data.xpos[b] + pts_body @ Rb.T
            static.setdefault(bn, []).append(part)
        else:
            movable.setdefault(bn, []).append(part)
            pose[bn] = (np.array(data.xpos[b]), np.array(data.xquat[b]))
            mass[bn] = float(model.body_mass[b])
    return movable, static, pose, mass


# ------------------------------------------------------------------ USD text
def _fmt_pts(pts):
    return ", ".join(f"({p[0]:.6f}, {p[1]:.6f}, {p[2]:.6f})" for p in pts)


def _fmt_uv(uvs):
    return ", ".join(f"({u[0]:.6f}, {u[1]:.6f})" for u in uvs)


def mesh_prim(part, indent, rel_tex=None, collision=True):
    pts, tris = part["points"], part["tris"]
    counts = ", ".join(["3"] * len(tris))
    idx = ", ".join(str(i) for i in tris.reshape(-1))
    ext = [pts.min(0), pts.max(0)]
    pad = " " * indent
    schemas = ['"PhysicsCollisionAPI"', '"PhysicsMeshCollisionAPI"'] if collision else []
    if part["texture"] and rel_tex:
        schemas.append('"MaterialBindingAPI"')
    api = f"\n{pad}    prepend apiSchemas = [{', '.join(schemas)}]" if schemas else ""
    name = part["prim"]
    lines = [f'{pad}def Mesh "{name}" ({api}\n{pad})', f"{pad}{{"]
    lines.append(f"{pad}    float3[] extent = [({ext[0][0]:.6f}, {ext[0][1]:.6f}, {ext[0][2]:.6f}), "
                 f"({ext[1][0]:.6f}, {ext[1][1]:.6f}, {ext[1][2]:.6f})]")
    lines.append(f"{pad}    int[] faceVertexCounts = [{counts}]")
    lines.append(f"{pad}    int[] faceVertexIndices = [{idx}]")
    lines.append(f"{pad}    point3f[] points = [{_fmt_pts(pts)}]")
    if collision:
        lines.append(f'{pad}    uniform token physics:approximation = "convexHull"')
    c = part["color"]
    lines.append(f"{pad}    color3f[] primvars:displayColor = [({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f})]")
    if part["texture"] and rel_tex and part["uvs"] is not None:
        lines.append(f"{pad}    texCoord2f[] primvars:st = [{_fmt_uv(part['uvs'])}] (")
        lines.append(f'{pad}        interpolation = "faceVarying"')
        lines.append(f"{pad}    )")
        lines.append(f"{pad}    rel material:binding = </world/Looks/{name}_mat>")
    lines.append(f'{pad}    uniform token subdivisionScheme = "none"')
    lines.append(f"{pad}}}")
    return "\n".join(lines)


def tex_material(name, rel_tex):
    return f'''    def Material "{name}_mat"
    {{
        token outputs:surface.connect = </world/Looks/{name}_mat/Shader.outputs:surface>
        def Shader "Shader"
        {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </world/Looks/{name}_mat/Tex.outputs:rgb>
            float inputs:roughness = 0.6
            float inputs:metallic = 0
            token outputs:surface
        }}
        def Shader "Tex"
        {{
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @{rel_tex}@
            float2 inputs:st.connect = </world/Looks/{name}_mat/uvReader.outputs:result>
            token inputs:wrapS = "repeat"
            token inputs:wrapT = "repeat"
            float3 outputs:rgb
        }}
        def Shader "uvReader"
        {{
            uniform token info:id = "UsdPrimvarReader_float2"
            token inputs:varname = "st"
            float2 outputs:result
        }}
    }}'''


def _dedupe_names(parts, parent):
    """Give every part a prim name unique within its parent. MuJoCo visual geoms
    can share a name (or have none, e.g. the bin boxes), which USD forbids among
    siblings."""
    bases = [(p["name"].replace("-", "_") or f"{parent}_geom") for p in parts]
    from collections import Counter

    total = Counter(bases)
    used = Counter()
    for part, base in zip(parts, bases):
        if total[base] > 1:
            part["prim"] = f"{base}_{used[base]}"
            used[base] += 1
        else:
            part["prim"] = base
    return parts


def write_scene(out_path, movable, static, pose, mass):
    scene_dir = os.path.dirname(os.path.abspath(out_path))
    body, looks = [], []
    seen_tex = {}

    # static props (fully baked into world)
    for bn in sorted(static):
        body.append(f'    def Xform "{bn}"\n    {{')
        for part in _dedupe_names(static[bn], bn):
            body.append(mesh_prim(part, 8, collision=(bn in ("bin1", "bin2"))))
        body.append("    }")

    # movable tools (rigid bodies at settled poses)
    for bn in sorted(movable):
        p, q = pose[bn]
        body.append(
            f'    def Xform "{bn}" (\n'
            f'        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]\n'
            f"    )\n    {{"
        )
        body.append(f"        float physics:mass = {mass[bn]:.6f}")
        body.append(f"        quatf xformOp:orient = ({q[0]:.6f}, {q[1]:.6f}, {q[2]:.6f}, {q[3]:.6f})")
        body.append(f"        double3 xformOp:translate = ({p[0]:.6f}, {p[1]:.6f}, {p[2]:.6f})")
        body.append('        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]')
        for part in _dedupe_names(movable[bn], bn):
            rel = None
            if part["texture"]:
                rel = os.path.relpath(part["texture"], scene_dir)
                nm = part["prim"]
                if nm not in seen_tex:
                    looks.append(tex_material(nm, rel))
                    seen_tex[nm] = True
            body.append(mesh_prim(part, 8, rel_tex=rel))
        body.append("    }")

    looks_block = ""
    if looks:
        looks_block = '    def Scope "Looks"\n    {\n' + "\n".join(looks) + "\n    }\n"

    header = f'''#usda 1.0
(
    defaultPrim = "world"
    metersPerUnit = 1
    kilogramsPerUnit = 1
    upAxis = "Z"
    doc = "Tool-sort setup converted directly from the compiled MuJoCo/robosuite scene (mujoco/tool_sort_env.py) by assets/objects/_utils/mujoco_import/mujoco_to_usd.py. Bins, table, tools and labels are all sourced from MuJoCo -- no native RoboLab payloads."
)

def Xform "world"
{{
{looks_block}{chr(10).join(body)}
}}
'''
    with open(out_path, "w") as f:
        f.write(header)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=os.path.join(_REPO, "assets/scenes/vab/tool_sort_four_mujoco.usda"))
    p.add_argument("--seed", type=int, default=0, help="seed for the settled pile")
    p.add_argument("--settle", type=int, default=800,
                   help="settle steps at reset; fewer is faster but leaves a looser pile")
    args = p.parse_args()

    env = build_env(args.seed, settle_steps=args.settle)
    movable, static, pose, mass = collect(env)
    write_scene(args.out, movable, static, pose, mass)
    n_parts = sum(len(v) for v in {**movable, **static}.values())
    print(f"wrote {args.out}")
    print(f"  {len(movable)} rigid bodies, {len(static)} static groups, {n_parts} meshes")
    env.close()


if __name__ == "__main__":
    main()
