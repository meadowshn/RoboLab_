#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Convert a compiled MuJoCo / robosuite tool-sort scene into a single RoboLab USD.

This is the inverse of ``assets/objects/_utils/mujoco_export/usd_to_mjcf.py``.
Where that tool takes RoboLab USD *into* MuJoCo one object at a time, this one
takes the whole compiled ``ToolSortPickPlace`` scene *out of* MuJoCo -- bins,
table, tools and labels -- and writes it as one self-contained ``.usda``.

Everything is sourced from the compiled ``mjModel``, so nothing here reuses a
native RoboLab asset directly: the bins are robosuite's ``BinsArena`` boxes; by
default the hammer and round nut are robosuite's procedural primitives and the
drill and clamp are the YCB meshes as MuJoCo has them. That is the point of
this variant -- the Isaac scene ``assets/scenes/vab/tool_sort_four.usda`` is
built the other way, from native RoboLab payloads.

Pass ``--usd`` to convert ``tool_sort_usd_env.ToolSortPickPlaceUSD`` instead,
where all four tools -- including hammer and round_nut -- are themselves mesh
geoms converted from RoboLab USD via ``usd_to_mjcf.py``. That makes this a full
USD -> MJCF -> USD round trip: the resulting scene's tool geometry is a
mesh-for-mesh copy of the original USD assets (baked to convex-hull collision),
just re-posed to wherever they settled in MuJoCo's physics.

How each MuJoCo geom becomes USD:

  * every geom is baked to a ``UsdGeom.Mesh`` (RoboLab's predicate reader,
    ``_read_local_mesh_points``, skips non-Mesh prims -- the same reason
    ``robosuite/round_nut/round_nut.usda`` is meshes not cubes). Boxes become 12
    triangles, cylinders are tessellated, mesh geoms are copied vertex-for-vertex.
  * only the *visual* geoms (MuJoCo group 1) are emitted, so the shape matches
    what the render shows; a ``convexHull`` MeshCollisionAPI is added so the
    scene is still physically usable -- and convex hull is exactly what MuJoCo
    itself uses for a mesh geom, so this loses nothing the MuJoCo scene had.
  * the arena's floor and walls are dropped by default (they are backdrop, not
    the tabletop setup) -- pass ``--backdrop`` to keep them, which is what puts
    the scene in an industrial room rather than in empty space. They come in
    already concrete- and steel-plate-textured, since ``industrial_finish`` is
    on by default in the source env. They join the "world" static group, which
    the renderer excludes from camera framing so the 6m floor does not blow out
    the shot; note that group carries no collision, so the floor is visual only.
  * the eight tools become rigid bodies (``PhysicsRigidBodyAPI`` + baked
    ``physics:mass``) posed at their settled positions from a seeded reset, so
    the USD reproduces the actual pile; bins, table and labels are static.
  * appearance: mesh geoms with UVs (drill, clamp) and box geoms (bins, the
    workbench, compartment labels) both reference their real MuJoCo texture --
    boxes get a proper per-face UV unwrap that reproduces MuJoCo's own
    ``texrepeat``/``texuniform`` tiling, so wood grain, the steel bench finish,
    and the baked label text all come through instead of a flat average
    colour. Cylinders (the thin bin/bench legs) are the one exception still
    left on flat ``displayColor`` -- a minor enough part of the scene that a
    cylindrical UV unwrap wasn't worth adding in this pass.

Run with the repo's MuJoCo venv (needs robosuite + mujoco + Pillow):

    MUJOCO_GL=egl .venv-mujoco/bin/python \
        assets/objects/_utils/mujoco_import/mujoco_to_usd.py --seed 0

    MUJOCO_GL=egl .venv-mujoco/bin/python \
        assets/objects/_utils/mujoco_import/mujoco_to_usd.py --usd --backdrop --seed 0

(The checked-in ``tool_sort_four_mujoco_usd.usda`` is that last command -- keep
the ``--backdrop`` when regenerating it or the industrial surround disappears.)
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
# World geoms that are arena backdrop rather than the tabletop setup. Dropped
# unless --backdrop is passed; see `collect`.
_SKIP_GEOMS = ("floor", "wall_")


def build_env(seed, settle_steps=800, usd=False):
    import mujoco  # noqa: F401  (imported for side effect of GL backend)
    from robosuite.controllers import load_controller_config

    import sys

    sys.path.insert(0, os.path.join(_REPO, "mujoco"))
    from tool_sort_env import ToolSortPickPlace
    from tool_sort_usd_env import ToolSortPickPlaceUSD

    np.random.seed(seed)
    env_cls = ToolSortPickPlaceUSD if usd else ToolSortPickPlace
    env = env_cls(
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
    """Parse the merged XML once: material name -> dict with the real texture
    file (if any), its mean RGB as a fallback/tint, and MuJoCo's own tiling
    attributes (`texrepeat`, `texuniform`) so box UVs can reproduce the same
    tiling instead of guessing.

    `texuniform="true"` (robosuite's wood/steel/floor materials) means
    texrepeat is repeats-per-metre, so tiling stays a fixed physical size
    regardless of the geom's own dimensions. `texuniform="false"` (the default;
    robosuite's compartment labels set this explicitly) means texrepeat is the
    total repeat count across the face regardless of size -- e.g. a label's
    texrepeat="1 1" paints exactly one copy of the image on the plate.
    """
    root = ET.fromstring(env.sim.model.get_xml())
    tex_file = {t.get("name"): t.get("file") for t in root.iter("texture")}
    table, cache = {}, {}
    for mat in root.iter("material"):
        name = mat.get("name")
        if name is None:
            continue
        texrepeat = tuple(float(x) for x in (mat.get("texrepeat") or "1 1").split()[:2])
        texuniform = (mat.get("texuniform") or "false").lower() == "true"
        rgba = tuple(float(x) for x in mat.get("rgba").split()[:3]) if mat.get("rgba") else None
        f = tex_file.get(mat.get("texture"))
        if f and os.path.exists(f):
            if f not in cache:
                cache[f] = tuple(
                    np.asarray(Image.open(f).convert("RGB")).reshape(-1, 3).mean(0) / 255.0
                )
            # In MuJoCo an rgba on a *textured* material multiplies the texture
            # rather than replacing it -- that is how the arena darkens brushed
            # steel to gunmetal for the bench. Carry it through as a tint so the
            # USD keeps it (see `tex_material`), and fold it into the flat
            # fallback colour for geoms that end up untextured (cylinders).
            tint = rgba if (rgba and not all(abs(v - 1.0) < 1e-6 for v in rgba)) else None
            color = tuple(c * t for c, t in zip(cache[f], tint)) if tint else cache[f]
            table[name] = {"tex": f, "color": color, "tint": tint,
                           "texrepeat": texrepeat, "texuniform": texuniform}
        elif rgba:
            table[name] = {"tex": None, "color": rgba, "tint": None,
                           "texrepeat": texrepeat, "texuniform": texuniform}
        else:
            table[name] = {"tex": None, "color": (0.5, 0.5, 0.5), "tint": None,
                           "texrepeat": texrepeat, "texuniform": texuniform}
    return table


# ---------------------------------------------------------------- geom baking
def box_mesh(half, texrepeat=(1.0, 1.0), texuniform=False):
    """6-faces-2-tris-each box (points stay welded, 8 corners), plus a
    faceVarying UV per triangle-corner (36 entries, one per (tri, corner) in
    the same order the triangles are emitted) so real textures -- wood,
    steel, compartment-label images -- can be applied instead of a flat
    average colour. faceVarying means the UV array's length only has to match
    the face-corner count, not the point count, so the two can stay welded
    and unwelded respectively (mirrors how ``mujoco_mesh`` already returns
    its own faceVarying texcoords).

    Each entry in `quads` is (corner indices..., which two of x/y/z that face
    spans) -- the span gives the face's physical width/height for the
    `texuniform=True` (repeats-per-metre) case; `texuniform=False` (e.g. label
    plates, texrepeat="1 1") just paints texrepeat copies regardless of size.
    """
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    pts = s * half
    # 12 triangles, outward winding; last element of each tuple is the
    # (width_axis, height_axis) the face spans, per the corner numbering above.
    quads = [
        (0, 1, 3, 2, (1, 2)),  # -X
        (4, 6, 7, 5, (1, 2)),  # +X
        (0, 2, 6, 4, (0, 1)),  # -Z (bottom)
        (1, 5, 7, 3, (0, 1)),  # +Z (top)
        (0, 4, 5, 1, (0, 2)),  # -Y
        (2, 3, 7, 6, (0, 2)),  # +Y
    ]
    corner_uv = {0: (0, 0), 1: (1, 0), 2: (1, 1), 3: (0, 1)}  # a,b,c,d within a face
    tris, uvs = [], []
    for a, b, c, d, (ax_w, ax_h) in quads:
        rep = (texrepeat[0] * 2 * half[ax_w], texrepeat[1] * 2 * half[ax_h]) if texuniform else texrepeat
        for tri_local in ((0, 1, 2), (0, 2, 3)):  # (a,b,c), (a,c,d)
            tris.append(tuple((a, b, c, d)[i] for i in tri_local))
            uvs += [tuple(corner_uv[i][k] * rep[k] for k in (0, 1)) for i in tri_local]
    return pts, np.array(tris), np.array(uvs)


def plane_mesh(half_x, half_y, texrepeat=(1.0, 1.0), texuniform=False):
    """Single quad in the geom's local xy plane, normal +Z, with UVs on the same
    convention as ``box_mesh``.

    MuJoCo's plane ``size`` is (half_x, half_y, grid_spacing) -- the third
    component is a rendering grid hint, *not* an extent, so it is ignored here.
    A plane with half_x or half_y of 0 is infinite in that axis; the arena's
    floor is a finite 3x3 half-extent, and an infinite ground plane has no
    meaningful mesh to bake, so those are rejected rather than silently
    emitted at some arbitrary size.
    """
    if half_x <= 0 or half_y <= 0:
        raise ValueError("infinite plane geom (zero half-extent) cannot be baked to a mesh")
    pts = np.array([
        [-half_x, -half_y, 0.0], [half_x, -half_y, 0.0],
        [half_x, half_y, 0.0], [-half_x, half_y, 0.0],
    ])
    rep = (texrepeat[0] * 2 * half_x, texrepeat[1] * 2 * half_y) if texuniform else texrepeat
    corner_uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * rep
    tris = np.array([(0, 1, 2), (0, 2, 3)])
    uvs = np.array([corner_uv[i] for tri in tris for i in tri])
    return pts, tris, uvs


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


def geom_mesh(model, g, mat=None):
    """Return (points, tris, uvs) for one geom in that geom's own local frame.

    `mat` (a `material_table()` entry) only affects box UVs -- cylinders (the
    thin bin/bench legs) still get no UVs and fall back to a flat colour;
    they're a minor enough part of the scene that it wasn't worth the extra
    cylindrical-unwrap code for this pass.
    """
    import mujoco

    gtype = int(model.geom_type[g])
    size = model.geom_size[g]
    texrepeat = mat["texrepeat"] if mat else (1.0, 1.0)
    texuniform = mat["texuniform"] if mat else False
    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        return box_mesh(size[:3], texrepeat=texrepeat, texuniform=texuniform)
    if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
        return plane_mesh(size[0], size[1], texrepeat=texrepeat, texuniform=texuniform)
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


def collect(env, backdrop=False):
    """Group visual geoms by body. Returns (movable, static) dicts of
    body_name -> list of baked parts, plus each movable body's world pose+mass.

    `backdrop=True` keeps the arena's floor and walls (`_SKIP_GEOMS`) instead of
    dropping them, which is what gives the scene its industrial surround --
    `ToolSortPickPlace(industrial_finish=True)`, the default, retextures those
    same geoms to concrete and steel plate. They land in the "world" static
    group alongside the workbench.
    """
    import mujoco

    model, data = env.sim.model._model, env.sim.data._data
    mats = material_table(env)

    movable, static, pose, mass = {}, {}, {}, {}
    for g in range(model.ngeom):
        if model.geom_group[g] != 1:  # visual geoms only
            continue
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if not backdrop and any(gname.startswith(s) for s in _SKIP_GEOMS):
            continue
        b = model.geom_bodyid[g]
        bn = body_name(model, b)
        if is_robot(bn):
            continue

        matid = int(model.geom_matid[g])
        matname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, matid) if matid >= 0 else None
        mat = mats.get(matname)
        color = mat["color"] if mat else tuple(model.geom_rgba[g][:3])

        pts, tris, uvs = geom_mesh(model, g, mat=mat)
        # geoms without UVs (currently: cylinders) fall back to a flat colour
        tex = mat["tex"] if (mat and mat["tex"] and uvs is not None) else None

        # geom pose relative to its body
        R = quat_to_mat(model.geom_quat[g])
        pts_body = model.geom_pos[g] + pts @ R.T

        part = {"name": gname, "points": pts_body, "tris": tris,
                "uvs": uvs, "color": color, "texture": tex,
                "tint": mat["tint"] if mat else None}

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


def tex_material(name, rel_tex, tint=None):
    # UsdUVTexture's `scale` multiplies the sampled value, which is exactly
    # MuJoCo's rgba-on-a-textured-material semantics.
    scale = ""
    if tint:
        scale = f"\n            float4 inputs:scale = ({tint[0]:.4f}, {tint[1]:.4f}, {tint[2]:.4f}, 1)"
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
            asset inputs:file = @{rel_tex}@{scale}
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


def _emit_parts(parts, bn, scene_dir, looks, seen_tex, collision):
    """Render one body's parts to USD text, wiring up a shared `Material` prim
    (added to `looks`, deduped via `seen_tex`) for every textured part."""
    lines = []
    for part in _dedupe_names(parts, bn):
        rel = None
        if part["texture"]:
            rel = os.path.relpath(part["texture"], scene_dir)
            nm = part["prim"]
            if nm not in seen_tex:
                looks.append(tex_material(nm, rel, tint=part.get("tint")))
                seen_tex[nm] = True
        lines.append(mesh_prim(part, 8, rel_tex=rel, collision=collision))
    return lines


def write_scene(out_path, movable, static, pose, mass, usd=False, backdrop=False):
    scene_dir = os.path.dirname(os.path.abspath(out_path))
    body, looks = [], []
    seen_tex = {}

    # static props (fully baked into world)
    for bn in sorted(static):
        body.append(f'    def Xform "{bn}"\n    {{')
        body += _emit_parts(static[bn], bn, scene_dir, looks, seen_tex, collision=(bn in ("bin1", "bin2")))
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
        body += _emit_parts(movable[bn], bn, scene_dir, looks, seen_tex, collision=True)
        body.append("    }")

    looks_block = ""
    if looks:
        looks_block = '    def Scope "Looks"\n    {\n' + "\n".join(looks) + "\n    }\n"

    src_env = "tool_sort_usd_env.ToolSortPickPlaceUSD" if usd else "tool_sort_env.ToolSortPickPlace"
    doc = (
        f'Tool-sort setup converted directly from the compiled MuJoCo/robosuite scene ({src_env}) '
        'by assets/objects/_utils/mujoco_import/mujoco_to_usd.py. Bins, table, tools and labels are '
        'all sourced from MuJoCo -- no native RoboLab payloads referenced directly.'
    )
    if usd:
        doc += (
            ' All four tools were themselves converted from RoboLab USD into MJCF via usd_to_mjcf.py, '
            'so their geometry here is a mesh-for-mesh USD round trip, re-posed to the settled pile.'
        )
    if backdrop:
        doc += (
            ' Generated with --backdrop, so the arena floor and walls are included as an industrial '
            'surround (concrete + steel plate); regenerating without that flag drops them.'
        )
    header = f'''#usda 1.0
(
    defaultPrim = "world"
    metersPerUnit = 1
    kilogramsPerUnit = 1
    upAxis = "Z"
    doc = "{doc}"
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
    p.add_argument("--out", default=None,
                   help="output .usda path (default: tool_sort_four_mujoco[_usd].usda under assets/scenes/vab)")
    p.add_argument("--seed", type=int, default=0, help="seed for the settled pile")
    p.add_argument("--settle", type=int, default=800,
                   help="settle steps at reset; fewer is faster but leaves a looser pile")
    p.add_argument("--usd", action="store_true",
                   help="convert the all-USD tool variant (tool_sort_usd_env.ToolSortPickPlaceUSD) instead of "
                        "the default mix of procedural + YCB-mesh tools")
    p.add_argument("--backdrop", action="store_true",
                   help="also convert the arena's floor and walls (concrete + steel plate under the default "
                        "industrial_finish), giving the scene an industrial surround instead of empty space")
    args = p.parse_args()

    out = args.out or os.path.join(
        _REPO, f"assets/scenes/vab/tool_sort_four_mujoco{'_usd' if args.usd else ''}.usda"
    )

    env = build_env(args.seed, settle_steps=args.settle, usd=args.usd)
    movable, static, pose, mass = collect(env, backdrop=args.backdrop)
    write_scene(out, movable, static, pose, mass, usd=args.usd, backdrop=args.backdrop)
    n_parts = sum(len(v) for v in {**movable, **static}.values())
    print(f"wrote {out}")
    print(f"  {len(movable)} rigid bodies, {len(static)} static groups, {n_parts} meshes")
    env.close()


if __name__ == "__main__":
    main()
