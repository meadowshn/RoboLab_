#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export world-frame triangle meshes for the four tools in the all-USD tool-sort
scene (``tool_sort_usd_env.ToolSortPickPlaceUSD``), sampled after the pile has
settled.

The mesh counterpart of ``export_tool_point_clouds.py``: same geometry source and
same world transform, but the compiled face topology is carried through instead
of being discarded, so each tool comes out as a watertight-as-authored triangle
soup rather than a bag of points.

    world = geom_xmat[g] @ mesh_vert[i] + geom_xpos[g]

Faces come from ``mesh_face[faceadr : faceadr + facenum]``, which indexes into
that mesh's own vertex block; when a tool spans several geoms (round_nut is nine
mesh segments) each geom's faces are shifted by the number of vertices already
emitted, so the concatenation stays consistent.

One instance per tool type is exported (``<tool>_0``), not all `n_per_tool`
copies -- they're geometrically identical, just posed differently in the pile.

Usage (no GL/offscreen renderer needed -- this reads sim state, not pixels):

    .venv-mujoco/bin/python mujoco/export_tool_meshes.py --seed 0 --out-dir /tmp/tool_meshes
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from robosuite.controllers import load_controller_config  # noqa: E402

from tool_sort_usd_env import ToolSortPickPlaceUSD  # noqa: E402

# tool -> RGB, just for the combined/visualization file
TOOL_COLOR = {
    "hammer": (230, 60, 60),
    "drill": (60, 140, 230),
    "round_nut": (90, 200, 90),
    "clamp": (230, 180, 40),
}


def body_mesh(model, data, body_id):
    """World-frame (vertices, triangles) of every mesh geom on `body_id`, merged.

    Each tool in this scene carries every mesh twice -- once as a group-0
    collision geom and once as a group-1 visual geom sharing the same
    ``geom_dataid`` and pose. Emitting both would stack two coincident copies of
    every surface, so geoms are de-duplicated by (mesh, world pose); a visual
    mesh that genuinely differs from its collision proxy still survives.
    """
    verts, faces, offset, seen = [], [], 0, set()
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != body_id:
            continue
        dataid = model.geom_dataid[g]
        if dataid < 0:
            continue  # not a mesh geom
        key = (int(dataid), data.geom_xpos[g].round(9).tobytes(), data.geom_xmat[g].round(9).tobytes())
        if key in seen:
            continue
        seen.add(key)
        adr, num = model.mesh_vertadr[dataid], model.mesh_vertnum[dataid]
        local = model.mesh_vert[adr : adr + num]
        xmat = data.geom_xmat[g].reshape(3, 3)
        verts.append(local @ xmat.T + data.geom_xpos[g])

        fadr, fnum = model.mesh_faceadr[dataid], model.mesh_facenum[dataid]
        faces.append(model.mesh_face[fadr : fadr + fnum] + offset)
        offset += num

    if not verts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
    return np.concatenate(verts, axis=0), np.concatenate(faces, axis=0)


def write_ply(path, points, faces, colors=None):
    nv, nf = len(points), len(faces)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {nv}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if colors is not None:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {nf}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for i in range(nv):
            x, y, z = points[i]
            if colors is not None:
                r, g, b = colors[i]
                f.write(f"{x} {y} {z} {int(r)} {int(g)} {int(b)}\n")
            else:
                f.write(f"{x} {y} {z}\n")
        for a, b, c in faces:
            f.write(f"3 {int(a)} {int(b)} {int(c)}\n")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", default="/tmp/tool_meshes")
    p.add_argument("--seed", type=int, default=0, help="Seed the pile; matches render_tool_sort.py's default.")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    np.random.seed(args.seed)
    env = ToolSortPickPlaceUSD(
        robots="Panda",
        controller_configs=load_controller_config(default_controller="OSC_POSE"),
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
    )
    env.reset()
    model, data = env.sim.model._model, env.sim.data._data

    combined_verts, combined_faces, combined_cols, offset = [], [], [], 0
    for tool in ("hammer", "drill", "round_nut", "clamp"):
        body_id = env.obj_body_id[f"{tool}_0"]
        verts, faces = body_mesh(model, data, body_id)
        out_path = os.path.join(args.out_dir, f"{tool}.ply")
        write_ply(out_path, verts, faces)
        print(f"{tool:10s} {len(verts):6d} verts {len(faces):6d} tris -> {out_path}")

        combined_verts.append(verts)
        combined_faces.append(faces + offset)
        combined_cols.append(np.tile(TOOL_COLOR[tool], (len(verts), 1)))
        offset += len(verts)

    combined_path = os.path.join(args.out_dir, "tool_sort_four_combined.ply")
    write_ply(
        combined_path,
        np.concatenate(combined_verts),
        np.concatenate(combined_faces),
        np.concatenate(combined_cols),
    )
    print(
        f"{'combined':10s} {offset:6d} verts "
        f"{sum(len(f) for f in combined_faces):6d} tris -> {combined_path}"
    )

    env.close()


if __name__ == "__main__":
    main()
