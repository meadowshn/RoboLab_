#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export world-frame point clouds for the four tools in the all-USD tool-sort
scene (``tool_sort_usd_env.ToolSortPickPlaceUSD``), sampled after the pile has
settled.

Every tool in that variant is one or more MuJoCo mesh geoms (round_nut is nine
mesh segments, not a primitive box), so the point cloud for each tool is just
its compiled mesh vertices -- summed over every geom on its root body --
transformed from geom-local to world frame:

    world = geom_xmat[g] @ mesh_vert[i] + geom_xpos[g]

which is exact (no resampling/decimation), since MuJoCo already recenters mesh
vertices into the geom frame at compile time and reports that frame's world
pose in ``data.geom_xmat``/``geom_xpos``.

One instance per tool type is exported (``<tool>_0``), not all `n_per_tool`
copies -- they're geometrically identical, just posed differently in the pile.

Usage (no GL/offscreen renderer needed -- this reads sim state, not pixels):

    .venv-mujoco/bin/python mujoco/export_tool_point_clouds.py --seed 0 --out-dir /tmp/point_clouds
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


def body_points(model, data, body_id):
    """World-frame vertices of every mesh geom on `body_id`, concatenated."""
    pts = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != body_id:
            continue
        dataid = model.geom_dataid[g]
        if dataid < 0:
            continue  # not a mesh geom
        adr, num = model.mesh_vertadr[dataid], model.mesh_vertnum[dataid]
        local = model.mesh_vert[adr : adr + num]
        xmat = data.geom_xmat[g].reshape(3, 3)
        pts.append(local @ xmat.T + data.geom_xpos[g])
    return np.concatenate(pts, axis=0) if pts else np.zeros((0, 3))


def write_ply(path, points, colors=None):
    n = len(points)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if colors is not None:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for i in range(n):
            x, y, z = points[i]
            if colors is not None:
                r, g, b = colors[i]
                f.write(f"{x} {y} {z} {int(r)} {int(g)} {int(b)}\n")
            else:
                f.write(f"{x} {y} {z}\n")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", default="/tmp/tool_point_clouds")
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

    combined_pts, combined_cols = [], []
    for tool in ("hammer", "drill", "round_nut", "clamp"):
        body_id = env.obj_body_id[f"{tool}_0"]
        pts = body_points(model, data, body_id)
        out_path = os.path.join(args.out_dir, f"{tool}.ply")
        write_ply(out_path, pts)
        print(f"{tool:10s} {len(pts):6d} pts -> {out_path}")

        combined_pts.append(pts)
        combined_cols.append(np.tile(TOOL_COLOR[tool], (len(pts), 1)))

    combined_path = os.path.join(args.out_dir, "tool_sort_four_combined.ply")
    write_ply(combined_path, np.concatenate(combined_pts), np.concatenate(combined_cols))
    print(f"{'combined':10s} {sum(len(p) for p in combined_pts):6d} pts -> {combined_path}")

    env.close()


if __name__ == "__main__":
    main()
