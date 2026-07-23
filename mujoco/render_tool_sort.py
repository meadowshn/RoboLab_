#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render the tool-sorting setup to a PNG, for docs and for eyeballing scene
changes without running a full episode.

The default is the birdseye shot used in the README: the whole workbench from
directly overhead, framed so both bins fill the frame and every compartment
label is legible. It is rendered portrait (the bench runs along world y) and
rotated 90 deg clockwise, which is a lossless transpose.

Two things this script exists to get right, both easy to miss:

  * `MjvOption.geomgroup[0] = 0`. The default option draws *every* geom group, so
    the robot's group-0 collision shells (green, per robosuite's
    `contact_geom_rgba`) paint over its visual meshes and the arm renders bright
    green and torn with z-fighting. robosuite's own viewer hides group 0; a bare
    `mujoco.Renderer` does not.
  * `vis.global_.offwidth/offheight` must be raised before constructing the
    Renderer, or anything past 640px wide fails outright.

Usage (see mujoco/README.md for the venv):

    MUJOCO_GL=egl .venv-mujoco/bin/python mujoco/render_tool_sort.py
    MUJOCO_GL=egl .venv-mujoco/bin/python mujoco/render_tool_sort.py --view wide --out /tmp/wide.png
"""
import argparse
import os
import sys

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from robosuite.controllers import load_controller_config  # noqa: E402

from tool_sort_env import ToolSortPickPlace  # noqa: E402
from tool_sort_usd_env import ToolSortPickPlaceUSD  # noqa: E402

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(_REPO, "tool_sort_setup.png")
USD_DEFAULT_OUT = os.path.join(_REPO, "tool_sort_setup_usd.png")

# name -> (lookat, distance, azimuth, elevation, width, height, rotate_cw_90)
VIEWS = {
    # Rendered portrait then rotated: _LABEL_QUAT in tool_sort_env.py is set so
    # the label text is upright in *this* view.
    "birdseye": ([0.01, 0.015, 0.80], 1.46, 90, -90, 1100, 1400, True),
    "wide": ([0.10, 0.020, 0.75], 2.00, 140, -22, 1000, 1000, False),
    "bin2": ([0.10, 0.280, 0.82], 0.78, 90, -89, 960, 960, False),
    "pile": ([0.10, -0.250, 0.86], 0.62, 125, -40, 960, 960, False),
}


def render(view, out_path, seed=None, usd=False):
    lookat, distance, azimuth, elevation, width, height, rotate = VIEWS[view]

    # Seed before constructing: robosuite samples a placement inside __init__ as
    # well as in reset(), so seeding later would only half-fix the pile.
    if seed is not None:
        np.random.seed(seed)

    env = (ToolSortPickPlaceUSD if usd else ToolSortPickPlace)(
        robots="Panda",
        controller_configs=load_controller_config(default_controller="OSC_POSE"),
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
    )
    env.reset()

    model, data = env.sim.model._model, env.sim.data._data
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    renderer = mujoco.Renderer(model, height=height, width=width)

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation

    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 0  # hide collision geoms; see module docstring

    renderer.update_scene(data, cam, scene_option=opt)
    img = Image.fromarray(renderer.render())
    if rotate:
        img = img.transpose(Image.ROTATE_270)  # 90 deg clockwise, lossless
    img.save(out_path, optimize=True)
    env.close()
    return img.size


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--view", choices=sorted(VIEWS), default="birdseye")
    p.add_argument("--out", default=None, help=f"Output PNG (default: {DEFAULT_OUT} for birdseye)")
    p.add_argument("--seed", type=int, default=0, help="Seed the pile; omit for a random one.")
    p.add_argument("--usd", action="store_true",
                   help="render the all-USD tool variant (tool_sort_usd_env)")
    args = p.parse_args()

    default_birdseye = USD_DEFAULT_OUT if args.usd else DEFAULT_OUT
    out = args.out or (default_birdseye if args.view == "birdseye"
                       else f"/tmp/tool_sort_{args.view}.png")
    size = render(args.view, out, seed=args.seed, usd=args.usd)
    print(f"{args.view} -> {out}  {size[0]}x{size[1]}  {os.path.getsize(out) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
