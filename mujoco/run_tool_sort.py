# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scripted OBB-grasp tool sorting in MuJoCo / robosuite.

Picks tools out of a cluttered bin1 and drops each into the compartment of bin2
whose label names its *type* -- with ``--n_per_tool 2`` (the default) every
hammer goes to the hammer compartment, and so on. Reuses the OBB grasp and OSC
waypoint machinery from ``run_hammer_pick_place`` -- ``grasp_from_obb`` is still
the single seam to swap for a real grasp model.

Tools are taken **top of pile first**: they start stacked on one another, so the
order is recomputed from live z each round rather than fixed up front. This is
the only concession the script makes to clutter -- the descent itself is still
blind to neighbours, so a buried tool can foul the gripper.

Run with the repo's MuJoCo venv:

    MUJOCO_GL=egl .venv-mujoco/bin/python mujoco/run_tool_sort.py --probe
    MUJOCO_GL=egl .venv-mujoco/bin/python mujoco/run_tool_sort.py --hold 80
    MUJOCO_GL=egl .venv-mujoco/bin/python mujoco/run_tool_sort.py --video /tmp/sort.gif
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from robosuite.controllers import load_controller_config  # noqa: E402

from run_hammer_pick_place import (  # noqa: E402
    _grab_frame,
    go_to,
    grasp_from_obb,
    top_down_grasp_quat,
)
from tool_sort_env import ToolSortPickPlace  # noqa: E402
from tool_sort_usd_env import ToolSortPickPlaceUSD  # noqa: E402


def pick_order(env, remaining):
    """Tools ordered top of pile first, by live body z."""
    return sorted(remaining, key=lambda t: -env.sim.data.body_xpos[env.obj_body_id[t]][2])


def sort_one(env, obs, tool, q_home, args, pos_scale, rot_scale, frames):
    """Run the full pick-and-place cycle for one tool. Returns the latest obs."""
    bid = env.obj_body_id[tool]
    grasp_pos, handle_yaw, half = grasp_from_obb(env, handle_frac=args.handle_frac, body_id=bid)
    grasp_quat = top_down_grasp_quat(q_home, handle_yaw, np.radians(args.yaw_offset_deg))

    idx = env.compartment_of(tool)
    cx, cy = env._compartment_center(idx)
    print(f"\n=== {tool}  -> compartment {idx}  ({cx:+.3f}, {cy:+.3f})")
    print(f"    OBB half-extents: {np.round(half, 3)}  handle yaw: {np.degrees(handle_yaw):+.1f} deg")
    print(f"    grasp pos: {np.round(grasp_pos, 3)}")

    OPEN, CLOSE = -args.grip_sign, args.grip_sign
    up = np.array([0, 0, 0.14])
    lift = np.array([0, 0, 0.20])
    over = np.array([cx, cy, env.bin2_pos[2] + 0.30])
    drop = np.array([cx, cy, env.bin2_pos[2] + 0.14])

    h = args.hold
    waypoints = [
        ("approach", grasp_pos + up, grasp_quat, OPEN, h),
        ("descend", grasp_pos, grasp_quat, OPEN, h),
        ("close", grasp_pos, grasp_quat, CLOSE, h),
        ("lift", grasp_pos + lift, grasp_quat, CLOSE, h),
        ("over_cell", over, q_home, CLOSE, h),
        ("descend2", drop, q_home, CLOSE, h),
        ("release", drop, q_home, OPEN, h),
        ("retract", over, q_home, OPEN, h),
    ]
    for label, tp, tq, grip, steps in waypoints:
        obs = go_to(env, obs, tp, tq, grip, steps, pos_scale, rot_scale, args.render,
                    frames=frames, cam=args.camera)
        p = env.sim.data.body_xpos[bid]
        print(f"    --- {label:9s} eef={np.round(obs['robot0_eef_pos'], 3)} "
              f"{tool}={np.round(p, 3)} sorted={env._tool_sorted(tool)}")
    return obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="report the pile and grasps, then exit")
    ap.add_argument("--handle_frac", type=float, default=0.5,
                    help="fraction of the long half-axis to offset the grasp toward the free end")
    ap.add_argument("--grip_sign", type=float, default=1.0, help="gripper close action sign (+1 or -1)")
    ap.add_argument("--yaw_offset_deg", type=float, default=0.0,
                    help="offset added to the OBB yaw for the gripper")
    ap.add_argument("--hold", type=int, default=60, help="control steps per waypoint")
    ap.add_argument("--n_per_tool", type=int, default=2,
                    help="copies of each of the 4 tool types to put in bin1")
    ap.add_argument("--clutter_spread", type=float, default=1.0,
                    help="fraction of bin1's usable footprint the tools drop over; "
                         "1.0 = as wide as the bin safely allows, lower = tighter pile")
    ap.add_argument("--only", type=str, default=None,
                    help="comma-separated subset of tool instances to sort, e.g. 'drill_0,clamp_1' "
                         "(default: all of them)")
    ap.add_argument("--render", action="store_true", help="on-screen viewer (needs a display)")
    ap.add_argument("--video", type=str, default=None, help="write a recording (.gif/.mp4)")
    ap.add_argument("--camera", type=str, default="frontview", help="camera for --video")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--usd", action="store_true",
                    help="all-USD tools (tool_sort_usd_env) instead of robosuite's "
                         "procedural hammer and round nut")
    args = ap.parse_args()

    np.random.seed(args.seed)
    cfg = load_controller_config(default_controller="OSC_POSE")
    pos_scale = float(np.array(cfg.get("output_max", [0.05]))[0]) or 0.05
    rot_scale = float(np.array(cfg.get("output_max", [0, 0, 0, 0.5]))[-1]) or 0.5

    env = (ToolSortPickPlaceUSD if args.usd else ToolSortPickPlace)(
        controller_configs=cfg,
        n_per_tool=args.n_per_tool,
        clutter_spread=args.clutter_spread,
        has_renderer=args.render,
        has_offscreen_renderer=args.video is not None,
        use_camera_obs=False,
        camera_names=args.camera,
        control_freq=20,
        horizon=20000,
    )
    obs = env.reset()
    q_home = obs["robot0_eef_quat"].copy()

    tools = args.only.split(",") if args.only else list(env.tool_names)
    for t in tools:
        if t not in env.tool_names:
            raise SystemExit(f"unknown tool {t!r}; choose from {env.tool_names}")

    print("pile at reset (top first):")
    for t in pick_order(env, tools):
        p = env.sim.data.body_xpos[env.obj_body_id[t]]
        print(f"  {t:12s} pos={np.round(p, 3)}  -> compartment {env.compartment_of(t)}")

    if args.probe:
        for t in pick_order(env, tools):
            gp, yaw, half = grasp_from_obb(env, handle_frac=args.handle_frac,
                                           body_id=env.obj_body_id[t])
            print(f"  {t:12s} grasp={np.round(gp, 3)} yaw={np.degrees(yaw):+7.1f} deg "
                  f"half={np.round(half, 3)}")
        env.close()
        print("PROBE OK")
        return

    frames = [] if args.video else None
    remaining = list(tools)
    while remaining:
        tool = pick_order(env, remaining)[0]
        obs = sort_one(env, obs, tool, q_home, args, pos_scale, rot_scale, frames)
        remaining.remove(tool)

    OPEN = -args.grip_sign
    for i in range(40):
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, OPEN]))
        if args.render:
            env.render()
        if frames is not None and i % 2 == 0:
            frames.append(_grab_frame(env, args.camera, 480, 640))

    print("\n=== final ===")
    for t in env.tool_names:
        p = env.sim.data.body_xpos[env.obj_body_id[t]]
        print(f"  {t:12s} pos={np.round(p, 3)}  compartment {env.compartment_of(t)}  "
              f"sorted={env._tool_sorted(t)}")
    print(f"reward (fraction sorted): {env.reward():.2f}   ALL SORTED: {env._check_success()}")

    if frames:
        import imageio
        path = args.video
        try:
            imageio.mimsave(path, frames, fps=20)
        except Exception as e:
            path = os.path.splitext(path)[0] + ".gif"
            imageio.mimsave(path, frames, fps=20)
            print(f"(mp4 writer unavailable: {e}; wrote gif instead)")
        print(f"saved {len(frames)} frames -> {path}")

    env.close()


if __name__ == "__main__":
    main()
