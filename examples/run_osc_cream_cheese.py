
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# isort: skip_file
"""Drive the RoboLab Franka through GaP's Cartesian waypoints using the absolute
differential-IK controller (DroidIKActionCfg), physics-only / headless (no RTX).

Feeds GaP's computed grasp/align/drop poses (cream cheese task, seed 1) as
eef-frame world targets, lets RoboLab IK solve the joints, steps PhysX, and logs
the simulated joint states + cream cheese pose + success predicate.

Stage 0 (this commit): create env headless without cameras, read the initial
eef pose and frame conventions. Run with --probe to stop after that.
"""
import argparse
import cv2  # noqa: F401  must import before isaaclab
import os
import sys
import json
import math
import traceback
import numpy as np
import torch

os.environ.setdefault("WARP_DISABLE_CUDA", "1")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="CreamCheeseInBasketTask")
parser.add_argument("--probe", action="store_true", help="create+reset+report eef pose, then exit")
parser.add_argument("--out", type=str, default="output/osc_cream_cheese")
parser.add_argument("--hold_steps", type=int, default=60, help="steps per waypoint")
parser.add_argument("--z_grasp", type=float, default=0.175, help="flange z at grasp")
parser.add_argument("--z_drop", type=float, default=0.28, help="flange z at release over basket")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
# Physics-only: do NOT enable cameras (RTX renderer crashes under IOMMU on this host).
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import robolab.constants  # noqa
from robolab.core.environments.factory import get_envs  # noqa
from robolab.core.environments.runtime import create_env, end_episode  # noqa
from robolab.registrations.droid.auto_env_registrations_abs_ik import auto_register_droid_abs_ik_envs  # noqa
from robolab.robots.droid import EEF_OFFSET_ROT  # noqa

robolab.constants.VERBOSE = False
robolab.constants.RECORD_IMAGE_DATA = False


def main():
    auto_register_droid_abs_ik_envs(task=args_cli.task, cameras=[])
    task_envs = get_envs(task=args_cli.task)
    if not task_envs:
        print(f"No environments for task {args_cli.task!r}")
        simulation_app.close(); return
    env_name = task_envs[0]
    print(f"env: {env_name}")
    env, _ = create_env(env_name, num_envs=1, use_fabric=True)
    obs, _ = env.reset()

    frames = env.scene["frames"]
    eef_idx = frames.data.target_frame_names.index("eef_frame")
    pos = frames.data.target_pos_w[0, eef_idx, :].cpu().numpy()
    quat = frames.data.target_quat_w[0, eef_idx, :].cpu().numpy()
    print(f"INITIAL eef_frame pos:  ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")
    print(f"INITIAL eef_frame quat: ({quat[0]:.3f}, {quat[1]:.3f}, {quat[2]:.3f}, {quat[3]:.3f})")
    print(f"EEF_OFFSET_ROT: {EEF_OFFSET_ROT}")

    # report cream cheese + basket world poses from the scene
    for key in ("cream_cheese", "basket"):
        try:
            obj = env.scene[key]
            p = obj.data.root_pos_w[0].cpu().numpy()
            print(f"{key} root pos: ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})")
        except Exception as e:
            print(f"{key}: not a scene rigid object ({e})")

    if args_cli.probe:
        print("PROBE OK")
        simulation_app.close(); return

    # ── Quaternion helpers (wxyz) ────────────────────────────────────────────
    def qmul(a, b):
        w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
        return torch.tensor([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
        ], dtype=torch.float32)

    def qinv(q):
        return torch.tensor([q[0], -q[1], -q[2], -q[3]], dtype=torch.float32)

    R_off = torch.tensor(EEF_OFFSET_ROT, dtype=torch.float32)
    init_eef_quat = torch.tensor(quat, dtype=torch.float32)   # down-pointing at home
    # base_link target quat that yields the home (down) eef orientation:
    base_quat = qmul(init_eef_quat, qinv(R_off))

    robot = env.scene["robot"]
    cc = env.scene["cream_cheese"]
    panda_idx = [i for i, n in enumerate(robot.data.joint_names) if n.startswith("panda_joint")]

    # ── Waypoints (eef_frame world targets). GaP x,y; z = fingertip goal + flange
    # offset (162.8mm base_link→fingertip). Tunable via args. ─────────────────
    FLANGE = 0.1628
    Z_HIGH   = 0.34                 # safe travel height (eef/flange)
    cheese_xy = (0.519, -0.042)
    basket_xy = (0.556, 0.268)
    z_grasp = args_cli.z_grasp      # flange z when grasping
    z_drop  = args_cli.z_drop       # flange z when releasing over basket

    # (label, x, y, z, gripper)  gripper: 0=open 1=close
    # Note: the basket's PhysX collision falls back to a solid convex hull (no
    # interior cavity), so we do NOT descend the held cheese into it — that would
    # collide and diverge the IK. Instead we carry the cheese to just above the
    # basket rim and release, letting it drop onto/into the basket region.
    waypoints = [
        ("approach_cheese", *cheese_xy, Z_HIGH,  0),
        ("descend_cheese",  *cheese_xy, z_grasp, 0),
        ("close",           *cheese_xy, z_grasp, 1),
        ("lift",            *cheese_xy, Z_HIGH,  1),
        ("above_basket",    *basket_xy, Z_HIGH,  1),
        ("settle",          *basket_xy, Z_HIGH,  1),
        ("release",         *basket_xy, Z_HIGH,  0),
        ("retract",         *basket_xy, Z_HIGH,  0),
    ]

    body_names = list(robot.data.body_names)
    log = {"joint_pos": [], "cc_pos": [], "cc_quat": [], "eef_pos": [], "grip": [],
           "body_pos": [], "body_quat": []}

    def record():
        log["joint_pos"].append(robot.data.joint_pos[0, panda_idx].cpu().numpy().copy())
        log["cc_pos"].append(cc.data.root_pos_w[0].cpu().numpy().copy())
        log["cc_quat"].append(cc.data.root_quat_w[0].cpu().numpy().copy())
        ep = frames.data.target_pos_w[0, eef_idx, :].cpu().numpy().copy()
        log["eef_pos"].append(ep)
        # actual simulated world pose of every robot body (link), for faithful render
        log["body_pos"].append(robot.data.body_pos_w[0].cpu().numpy().copy())
        log["body_quat"].append(robot.data.body_quat_w[0].cpu().numpy().copy())

    action = torch.zeros(1, 8, device=env.device)
    action[0, 3:7] = base_quat.to(env.device)
    hold = args_cli.hold_steps

    cur = np.array([0.360, 0.000, 0.472])   # start from home eef pos
    for (label, tx, ty, tz, grip) in waypoints:
        tgt = np.array([tx, ty, tz])
        print(f"--- {label}: target ({tx:.3f},{ty:.3f},{tz:.3f}) grip={grip}")
        for s in range(hold):
            alpha = min(1.0, (s + 1) / max(1, hold - 10))   # ease into target
            p = cur * (1 - alpha) + tgt * alpha
            action[0, 0:3] = torch.tensor(p, dtype=torch.float32, device=env.device)
            action[0, 7] = float(grip)
            obs, _, term, trunc, info = env.step(action)
            log["grip"].append(grip)
            record()
            if term or trunc:
                print(f"  [{label} s{s}] term={bool(term)} trunc={bool(trunc)}")
        cur = tgt

    # success: cream cheese inside basket (xy within tol, z above basket base)
    ccp = cc.data.root_pos_w[0].cpu().numpy()
    bxy = np.array(basket_xy)
    in_xy = np.linalg.norm(ccp[:2] - bxy) < 0.1
    print(f"\ncream cheese final pos: ({ccp[0]:.3f},{ccp[1]:.3f},{ccp[2]:.3f})")
    print(f"in-basket (xy<0.1 & z>0.02): {bool(in_xy and ccp[2] > 0.02)}")

    os.makedirs(args_cli.out, exist_ok=True)
    np.savez(os.path.join(args_cli.out, "traj.npz"),
             joint_pos=np.array(log["joint_pos"]),
             cc_pos=np.array(log["cc_pos"]),
             cc_quat=np.array(log["cc_quat"]),
             eef_pos=np.array(log["eef_pos"]),
             grip=np.array(log["grip"]),
             body_pos=np.array(log["body_pos"]),
             body_quat=np.array(log["body_quat"]),
             body_names=np.array(body_names),
             joint_names=np.array(robot.data.joint_names))
    print(f"saved traj → {args_cli.out}/traj.npz  ({len(log['grip'])} steps)")

    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}")
        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
