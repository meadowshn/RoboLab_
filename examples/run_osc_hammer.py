
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# isort: skip_file
"""Pick-and-place a hammer into a bin with the RoboLab Franka, deriving the grasp
from the hammer's oriented bounding box (OBB).

This mirrors ``run_osc_cream_cheese.py`` but, instead of hard-coding the grasp
(x, y) and a fixed down-gripper orientation, it queries the hammer's world-space
OBB at reset (``WorldState.get_bbox``) and computes:

  * grasp position  = OBB centroid (x, y), grasp height from ``--z_grasp``
  * grasp yaw       = principal (longest) horizontal OBB axis, so the gripper
                      fingers close *across* the handle rather than along it.

The OBB is a deliberately simple, geometry-only grasp heuristic — good enough to
pick a hammer lying on the table. It is the placeholder the user asked for
("use OBB for now"); swapping in a learned/analytic grasp model later only means
replacing ``grasp_from_obb`` below.

Physics-only / headless (no RTX): this host crashes the RTX renderer under
IOMMU, so we never enable cameras. Run with ``--probe`` to create+reset+report
the OBB-derived grasp and exit without stepping.
"""
import argparse
import cv2  # noqa: F401  must import before isaaclab
import os
import sys
import math
import traceback
import numpy as np
import torch

os.environ.setdefault("WARP_DISABLE_CUDA", "1")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="HammerInBinTask")
parser.add_argument("--probe", action="store_true", help="create+reset+report OBB grasp, then exit")
parser.add_argument("--out", type=str, default="output/osc_hammer")
parser.add_argument("--hold_steps", type=int, default=60, help="steps per waypoint")
parser.add_argument("--z_grasp", type=float, default=0.18, help="flange z at grasp (fingertip ~ z_grasp-0.163)")
parser.add_argument("--z_travel", type=float, default=0.36, help="flange z for safe travel / lift")
parser.add_argument("--z_drop", type=float, default=0.34, help="flange z at release over the bin")
parser.add_argument("--yaw_offset_deg", type=float, default=90.0,
                    help="offset added to the OBB long-axis yaw to get the gripper yaw "
                         "(90 => fingers close across the handle). Flip by +/-90 if the "
                         "gripper grabs along the handle instead of across it.")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
# Physics-only: do NOT enable cameras (RTX renderer crashes under IOMMU on this host).
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import robolab.constants  # noqa
from robolab.core.environments.factory import get_envs  # noqa
from robolab.core.environments.runtime import create_env  # noqa
from robolab.registrations.droid.auto_env_registrations_abs_ik import auto_register_droid_abs_ik_envs  # noqa
from robolab.robots.droid import EEF_OFFSET_ROT  # noqa
from robolab.core.world.world_state import get_world  # noqa

robolab.constants.VERBOSE = False
robolab.constants.RECORD_IMAGE_DATA = False


# ── Quaternion helpers (wxyz) ────────────────────────────────────────────────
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


def yaw_quat_z(angle_rad):
    """World-Z rotation quaternion (wxyz)."""
    h = angle_rad / 2.0
    return torch.tensor([math.cos(h), 0.0, 0.0, math.sin(h)], dtype=torch.float32)


def grasp_from_obb(world, object_name, env_id=0):
    """Derive a top-down grasp (x, y, yaw) from an object's world-space OBB.

    Returns (cx, cy, cz, yaw_long) where (cx, cy, cz) is the OBB centroid and
    yaw_long is the world-frame yaw (rad) of the OBB's longest horizontal axis —
    i.e. the direction the handle points along the table.
    """
    corners, centroid = world.get_bbox(object_name, env_id=env_id)
    pts = np.array([[c[0], c[1], c[2]] for c in corners], dtype=np.float64)  # (8, 3)
    c = np.array([centroid[0], centroid[1], centroid[2]], dtype=np.float64)

    # Principal axes of the box = right singular vectors of the centered corners.
    # The largest-variance direction is the OBB's longest edge (the handle axis).
    u, s, vt = np.linalg.svd(pts - pts.mean(axis=0))
    long_axis = vt[0]
    yaw_long = math.atan2(long_axis[1], long_axis[0])
    return c[0], c[1], c[2], yaw_long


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
    world = get_world(env)

    frames = env.scene["frames"]
    eef_idx = frames.data.target_frame_names.index("eef_frame")
    pos = frames.data.target_pos_w[0, eef_idx, :].cpu().numpy()
    quat = frames.data.target_quat_w[0, eef_idx, :].cpu().numpy()
    print(f"INITIAL eef_frame pos:  ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")
    print(f"INITIAL eef_frame quat: ({quat[0]:.3f}, {quat[1]:.3f}, {quat[2]:.3f}, {quat[3]:.3f})")

    # ── OBB-derived grasp for the hammer ─────────────────────────────────────
    hx, hy, hz, yaw_long = grasp_from_obb(world, "hammer", env_id=0)
    grip_yaw = yaw_long + math.radians(args_cli.yaw_offset_deg)
    dims = world.get_dimensions("hammer")
    print(f"hammer OBB centroid: ({hx:.3f}, {hy:.3f}, {hz:.3f})  local dims={np.round(dims,3)}")
    print(f"hammer handle yaw (long axis): {math.degrees(yaw_long):.1f} deg "
          f"-> gripper yaw {math.degrees(grip_yaw):.1f} deg")

    # bin (place target) pose
    bpos, _ = world.get_pose("bin", env_id=0)
    bx, by = float(bpos[0]), float(bpos[1])
    print(f"bin pos: ({bx:.3f}, {by:.3f}, {float(bpos[2]):.3f})")

    # ── Target base_link (flange) orientation ────────────────────────────────
    # Home eef points straight down. Rotate it about world Z by grip_yaw to align
    # the fingers across the handle, then convert to the base_link target the IK
    # action expects (eef = base_link ⊗ EEF_OFFSET_ROT).
    R_off = torch.tensor(EEF_OFFSET_ROT, dtype=torch.float32)
    home_eef_quat = torch.tensor(quat, dtype=torch.float32)
    eef_quat_des = qmul(yaw_quat_z(grip_yaw), home_eef_quat)
    base_quat = qmul(eef_quat_des, qinv(R_off))

    if args_cli.probe:
        print("PROBE OK")
        simulation_app.close(); return

    robot = env.scene["robot"]
    hammer = env.scene["hammer"]

    Z_HIGH = args_cli.z_travel
    z_grasp = args_cli.z_grasp
    z_drop = args_cli.z_drop

    # (label, x, y, z, gripper)  gripper: 0=open 1=close
    waypoints = [
        ("approach_hammer", hx, hy, Z_HIGH,  0),
        ("descend_hammer",  hx, hy, z_grasp, 0),
        ("close",           hx, hy, z_grasp, 1),
        ("lift",            hx, hy, Z_HIGH,  1),
        ("above_bin",       bx, by, Z_HIGH,  1),
        ("settle",          bx, by, z_drop,  1),
        ("release",         bx, by, z_drop,  0),
        ("retract",         bx, by, Z_HIGH,  0),
    ]

    log = {"joint_pos": [], "h_pos": [], "h_quat": [], "grip": [],
           "body_pos": [], "body_quat": []}
    panda_idx = [i for i, n in enumerate(robot.data.joint_names) if n.startswith("panda_joint")]
    body_names = list(robot.data.body_names)

    def record(grip):
        log["joint_pos"].append(robot.data.joint_pos[0, panda_idx].cpu().numpy().copy())
        log["h_pos"].append(hammer.data.root_pos_w[0].cpu().numpy().copy())
        log["h_quat"].append(hammer.data.root_quat_w[0].cpu().numpy().copy())
        log["grip"].append(grip)
        log["body_pos"].append(robot.data.body_pos_w[0].cpu().numpy().copy())
        log["body_quat"].append(robot.data.body_quat_w[0].cpu().numpy().copy())

    action = torch.zeros(1, 8, device=env.device)
    action[0, 3:7] = base_quat.to(env.device)
    hold = args_cli.hold_steps

    cur = np.array([pos[0], pos[1], Z_HIGH])   # start from home eef xy at travel height
    for (label, tx, ty, tz, grip) in waypoints:
        tgt = np.array([tx, ty, tz])
        print(f"--- {label}: target ({tx:.3f},{ty:.3f},{tz:.3f}) grip={grip}")
        for s in range(hold):
            alpha = min(1.0, (s + 1) / max(1, hold - 10))   # ease into target
            p = cur * (1 - alpha) + tgt * alpha
            action[0, 0:3] = torch.tensor(p, dtype=torch.float32, device=env.device)
            action[0, 7] = float(grip)
            obs, _, term, trunc, info = env.step(action)
            record(grip)
            if term or trunc:
                print(f"  [{label} s{s}] term={bool(term)} trunc={bool(trunc)}")
        cur = tgt

    # success heuristic: hammer settled over the bin xy
    hp = hammer.data.root_pos_w[0].cpu().numpy()
    in_xy = np.linalg.norm(hp[:2] - np.array([bx, by])) < 0.12
    print(f"\nhammer final pos: ({hp[0]:.3f},{hp[1]:.3f},{hp[2]:.3f})")
    print(f"in-bin (xy<0.12 & z>0.02): {bool(in_xy and hp[2] > 0.02)}")

    os.makedirs(args_cli.out, exist_ok=True)
    np.savez(os.path.join(args_cli.out, "traj.npz"),
             joint_pos=np.array(log["joint_pos"]),
             h_pos=np.array(log["h_pos"]),
             h_quat=np.array(log["h_quat"]),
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
