# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# isort: skip_file
"""Post a syringe through the lid of a sharps box with the RoboLab Franka.

The Isaac counterpart of ``post_upright()`` in VAB-industrial's
``mujoco/run_tool_sort.py``, and the demonstrator side of
``SyringeInSharpsBoxTask``. Structure and CLI follow ``run_osc_hammer.py``; what
is new here is the reorientation, because this target cannot be filled by
dropping something on it.

The box is sealed apart from a 0.055 m circular hole in its lid, so a syringe
released flat over it just lands on top -- which the task's success predicate
(``object_enclosed``) correctly scores as a failure. It has to be stood on end
and posted through the hole, the way a person does it: held upright over the
aperture and let go, rather than carried down through it. The gripper is
horizontal in the upright pose and would have to duck below the rim to insert
the syringe by hand, which puts the arm somewhere it tracks badly.

Two details carried over from the MuJoCo version, both of which cost accuracy if
dropped:

  * The stand-up rotation is yaw 90 deg about z *then* 90 deg about x, not a
    bare 90 about y. Both leave the syringe vertical, but the bare-y version
    swings the gripper round to reach in from +x, away from the arm's base, and
    the Panda cannot hold that pose over the far side of the bench -- it drifts
    a quarter of a metre. Going via z leaves the gripper reaching in +y with the
    arm on the near side, a pose it holds to under a millimetre.

  * The release height is measured, not predicted. How far the syringe hangs
    below the flange once upright depends on where along the barrel the fingers
    happened to close, and that varies by a centimetre or two -- the difference
    between dropping cleanly through a 55 mm hole and catching its rim. So the
    descent target is computed from the syringe's live bounding box after the
    stand-up move, not from the grasp.

STATUS -- run and passing headless on an A100: ``object_enclosed`` scores True,
reproducibly (three consecutive runs, syringe settling at (0.561, -0.208, 0.010)
inside the cavity). The earlier note that Isaac Sim could not start here was
wrong about the general case: it launches fine physics-only, which is all this
demo needs since it requests no cameras. The RTX renderer is still untested on
this host, so ``--enable_cameras`` may well hit the DLSS problem.

Driving the arm through the motion corrected three things that the offline
geometry check could not have caught, all in the pick rather than the post:

  * ``--yaw_offset_deg`` was 90, which closes the fingers *along* the barrel.
    The Robotiq fingers separate along the axis 90 deg from the commanded
    gripper yaw, not along it, so the offset that closes across the barrel is
    180. At 90 the gripper shut on air and the syringe never moved.

  * ``--z_grasp`` was 0.175, about 7 mm too high -- that is a fingertip height
    of 27 mm against a barrel whose top is at 13.6 mm, so the pads closed just
    over it. The fingertips touch the table at a commanded z of ~0.148, and
    0.168 was measured to grip; below ~0.160 the gripper swipes the syringe off
    the bench instead.

  * The stand-up rotation displaces the syringe from the flange, which the
    original waypoints did not account for. See the comment at ``over_aperture``.

Run ``--probe`` to report the grasp, aperture and reach geometry and exit
without stepping.

There is no video from this script: ``--enable_cameras`` needs the RTX renderer,
which crashes on this host. To see the run, replay the ``traj.npz`` it saves with
``assets/scenes/_utils/render_traj_pyrender.py``, which rasterizes the logged
poses offline. Stop it before the end -- the success predicate fires at about
step 423 of 540 and the arm curls up over the steps after it, because this script
keeps stepping a terminated episode.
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
parser.add_argument("--task", type=str, default="SyringeInSharpsBoxTask")
parser.add_argument("--probe", action="store_true", help="report grasp/aperture geometry, then exit")
parser.add_argument("--out", type=str, default="output/osc_syringe_sharps_box")
parser.add_argument("--hold_steps", type=int, default=60, help="steps per waypoint")
parser.add_argument("--z_grasp", type=float, default=0.168,
                    help="flange z at grasp. Measured, not guessed: the fingertips touch the "
                         "table at a commanded z of ~0.148, so this puts them ~20 mm up, "
                         "straddling the 13.6 mm barrel. 0.175 closes above it and misses.")
parser.add_argument("--z_travel", type=float, default=0.40, help="flange z for travel / lift")
parser.add_argument("--rim_clearance", type=float, default=0.01,
                    help="gap between the syringe's lower end and the lid at release")
parser.add_argument("--upright_height", type=float, default=0.14,
                    help="flange height above the lid rim while standing the syringe up")
parser.add_argument("--yaw_offset_deg", type=float, default=180.0,
                    help="offset added to the OBB long-axis yaw. The Robotiq fingers separate "
                         "along the axis 90 deg from the commanded gripper yaw, so 180 (not 90) "
                         "is what closes them across the barrel. Flip by +/-90 if it grabs "
                         "along the barrel instead.")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
# Physics-only: no cameras (the RTX renderer is not usable on this class of host).
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import robolab.constants  # noqa
from robolab.core.environments.factory import get_envs  # noqa
from robolab.core.environments.runtime import create_env  # noqa
from robolab.registrations.droid.auto_env_registrations_abs_ik import auto_register_droid_abs_ik_envs  # noqa
from robolab.robots.droid import EEF_OFFSET_ROT  # noqa
from robolab.core.world.world_state import get_world  # noqa
from robolab.core.task.conditionals import object_enclosed  # noqa

robolab.constants.VERBOSE = False
robolab.constants.RECORD_IMAGE_DATA = False


# ── Quaternion helpers (wxyz), as in run_osc_hammer.py ───────────────────────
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


def axis_quat(axis, angle_rad):
    """Rotation of `angle_rad` about a world axis ('x', 'y' or 'z'), wxyz."""
    h = angle_rad / 2.0
    s = {"x": (math.sin(h), 0.0, 0.0), "y": (0.0, math.sin(h), 0.0),
         "z": (0.0, 0.0, math.sin(h))}[axis]
    return torch.tensor([math.cos(h), *s], dtype=torch.float32)


def grasp_from_obb(world, object_name, env_id=0):
    """Top-down grasp (x, y, z, yaw) from an object's world-space OBB.

    Same geometry-only heuristic as run_osc_hammer.py: the longest horizontal
    OBB axis is the barrel, and the gripper closes across it. Unlike the MuJoCo
    version this does not bias the grasp toward the light end -- a syringe is
    near enough uniform along its length that the centroid is a fine place to
    take it, and the plunger flange at one end is the only real asymmetry.
    """
    corners, centroid = world.get_bbox(object_name, env_id=env_id)
    pts = np.array([[c[0], c[1], c[2]] for c in corners], dtype=np.float64)
    c = np.array([centroid[0], centroid[1], centroid[2]], dtype=np.float64)
    _, _, vt = np.linalg.svd(pts - pts.mean(axis=0))
    long_axis = vt[0]
    return c[0], c[1], c[2], math.atan2(long_axis[1], long_axis[0])


def centroid_xy(world, object_name, env_id=0):
    """World (x, y) of the object's bounding-box centre, as it is oriented now."""
    _, centroid = world.get_bbox(object_name, env_id=env_id)
    return float(centroid[0]), float(centroid[1])


def lowest_z(world, object_name, env_id=0):
    """World z of the lowest corner of an object's bounding box, as it is
    oriented right now -- how deep the thing in the gripper currently hangs.

    The Isaac stand-in for ``tool_sort_env.tool_lowest_z``, which reads the
    collision geoms off the compiled MuJoCo model. A bounding box is the coarser
    of the two: for a syringe held upright the box's lowest corner is the needle
    tip, which is what we want, but on a tool with a wider head it would sit
    below the real geometry and post from slightly too high.
    """
    corners, _ = world.get_bbox(object_name, env_id=env_id)
    return min(float(c[2]) for c in corners)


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

    # ── Grasp, from the syringe's OBB ────────────────────────────────────────
    sx, sy, sz, yaw_long = grasp_from_obb(world, "syringe", env_id=0)
    grip_yaw = yaw_long + math.radians(args_cli.yaw_offset_deg)
    print(f"syringe OBB centroid: ({sx:.3f}, {sy:.3f}, {sz:.3f})  "
          f"dims={np.round(world.get_dimensions('syringe'), 4)}")
    print(f"barrel yaw {math.degrees(yaw_long):+.1f} deg -> gripper yaw {math.degrees(grip_yaw):+.1f} deg")

    # ── Aperture, from the box's pose and dimensions ─────────────────────────
    # make_sharps_box.py centres the hole on the lid, so the aperture shares the
    # box's (x, y) and the rim is half the box height above its origin.
    bpos, _ = world.get_pose("sharps_box", env_id=0)
    bdims = world.get_dimensions("sharps_box")
    ax, ay = float(bpos[0]), float(bpos[1])
    rim = float(bpos[2]) + float(bdims[2]) / 2.0
    print(f"sharps box at ({ax:.3f}, {ay:.3f}, {float(bpos[2]):.3f})  dims={np.round(bdims, 4)}")
    print(f"aperture centre ({ax:.3f}, {ay:.3f})  lid rim z={rim:.3f}")
    reach = math.hypot(ax, ay)
    print(f"aperture is {reach:.3f} m from the base in xy; release will be near "
          f"{math.hypot(reach, rim + args_cli.upright_height):.3f} m of reach "
          f"(Panda limit ~0.855)")

    # ── Orientations ─────────────────────────────────────────────────────────
    # Home eef points straight down. The grasp yaws that about world z. The
    # upright pose applies, on top of the home orientation, a 90 deg yaw about z
    # followed by 90 deg about x -- see the module docstring for why not a bare
    # rotation about y.
    R_off = torch.tensor(EEF_OFFSET_ROT, dtype=torch.float32)
    home_eef = torch.tensor(quat, dtype=torch.float32)
    grasp_eef = qmul(axis_quat("z", grip_yaw), home_eef)
    upright_eef = qmul(axis_quat("x", math.pi / 2), qmul(axis_quat("z", math.pi / 2), home_eef))
    grasp_base = qmul(grasp_eef, qinv(R_off))
    upright_base = qmul(upright_eef, qinv(R_off))

    if args_cli.probe:
        print("PROBE OK")
        simulation_app.close(); return

    robot = env.scene["robot"]
    syringe = env.scene["syringe"]

    Z_HIGH = args_cli.z_travel
    log = {"joint_pos": [], "s_pos": [], "s_quat": [], "grip": [],
           "body_pos": [], "body_quat": []}
    panda_idx = [i for i, n in enumerate(robot.data.joint_names) if n.startswith("panda_joint")]

    def record(grip):
        log["joint_pos"].append(robot.data.joint_pos[0, panda_idx].cpu().numpy().copy())
        log["s_pos"].append(syringe.data.root_pos_w[0].cpu().numpy().copy())
        log["s_quat"].append(syringe.data.root_quat_w[0].cpu().numpy().copy())
        log["grip"].append(grip)
        log["body_pos"].append(robot.data.body_pos_w[0].cpu().numpy().copy())
        log["body_quat"].append(robot.data.body_quat_w[0].cpu().numpy().copy())

    action = torch.zeros(1, 8, device=env.device)
    hold = args_cli.hold_steps
    cur = np.array([pos[0], pos[1], Z_HIGH])

    def go_to(label, target, base_quat, grip):
        nonlocal cur
        tgt = np.array(target, dtype=float)
        print(f"--- {label}: ({tgt[0]:.3f}, {tgt[1]:.3f}, {tgt[2]:.3f}) grip={grip}")
        action[0, 3:7] = base_quat.to(env.device)
        for s in range(hold):
            alpha = min(1.0, (s + 1) / max(1, hold - 10))   # ease into target
            p = cur * (1 - alpha) + tgt * alpha
            action[0, 0:3] = torch.tensor(p, dtype=torch.float32, device=env.device)
            action[0, 7] = float(grip)
            _, _, term, trunc, _ = env.step(action)
            record(grip)
            if term or trunc:
                print(f"  [{label} s{s}] term={bool(term)} trunc={bool(trunc)}")
        cur = tgt

    OPEN, CLOSE = 0, 1

    # Pick it up flat, exactly as the hammer demo does.
    go_to("approach", (sx, sy, Z_HIGH), grasp_base, OPEN)
    go_to("descend", (sx, sy, args_cli.z_grasp), grasp_base, OPEN)
    go_to("close", (sx, sy, args_cli.z_grasp), grasp_base, CLOSE)
    go_to("lift", (sx, sy, Z_HIGH), grasp_base, CLOSE)

    # Stand it on end in free space, clear of the box, before going anywhere
    # near the lid: this rotation swings the syringe through a wide arc and
    # doing it over the box risks clipping the rim.
    go_to("stand_upright", (sx, sy, Z_HIGH), upright_base, CLOSE)

    # Standing the syringe up does not just rotate it in place: the fingers sit
    # about 0.15 m below the eef frame, so the 90 deg rotation about x swings
    # that vertical offset out into the horizontal plane. The syringe ends up a
    # sixth of a metre from the flange in y, and commanding the flange to the
    # aperture drops it on the bench beside the box. Measure the offset once the
    # upright pose has settled and aim the flange off by it, so that it is the
    # *syringe* that ends up over the hole rather than the wrist.
    fx, fy = (float(v) for v in frames.data.target_pos_w[0, eef_idx, :2].cpu())
    cx, cy = centroid_xy(world, "syringe", env_id=0)
    dx, dy = cx - fx, cy - fy
    print(f"    upright syringe sits ({dx:+.3f}, {dy:+.3f}) from the flange in xy; "
          f"aiming the flange at ({ax - dx:.3f}, {ay - dy:.3f})")

    # Over the aperture, still high, then measure how far it actually hangs.
    go_to("over_aperture", (ax - dx, ay - dy, rim + args_cli.upright_height), upright_base, CLOSE)
    flange_z = float(frames.data.target_pos_w[0, eef_idx, 2].cpu())
    hang = flange_z - lowest_z(world, "syringe", env_id=0)
    z_post = rim + args_cli.rim_clearance + hang
    print(f"    syringe hangs {hang:.3f} below the flange (rim {rim:.3f}) -> post at z={z_post:.3f}")

    # Bring the lower end to just over the lid so it drops through the hole
    # rather than into it from a height, then let go.
    go_to("post", (ax - dx, ay - dy, z_post), upright_base, CLOSE)
    go_to("release", (ax - dx, ay - dy, z_post), upright_base, OPEN)
    go_to("retract", (ax - dx, ay - dy, rim + 0.22), upright_base, OPEN)

    # ── Did it actually go in? ───────────────────────────────────────────────
    # Scored with the task's own success predicate rather than a bespoke
    # heuristic, so a pass here means the same thing as a pass in evaluation.
    sp = syringe.data.root_pos_w[0].cpu().numpy()
    enclosed = bool(object_enclosed(env, object="syringe", container="sharps_box",
                                    require_contact_with=True, require_gripper_detached=True,
                                    env_id=0))
    print(f"\nsyringe final pos: ({sp[0]:.3f}, {sp[1]:.3f}, {sp[2]:.3f})")
    print(f"object_enclosed(syringe, sharps_box): {enclosed}")
    if not enclosed:
        print("  (resting on the lid scores False by design -- the box is sealed "
              "apart from the aperture; check z_post and yaw_offset_deg first)")

    os.makedirs(args_cli.out, exist_ok=True)
    np.savez(os.path.join(args_cli.out, "traj.npz"),
             joint_pos=np.array(log["joint_pos"]),
             s_pos=np.array(log["s_pos"]),
             s_quat=np.array(log["s_quat"]),
             grip=np.array(log["grip"]),
             body_pos=np.array(log["body_pos"]),
             body_quat=np.array(log["body_quat"]),
             body_names=np.array(list(robot.data.body_names)),
             joint_names=np.array(robot.data.joint_names))
    print(f"saved traj -> {args_cli.out}/traj.npz  ({len(log['grip'])} steps)")

    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}")
        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
