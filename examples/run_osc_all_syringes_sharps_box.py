"""Scripted OSC demo: post all five syringes from the tray into the sharps box.

The repeated form of ``run_osc_syringe_sharps_box.py``, which does one. Read that
file first -- the waypoint sequence, the reason the stand-upright rotation needs a
flange offset, and the tuned ``--z_grasp`` / ``--yaw_offset_deg`` are all argued
there and are unchanged here. What this adds is the loop: pick, stand up, post,
retract, then come back for the next one, four more times.

Two things do change, both because the syringes now start in a tray rather than
flat on the bench:

  * ``--z_grasp`` is no longer an absolute height. The tray floor stands the
    syringes ~2 mm above the table, and a fixed flange height that was tuned for
    the bench closes that much too low. It is instead an *offset above the
    syringe's own centroid*, defaulting to the 0.1612 m that the validated
    single-syringe numbers imply (0.168 flange less the 0.0068 half-thickness),
    and measured per syringe. Pass ``--z_grasp_abs`` to go back to a fixed height.

  * The scene's five syringes are named ``syringe``, ``syringe_1`` ... ``syringe_4``
    -- USD puts the first instance under the bare asset name.

STATUS -- run headless on an A100: 4 of 5 posted, reward 0.80. The fifth is not
dropped or mis-grasped; it goes into the aperture and stops there, ending at
z = 0.185 against a lid rim of 0.180, i.e. caught upright in the hole with the
four already inside beneath it. Watch the end of the playback and you can see it
standing in the lid. Whether that is the pile below fouling the last one or the
release simply being marginal, this script does not answer.

``--headless`` is required, and is not optional on this class of host: without it
Isaac tries to open a window, fails (no display), and the RTX scene renderer then
segfaults in plugin pre-startup. That is the crash the sibling script's STATUS
note describes, and it is a windowing issue rather than a physics one -- the note
there claiming Isaac cannot start at all is too pessimistic; physics-only runs
are fine, they just have to be asked for.

One correctness note worth keeping, because it cost a rewrite of the scene: the
grasp yaw MUST be folded onto the half-turn nearest the upright pose's own yaw
(``align_grasp_yaw``). ``grasp_from_obb`` returns the barrel's axis from an SVD,
whose sign is arbitrary, so the same syringe can come back as yaw +90 or -90 --
the same grip either way, but a 180 deg different wrist pose. Land on the far one
and the stand-up snap carries that extra half-turn and throws the syringe out of
the fingers. The sibling script never hit this because its one syringe happened
to come back on the near half-turn.

There is no video from this script: ``--enable_cameras`` needs the RTX renderer.
Replay the ``traj.npz`` it saves with
``assets/scenes/_utils/render_traj_pyrender.py``, which rasterizes the logged
poses offline and animates all five syringes.
"""
import argparse
import math
import os
import sys
import traceback

import cv2  # noqa: F401  must import before isaaclab
import numpy as np
import torch
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="AllSyringesInSharpsBoxTask")
parser.add_argument("--probe", action="store_true", help="report grasp/aperture geometry, then exit")
parser.add_argument("--out", type=str, default="output/osc_all_syringes_sharps_box")
parser.add_argument("--hold_steps", type=int, default=60, help="steps per waypoint")
parser.add_argument("--z_grasp", type=float, default=0.1612,
                    help="flange height ABOVE THE SYRINGE'S CENTROID at grasp. The bench-tuned "
                         "0.168 absolute less the syringe's 0.0068 half-thickness, so it lands "
                         "in the same place relative to the barrel whatever it is resting on.")
parser.add_argument("--z_grasp_abs", type=float, default=None,
                    help="absolute flange z at grasp, overriding --z_grasp")
parser.add_argument("--z_travel", type=float, default=0.40, help="flange z for travel / lift")
parser.add_argument("--rim_clearance", type=float, default=0.01,
                    help="gap between the syringe's lower end and the lid at release")
parser.add_argument("--upright_height", type=float, default=0.14,
                    help="flange height above the lid rim while standing the syringe up")
parser.add_argument("--yaw_offset_deg", type=float, default=180.0,
                    help="offset added to the OBB long-axis yaw; 180 closes the fingers across "
                         "the barrel (see the sibling script for why not 90)")
parser.add_argument("--only", type=str, default=None,
                    help="comma-separated subset of syringes to post, e.g. 'syringe,syringe_2'")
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

SYRINGES = ["syringe", "syringe_1", "syringe_2", "syringe_3", "syringe_4"]

#: Yaw about z baked into the upright pose (``Rz(90)`` before the tip about x).
#: The grasp yaw is folded onto this one -- see ``align_grasp_yaw``.
UPRIGHT_YAW = math.pi / 2


def align_grasp_yaw(grip_yaw, target=UPRIGHT_YAW):
    """Fold a grasp yaw onto the half-turn nearest `target`.

    A parallel two-finger gripper grips identically at yaw and yaw+180: the
    fingers just swap places. Which of the two ``grasp_from_obb`` reports is
    arbitrary, because it comes from the sign of an SVD's principal axis, and
    that sign is not meaningful.

    It matters anyway, because the stand-up waypoint snaps the wrist straight to
    the upright pose in a single control step. Land on the far half-turn and that
    snap carries an extra 180 deg of yaw on top of the tip about x, which whips
    the syringe out of the fingers -- onto the bench if you are lucky and onto
    the floor if you are not. Choosing the equivalent yaw nearest the upright
    pose's own makes the stand-up a pure tip, which is the motion the sibling
    script was tuned around and holds to under a millimetre.
    """
    while grip_yaw - target > math.pi / 2:
        grip_yaw -= math.pi
    while target - grip_yaw > math.pi / 2:
        grip_yaw += math.pi
    return grip_yaw


# ── Quaternion helpers (wxyz), as in the sibling script ─────────────────────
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
    """Top-down grasp (x, y, z, yaw) from an object's world-space OBB."""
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
    """World z of the lowest corner of an object's bounding box, as oriented now."""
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

    targets = args_cli.only.split(",") if args_cli.only else list(SYRINGES)
    for name in targets:
        if name not in SYRINGES:
            print(f"unknown syringe {name!r}; choose from {SYRINGES}")
            simulation_app.close(); return

    frames = env.scene["frames"]
    eef_idx = frames.data.target_frame_names.index("eef_frame")
    pos = frames.data.target_pos_w[0, eef_idx, :].cpu().numpy()
    quat = frames.data.target_quat_w[0, eef_idx, :].cpu().numpy()
    print(f"INITIAL eef_frame pos:  ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")

    # ── Aperture, from the box's pose and dimensions ─────────────────────────
    bpos, _ = world.get_pose("sharps_box", env_id=0)
    bdims = world.get_dimensions("sharps_box")
    ax, ay = float(bpos[0]), float(bpos[1])
    rim = float(bpos[2]) + float(bdims[2]) / 2.0
    print(f"sharps box at ({ax:.3f}, {ay:.3f}, {float(bpos[2]):.3f})  dims={np.round(bdims, 4)}")
    print(f"aperture centre ({ax:.3f}, {ay:.3f})  lid rim z={rim:.3f}")

    print("\ntray at reset:")
    for name in SYRINGES:
        sx, sy, sz, yaw = grasp_from_obb(world, name, env_id=0)
        reach = math.hypot(sx, sy)
        print(f"  {name:10s} ({sx:+.3f}, {sy:+.3f}, {sz:+.4f})  yaw {math.degrees(yaw):+6.1f} deg  "
              f"reach {reach:.3f}")

    R_off = torch.tensor(EEF_OFFSET_ROT, dtype=torch.float32)
    home_eef = torch.tensor(quat, dtype=torch.float32)
    upright_eef = qmul(axis_quat("x", math.pi / 2), qmul(axis_quat("z", math.pi / 2), home_eef))
    upright_base = qmul(upright_eef, qinv(R_off))

    if args_cli.probe:
        print("PROBE OK")
        simulation_app.close(); return

    robot = env.scene["robot"]
    syringes = {n: env.scene[n] for n in SYRINGES}

    Z_HIGH = args_cli.z_travel
    log = {"joint_pos": [], "s_pos": [], "s_quat": [], "grip": [],
           "body_pos": [], "body_quat": []}
    panda_idx = [i for i, n in enumerate(robot.data.joint_names) if n.startswith("panda_joint")]

    def record(grip):
        log["joint_pos"].append(robot.data.joint_pos[0, panda_idx].cpu().numpy().copy())
        # (N, 3) / (N, 4) per step: every syringe is animated, not just the one
        # currently in the fingers, so the replay shows the tray emptying.
        log["s_pos"].append(np.stack([syringes[n].data.root_pos_w[0].cpu().numpy().copy()
                                      for n in SYRINGES]))
        log["s_quat"].append(np.stack([syringes[n].data.root_quat_w[0].cpu().numpy().copy()
                                       for n in SYRINGES]))
        log["grip"].append(grip)
        log["body_pos"].append(robot.data.body_pos_w[0].cpu().numpy().copy())
        log["body_quat"].append(robot.data.body_quat_w[0].cpu().numpy().copy())

    action = torch.zeros(1, 8, device=env.device)
    hold = args_cli.hold_steps
    cur = np.array([pos[0], pos[1], Z_HIGH])

    def go_to(label, target, base_quat, grip, watch=None):
        nonlocal cur
        tgt = np.array(target, dtype=float)
        action[0, 3:7] = base_quat.to(env.device)
        for s in range(hold):
            alpha = min(1.0, (s + 1) / max(1, hold - 10))   # ease into target
            p = cur * (1 - alpha) + tgt * alpha
            action[0, 0:3] = torch.tensor(p, dtype=torch.float32, device=env.device)
            action[0, 7] = float(grip)
            env.step(action)
            record(grip)
        cur = tgt
        # Per-waypoint trace, as in the sibling script: the flange where it
        # actually ended up (not where it was commanded) and the syringe being
        # worked on, which is what tells a missed grasp from a lost one.
        e = frames.data.target_pos_w[0, eef_idx, :].cpu().numpy()
        msg = f"    --- {label:14s} eef=({e[0]:+.3f}, {e[1]:+.3f}, {e[2]:+.3f})"
        if watch is not None:
            w = syringes[watch].data.root_pos_w[0].cpu().numpy()
            msg += f"  {watch}=({w[0]:+.3f}, {w[1]:+.3f}, {w[2]:+.3f})"
        print(msg, flush=True)

    OPEN, CLOSE = 0, 1

    def post_one(name):
        """The full pick-stand-post-retract cycle for one syringe."""
        sx, sy, sz, yaw_long = grasp_from_obb(world, name, env_id=0)
        grip_yaw = align_grasp_yaw(yaw_long + math.radians(args_cli.yaw_offset_deg))
        grasp_eef = qmul(axis_quat("z", grip_yaw), home_eef)
        grasp_base = qmul(grasp_eef, qinv(R_off))
        z_grasp = args_cli.z_grasp_abs if args_cli.z_grasp_abs is not None else sz + args_cli.z_grasp
        print(f"\n=== {name}  centroid ({sx:+.3f}, {sy:+.3f}, {sz:+.4f})  "
              f"barrel yaw {math.degrees(yaw_long):+.1f} -> gripper {math.degrees(grip_yaw):+.1f} deg  "
              f"grasp z {z_grasp:.4f}")

        go_to("approach", (sx, sy, Z_HIGH), grasp_base, OPEN, watch=name)
        go_to("descend", (sx, sy, z_grasp), grasp_base, OPEN, watch=name)
        go_to("close", (sx, sy, z_grasp), grasp_base, CLOSE, watch=name)
        go_to("lift", (sx, sy, Z_HIGH), grasp_base, CLOSE, watch=name)

        # Stand it on end in free space, clear of the box, before going near the
        # lid: this rotation swings the syringe through a wide arc.
        go_to("stand_upright", (sx, sy, Z_HIGH), upright_base, CLOSE, watch=name)

        # The rotation swings the fingers' 0.15 m vertical offset out into the
        # horizontal plane, so the syringe ends up well off the flange in xy.
        # Aim the flange off by that, so it is the syringe over the hole.
        fx, fy = (float(v) for v in frames.data.target_pos_w[0, eef_idx, :2].cpu())
        cx, cy = centroid_xy(world, name, env_id=0)
        dx, dy = cx - fx, cy - fy

        go_to("over_aperture", (ax - dx, ay - dy, rim + args_cli.upright_height),
              upright_base, CLOSE, watch=name)
        flange_z = float(frames.data.target_pos_w[0, eef_idx, 2].cpu())
        hang = flange_z - lowest_z(world, name, env_id=0)
        z_post = rim + args_cli.rim_clearance + hang
        print(f"    offset ({dx:+.3f}, {dy:+.3f}) from flange; hangs {hang:.3f} "
              f"-> post at z={z_post:.3f}")

        go_to("post", (ax - dx, ay - dy, z_post), upright_base, CLOSE, watch=name)
        go_to("release", (ax - dx, ay - dy, z_post), upright_base, OPEN, watch=name)
        go_to("retract", (ax - dx, ay - dy, rim + 0.22), upright_base, OPEN, watch=name)

        p = syringes[name].data.root_pos_w[0].cpu().numpy()
        got = bool(object_enclosed(env, object=name, container="sharps_box",
                                   require_contact_with=True, require_gripper_detached=True,
                                   env_id=0))
        print(f"    {name} -> ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})  enclosed={got}")
        return got

    for name in targets:
        post_one(name)

    # ── Score with the task's own predicate ──────────────────────────────────
    print("\n=== goal predicates ===")
    results = {}
    for name in SYRINGES:
        results[name] = bool(object_enclosed(env, object=name, container="sharps_box",
                                             require_contact_with=True,
                                             require_gripper_detached=True, env_id=0))
        p = syringes[name].data.root_pos_w[0].cpu().numpy()
        print(f"  {name:10s} ({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f})  enclosed={results[name]}")
    n_ok = sum(results.values())
    print(f"\nreward: {n_ok / len(SYRINGES):.2f}   {n_ok}/{len(SYRINGES)} posted   "
          f"GOAL SATISFIED: {n_ok == len(SYRINGES)}")

    os.makedirs(args_cli.out, exist_ok=True)
    np.savez(os.path.join(args_cli.out, "traj.npz"),
             joint_pos=np.array(log["joint_pos"]),
             s_pos=np.array(log["s_pos"]),
             s_quat=np.array(log["s_quat"]),
             grip=np.array(log["grip"]),
             body_pos=np.array(log["body_pos"]),
             body_quat=np.array(log["body_quat"]),
             body_names=np.array(list(robot.data.body_names)),
             joint_names=np.array(robot.data.joint_names),
             object_names=np.array(SYRINGES))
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
