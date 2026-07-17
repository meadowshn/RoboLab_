# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scripted OBB-grasp pick-and-place of a hammer in MuJoCo / robosuite.

Derives the grasp from the hammer's oriented bounding box (OBB), computed from
the simulator geometry at reset:

  * OBB long axis          -> handle direction (the gripper yaws to close across it)
  * OBB centroid + COM side -> a grasp point on the free handle (away from the head)

then drives a Franka Panda with the OSC_POSE controller through
approach -> descend -> close -> lift -> over-bin2 -> release waypoints.

``grasp_from_obb`` is the single seam to replace with a learned/analytic grasp
model later ("use OBB for now").

Run with the vab conda env (robosuite 1.4 + mujoco):

    /mnt/spare-ssd/meadowshen/miniconda3/envs/vab/bin/python \
        mujoco/run_hammer_pick_place.py --hammer_yaw 30
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import robosuite  # noqa: E402
from robosuite.controllers import load_controller_config  # noqa: E402
from robosuite.utils import transform_utils as T  # noqa: E402

from hammer_pick_place_env import HammerPickPlace  # noqa: E402


# ----------------------------------------------------------------- OBB helpers
def _geom_corners_local(model, gid):
    """8 corners of a geom's box approximation, in the geom's parent-body frame."""
    gtype = model.geom_type[gid]
    size = model.geom_size[gid].copy()
    # MuJoCo geom sizes: box -> (hx,hy,hz); cylinder/capsule -> (r, halflen, _)
    import mujoco

    center = np.zeros(3)  # box offset within the geom's own frame

    if gtype == mujoco.mjtGeom.mjGEOM_BOX:
        half = size[:3]
    elif gtype in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
        half = np.array([size[0], size[0], size[1]])
    elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
        half = np.array([size[0], size[0], size[0]])
    elif gtype == mujoco.mjtGeom.mjGEOM_MESH:
        # geom_size is not meaningful for meshes; the compiler stores the real
        # extents in geom_aabb as (center, half-extents). Without this branch a
        # mesh fell through to the isotropic default below and collapsed to a
        # cube of size[0] -- e.g. the YCB drill became a 5.8cm cube, erasing the
        # long axis the grasp keys off.
        aabb = model.geom_aabb[gid]
        center, half = aabb[:3].copy(), aabb[3:].copy()
    else:
        half = np.array([size[0], size[0], size[0]])

    gpos = model.geom_pos[gid].copy()
    gquat = model.geom_quat[gid].copy()  # wxyz
    Rg = T.quat2mat(T.convert_quat(gquat, to="xyzw"))
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return (gpos[None, :] + (center[None, :] + signs * half) @ Rg.T)


def compute_obb(env, body_id=None):
    """Oriented bounding box of a body, from simulator geometry.

    Args:
        body_id: body to box. Defaults to the hammer, so the single-object
            hammer task can call this with just the env.

    Returns dict with world-frame center, orthonormal axes (columns), and
    half-extents, plus the parent body pose.
    """
    sim = env.sim
    bid = env.hammer_body_id if body_id is None else body_id
    p = sim.data.body_xpos[bid].copy()
    R = sim.data.body_xmat[bid].reshape(3, 3).copy()  # body->world

    gids = [g for g in range(sim.model.ngeom) if sim.model.geom_bodyid[g] == bid]
    pts = np.concatenate([_geom_corners_local(sim.model, g) for g in gids], axis=0)  # (N,3) body frame

    lo, hi = pts.min(axis=0), pts.max(axis=0)
    center_local = (lo + hi) / 2.0
    half = (hi - lo) / 2.0
    center_world = p + R @ center_local
    return {"center": center_world, "R": R, "half": half,
            "center_local": center_local, "body_pos": p}


def grasp_from_obb(env, handle_frac=0.5, body_id=None):
    """Grasp point + handle yaw from a body's OBB.

    Grasp point: OBB centroid shifted along the long axis toward the *light* end
    (the free handle, opposite the heavy head identified via the body COM).
    handle_yaw: world-frame yaw (rad) of the handle's long axis in the table plane.

    Args:
        body_id: body to grasp. Defaults to the hammer.
    """
    bid = env.hammer_body_id if body_id is None else body_id
    obb = compute_obb(env, body_id=bid)
    R, half = obb["R"], obb["half"]
    long_idx = int(np.argmax(half))
    long_axis = R[:, long_idx]

    # Which end is the head? The COM sits toward the (heavy) head.
    com_world = env.sim.data.xipos[bid].copy()
    com_local = R.T @ (com_world - obb["body_pos"])
    head_sign = np.sign(com_local[long_idx] - obb["center_local"][long_idx]) or 1.0
    handle_sign = -head_sign

    grasp_local = obb["center_local"].copy()
    grasp_local[long_idx] += handle_sign * handle_frac * half[long_idx]
    grasp_pos = obb["body_pos"] + R @ grasp_local

    handle_yaw = np.arctan2(long_axis[1], long_axis[0])
    return grasp_pos, handle_yaw, half


def top_down_grasp_quat(q_home_xyzw, handle_yaw, yaw_offset_rad):
    """Rotate the home (downward) gripper orientation about world Z so the fingers
    close across the handle. The home pose already points the gripper down with
    fingers along world Y, so a world-Z yaw is all that's needed.

    The gripper is symmetric under a 180-deg flip, so the yaw is wrapped into
    [-90, 90] deg to keep the wrist near its neutral range (a raw +/-180 yaw
    would drive the Panda's last joint into its limit)."""
    yaw = handle_yaw + yaw_offset_rad
    yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2   # wrap to (-90, 90] deg
    q_yaw = T.axisangle2quat(np.array([0.0, 0.0, yaw]))
    return T.quat_multiply(q_yaw, q_home_xyzw)


# ---------------------------------------------------------------- OSC control
def osc_action(obs, target_pos, target_quat_xyzw, grip, pos_scale, rot_scale):
    eef_pos = obs["robot0_eef_pos"]
    eef_quat = obs["robot0_eef_quat"]  # xyzw
    dpos = np.clip((target_pos - eef_pos) / pos_scale, -1.0, 1.0)
    q_err = T.quat_multiply(target_quat_xyzw, T.quat_inverse(eef_quat))
    aa = T.quat2axisangle(q_err)
    drot = np.clip(aa / rot_scale, -1.0, 1.0)
    return np.concatenate([dpos, drot, [grip]])


def _grab_frame(env, cam, h, w):
    """Offscreen RGB frame (robosuite renders bottom-up, so flip vertically)."""
    img = env.sim.render(width=w, height=h, camera_name=cam)
    return img[::-1]


def go_to(env, obs, target_pos, target_quat, grip, steps, pos_scale, rot_scale,
          render, frames=None, cam="frontview", vh=480, vw=640, every=2):
    for i in range(steps):
        action = osc_action(obs, target_pos, target_quat, grip, pos_scale, rot_scale)
        obs, reward, done, info = env.step(action)
        if render:
            env.render()
        if frames is not None and i % every == 0:
            frames.append(_grab_frame(env, cam, vh, vw))
    return obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hammer_yaw", type=float, default=30.0, help="hammer yaw in degrees")
    ap.add_argument("--randomize", action="store_true", help="random hammer yaw each reset")
    ap.add_argument("--probe", action="store_true", help="report OBB grasp then exit (no motion)")
    ap.add_argument("--handle_frac", type=float, default=0.5,
                    help="fraction of the handle half-length to offset the grasp toward the free end")
    ap.add_argument("--grip_sign", type=float, default=1.0, help="gripper close action sign (+1 or -1)")
    ap.add_argument("--yaw_offset_deg", type=float, default=0.0,
                    help="offset added to the handle yaw for the gripper (flip by 90 if it grabs "
                         "along the handle instead of across it)")
    ap.add_argument("--hold", type=int, default=45, help="control steps per waypoint")
    ap.add_argument("--render", action="store_true", help="on-screen viewer (needs a display)")
    ap.add_argument("--video", type=str, default=None,
                    help="write a recording of the run to this path (.gif, or .mp4 if ffmpeg present)")
    ap.add_argument("--camera", type=str, default="frontview", help="camera for --video")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    np.random.seed(args.seed)
    cfg = load_controller_config(default_controller="OSC_POSE")
    pos_scale = float(np.array(cfg.get("output_max", [0.05]))[0]) or 0.05
    rot_scale = float(np.array(cfg.get("output_max", [0, 0, 0, 0.5]))[-1]) or 0.5

    env = HammerPickPlace(
        controller_configs=cfg,
        hammer_yaw=np.radians(args.hammer_yaw),
        randomize_hammer=args.randomize,
        has_renderer=args.render,
        has_offscreen_renderer=args.video is not None,
        use_camera_obs=False,
        camera_names=args.camera,
        control_freq=20,
        horizon=2000,
    )
    obs = env.reset()
    q_home = obs["robot0_eef_quat"].copy()   # downward gripper orientation at reset

    grasp_pos, handle_yaw, half = grasp_from_obb(env, handle_frac=args.handle_frac)
    grasp_quat = top_down_grasp_quat(q_home, handle_yaw, np.radians(args.yaw_offset_deg))
    print(f"hammer OBB half-extents: {np.round(half,3)}  (long axis => handle)")
    print(f"grasp pos: {np.round(grasp_pos,3)}  handle yaw: {np.degrees(handle_yaw):.1f} deg")
    print(f"bin2 (place) pos: {env.bin2_pos}")

    if args.probe:
        env.close()
        print("PROBE OK")
        return

    OPEN, CLOSE = -args.grip_sign, args.grip_sign
    up = np.array([0, 0, 0.12])
    lift = np.array([0, 0, 0.16])
    bin2_hi = np.array([env.bin2_pos[0], env.bin2_pos[1], grasp_pos[2] + 0.16])
    bin2_drop = np.array([env.bin2_pos[0], env.bin2_pos[1], env.bin2_pos[2] + 0.12])

    # Grasp phases hold the OBB-aligned yaw; transit/place phases use the neutral
    # home orientation (the yawed grasp pose is not reachable over bin2, and the
    # hammer stays gripped as the wrist rotates back).
    h = args.hold
    waypoints = [
        ("approach", grasp_pos + up,   grasp_quat, OPEN,  h),
        ("descend",  grasp_pos,        grasp_quat, OPEN,  h),
        ("close",    grasp_pos,        grasp_quat, CLOSE, h),
        ("lift",     grasp_pos + lift, grasp_quat, CLOSE, h),
        ("over_bin", bin2_hi,          q_home,     CLOSE, h),
        ("descend2", bin2_drop,        q_home,     CLOSE, h),
        ("release",  bin2_drop,        q_home,     OPEN,  h),
        ("retract",  bin2_hi,          q_home,     OPEN,  h),
    ]
    frames = [] if args.video else None
    for label, tp, tq, grip, steps in waypoints:
        obs = go_to(env, obs, tp, tq, grip, steps, pos_scale, rot_scale, args.render,
                    frames=frames, cam=args.camera)
        hp = env.sim.data.body_xpos[env.hammer_body_id]
        print(f"--- {label:9s} eef={np.round(obs['robot0_eef_pos'],3)} "
              f"hammer={np.round(hp,3)} success={env._check_success()}")

    # settle
    for i in range(40):
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, OPEN]))
        if args.render:
            env.render()
        if frames is not None and i % 2 == 0:
            frames.append(_grab_frame(env, args.camera, 480, 640))
    hp = env.sim.data.body_xpos[env.hammer_body_id]
    print(f"\nFINAL hammer pos: {np.round(hp,3)}  SUCCESS: {env._check_success()}")

    if frames:
        import imageio
        path = args.video
        try:
            imageio.mimsave(path, frames, fps=20)
        except Exception as e:
            # ffmpeg (mp4) unavailable -> fall back to gif
            path = os.path.splitext(path)[0] + ".gif"
            imageio.mimsave(path, frames, fps=20)
            print(f"(mp4 writer unavailable: {e}; wrote gif instead)")
        print(f"saved {len(frames)} frames -> {path}")

    env.close()


if __name__ == "__main__":
    main()
