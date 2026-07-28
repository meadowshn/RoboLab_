#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render a saved RoboLab trajectory to video, without Isaac Sim.

The normal way to get an episode video is to run the task with cameras enabled
and let the env record it. That is not available on this class of host: the RTX
renderer hard-crashes on data-center GPUs (A100/H100), taking the whole process
with it -- see the note at the top of ``render_usd_pyrender.py``. This is the
same rasterizer fallback applied to motion instead of a still: it replays the
``traj.npz`` that ``examples/run_osc_syringe_sharps_box.py`` (and its siblings)
save, and rasterizes each step with pyrender.

It renders the trajectory that was actually simulated, rather than re-simulating
anything -- the npz carries the world pose of every robot link and of the
manipulated object at every step, so there is nothing left to compute. What it
cannot show is anything absent from that log: other objects in the scene are
drawn at their rest pose, so if the arm knocks one over, the video will not know.

Geometry comes from the scene and robot USDs. Both are read in *body-local*
frames -- ``inv(body_world) @ prim_world`` at the USD's rest pose -- so that the
per-step world poses in the npz can be applied straight on top.

Usage (needs pxr, trimesh, pyrender, PyOpenGL -- the .venv-mujoco environment
from mujoco/README.md, not the Isaac .venv):

    PYOPENGL_PLATFORM=egl .venv-mujoco/bin/python \
        assets/scenes/_utils/render_traj_pyrender.py \
        --traj output/osc_syringe_sharps_box/traj.npz \
        --out output/osc_syringe_sharps_box/playback.mp4
"""
import argparse
import os
import shutil
import subprocess
import sys

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pyrender
import trimesh
from pxr import Usd, UsdGeom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from render_usd_pyrender import (  # noqa: E402
    AMBIENT, DISPLAY_GAMMA, FILL_INTENSITY, KEY_INTENSITY,
    _world_matrix, gprim_mesh, load_parts, look_at,
)

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

# Where each body name in the npz lives in the robot USD. The npz stores bare
# body names ('panda_link0', 'left_inner_finger'); the arm and the gripper sit
# under different parents, so a single prefix will not do.
ROBOT_PARENTS = ("/panda", "/panda/Gripper/Robotiq_2F_85")


def open_encoder(out_path, size, fps):
    """Pipe raw RGB frames to the system ffmpeg.

    ``robolab.core.utils.video_utils.VideoWriter`` is the usual writer, but it
    goes through imageio-ffmpeg, which is not installed in the pyrender
    environment this script runs under (see the venv note in the module
    docstring). The system ffmpeg the README already requires needs no extra
    package, and the encoder settings match VideoWriter's so the output plays
    in the same browsers.
    """
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found on PATH (see README: a system ffmpeg is required)")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "medium", "-crf", "20", "-movflags", "+faststart",
        out_path,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def quat_pose(pos, quat_wxyz):
    """4x4 world transform from an Isaac (position, wxyz quaternion) pair."""
    T = trimesh.transformations.quaternion_matrix(np.asarray(quat_wxyz, dtype=float))
    T[:3, 3] = pos
    return T


def load_body_meshes(usd_path, body_paths):
    """{body: [trimesh, ...]} with every mesh expressed in its body's local frame.

    A body's drawable geometry is whatever gprims sit beneath its prim. Baking
    ``inv(body_world) @ prim_world`` in at load time means each frame costs one
    ``set_pose`` per body rather than a vertex transform.
    """
    stage = Usd.Stage.Open(usd_path)
    asset_dir = os.path.dirname(os.path.abspath(usd_path))
    out = {}
    for body, path in body_paths.items():
        prim = stage.GetPrimAtPath(path)
        if not (prim and prim.IsValid()):
            raise SystemExit(f"{usd_path}: no prim at {path} (for body {body!r})")
        inv_body = np.linalg.inv(_world_matrix(prim))
        meshes = []
        # TraverseInstanceProxies, or the gripper renders as two floating
        # fingertips: most of the Robotiq's parts are USD instances, and a plain
        # PrimRange stops at the instance and never reaches the prototype's
        # Mesh. Instance proxies still answer ComputeLocalToWorldTransform, so
        # nothing else here has to change.
        for descendant in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            mesh = gprim_mesh(descendant, stage, asset_dir, inv_body @ _world_matrix(descendant))
            if mesh is not None:
                meshes.append(mesh)
        out[body] = meshes
    return out


def resolve_robot_paths(usd_path, body_names):
    """Map npz body names onto prim paths, checking each one exists."""
    stage = Usd.Stage.Open(usd_path)
    paths = {}
    for body in body_names:
        for parent in ROBOT_PARENTS:
            candidate = f"{parent}/{body}"
            if stage.GetPrimAtPath(candidate):
                paths[body] = candidate
                break
        else:
            raise SystemExit(f"{usd_path}: no prim for body {body!r} under {ROBOT_PARENTS}")
    return paths


def build_scene(static_parts, robot_meshes, object_meshes):
    """pyrender scene plus the nodes whose pose changes per frame.

    `object_meshes` is {object name: [trimesh, ...]}; the returned object nodes
    are keyed the same way. Kept separate from the robot's body nodes so an
    object sharing a name with a link cannot collide with it.
    """
    scene = pyrender.Scene(bg_color=[245, 245, 245, 255], ambient_light=[AMBIENT] * 3)

    def add(mesh, pose):
        pm = pyrender.Mesh.from_trimesh(mesh, smooth=False)
        for prim in pm.primitives:
            # See render_usd_pyrender.render_views: trimesh hands back
            # metallicFactor=1.0, which kills the diffuse term entirely.
            prim.material.metallicFactor = 0.0
        return scene.add(pm, pose=pose)

    for mesh, _ in static_parts:
        add(mesh, np.eye(4))
    body_nodes = {body: [add(m, np.eye(4)) for m in meshes] for body, meshes in robot_meshes.items()}
    object_nodes = {name: [add(m, np.eye(4)) for m in meshes]
                    for name, meshes in object_meshes.items()}
    return scene, body_nodes, object_nodes


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj", default=os.path.join(_REPO, "output/osc_syringe_sharps_box/traj.npz"))
    ap.add_argument("--scene", default=os.path.join(_REPO, "assets/scenes/vab/syringe_in_sharps_box.usda"))
    ap.add_argument("--robot", default=os.path.join(_REPO, "assets/robots/franka_robotiq_2f_85_flattened.usd"))
    ap.add_argument("--object", nargs="+", default=None,
                    help="prim name(s) under /world for the manipulated object(s), posed from "
                         "s_pos/s_quat. Defaults to the npz's `object_names` if it has one "
                         "(multi-object runs write it), else to a single 'syringe'.")
    ap.add_argument("--out", default=os.path.join(_REPO, "output/osc_syringe_sharps_box/playback.mp4"))
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--stride", type=int, default=1, help="render every Nth step")
    ap.add_argument("--end", type=int, default=None,
                    help="stop after this step. Worth setting: these demos keep stepping after the "
                         "task terminates, and what the arm does then is not part of the episode "
                         "(run_osc_syringe_sharps_box terminates on success ~step 423 of 540, and "
                         "the arm curls up on itself over the frames after it).")
    ap.add_argument("--size", type=int, nargs=2, default=(960, 720), metavar=("W", "H"))
    # The default camera sits opposite the arm rather than beside it. The Panda
    # posts the syringe reaching in +y, so a view from -y (azimuth about -68,
    # the natural mirror of render_usd_pyrender's stills) puts the wrist between
    # the lens and the box exactly when the syringe goes in, and the one moment
    # worth watching is hidden behind the gripper. From +y the arm reaches away
    # from the camera and the lid, the hole and the hanging syringe all stay
    # clear. The elevation is high enough to see into the hole without going so
    # top-down that the upright syringe foreshortens to a dot.
    #
    # To match the MuJoCo demo instead, which records robosuite's `frontview`
    # (`pos 1.6 0 1.45` in table_arena.xml -- square on from +x, looking back at
    # the arm and about 0.4 up for every 1.0 out):
    #
    #     --azimuth 0 --zoom 0.68 --elevation 0.40
    #
    # That view also keeps the wrist off the box, and the whole arm stays in
    # frame at full extension; going closer than zoom ~0.6 crops the elbow.
    ap.add_argument("--azimuth", type=float, default=60.0,
                    help="camera azimuth in degrees; 0 looks from +x, -90 from -y")
    ap.add_argument("--elevation", type=float, default=0.42,
                    help="camera height above the framed centre, in scene diagonals")
    ap.add_argument("--zoom", type=float, default=0.70,
                    help="camera distance in scene diagonals; smaller is closer")
    args = ap.parse_args()

    traj = np.load(args.traj, allow_pickle=True)
    body_names = [str(b) for b in traj["body_names"]]
    body_pos, body_quat = traj["body_pos"], traj["body_quat"]
    obj_pos, obj_quat = traj["s_pos"], traj["s_quat"]
    # Single-object runs log (T, 3) / (T, 4); multi-object runs log (T, N, 3) /
    # (T, N, 4) plus `object_names`. Normalise to the multi form so the rest of
    # this function has one case to handle, and older traj.npz files still play.
    if obj_pos.ndim == 2:
        obj_pos, obj_quat = obj_pos[:, None, :], obj_quat[:, None, :]
    if args.object is not None:
        objects = list(args.object)
    elif "object_names" in traj:
        objects = [str(o) for o in traj["object_names"]]
    else:
        objects = ["syringe"]
    if len(objects) != obj_pos.shape[1]:
        raise SystemExit(f"{args.traj}: logs {obj_pos.shape[1]} object pose track(s) but "
                         f"{len(objects)} object name(s) were given: {objects}")
    n_steps = len(body_pos) if args.end is None else min(args.end, len(body_pos))
    print(f"{args.traj}: {len(body_pos)} steps, {len(body_names)} bodies, "
          f"{len(objects)} moving object(s)"
          + (f" (rendering the first {n_steps})" if n_steps != len(body_pos) else ""))

    # The scene USD is authored in the same world frame the npz logs poses in
    # (verified: the sharps box sits at the same (x, y, z) in both), so static
    # props need no transform at all. The manipulated objects are the exception --
    # they are drawn from their own per-step poses, so drop the rest-pose copies.
    static_parts = [(m, g) for m, g in load_parts(args.scene) if g not in objects]
    print(f"scene: {len(static_parts)} static parts (excluding {', '.join(objects)})")

    object_meshes = load_body_meshes(args.scene, {o: f"/world/{o}" for o in objects})
    robot_meshes = load_body_meshes(args.robot, resolve_robot_paths(args.robot, body_names))
    print(f"robot: {sum(len(v) for v in robot_meshes.values())} meshes over {len(robot_meshes)} bodies; "
          f"objects: {sum(len(v) for v in object_meshes.values())} meshes")

    scene, body_nodes, object_nodes = build_scene(static_parts, robot_meshes, object_meshes)

    # Frame on where the action actually is: the props plus every pose the arm
    # and the object pass through. Framing on the static geometry alone crops
    # the arm at full extension.
    frame_pts = [m.vertices for m, g in static_parts if g not in ("world", "GroundPlane", "arena")]
    frame_pts += [body_pos[:n_steps].reshape(-1, 3), obj_pos[:n_steps].reshape(-1, 3)]

    pts = np.concatenate(frame_pts)
    lo, hi = pts.min(0), pts.max(0)
    center, diag = (lo + hi) / 2, float(np.linalg.norm(hi - lo))

    az = np.radians(args.azimuth)
    eye = center + diag * np.array([args.zoom * np.cos(az), args.zoom * np.sin(az), args.elevation])
    cam_pose = look_at(eye, center)
    scene.add(pyrender.PerspectiveCamera(yfov=np.pi / 4), pose=cam_pose)
    scene.add(pyrender.DirectionalLight(color=[1, 1, 1], intensity=KEY_INTENSITY),
              pose=look_at(center + diag * np.array([0.45, -0.35, 1.0]), center))
    scene.add(pyrender.DirectionalLight(color=[1, 1, 1], intensity=FILL_INTENSITY), pose=cam_pose)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    renderer = pyrender.OffscreenRenderer(*args.size)
    encoder = open_encoder(args.out, args.size, args.fps)
    try:
        for step in range(0, n_steps, args.stride):
            for i, body in enumerate(body_names):
                pose = quat_pose(body_pos[step, i], body_quat[step, i])
                for node in body_nodes[body]:
                    scene.set_pose(node, pose)
            for j, name in enumerate(objects):
                obj_pose = quat_pose(obj_pos[step, j], obj_quat[step, j])
                for node in object_nodes[name]:
                    scene.set_pose(node, obj_pose)

            color, _ = renderer.render(scene)
            color = (255.0 * np.power(color / 255.0, 1.0 / DISPLAY_GAMMA)).clip(0, 255).astype(np.uint8)
            encoder.stdin.write(color.tobytes())
            if step % (50 * args.stride) == 0:
                print(f"  step {step}/{n_steps}")
    finally:
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise SystemExit(f"ffmpeg exited {encoder.returncode}")
        renderer.delete()

    n_frames = len(range(0, n_steps, args.stride))
    print(f"wrote {args.out}  {n_frames} frames @ {args.fps} fps  ({n_frames / args.fps:.1f} s)")


if __name__ == "__main__":
    main()
