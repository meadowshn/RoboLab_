#!/usr/bin/env python3
"""Render preview screenshots of converted MJCF objects (see usd_to_mjcf.py)
for visual comparison against the Isaac-Sim-rendered thumbnails under
assets/objects/_images/<dataset>/. The camera auto-frames each object from
its mesh's own bounding box (a 3/4 view at ~2.2x the bounding radius) rather
than reusing Isaac Sim's fixed camera numbers, which are tuned to Isaac's own
object placement/scale and don't transfer directly to a fresh MJCF scene.
Runs entirely on CPU/software OpenGL, no NVIDIA GPU required.

Usage: render_preview.py --src assets/objects/handal/mujoco --dst /tmp/preview
"""
import argparse
import glob
import os

import mujoco
import numpy as np
from PIL import Image

RESOLUTION = (240, 240)
GROUND_MARGIN = 0.02

SCENE_TEMPLATE = """<mujoco model="preview">
  <compiler angle="radian"/>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.6 0.6 0.6" rgb2="0.7 0.7 0.7" width="128" height="128"/>
    <material name="ground_mat" texture="grid" texrepeat="4 4"/>
  </asset>
  <worldbody>
    <light pos="0.5 0.5 1" dir="-0.5 -0.5 -1" diffuse="1 1 1" directional="true"/>
    <geom name="ground" type="plane" size="1 1 0.01" pos="0 0 {ground_z}" material="ground_mat"/>
  </worldbody>
  <include file="{obj_xml}"/>
</mujoco>
"""


def render_one(obj_xml_path, out_path):
    scene_dir = os.path.dirname(os.path.abspath(obj_xml_path))
    scene_path = os.path.join(scene_dir, "_preview_scene.xml")

    # First load the object alone to measure its mesh bounding box, since the
    # ground plane needs to sit just below it and the camera needs to frame it.
    obj_model = mujoco.MjModel.from_xml_path(obj_xml_path)
    obj_data = mujoco.MjData(obj_model)
    mujoco.mj_forward(obj_model, obj_data)
    mesh_id = obj_model.geom_dataid[0]
    vert_start = obj_model.mesh_vertadr[mesh_id]
    vert_count = obj_model.mesh_vertnum[mesh_id]
    verts = obj_model.mesh_vert[vert_start:vert_start + vert_count]
    bbox_min, bbox_max = verts.min(axis=0), verts.max(axis=0)
    center = (bbox_min + bbox_max) / 2
    radius = float(np.linalg.norm(bbox_max - bbox_min) / 2)

    with open(scene_path, "w") as f:
        f.write(SCENE_TEMPLATE.format(ground_z=bbox_min[2] - GROUND_MARGIN, obj_xml=os.path.abspath(obj_xml_path)))
    try:
        model = mujoco.MjModel.from_xml_path(scene_path)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat = center
        cam.distance = radius * 2.2
        cam.azimuth = 130
        cam.elevation = -20

        renderer = mujoco.Renderer(model, height=RESOLUTION[1], width=RESOLUTION[0])
        renderer.update_scene(data, camera=cam)
        img = renderer.render()
        Image.fromarray(img).save(out_path)
    finally:
        os.remove(scene_path)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", required=True, help="Directory of converted objects (output of usd_to_mjcf.py).")
    p.add_argument("--dst", required=True, help="Output directory for preview PNGs.")
    args = p.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    for obj_xml in sorted(glob.glob(os.path.join(args.src, "*", "*.xml"))):
        name = os.path.splitext(os.path.basename(obj_xml))[0]
        out_path = os.path.join(args.dst, f"{name}.png")
        render_one(obj_xml, out_path)
        print(f"{obj_xml} -> {out_path}")


if __name__ == "__main__":
    main()
