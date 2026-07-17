#!/usr/bin/env python3
"""Convert RoboLab rigid-object USDs (single mesh + OmniPBR material +
PhysicsRigidBodyAPI/PhysicsMaterialAPI, e.g. assets/objects/handal/*.usd)
into standalone MuJoCo MJCF assets.

Each source USD becomes a self-contained directory:
  <dst>/<name>/<name>.xml       - MJCF model (one free body, mesh geom)
  <dst>/<name>/meshes/<name>.obj - triangle mesh with per-vertex UVs
  <dst>/<name>/textures/<tex>.png - copy of the diffuse texture

Assumes exactly one Mesh prim, an identity-transform root Xform, and
triangulated faces with vertex-interpolated `primvars:st` UVs, which holds
for every object currently under assets/objects/handal/.

Usage: usd_to_mjcf.py --src assets/objects/handal --dst assets/objects/handal/mujoco
       usd_to_mjcf.py --src assets/objects/handal/hammer.usd --dst /tmp/out
"""
import argparse
import glob
import os
import shutil

import numpy as np
from pxr import Usd, UsdGeom


def find_prims_by_type(stage, type_name):
    return [p for p in stage.Traverse() if p.GetTypeName() == type_name]


def load_object(usd_path):
    stage = Usd.Stage.Open(usd_path)
    root = [p for p in find_prims_by_type(stage, "Xform") if p.GetParent().GetPath() == "/"][0]
    mesh_prim = find_prims_by_type(stage, "Mesh")[0]
    mat_prim = next(p for p in stage.Traverse() if p.GetName() == "OmniPBR")
    phys_mat = stage.GetPrimAtPath(root.GetPath().AppendChild("physics_material"))

    mesh = UsdGeom.Mesh(mesh_prim)
    points = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
    counts = mesh.GetFaceVertexCountsAttr().Get()
    if any(c != 3 for c in counts):
        raise ValueError(f"{usd_path}: non-triangulated face found")
    indices = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64).reshape(-1, 3)

    uv_primvar = UsdGeom.PrimvarsAPI(mesh_prim).GetPrimvar("st")
    uvs = np.array(uv_primvar.Get(), dtype=np.float64)
    if uv_primvar.GetInterpolation() != "vertex" or len(uvs) != len(points):
        raise ValueError(f"{usd_path}: expected per-vertex UVs matching point count")

    xf = UsdGeom.Xformable(mesh_prim)
    translate = np.zeros(3)
    rotate_zyx = np.zeros(3)
    scale = np.ones(3)
    for op in xf.GetOrderedXformOps():
        name, val = op.GetOpName(), op.Get()
        if name == "xformOp:translate":
            translate = np.array(val, dtype=np.float64)
        elif name == "xformOp:rotateZYX":
            rotate_zyx = np.array(val, dtype=np.float64)
        elif name == "xformOp:scale":
            scale = np.array(val, dtype=np.float64)

    points = bake_zyx_transform(points, translate, rotate_zyx, scale)

    texture_path = str(mat_prim.GetAttribute("inputs:diffuse_texture").Get()).strip("@")
    texture_path = os.path.normpath(os.path.join(os.path.dirname(usd_path), texture_path))

    mass = float(root.GetAttribute("physics:mass").Get())
    static_friction = float(phys_mat.GetAttribute("physics:staticFriction").Get())
    dynamic_friction = float(phys_mat.GetAttribute("physics:dynamicFriction").Get())
    description = root.GetAttribute("description").Get()

    return {
        "name": os.path.splitext(os.path.basename(usd_path))[0],
        "points": points,
        "indices": indices,
        "uvs": uvs,
        "texture_path": texture_path,
        "mass": mass,
        "friction": (static_friction + dynamic_friction) / 2.0,
        "description": description,
    }


def bake_zyx_transform(points, translate, rotate_zyx_deg, scale):
    """USD xformOpOrder [translate, rotateZYX, scale] applied right-to-left
    per-point: p' = translate + R_z @ R_y @ R_x @ (scale * p)."""
    rx, ry, rz = np.radians(rotate_zyx_deg)

    def rot_x(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    def rot_y(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    def rot_z(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    r = rot_z(rz) @ rot_y(ry) @ rot_x(rx)
    return (points * scale) @ r.T + translate


def write_obj(path, points, indices, uvs):
    with open(path, "w") as f:
        for p in points:
            f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        for uv in uvs:
            f.write(f"vt {uv[0]:.6f} {uv[1]:.6f}\n")
        for tri in indices:
            i, j, k = tri + 1
            f.write(f"f {i}/{i} {j}/{j} {k}/{k}\n")


def write_mjcf(path, obj):
    name = obj["name"]
    tex_name = os.path.basename(obj["texture_path"])
    xml = f"""<mujoco model="{name}">
  <!-- {obj["description"]} -->
  <compiler angle="radian" meshdir="meshes" texturedir="textures" autolimits="true"/>

  <asset>
    <texture name="{name}_tex" type="2d" file="{tex_name}"/>
    <material name="{name}_mat" texture="{name}_tex" specular="0.2" shininess="0.1"/>
    <mesh name="{name}" file="{name}.obj"/>
  </asset>

  <worldbody>
    <body name="{name}">
      <freejoint/>
      <geom type="mesh" mesh="{name}" material="{name}_mat" mass="{obj["mass"]:.6f}"
            friction="{obj["friction"]:.3f} 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>
"""
    with open(path, "w") as f:
        f.write(xml)


def write_mjcf_robosuite(path, obj):
    """MJCF in the layout robosuite's ``MujocoXMLObject`` requires:

    * the collision geom inside a nested ``<body name="object">``,
    * ``bottom_site`` / ``top_site`` / ``horizontal_radius_site`` on the outer
      body (robosuite reads placement extents from these),
    * no freejoint (robosuite adds one itself), and
    * asset paths relative to the xml's folder -- robosuite rewrites ``file=``
      to an absolute path off that folder and ignores ``<compiler meshdir=...>``,
      so the directory has to be part of ``file`` itself.

    The geom is shifted by -AABB-center so the body origin sits at the object's
    center, which keeps the free-joint pose and the OBB grasp well behaved.
    """
    name = obj["name"]
    tex_name = os.path.basename(obj["texture_path"])
    pts = obj["points"]
    center = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
    local = pts - center
    lo_z, hi_z = float(local[:, 2].min()), float(local[:, 2].max())
    radius = float(np.linalg.norm(local[:, :2], axis=1).max())

    xml = f"""<mujoco model="{name}">
  <!-- {obj["description"]} -->
  <asset>
    <texture name="{name}_tex" type="2d" file="textures/{tex_name}"/>
    <material name="{name}_mat" texture="{name}_tex" specular="0.2" shininess="0.1"/>
    <mesh name="{name}_mesh" file="meshes/{name}.obj"/>
  </asset>

  <worldbody>
    <body>
      <body name="object">
        <geom pos="{-center[0]:.6f} {-center[1]:.6f} {-center[2]:.6f}" type="mesh" mesh="{name}_mesh"
              material="{name}_mat" mass="{obj["mass"]:.6f}" group="0" condim="4"
              friction="{obj["friction"]:.3f} 0.005 0.0001"
              solimp="0.998 0.998 0.001" solref="0.001 1"/>
      </body>
      <site name="bottom_site" pos="0 0 {lo_z:.6f}" rgba="0 0 0 0" size="0.005"/>
      <site name="top_site" pos="0 0 {hi_z:.6f}" rgba="0 0 0 0" size="0.005"/>
      <site name="horizontal_radius_site" pos="{radius:.6f} 0 0" rgba="0 0 0 0" size="0.005"/>
    </body>
  </worldbody>
</mujoco>
"""
    with open(path, "w") as f:
        f.write(xml)


def convert_one(usd_path, dst_root, flavor="standalone"):
    obj = load_object(usd_path)
    name = obj["name"]
    out_dir = os.path.join(dst_root, name)
    os.makedirs(os.path.join(out_dir, "meshes"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "textures"), exist_ok=True)

    write_obj(os.path.join(out_dir, "meshes", f"{name}.obj"), obj["points"], obj["indices"], obj["uvs"])
    shutil.copy(obj["texture_path"], os.path.join(out_dir, "textures", os.path.basename(obj["texture_path"])))
    writer = write_mjcf_robosuite if flavor == "robosuite" else write_mjcf
    writer(os.path.join(out_dir, f"{name}.xml"), obj)
    return out_dir


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", required=True, help="A single object .usd file or a directory containing them.")
    p.add_argument("--dst", required=True, help="Output directory for converted MJCF assets.")
    p.add_argument(
        "--flavor",
        choices=["standalone", "robosuite"],
        default="standalone",
        help="standalone: one free body, loadable directly by mujoco. "
        "robosuite: layout required by robosuite's MujocoXMLObject.",
    )
    args = p.parse_args()

    if os.path.isdir(args.src):
        usd_files = sorted(glob.glob(os.path.join(args.src, "*.usd")))
    else:
        usd_files = [args.src]

    for usd_path in usd_files:
        out_dir = convert_one(usd_path, args.dst, flavor=args.flavor)
        print(f"{usd_path} -> {out_dir}")


if __name__ == "__main__":
    main()
