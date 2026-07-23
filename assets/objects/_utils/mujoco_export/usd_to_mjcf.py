#!/usr/bin/env python3
"""Convert RoboLab rigid-object USDs (PhysicsRigidBodyAPI, one or more Mesh
prims, e.g. assets/objects/handal/*.usd) into standalone MuJoCo MJCF assets.

Each source USD becomes a self-contained directory:
  <dst>/<name>/<name>.xml       - MJCF model (one free body, one geom per Mesh)
  <dst>/<name>/meshes/*.obj      - triangle meshes, with per-vertex UVs if present
  <dst>/<name>/textures/<tex>.png - copy of the diffuse texture, if any

Two source shapes are handled:

  * **Textured single mesh** (handal, ycb): one Mesh prim with a `OmniPBR`
    shader and vertex-interpolated `primvars:st` UVs -> one textured geom.
  * **Untextured multi-mesh** (assets/objects/robosuite/round_nut): several Mesh
    prims carrying `primvars:displayColor` and no material -> one flat-coloured
    geom each. Keeping the prims separate matters: MuJoCo takes the *convex
    hull* of a mesh geom for collision, so merging the round nut's nine boxes
    into one mesh would fill in the hole its handle is meant to hook through.

Faces may be triangles or quads (fan-triangulated here); the root Xform is
assumed to have an identity transform.

Usage: usd_to_mjcf.py --src assets/objects/handal --dst assets/objects/handal/mujoco
       usd_to_mjcf.py --src assets/objects/handal/hammer.usd --dst /tmp/out
"""
import argparse
import glob
import os
import shutil

import numpy as np
from pxr import Usd, UsdGeom


# Sliding friction for USDs that declare no `physics_material` prim (the
# untextured multi-mesh objects). MuJoCo's own default, so the object behaves as
# a plain MJCF geom would rather than inheriting a handal tool's grippier 2.0.
DEFAULT_FRICTION = 1.0
DEFAULT_COLOR = (0.5, 0.5, 0.5)


def find_prims_by_type(stage, type_name):
    return [p for p in stage.Traverse() if p.GetTypeName() == type_name]


def load_part(usd_path, mesh_prim):
    """One Mesh prim -> points (transform baked in), triangles, UVs, colour."""
    mesh = UsdGeom.Mesh(mesh_prim)
    points = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
    counts = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    flat = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    indices = triangulate(usd_path, counts, flat)

    uv_primvar = UsdGeom.PrimvarsAPI(mesh_prim).GetPrimvar("st")
    uvs = None
    if uv_primvar:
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

    color = UsdGeom.Gprim(mesh_prim).GetDisplayColorAttr().Get()
    return {
        "name": mesh_prim.GetName(),
        "points": bake_zyx_transform(points, translate, rotate_zyx, scale),
        "indices": indices,
        "uvs": uvs,
        "color": tuple(color[0]) if color else DEFAULT_COLOR,
    }


def triangulate(usd_path, counts, flat_indices):
    """Fan-triangulate a USD face-vertex stream. Convex faces only, which holds
    for the box and quad-sphere sources here."""
    tris = []
    off = 0
    for c in counts:
        if c < 3:
            raise ValueError(f"{usd_path}: degenerate face with {c} vertices")
        face = flat_indices[off : off + c]
        tris.extend([face[0], face[i], face[i + 1]] for i in range(1, c - 1))
        off += c
    return np.array(tris, dtype=np.int64)


def load_object(usd_path, scale=1.0):
    stage = Usd.Stage.Open(usd_path)
    root = [p for p in find_prims_by_type(stage, "Xform") if p.GetParent().GetPath() == "/"][0]
    mesh_prims = find_prims_by_type(stage, "Mesh")
    if not mesh_prims:
        raise ValueError(f"{usd_path}: no Mesh prim found")
    mat_prim = next((p for p in stage.Traverse() if p.GetName() == "OmniPBR"), None)
    phys_mat = stage.GetPrimAtPath(root.GetPath().AppendChild("physics_material"))

    parts = [load_part(usd_path, p) for p in mesh_prims]

    texture_path = None
    if mat_prim is not None:
        texture_path = str(mat_prim.GetAttribute("inputs:diffuse_texture").Get()).strip("@")
        texture_path = os.path.normpath(os.path.join(os.path.dirname(usd_path), texture_path))
    elif len(parts) == 1 and parts[0]["uvs"] is not None:
        raise ValueError(f"{usd_path}: mesh carries UVs but no OmniPBR shader to texture it")

    friction = DEFAULT_FRICTION
    if phys_mat.IsValid():
        static_friction = float(phys_mat.GetAttribute("physics:staticFriction").Get())
        dynamic_friction = float(phys_mat.GetAttribute("physics:dynamicFriction").Get())
        friction = (static_friction + dynamic_friction) / 2.0

    return {
        "name": os.path.splitext(os.path.basename(usd_path))[0],
        "parts": parts,
        "scale": scale,
        # Scaled: everything measured off this (body center, sites, density) has
        # to describe the object as it will appear, not as the OBJ stores it.
        "points": np.concatenate([p["points"] for p in parts]) * scale,
        "texture_path": texture_path,
        "mass": float(root.GetAttribute("physics:mass").Get()),
        "friction": friction,
        "description": root.GetAttribute("description").Get() or "",
    }


def mesh_volume(points, indices):
    """Signed volume of a closed triangle mesh (divergence theorem)."""
    a, b, c = points[indices[:, 0]], points[indices[:, 1]], points[indices[:, 2]]
    return abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)


def part_density(obj):
    """Density that makes the geoms sum to the USD's declared mass.

    A multi-geom body cannot use a per-geom ``mass=``: MuJoCo would give *each*
    geom that mass and the body would come out N times too heavy. A shared
    density instead splits the mass across the parts in proportion to their
    volume, which is what a solid object of uniform material does anyway.
    """
    total = sum(mesh_volume(p["points"] * obj["scale"], p["indices"]) for p in obj["parts"])
    return obj["mass"] / total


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
        for uv in uvs if uvs is not None else []:
            f.write(f"vt {uv[0]:.6f} {uv[1]:.6f}\n")
        for tri in indices:
            i, j, k = tri + 1
            if uvs is None:
                f.write(f"f {i} {j} {k}\n")
            else:
                f.write(f"f {i}/{i} {j}/{j} {k}/{k}\n")


def mesh_stem(obj, part):
    """OBJ / mesh-asset stem. Single-part objects keep the bare object name, so
    re-running the converter over handal/ and ycb/ reproduces those files."""
    return obj["name"] if len(obj["parts"]) == 1 else f"{obj['name']}_{part['name']}"


def geom_appearance(obj, part):
    """`material=` for a textured object, `rgba=` from displayColor otherwise."""
    if obj["texture_path"] is not None:
        return f'material="{obj["name"]}_mat"'
    r, g, b = part["color"]
    return f'rgba="{r:.3f} {g:.3f} {b:.3f} 1"'


def geom_weight(obj):
    """Per-geom `mass=` for a lone geom, shared `density=` when there are several
    (see part_density)."""
    if len(obj["parts"]) == 1:
        return f'mass="{obj["mass"]:.6f}"'
    return f'density="{part_density(obj):.3f}"'


def asset_lines(obj, subdirs, mesh_suffix):
    """<asset> children. `subdirs` prefixes the file paths -- empty for the
    standalone flavor, which sets them via <compiler meshdir/texturedir>."""
    tex_dir, mesh_dir = subdirs
    lines = []
    if obj["texture_path"] is not None:
        name, tex = obj["name"], os.path.basename(obj["texture_path"])
        lines.append(f'<texture name="{name}_tex" type="2d" file="{tex_dir}{tex}"/>')
        lines.append(
            f'<material name="{name}_mat" texture="{name}_tex" specular="0.2" shininess="0.1"/>'
        )
    s = obj["scale"]
    scale = "" if s == 1.0 else ' scale="{0:g} {0:g} {0:g}"'.format(s)
    for part in obj["parts"]:
        stem = mesh_stem(obj, part)
        lines.append(f'<mesh name="{stem}{mesh_suffix}" file="{mesh_dir}{stem}.obj"{scale}/>')
    return lines


def indent_block(lines, spaces):
    return ("\n" + " " * spaces).join(lines)


def header_comment(obj):
    """The object's USD `description`, if it has one (the hand-written USDs
    under assets/objects/robosuite/ carry their notes in the file itself)."""
    return f'  <!-- {obj["description"]} -->\n' if obj["description"] else ""


def write_mjcf(path, obj):
    geoms = [
        f'<geom type="mesh" mesh="{mesh_stem(obj, p)}" {geom_appearance(obj, p)} '
        f'{geom_weight(obj)}\n            friction="{obj["friction"]:.3f} 0.005 0.0001"/>'
        for p in obj["parts"]
    ]
    xml = f"""<mujoco model="{obj["name"]}">
{header_comment(obj)}  <compiler angle="radian" meshdir="meshes" texturedir="textures" autolimits="true"/>

  <asset>
    {indent_block(asset_lines(obj, ("", ""), ""), 4)}
  </asset>

  <worldbody>
    <body name="{obj["name"]}">
      <freejoint/>
      {indent_block(geoms, 6)}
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

    The geoms are shifted by -AABB-center so the body origin sits at the
    object's center, which keeps the free-joint pose and the OBB grasp well
    behaved. All parts share that one shift, so their relative layout survives.
    """
    name = obj["name"]
    pts = obj["points"]
    center = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
    local = pts - center
    lo_z, hi_z = float(local[:, 2].min()), float(local[:, 2].max())
    radius = float(np.linalg.norm(local[:, :2], axis=1).max())

    geoms = [
        f'<geom pos="{-center[0]:.6f} {-center[1]:.6f} {-center[2]:.6f}" type="mesh" '
        f'mesh="{mesh_stem(obj, p)}_mesh"\n              {geom_appearance(obj, p)} '
        f'{geom_weight(obj)} group="0" condim="4"\n'
        f'              friction="{obj["friction"]:.3f} 0.005 0.0001"\n'
        f'              solimp="0.998 0.998 0.001" solref="0.001 1"/>'
        for p in obj["parts"]
    ]
    xml = f"""<mujoco model="{name}">
{header_comment(obj)}  <asset>
    {indent_block(asset_lines(obj, ("textures/", "meshes/"), "_mesh"), 4)}
  </asset>

  <worldbody>
    <body>
      <body name="object">
        {indent_block(geoms, 8)}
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


def convert_one(usd_path, dst_root, flavor="standalone", scale=1.0):
    obj = load_object(usd_path, scale=scale)
    name = obj["name"]
    out_dir = os.path.join(dst_root, name)
    os.makedirs(os.path.join(out_dir, "meshes"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "textures"), exist_ok=True)

    for part in obj["parts"]:
        write_obj(
            os.path.join(out_dir, "meshes", f"{mesh_stem(obj, part)}.obj"),
            part["points"],
            part["indices"],
            part["uvs"],
        )
    if obj["texture_path"] is not None:
        shutil.copy(
            obj["texture_path"], os.path.join(out_dir, "textures", os.path.basename(obj["texture_path"]))
        )
    writer = write_mjcf_robosuite if flavor == "robosuite" else write_mjcf
    writer(os.path.join(out_dir, f"{name}.xml"), obj)
    return out_dir


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--src", required=True, help="A single object .usd/.usda file or a directory containing them."
    )
    p.add_argument("--dst", required=True, help="Output directory for converted MJCF assets.")
    p.add_argument(
        "--flavor",
        choices=["standalone", "robosuite"],
        default="standalone",
        help="standalone: one free body, loadable directly by mujoco. "
        "robosuite: layout required by robosuite's MujocoXMLObject.",
    )
    p.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Uniform scale, emitted as <mesh scale=...> so the OBJ stays a faithful copy of "
        "the USD mesh. Mass is left at the USD's declared value, matching how a scaled "
        "payload behaves in Isaac (PhysicsMassAPI is not rescaled).",
    )
    args = p.parse_args()

    if os.path.isdir(args.src):
        usd_files = sorted(
            glob.glob(os.path.join(args.src, "*.usd")) + glob.glob(os.path.join(args.src, "*.usda"))
        )
    else:
        usd_files = [args.src]

    for usd_path in usd_files:
        out_dir = convert_one(usd_path, args.dst, flavor=args.flavor, scale=args.scale)
        print(f"{usd_path} -> {out_dir}")


if __name__ == "__main__":
    main()
