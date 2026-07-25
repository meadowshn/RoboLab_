#!/usr/bin/env python3
"""Convert a downloaded model (zip / glb / gltf / obj / fbx / ply / stl) directly
into a MuJoCo MJCF asset, without going through USD.

Companion to `convert_sketchfab_to_usd.py`, which targets the Isaac/USD side. The
mesh preparation is deliberately identical -- Y-up to Z-up, uniform scale to
--target-size, bbox centred on the origin -- so the same source zip produces the
same geometry down either path.

Going direct matters for MuJoCo-bound assets. Routing a Sketchfab USD through
`../mujoco_export/usd_to_mjcf.py` is not equivalent: that script emits one geom
per Mesh prim and this importer's USD sibling writes *two* (`<name>_vis` and
`<name>_col`), so the object arrives with its collider overlapping its visual
mesh and, because it then has two parts, its mass redistributed by volume across
both. The shipped YCB/HANDAL USDs are single-mesh, which is why that path works
for them and not for these.

It also drops the dependency: this script needs only trimesh + numpy, where the
USD path needs `pxr` from the Isaac Sim extension cache.

Usage:
  python convert_sketchfab_to_mjcf.py SRC --name pipe_wrench \
      --target-size 0.25 --mass 0.9
"""
import argparse
import os
import shutil
import sys
import tempfile
import zipfile

import numpy as np
import trimesh

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([os.pardir] * 4)))

# Sliding friction. 2.0 matches the tools already in mujoco/tool_sort_env.py
# (ycb clamp and cordless_drill), so a new tool grips the gripper the same way
# the existing ones do rather than behaving like a different material.
FRICTION = 2.0
MASS = 0.05

MESH_EXTS = (".glb", ".gltf", ".obj", ".fbx", ".ply", ".stl", ".dae")
# Sketchfab zips bundle a Y-up glTF; OBJ exports from the same zip are Y-up too.
Y_UP_EXTS = (".glb", ".gltf", ".dae", ".fbx")
TEX_EXTS = (".png", ".jpg", ".jpeg")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("src", help="A .zip, a mesh file, or a directory containing one.")
    p.add_argument("--name", help="Asset name; output is <dst>/<name>/<name>.xml "
                   "(not needed with --list).")
    p.add_argument("--dataset", default="industrial",
                   help="Dataset folder the asset belongs to (default 'industrial').")
    p.add_argument("--dst", default=None,
                   help="Output dir. Defaults to <repo>/assets/objects/<dataset>/mujoco/, which is "
                        "the layout VAB-industrial resolves tool MJCFs from.")
    p.add_argument("--target-size", type=float, default=None,
                   help="Longest bbox dimension in metres. Mesh is uniformly scaled to match. "
                        "Omit only if the source is already in real-world metres.")
    p.add_argument("--scale", type=float, default=None,
                   help="Uniform scale factor applied to the source instead of --target-size. Use "
                        "this for a multi-tool pack: sizing each tool to its own --target-size "
                        "would discard the relative proportions the pack was authored with, so "
                        "derive one factor from a reference tool and pass it to all of them.")
    p.add_argument("--select", default=None, metavar="NAME",
                   help="Extract a single named mesh from a multi-mesh source (a tool pack). "
                        "Matched case-insensitively as a substring of the scene's geometry names. "
                        "Without it, every mesh in the source is merged into one object.")
    p.add_argument("--list", action="store_true",
                   help="List the source's meshes with their sizes and exit, without converting. "
                        "Use it to find the --select names in a pack.")
    p.add_argument("--up", choices=["y", "z"], default=None,
                   help="Source up-axis. Default: y for glb/gltf/dae/fbx, z otherwise.")
    p.add_argument("--rotate", default=None, metavar="RX,RY,RZ",
                   help="Extra XYZ rotation in degrees, applied after the up-axis fix and before "
                        "scaling/centring. Use this to bring the model into its natural rest pose, "
                        "e.g. '0,90,0' to lay an upright wrench flat.")
    p.add_argument("--mass", type=float, default=MASS, help=f"Body mass in kg (default {MASS}).")
    p.add_argument("--friction", type=float, default=FRICTION,
                   help=f"Sliding friction (default {FRICTION}).")
    p.add_argument("--texture", default=None,
                   help="Explicit diffuse texture path, when trimesh cannot recover one from the "
                        "source (a bare .obj with no .mtl, typically).")
    p.add_argument("--color", default=None, metavar="R,G,B",
                   help="Flat RGB colour (0-1 each), used when the source carries no texture -- an "
                        "STL or CAD export, typically. Overrides the material colour if the source "
                        "has one; ignored once a texture is in play.")
    p.add_argument("--tex-max-size", type=int, default=1024,
                   help="Downscale the texture so its longest side is at most this many pixels "
                        "(0 disables). Sketchfab ships 4K maps that cost ~7 MB each in git and "
                        "resolve to a handful of pixels in a sim camera. Default 1024.")
    p.add_argument("--collision", choices=["combined", "separate"], default="combined",
                   help="'combined' (default): one geom is both drawn and collided, matching every "
                        "shipped asset. 'separate': full-resolution visual geom plus a decimated "
                        "collision geom -- cheaper contacts on a dense mesh, at the cost of a "
                        "layout the existing assets do not use.")
    p.add_argument("--col-faces", type=int, default=4000,
                   help="Decimate the collision mesh to about this many faces (0 disables). "
                        "Only used with --collision separate.")
    p.add_argument("--max-faces", type=int, default=0,
                   help="Decimate the VISUAL mesh to about this many faces (0 disables). CAD/STL "
                        "exports arrive over-tessellated -- an 86k-tri box costs ~3 MB of OBJ that "
                        "no sim camera resolves. The collider is the convex hull either way, so this "
                        "changes only rendering and file size, not physics.")
    p.add_argument("--split", default=None, metavar="AXIS:POS[,AXIS:POS...]",
                   help="Cut the collider into convex pieces at these planes, e.g. 'x:-0.010'. "
                        "MuJoCo collides a mesh geom as its CONVEX HULL, so a tool with a thin "
                        "shaft or an opening (screwdriver, open-end wrench, pliers) is otherwise "
                        "collided as the solid blob spanning its extremes. Each piece becomes its "
                        "own geom, hulled independently. Implies --collision separate: the visual "
                        "geom stays the full-resolution textured mesh. Coordinates are in final "
                        "metres, measured from the centred origin.")
    p.add_argument("--flavor", choices=["robosuite", "standalone"], default="robosuite",
                   help="'robosuite' (default) emits the nested <body name='object'> + placement "
                        "sites that robosuite's MujocoXMLObject requires. 'standalone' emits a "
                        "plain freejoint body for loading in bare MuJoCo.")
    p.add_argument("--description", default=None, help="Written as a comment in the MJCF.")
    p.add_argument("--source-url", default=None, help="Source model URL, recorded in the MJCF.")
    p.add_argument("--author", default=None, help="Original author, recorded for attribution.")
    p.add_argument("--overwrite", action="store_true", help="Replace an existing output directory.")
    return p.parse_args()


def find_mesh_file(src, workdir):
    """Resolve `src` (zip / dir / file) to a single mesh path on disk."""
    if src.lower().endswith(".zip"):
        with zipfile.ZipFile(src) as z:
            z.extractall(workdir)
        src = workdir
    if os.path.isdir(src):
        hits = []
        for root, _, files in os.walk(src):
            for f in files:
                if f.lower().endswith(MESH_EXTS):
                    hits.append(os.path.join(root, f))
        if not hits:
            sys.exit(f"ERROR: no mesh file ({', '.join(MESH_EXTS)}) found under {src}")
        # Prefer glTF/GLB: Sketchfab's autoconverted glTF has textures + transforms baked sanely.
        hits.sort(key=lambda p: (MESH_EXTS.index(os.path.splitext(p)[1].lower()), len(p)))
        if len(hits) > 1:
            print(f"note        : {len(hits)} meshes found, using {os.path.relpath(hits[0], src)}")
        return hits[0]
    if not os.path.exists(src):
        sys.exit(f"ERROR: {src} does not exist")
    return src


def scene_parts(scene):
    """Every geometry in `scene` as (name, world-space mesh), node transform baked in."""
    out = []
    for node in scene.graph.nodes_geometry:
        transform, gname = scene.graph[node]
        out.append((gname, scene.geometry[gname].copy().apply_transform(transform)))
    return sorted(out, key=lambda kv: kv[0])


def list_parts(path):
    """Print the source's meshes and their sizes, for finding --select names."""
    loaded = trimesh.load(path, force="scene", process=False)
    parts = scene_parts(loaded) if isinstance(loaded, trimesh.Scene) else [("<single mesh>", loaded)]
    print(f"{len(parts)} mesh(es) in {os.path.basename(path)}\n")
    print(f"{'name':32s} {'verts':>7s} {'tris':>7s}   extents (source units)")
    for name, g in parts:
        e = g.extents
        print(f"{name:32s} {len(g.vertices):7d} {len(g.faces):7d}   "
              f"{e[0]:9.1f} x {e[1]:8.1f} x {e[2]:8.1f}")


def load_mesh(path, select=None):
    """Load `path` as a single Trimesh with node transforms applied.

    With `select`, only the matching geometry is taken -- a tool pack ships every
    tool in one glTF, and merging them would produce a single object welding all
    of them together.
    """
    loaded = trimesh.load(path, force="scene", process=False)
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            sys.exit(f"ERROR: {path} contains no geometry")
        parts = scene_parts(loaded)
        if select:
            hits = [(n, g) for n, g in parts if select.lower() in n.lower()]
            if not hits:
                sys.exit(f"ERROR: --select {select!r} matched none of: "
                         f"{', '.join(n for n, _ in parts)}")
            if len(hits) > 1:
                sys.exit(f"ERROR: --select {select!r} is ambiguous, matched: "
                         f"{', '.join(n for n, _ in hits)}")
            print(f"selected    : {hits[0][0]}")
            mesh = hits[0][1]
        else:
            if len(parts) > 1:
                print(f"WARNING: {len(parts)} meshes in source, merging them all into one object. "
                      f"Pass --select to extract just one, or --list to see them:\n"
                      f"         {', '.join(n for n, _ in parts)}", file=sys.stderr)
            mesh = trimesh.util.concatenate([g for _, g in parts])
    else:
        mesh = loaded
    if mesh.faces is None or len(mesh.faces) == 0:
        sys.exit(f"ERROR: {path} has no triangles")
    # STL stores three unshared vertices per triangle, so an 86k-tri box arrives as
    # 258k points. Merging is lossless here: trimesh keeps vertices that differ in
    # UV or normal split, so textured glTF is unaffected.
    mesh.merge_vertices()
    return mesh


def orient_and_scale(mesh, src_up, target_size, rotate=None, scale_factor=None):
    """Rotate to Z-up, apply `rotate`, scale, centre on the origin.

    Scale comes from `scale_factor` if given, else from fitting the longest bbox
    dimension to `target_size`.
    """
    v = np.asarray(mesh.vertices, dtype=np.float64)
    if src_up == "y":
        # Y-up -> Z-up: (x, y, z) -> (x, -z, y)
        v = np.column_stack([v[:, 0], -v[:, 2], v[:, 1]])
    if rotate:
        rx, ry, rz = (np.deg2rad(float(t)) for t in rotate.split(","))
        for ang, axis in ((rx, [1, 0, 0]), (ry, [0, 1, 0]), (rz, [0, 0, 1])):
            if ang:
                r = trimesh.transformations.rotation_matrix(ang, axis)[:3, :3]
                v = v @ r.T
    extent = v.max(axis=0) - v.min(axis=0)
    longest = float(extent.max())
    scale = 1.0
    if scale_factor:
        scale = scale_factor
        v = v * scale
    elif target_size:
        if longest <= 0:
            sys.exit("ERROR: degenerate mesh (zero extent)")
        scale = target_size / longest
        v = v * scale
    v = v - (v.max(axis=0) + v.min(axis=0)) / 2.0  # centre bbox on origin
    mesh.vertices = v
    return mesh, scale


def decimate(mesh, target_faces):
    """Best-effort decimation for the collision mesh; returns the input on failure.

    Failure is loud: a full-resolution collider still loads, so a silent fallback
    just means every scene using the asset pays the contact cost forever.
    """
    if not target_faces or len(mesh.faces) <= target_faces:
        return mesh
    errors = []
    for attempt in (
        lambda: mesh.simplify_quadric_decimation(face_count=target_faces),
        lambda: mesh.simplify_quadric_decimation(target_faces),
    ):
        try:
            out = attempt()
            if out is not None and len(out.faces) > 0:
                return out
        except Exception as e:
            errors.append(f"{type(e).__name__}: {e}")
            continue
    print(f"WARNING: collider decimation failed, keeping {len(mesh.faces)} tris.\n"
          f"         {'; '.join(dict.fromkeys(errors)) or 'no usable result'}\n"
          f"         `simplify_quadric_decimation` needs `fast_simplification` installed.",
          file=sys.stderr)
    return mesh


def split_convex(mesh, spec):
    """Cut `mesh` into pieces at the given axis-aligned planes.

    `spec` is 'x:-0.010' or 'x:-0.010,x:0.05'. Each region of the resulting plane
    arrangement is returned as the **convex hull** of the source vertices falling
    in it, plus the points where source edges cross its bounding planes (without
    those, a hull would stop at the last real vertex and leave a gap at the cut).

    Hulls rather than exact slices, deliberately: MuJoCo hulls a mesh geom for
    collision regardless, so the hull *is* what the geom physically becomes. Taking
    it here makes that explicit, and yields a closed watertight solid with a
    well-defined volume to apportion mass by. It also avoids trimesh's mesh
    slicer, which pulls in shapely and a triangulation engine to cap its output.
    """
    planes = []
    for token in spec.split(","):
        try:
            axis, pos = token.split(":")
            planes.append(("xyz".index(axis.strip().lower()), float(pos)))
        except (ValueError, IndexError):
            sys.exit(f"ERROR: bad --split token {token!r}; expected AXIS:POS, e.g. 'x:-0.010'")

    v = np.asarray(mesh.vertices, dtype=np.float64)
    edges = np.asarray(mesh.edges_unique, dtype=np.int64)
    side = np.column_stack([v[:, ax] - pos for ax, pos in planes])  # (n_verts, n_planes)

    # Where each source edge crosses each plane, so a hull reaches the cut face.
    crossings = []
    for k, (ax, pos) in enumerate(planes):
        a, b = side[edges[:, 0], k], side[edges[:, 1], k]
        hit = (a > 0) != (b > 0)
        if not hit.any():
            continue
        va, vb = v[edges[hit, 0]], v[edges[hit, 1]]
        t = (a[hit] / (a[hit] - b[hit]))[:, None]
        crossings.append(va + t * (vb - va))
    cross = np.vstack(crossings) if crossings else np.empty((0, 3))
    cross_side = np.column_stack([cross[:, ax] - pos for ax, pos in planes]) if len(cross) else \
        np.empty((0, len(planes)))

    pieces = []
    tol = 1e-9
    for signs in np.ndindex(*([2] * len(planes))):  # every region of the arrangement
        want = np.array([1 if s else -1 for s in signs])
        keep = np.all(side * want >= 0, axis=1)
        near = np.all(cross_side * want >= -tol, axis=1) if len(cross) else np.zeros(0, bool)
        pts = np.vstack([v[keep], cross[near]]) if len(cross) else v[keep]
        if len(pts) < 4:
            continue
        try:
            pieces.append(trimesh.PointCloud(pts).convex_hull)
        except Exception as e:
            print(f"WARNING: could not hull a --split region ({e}); skipping it.", file=sys.stderr)
    if len(pieces) < 2:
        sys.exit("ERROR: --split produced fewer than 2 pieces; check the plane is inside the mesh "
                 "(coordinates are in final metres from the centred origin).")
    return pieces


def piece_masses(pieces, total_mass):
    """Split `total_mass` across pieces by convex-hull volume.

    Hull volume, not mesh volume, because the hull is what MuJoCo actually
    collides and therefore what the geom physically is. Explicit per-geom mass
    rather than a shared density: MuJoCo derives a mesh geom's volume itself, so
    apportioning here is the only way the parts are guaranteed to sum to
    --mass.
    """
    vols = np.array([max(p.convex_hull.volume, 1e-12) for p in pieces], dtype=np.float64)
    return (vols / vols.sum()) * total_mass


def extract_texture(mesh, src_mesh_path, out_dir, explicit=None, max_size=1024, has_uvs=True):
    """Save the diffuse texture into <out_dir>/textures; return its basename or None."""
    tex_dir = os.path.join(out_dir, "textures")
    if explicit:
        if not os.path.exists(explicit):
            sys.exit(f"ERROR: --texture {explicit} does not exist")
        os.makedirs(tex_dir, exist_ok=True)
        out = os.path.join(tex_dir, os.path.basename(explicit))
        shutil.copy(explicit, out)
        _shrink(out, max_size)
        return os.path.basename(explicit)

    # No UVs means no way to map a texture onto the mesh -- an STL or CAD export.
    # Bailing here is also what stops the sibling-file search below from grabbing
    # an unrelated PNG that merely happens to sit next to the source file.
    if not has_uvs:
        return None

    mat = getattr(getattr(mesh, "visual", None), "material", None)
    img = None
    if mat is not None:
        img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    if img is not None:
        os.makedirs(tex_dir, exist_ok=True)
        try:
            out = os.path.join(tex_dir, "diffuse.png")
            img.convert("RGBA").save(out)
            _shrink(out, max_size)
            return "diffuse.png"
        except Exception as e:
            print(f"WARNING: could not save embedded texture ({e}); falling back to a file search.",
                  file=sys.stderr)

    # glTF sometimes references its texture as a sibling file rather than embedding it.
    # Sketchfab ships normal/metallicRoughness maps alongside baseColor and MuJoCo
    # uses only the diffuse one, so prefer a basecolor-looking name over the others.
    src_dir = os.path.dirname(os.path.abspath(src_mesh_path))
    hits = [os.path.join(r, f) for r, _, fs in os.walk(src_dir) for f in fs
            if f.lower().endswith(TEX_EXTS)]
    if hits:
        hits.sort(key=lambda p: (0 if any(k in os.path.basename(p).lower()
                                          for k in ("basecolor", "diffuse", "albedo")) else 1,
                                 os.path.basename(p).lower()))
        os.makedirs(tex_dir, exist_ok=True)
        out = os.path.join(tex_dir, os.path.basename(hits[0]))
        shutil.copy(hits[0], out)
        _shrink(out, max_size)
        print(f"note        : no embedded texture; using sibling file {os.path.basename(hits[0])}")
        return os.path.basename(hits[0])
    return None


def _shrink(path, max_size):
    """Downscale a texture in place so its longest side is <= max_size."""
    if not max_size:
        return
    try:
        from PIL import Image
    except ImportError:
        return
    with Image.open(path) as im:
        if max(im.size) <= max_size:
            return
        before = max(im.size)
        im.thumbnail((max_size, max_size), Image.LANCZOS)
        im.save(path)
    print(f"note        : texture downscaled {before}px -> {max_size}px "
          f"({os.path.getsize(path) / 1e6:.1f} MB)")


def base_color(mesh):
    """Flat RGB fallback for an untextured mesh, from its material if it has one."""
    mat = getattr(getattr(mesh, "visual", None), "material", None)
    factor = getattr(mat, "baseColorFactor", None) if mat is not None else None
    if factor is not None and len(factor) >= 3:
        return tuple(float(c) / 255.0 if max(factor) > 1.0 else float(c) for c in factor[:3])
    return (0.5, 0.5, 0.5)


def write_obj(path, mesh, uvs):
    with open(path, "w") as f:
        for p in mesh.vertices:
            f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        for uv in uvs if uvs is not None else []:
            f.write(f"vt {uv[0]:.6f} {uv[1]:.6f}\n")
        for tri in mesh.faces:
            i, j, k = np.asarray(tri) + 1
            if uvs is None:
                f.write(f"f {i} {j} {k}\n")
            else:
                f.write(f"f {i}/{i} {j}/{j} {k}/{k}\n")


def provenance(a):
    """Attribution comment. CC-BY source models must stay attributable in-repo."""
    bits = [b for b in (
        a.description,
        f"Author: {a.author}" if a.author else None,
        f"Source: {a.source_url}" if a.source_url else None,
    ) if b]
    return "".join(f"  <!-- {b} -->\n" for b in bits)


def asset_block(name, tex, parts, subdirs=("textures/", "meshes/")):
    """<asset> children. `subdirs` prefixes the file paths -- empty for the
    standalone flavor, which sets them via <compiler meshdir/texturedir>."""
    tex_dir, mesh_dir = subdirs
    lines = []
    if tex:
        lines.append(f'<texture name="{name}_tex" type="2d" file="{tex_dir}{tex}"/>')
        lines.append(f'<material name="{name}_mat" texture="{name}_tex" '
                     f'specular="0.2" shininess="0.1"/>')
    for stem in parts:
        lines.append(f'<mesh name="{stem}_mesh" file="{mesh_dir}{stem}.obj"/>')
    return ("\n" + " " * 4).join(lines)


def appearance(name, tex, rgba, textured=True):
    """`material=` for the textured geom, flat `rgba=` otherwise.

    Collision pieces pass textured=False: slicing does not carry UVs through, so
    binding them to the texture would sample garbage.

    They are also written fully transparent, which is load-bearing rather than
    cosmetic. robosuite's ``MujocoXMLObject(..., duplicate_collision_geoms=True)``
    -- how VAB-industrial's tool_sort_env builds every object -- mirrors each
    collision geom into a *visual* one. With an opaque collider that paints the
    convex hulls over the textured mesh. Alpha is ignored by the contact solver,
    so nothing physical changes.
    """
    if tex and textured:
        return f'material="{name}_mat"'
    r, g, b = rgba
    return f'rgba="{r:.3f} {g:.3f} {b:.3f} {1 if textured else 0}"'


def write_mjcf_robosuite(path, name, tex, rgba, friction, verts, parts, header):
    """MJCF in the layout robosuite's ``MujocoXMLObject`` requires:

    * the collision geom inside a nested ``<body name="object">``,
    * ``bottom_site`` / ``top_site`` / ``horizontal_radius_site`` on the outer body
      (robosuite reads placement extents from these),
    * no freejoint (robosuite adds one itself), and
    * asset paths relative to the xml's folder -- robosuite rewrites ``file=`` to an
      absolute path off that folder and ignores ``<compiler meshdir=...>``.

    Matches assets/objects/ycb/mujoco/*/*.xml, which is what tool_sort_env.py loads.
    """
    lo_z, hi_z = float(verts[:, 2].min()), float(verts[:, 2].max())
    radius = float(np.linalg.norm(verts[:, :2], axis=1).max())
    # Shift geoms by -AABB-centre so the body origin sits at the object's centre,
    # matching assets/objects/ycb/mujoco/*/*.xml. The importer already centres the
    # mesh, so this is identity -- it is written out anyway to keep the emitted
    # MJCF byte-comparable with those files.
    centre = (verts.min(axis=0) + verts.max(axis=0)) / 2.0
    pos = f'pos="{-centre[0]:.6f} {-centre[1]:.6f} {-centre[2]:.6f}" '

    has_visual = any(not c for _, c, _ in parts)
    geoms = []
    for stem, is_col, part_mass in parts:
        if is_col:
            geoms.append(
                f'<geom {pos}type="mesh" mesh="{stem}_mesh"\n'
                f'              {appearance(name, tex, rgba, not has_visual)} mass="{part_mass:.6f}" '
                f'group="0" condim="4"\n'
                f'              friction="{friction:.3f} 0.005 0.0001"\n'
                f'              solimp="0.998 0.998 0.001" solref="0.001 1"/>'
            )
        else:
            # Drawn only: no contacts, and density 0 so it contributes no inertia.
            geoms.append(
                f'<geom {pos}type="mesh" mesh="{stem}_mesh"\n'
                f'              {appearance(name, tex, rgba)} density="0" '
                f'group="1" contype="0" conaffinity="0"/>'
            )

    body = ("\n" + " " * 8).join(geoms)
    xml = f"""<mujoco model="{name}">
{header}  <asset>
    {asset_block(name, tex, [s for s, _, _ in parts])}
  </asset>

  <worldbody>
    <body>
      <body name="object">
        {body}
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


def write_mjcf_standalone(path, name, tex, rgba, friction, verts, parts, header):
    """Plain free-floating body, for loading the asset in bare MuJoCo."""
    has_visual = any(not c for _, c, _ in parts)
    geoms = []
    for stem, is_col, part_mass in parts:
        if is_col:
            geoms.append(f'<geom type="mesh" mesh="{stem}_mesh" '
                         f'{appearance(name, tex, rgba, not has_visual)} '
                         f'mass="{part_mass:.6f}"\n            '
                         f'friction="{friction:.3f} 0.005 0.0001"/>')
        else:
            geoms.append(f'<geom type="mesh" mesh="{stem}_mesh" {appearance(name, tex, rgba)} '
                         f'density="0" contype="0" conaffinity="0" group="1"/>')

    assets = asset_block(name, tex, [s for s, _, _ in parts], subdirs=("", ""))
    body = ("\n" + " " * 6).join(geoms)
    xml = f"""<mujoco model="{name}">
{header}  <compiler angle="radian" meshdir="meshes" texturedir="textures" autolimits="true"/>

  <asset>
    {assets}
  </asset>

  <worldbody>
    <body name="{name}">
      <freejoint/>
      {body}
    </body>
  </worldbody>
</mujoco>
"""
    with open(path, "w") as f:
        f.write(xml)


def main():
    a = parse_args()
    if a.target_size and a.scale:
        sys.exit("ERROR: pass --target-size or --scale, not both.")
    if not a.list and not a.name:
        sys.exit("ERROR: --name is required (omit it only with --list).")
    if a.list:
        with tempfile.TemporaryDirectory() as workdir:
            list_parts(find_mesh_file(a.src, workdir))
        return
    dst_root = a.dst or os.path.join(_REPO_ROOT, "assets", "objects", a.dataset, "mujoco")
    out_dir = os.path.join(dst_root, a.name)
    if os.path.exists(out_dir) and not a.overwrite:
        sys.exit(f"ERROR: {out_dir} exists (pass --overwrite)")
    os.makedirs(os.path.join(out_dir, "meshes"), exist_ok=True)

    with tempfile.TemporaryDirectory() as workdir:
        src_mesh = find_mesh_file(a.src, workdir)
        ext = os.path.splitext(src_mesh)[1].lower()
        src_up = a.up or ("y" if ext in Y_UP_EXTS else "z")
        print(f"source mesh : {os.path.basename(src_mesh)}")
        print(f"source up   : {src_up.upper()}-up")

        if a.list:
            list_parts(src_mesh)
            return
        mesh = load_mesh(src_mesh, a.select)
        raw_extent = mesh.extents
        uvs = None
        vis = getattr(mesh, "visual", None)
        if vis is not None and getattr(vis, "uv", None) is not None and len(vis.uv) == len(mesh.vertices):
            uvs = np.asarray(vis.uv, dtype=np.float64)

        mesh, scale = orient_and_scale(mesh, src_up, a.target_size, a.rotate, a.scale)
        rgba = base_color(mesh)
        if a.color:
            try:
                rgba = tuple(float(c) for c in a.color.split(","))
                assert len(rgba) == 3
            except (ValueError, AssertionError):
                sys.exit(f"ERROR: --color {a.color!r} must be three comma-separated 0-1 floats, "
                         f"e.g. '0.95,0.8,0.1'")
        # --color asks for a flat colour explicitly; don't also recover a texture,
        # which would win over it in appearance().
        if a.color:
            tex = None
        else:
            tex = extract_texture(mesh, src_mesh, out_dir, a.texture, a.tex_max_size,
                                  has_uvs=uvs is not None)

        if a.max_faces and len(mesh.faces) > a.max_faces:
            if uvs is not None:
                print("WARNING: --max-faces skipped -- the mesh is textured, and decimating would "
                      "break its per-vertex UVs.", file=sys.stderr)
            else:
                before = len(mesh.faces)
                mesh = decimate(mesh, a.max_faces)
                print(f"note        : visual decimated {before} -> {len(mesh.faces)} tris")

        separate = a.collision == "separate" or a.split
        pieces = split_convex(mesh, a.split) if a.split else (
            [decimate(mesh.copy(), a.col_faces)] if separate else [])

    if tex is None and uvs is not None:
        print("WARNING: mesh carries UVs but no texture was recovered; it will render as a flat "
              "colour. Pass --texture to supply one explicitly.", file=sys.stderr)

    ext_m = mesh.vertices.max(axis=0) - mesh.vertices.min(axis=0)
    print(f"raw extents : {np.round(raw_extent, 4).tolist()} (source units)")
    print(f"scale factor: {scale:.6g}")
    print(f"final extent: {np.round(ext_m, 4).tolist()} m  (X, Y, Z)")
    print(f"visual      : {len(mesh.vertices)} verts / {len(mesh.faces)} tris")
    print(f"texture     : {tex or 'none (flat colour)'}")

    # (mesh_stem, is_collision, mass). Combined: one geom does both jobs, as
    # every shipped asset does. Otherwise a drawn-only visual geom plus one or
    # more collision pieces, each hulled independently by MuJoCo.
    if not separate:
        parts = [(a.name, True, a.mass)]
        write_obj(os.path.join(out_dir, "meshes", f"{a.name}.obj"), mesh, uvs)
        print(f"collision   : convex hull of the visual mesh")
    else:
        masses = piece_masses(pieces, a.mass)
        parts = [(f"{a.name}_vis", False, 0.0)]
        write_obj(os.path.join(out_dir, "meshes", f"{a.name}_vis.obj"), mesh, uvs)
        for i, (piece, pm) in enumerate(zip(pieces, masses)):
            stem = f"{a.name}_col{i}" if len(pieces) > 1 else f"{a.name}_col"
            write_obj(os.path.join(out_dir, "meshes", f"{stem}.obj"), piece, None)
            parts.append((stem, True, pm))
            print(f"collision {i} : {len(piece.vertices):5d} verts / {len(piece.faces):5d} tris  "
                  f"hull {piece.convex_hull.volume * 1e6:7.1f} cm^3  mass {pm:.4f} kg")
    print(f"mass        : {a.mass} kg total")

    writer = write_mjcf_robosuite if a.flavor == "robosuite" else write_mjcf_standalone
    xml_path = os.path.join(out_dir, f"{a.name}.xml")
    writer(xml_path, a.name, tex, rgba, a.friction,
           np.asarray(mesh.vertices), parts, provenance(a))

    print(f"\nwrote {xml_path}")


if __name__ == "__main__":
    main()
