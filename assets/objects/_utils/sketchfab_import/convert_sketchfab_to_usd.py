#!/usr/bin/env python3
"""Convert a Sketchfab download (zip / glb / gltf / obj / fbx / ply / stl) into a
RoboLab object USD.

Physics schema and prim layout mirror the LIBERO/YCB assets: Z-up stage,
metersPerUnit=1.0, geometry centred on the origin, RigidBodyAPI+MassAPI on the
root Xform, separate `<name>_vis` / `<name>_col` meshes, and PhysX convex
decomposition on the collider.

Sketchfab meshes carry no reliable real-world unit, so scale is set explicitly:
--target-size gives the longest bounding-box dimension in metres (the mesh is
uniformly scaled to match). glTF/GLB are Y-up by convention and are rotated to
Z-up unless --up is overridden.

Usage:
  python convert_sketchfab_to_usd.py SRC --name syringe --dataset sketchfab \
      --target-size 0.145 --class-name syringe
"""
import argparse
import os
import shutil
import sys
import tempfile
import zipfile

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([os.pardir] * 4)))

# Physics defaults, matching assets/objects/_utils/libero_import/convert_rigid_to_usd.py
MASS, SF, DF, REST = 0.05, 5.0, 5.0, 0.1

MESH_EXTS = (".glb", ".gltf", ".obj", ".fbx", ".ply", ".stl", ".dae")
# Sketchfab zips bundle a Y-up glTF; OBJ exports from the same zip are Y-up too.
Y_UP_EXTS = (".glb", ".gltf", ".dae", ".fbx")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("src", help="Sketchfab .zip, or a mesh file, or a directory containing one.")
    p.add_argument("--name", required=True, help="Asset name; output is <dst>/<name>.usd")
    p.add_argument("--dataset", default="sketchfab", help="`dataset` attribute written on the root prim.")
    p.add_argument("--class-name", default=None, help="`class` attribute (semantic label). Defaults to --name.")
    p.add_argument("--description", default=None,
                   help="`description` attribute on the root prim (required by docs/objects.md).")
    p.add_argument("--source-url", default=None, help="Source model URL, recorded on the root prim.")
    p.add_argument("--author", default=None, help="Original author, recorded on the root prim for attribution.")
    p.add_argument("--dst", default=None, help="Output dir. Defaults to <repo>/assets/objects/<dataset>/")
    p.add_argument("--target-size", type=float, default=None,
                   help="Longest bbox dimension in metres. Mesh is uniformly scaled to match.")
    p.add_argument("--up", choices=["y", "z"], default=None,
                   help="Source up-axis. Default: y for glb/gltf/dae/fbx, z otherwise.")
    p.add_argument("--rotate", default=None, metavar="RX,RY,RZ",
                   help="Extra XYZ rotation in degrees, applied after the up-axis fix and before "
                        "scaling/centring. Use this to bring the model into its natural rest pose, "
                        "e.g. '0,90,0' to lay an upright syringe on its side.")
    p.add_argument("--mass", type=float, default=MASS, help=f"Rigid-body mass in kg (default {MASS}).")
    p.add_argument("--max-hulls", type=int, default=64, help="PhysX convex-decomposition max hulls.")
    p.add_argument("--col-faces", type=int, default=4000,
                   help="Decimate the collision mesh to about this many faces (0 disables).")
    p.add_argument("--col-purpose", choices=["guide", "default"], default="guide",
                   help="Imageable purpose for the collider. 'guide' keeps it out of the render "
                        "(PhysX still collides against it); 'default' matches the older LIBERO "
                        "assets, which draw the collision hull on top of the visual mesh.")
    p.add_argument("--overwrite", action="store_true", help="Replace an existing output USD.")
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
        return hits[0]
    if not os.path.exists(src):
        sys.exit(f"ERROR: {src} does not exist")
    return src


def load_mesh(path):
    """Load `path` as a single concatenated Trimesh with node transforms applied."""
    loaded = trimesh.load(path, force="scene", process=False)
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            sys.exit(f"ERROR: {path} contains no geometry")
        mesh = loaded.to_mesh() if hasattr(loaded, "to_mesh") else trimesh.util.concatenate(
            [g.copy().apply_transform(loaded.graph[n][0])
             for n, g in ((n, loaded.geometry[loaded.graph[n][1]]) for n in loaded.graph.nodes_geometry)]
        )
    else:
        mesh = loaded
    if mesh.faces is None or len(mesh.faces) == 0:
        sys.exit(f"ERROR: {path} has no triangles")
    # STL stores three unshared vertices per triangle, so an 86k-tri box arrives as
    # 258k points and lands in the USD that way. Merging is lossless here: trimesh
    # keeps vertices that differ in UV or normal split, so textured glTF is unaffected.
    mesh.merge_vertices()
    return mesh


def orient_and_scale(mesh, src_up, target_size, rotate=None):
    """Rotate to Z-up, apply `rotate`, uniformly scale to `target_size`, centre on the origin."""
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
    if target_size:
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
    just means every scene using the asset pays the PhysX cook cost forever.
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


def set_schemas(prim, schemas):
    op = Sdf.TokenListOp()
    op.explicitItems = list(dict.fromkeys(list(prim.GetAppliedSchemas()) + schemas))
    prim.SetMetadata("apiSchemas", op)


def write_mesh(stage, path, mesh, uvs=None):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in mesh.vertices]))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(mesh.faces)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for i in mesh.faces.reshape(-1)]))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(False)
    m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, mesh.vertices.min(axis=0))),
                                      Gf.Vec3f(*map(float, mesh.vertices.max(axis=0)))]))
    if uvs is not None and len(uvs):
        st = uvs[mesh.faces.reshape(-1)]
        pv = UsdGeom.PrimvarsAPI(m.GetPrim()).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        pv.Set(Vt.Vec2fArray([Gf.Vec2f(float(u[0]), float(u[1])) for u in st]))
    return m


def extract_texture(mesh, out_dir):
    """Save the mesh's diffuse texture next to the USD; return its basename or None."""
    mat = getattr(getattr(mesh, "visual", None), "material", None)
    if mat is None:
        return None
    img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    if img is None:
        return None
    os.makedirs(os.path.join(out_dir, "textures"), exist_ok=True)
    fn = "diffuse.png"
    try:
        img.convert("RGBA").save(os.path.join(out_dir, "textures", fn))
    except Exception:
        return None
    return fn


def main():
    a = parse_args()
    dst = a.dst or os.path.join(_REPO_ROOT, "assets", "objects", a.dataset)
    os.makedirs(dst, exist_ok=True)
    out_usd = os.path.join(dst, f"{a.name}.usd")
    if os.path.exists(out_usd) and not a.overwrite:
        sys.exit(f"ERROR: {out_usd} exists (pass --overwrite)")

    with tempfile.TemporaryDirectory() as workdir:
        src_mesh = find_mesh_file(a.src, workdir)
        ext = os.path.splitext(src_mesh)[1].lower()
        src_up = a.up or ("y" if ext in Y_UP_EXTS else "z")
        print(f"source mesh : {src_mesh}")
        print(f"source up   : {src_up.upper()}-up")

        mesh = load_mesh(src_mesh)
        raw_extent = mesh.extents
        uvs = None
        vis = getattr(mesh, "visual", None)
        if vis is not None and getattr(vis, "uv", None) is not None and len(vis.uv) == len(mesh.vertices):
            uvs = np.asarray(vis.uv, dtype=np.float64)

        mesh, scale = orient_and_scale(mesh, src_up, a.target_size, a.rotate)
        tex = extract_texture(mesh, dst)

        col = decimate(mesh.copy(), a.col_faces)

    ext_m = mesh.vertices.max(axis=0) - mesh.vertices.min(axis=0)
    print(f"raw extents : {np.round(raw_extent, 4).tolist()} (source units)")
    print(f"scale factor: {scale:.6g}")
    print(f"final extent: {np.round(ext_m, 4).tolist()} m  (X, Y, Z)")
    print(f"visual      : {len(mesh.vertices)} verts / {len(mesh.faces)} tris")
    print(f"collision   : {len(col.vertices)} verts / {len(col.faces)} tris")
    print(f"texture     : {tex or 'none'}")

    name = a.name
    stage = Usd.Stage.CreateNew(out_usd)
    stage.SetMetadata("upAxis", "Z")
    stage.SetMetadata("metersPerUnit", 1.0)

    root = UsdGeom.Xform.Define(stage, f"/{name}")
    rp = root.GetPrim()
    stage.SetDefaultPrim(rp)
    rp.ApplyAPI(UsdPhysics.RigidBodyAPI)
    rp.ApplyAPI(UsdPhysics.MassAPI)
    set_schemas(rp, ["PhysicsRigidBodyAPI", "PhysxRigidBodyAPI", "PhysicsMassAPI"])
    UsdPhysics.RigidBodyAPI(rp).CreateRigidBodyEnabledAttr(True)
    UsdPhysics.RigidBodyAPI(rp).CreateKinematicEnabledAttr(False)
    rp.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
    UsdPhysics.MassAPI(rp).CreateMassAttr(a.mass)
    rp.CreateAttribute("class", Sdf.ValueTypeNames.String).Set(a.class_name or name)
    rp.CreateAttribute("dataset", Sdf.ValueTypeNames.String).Set(a.dataset)
    rp.CreateAttribute("name", Sdf.ValueTypeNames.String).Set(name.replace("_", " ").title())
    rp.CreateAttribute("description", Sdf.ValueTypeNames.String).Set(
        a.description or name.replace("_", " "))
    # Provenance: CC-BY source models must stay attributable once inside the repo.
    if a.source_url:
        rp.CreateAttribute("source_url", Sdf.ValueTypeNames.String).Set(a.source_url)
    if a.author:
        rp.CreateAttribute("author", Sdf.ValueTypeNames.String).Set(a.author)
    UsdGeom.XformCommonAPI(root).SetTranslate(Gf.Vec3d(0, 0, 0))
    UsdGeom.XformCommonAPI(root).SetScale(Gf.Vec3f(1, 1, 1))

    if tex:
        UsdGeom.Scope.Define(stage, f"/{name}/Looks")
        mat = UsdShade.Material.Define(stage, f"/{name}/Looks/Material")
        sh = UsdShade.Shader.Define(stage, f"/{name}/Looks/Material/OmniPBR")
        # The MDL must be declared via sourceAsset, as the YCB assets do. Declaring
        # only `info:id` (the LIBERO pattern) leaves implementationSource="id", which
        # never resolves to OmniPBR.mdl -- the texture is silently dropped and the
        # object renders in a flat fallback colour.
        sh.CreateIdAttr("OmniPBR")
        sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
        sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
        sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(f"./textures/{tex}")
        sh.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, 1, 1))
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
        sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")

    vm = write_mesh(stage, f"/{name}/{name}_vis", mesh, uvs)
    if tex:
        vm.GetPrim().CreateRelationship("material:binding").SetTargets([Sdf.Path(f"/{name}/Looks/Material")])

    cm = write_mesh(stage, f"/{name}/{name}_col", col)
    cp = cm.GetPrim()
    UsdGeom.Imageable(cm).CreatePurposeAttr(a.col_purpose)
    set_schemas(cp, ["PhysicsCollisionAPI", "PhysxCollisionAPI",
                     "PhysxConvexDecompositionCollisionAPI", "PhysicsMeshCollisionAPI",
                     "MaterialBindingAPI"])
    UsdPhysics.MeshCollisionAPI(cp).CreateApproximationAttr("convexDecomposition")
    cp.CreateAttribute("physxConvexDecompositionCollision:maxConvexHulls", Sdf.ValueTypeNames.Int).Set(a.max_hulls)
    cp.CreateAttribute("physxConvexDecompositionCollision:shrinkWrap", Sdf.ValueTypeNames.Bool).Set(True)
    cp.CreateRelationship("material:binding:physics").SetTargets([Sdf.Path(f"/{name}/physics_material")])

    pm = stage.DefinePrim(f"/{name}/physics_material")
    pm.ApplyAPI(UsdPhysics.MaterialAPI)
    mapi = UsdPhysics.MaterialAPI(pm)
    mapi.CreateStaticFrictionAttr(SF)
    mapi.CreateDynamicFrictionAttr(DF)
    mapi.CreateRestitutionAttr(REST)

    stage.Save()
    print(f"\nwrote {out_usd}")


if __name__ == "__main__":
    main()
