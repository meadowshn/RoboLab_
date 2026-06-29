#!/usr/bin/env python3
"""Batch-convert ALL rigid LIBERO objects (stable_hope_objects +
stable_scanned_objects) to RoboLab USD. Auto-detects the visual mesh (OBJ or
MuJoCo .msh), collision mesh, per-axis scale (from the object's .xml), and
texture. Geometry-faithful; physics schema matches the cream-cheese asset.

Paths: --libero / $LIBERO_ROOT (LIBERO assets root, required) and
       --dst / $ROBOLAB_LIBERO_USD_DIR (output, defaults to
       <repo>/assets/objects/libero/).
"""
import argparse, os, glob, re, struct, shutil, sys, traceback
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([os.pardir] * 4)))
_p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
_p.add_argument("--libero", default=os.environ.get("LIBERO_ROOT"),
                help="Path to LIBERO assets root (contains stable_hope_objects/, "
                     "stable_scanned_objects/). Falls back to $LIBERO_ROOT.")
_p.add_argument("--dst", default=os.environ.get(
                "ROBOLAB_LIBERO_USD_DIR",
                os.path.join(_REPO_ROOT, "assets", "objects", "libero")),
                help="Output directory for converted USDs.")
_args = _p.parse_args()

if not _args.libero:
    sys.exit("ERROR: pass --libero <path> or set $LIBERO_ROOT.")
LB = _args.libero
DST = _args.dst
SRC_DIRS = [f"{LB}/stable_hope_objects", f"{LB}/stable_scanned_objects"]
MASS, SF, DF, REST = 0.3, 5.0, 5.0, 0.1


def read_scale(name, d):
    for xml in (f"{d}/{name}.xml", *glob.glob(f"{d}/*.xml")):
        if os.path.exists(xml):
            m = re.search(r'scale="([^"]+)"', open(xml).read())
            if m:
                v = [float(x) for x in m.group(1).split()]
                return v * 3 if len(v) == 1 else v[:3]
    return [1.0, 1.0, 1.0]


def parse_msh(path, scale):
    data = open(path, "rb").read()
    nv, nn, nt, nf = struct.unpack("4i", data[:16]); off = 16
    verts = np.frombuffer(data[off:off+12*nv], np.float32).reshape(-1, 3).astype(float); off += 12*nv
    off += 12*nn
    uvs = np.frombuffer(data[off:off+8*nt], np.float32).reshape(-1, 2).astype(float).copy() if nt else None; off += 8*nt
    faces = np.frombuffer(data[off:off+12*nf], np.int32).reshape(-1, 3)
    verts = verts * np.array(scale)
    # per-vertex uvs (nv==nt typically) -> faceVarying via face indices
    fvi = faces.reshape(-1)
    st = uvs[fvi] if (uvs is not None and len(uvs) == nv) else None
    return verts, list(faces.reshape(-1)), [3]*nf, st


def parse_obj(path, scale):
    verts, uvs, fc, vi, ti = [], [], [], [], []
    for raw in open(path):
        p = raw.split()
        if not p or p[0] == "#":
            continue
        if p[0] == "v": verts.append([float(p[1])*scale[0], float(p[2])*scale[1], float(p[3])*scale[2]])
        elif p[0] == "vt": uvs.append([float(p[1]), float(p[2])])
        elif p[0] == "f":
            idx = []
            for tok in p[1:]:
                b = tok.split("/")
                idx.append((int(b[0])-1, int(b[1])-1 if len(b) > 1 and b[1] else -1))
            for k in range(1, len(idx)-1):
                for a in (idx[0], idx[k], idx[k+1]):
                    vi.append(a[0]); ti.append(a[1])
                fc.append(3)
    st = None
    if uvs and ti and ti[0] >= 0:
        st = [uvs[i] for i in ti]
    return [np.array(v) for v in verts], vi, fc, st


def find_visual(name, d):
    for c in ["textured.obj", f"{name}.obj", "model.obj"]:
        if os.path.exists(f"{d}/{c}"): return f"{d}/{c}", "obj"
    objs = [o for o in glob.glob(f"{d}/*.obj") if not re.search(r"col|coll", os.path.basename(o), re.I)]
    if objs: return objs[0], "obj"
    msh = glob.glob(f"{d}/visual/*_vis.msh")
    if msh: return msh[0], "msh"
    return None, None


def find_collision(d):
    cols = [o for o in glob.glob(f"{d}/*.obj") if re.search(r"col|coll", os.path.basename(o), re.I)]
    if cols: return cols[0]
    c = glob.glob(f"{d}/collision/*.obj")
    return c[0] if c else None


def find_texture(d):
    for c in ["texture_map.png", "texture.png"]:
        if os.path.exists(f"{d}/{c}"): return f"{d}/{c}"
    p = glob.glob(f"{d}/*.png")
    return p[0] if p else None


def set_schemas(prim, schemas):
    op = Sdf.TokenListOp(); op.explicitItems = list(dict.fromkeys(list(prim.GetAppliedSchemas()) + schemas))
    prim.SetMetadata("apiSchemas", op)


def write_mesh(stage, path, verts, fvi, fvc, st):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in verts]))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([int(c) for c in fvc]))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for i in fvi]))
    m.CreateSubdivisionSchemeAttr("none"); m.CreateDoubleSidedAttr(False)
    if st is not None and len(st):
        pv = UsdGeom.PrimvarsAPI(m.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        pv.Set(Vt.Vec2fArray([Gf.Vec2f(float(u[0]), float(u[1])) for u in st]))
    return m


def convert(name, d):
    scale = read_scale(name, d)
    vsrc, vkind = find_visual(name, d)
    if not vsrc:
        return f"SKIP {name}: no visual mesh"
    tex = find_texture(d)
    out = f"{DST}/{name}"; os.makedirs(f"{out}/textures", exist_ok=True)
    if tex: shutil.copy(tex, f"{out}/textures/{os.path.basename(tex)}")

    if vkind == "obj":
        vv, vfi, vfc, vst = parse_obj(vsrc, scale)
    else:
        vv, vfi, vfc, vst = parse_msh(vsrc, scale)

    csrc = find_collision(d)
    if csrc:
        cv, cfi, cfc, _ = parse_obj(csrc, scale)
    else:
        cv, cfi, cfc = vv, vfi, vfc   # fall back: visual as collision

    stage = Usd.Stage.CreateNew(f"{out}/{name}.usd")
    stage.SetMetadata("upAxis", "Z"); stage.SetMetadata("metersPerUnit", 1.0)
    root = UsdGeom.Xform.Define(stage, f"/{name}"); rp = root.GetPrim()
    stage.SetDefaultPrim(rp)
    rp.ApplyAPI(UsdPhysics.RigidBodyAPI); rp.ApplyAPI(UsdPhysics.MassAPI)
    set_schemas(rp, ["PhysicsRigidBodyAPI", "PhysxRigidBodyAPI", "PhysicsMassAPI"])
    UsdPhysics.RigidBodyAPI(rp).CreateRigidBodyEnabledAttr(True)
    UsdPhysics.RigidBodyAPI(rp).CreateKinematicEnabledAttr(False)
    rp.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
    UsdPhysics.MassAPI(rp).CreateMassAttr(MASS)
    rp.CreateAttribute("class", Sdf.ValueTypeNames.String).Set("object")
    rp.CreateAttribute("dataset", Sdf.ValueTypeNames.String).Set("libero")
    rp.CreateAttribute("name", Sdf.ValueTypeNames.String).Set(name.replace("_", " ").title())
    UsdGeom.XformCommonAPI(root).SetTranslate(Gf.Vec3d(0, 0, 0))
    UsdGeom.XformCommonAPI(root).SetScale(Gf.Vec3f(1, 1, 1))

    if tex:
        UsdGeom.Scope.Define(stage, f"/{name}/Looks")
        mat = UsdShade.Material.Define(stage, f"/{name}/Looks/Material")
        sh = UsdShade.Shader.Define(stage, f"/{name}/Looks/Material/OmniPBR"); sh.CreateIdAttr("OmniPBR")
        sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(f"./textures/{os.path.basename(tex)}")
        sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")

    vm = write_mesh(stage, f"/{name}/{name}_vis", vv, vfi, vfc, vst)
    if tex:
        vm.GetPrim().CreateRelationship("material:binding").SetTargets([Sdf.Path(f"/{name}/Looks/Material")])

    cm = write_mesh(stage, f"/{name}/{name}_col", cv, cfi, cfc, None)
    cp = cm.GetPrim()
    set_schemas(cp, ["PhysicsCollisionAPI", "PhysxCollisionAPI", "PhysxConvexDecompositionCollisionAPI", "PhysicsMeshCollisionAPI", "MaterialBindingAPI"])
    cp.CreateAttribute("physxConvexDecompositionCollision:maxConvexHulls", Sdf.ValueTypeNames.Int).Set(256)
    cp.CreateAttribute("physxConvexDecompositionCollision:shrinkWrap", Sdf.ValueTypeNames.Bool).Set(True)
    cp.CreateRelationship("material:binding:physics").SetTargets([Sdf.Path(f"/{name}/physics_material")])

    pm = stage.DefinePrim(f"/{name}/physics_material"); pm.ApplyAPI(UsdPhysics.MaterialAPI)
    a = UsdPhysics.MaterialAPI(pm); a.CreateStaticFrictionAttr(SF); a.CreateDynamicFrictionAttr(DF); a.CreateRestitutionAttr(REST)
    stage.Save()
    nverts = len(vv)
    return f"OK   {name}: {nverts}v ({vkind})  scale={scale}  tex={'y' if tex else 'n'}"


done, fail = [], []
for sd in SRC_DIRS:
    for d in sorted(glob.glob(f"{sd}/*/")):
        name = os.path.basename(d.rstrip("/"))
        if os.path.exists(f"{DST}/{name}/{name}.usd"):
            done.append(f"--   {name}: already converted"); continue
        try:
            r = convert(name, d); (done if r.startswith("OK") else fail).append(r)
        except Exception as e:
            fail.append(f"FAIL {name}: {e}")
            traceback.print_exc()
print("\n".join(done))
print("\n=== FAILURES ===" if fail else "=== no failures ===")
print("\n".join(fail))
print(f"\nconverted OK: {sum(1 for x in done if x.startswith('OK'))}  already: {sum(1 for x in done if x.startswith('--'))}  failed: {len(fail)}")
