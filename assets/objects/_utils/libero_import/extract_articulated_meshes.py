#!/usr/bin/env python3
"""Load each articulated LIBERO MJCF in MuJoCo at rest (qpos=0), extract every
VISUAL geom (group 1) as world-space geometry, and write one combined OBJ per
object. Mesh geoms use their actual mesh; primitive geoms (box/capsule/cylinder)
are tessellated. Output: /tmp/articulated/<name>.obj  (for Blender rendering)."""
import os, glob, re
import numpy as np
import trimesh
import mujoco

ART = "/mnt/spare-ssd/meadowshen/gap/graph-as-policy/third_party/Variational-Automation-Benchmark/libero/libero/assets/articulated_objects"
OUT = "/tmp/articulated"; os.makedirs(OUT, exist_ok=True)


def patched_xml(xml):
    """Patch MJCF so it compiles standalone: bound min mass/inertia, dedup
    repeated asset names. Returns a temp path in the same dir (mesh paths resolve)."""
    txt = open(xml).read()
    # bound mass/inertia on the compiler tag (fixes massless moving bodies)
    if "boundmass" not in txt:
        if "<compiler" in txt:
            txt = re.sub(r"<compiler", '<compiler boundmass="0.001" boundinertia="0.0001"', txt, count=1)
        else:
            txt = txt.replace("<mujoco", '<mujoco>\n<compiler boundmass="0.001" boundinertia="0.0001"/', 1)
    # drop DUPLICATE asset definitions (same tag+name) — keeps first so refs resolve
    seen = set()
    def drop_dup(mobj):
        tag, nm = mobj.group(1), mobj.group(2)
        key = (tag, nm)
        if key in seen:
            return ""              # remove the duplicate definition
        seen.add(key); return mobj.group(0)
    txt = re.sub(r'<(texture|material|mesh)\b[^>]*?\bname="([^"]+)"[^>]*?/>', drop_dup, txt)
    tmp = xml.replace(".xml", "._patched.xml")
    open(tmp, "w").write(txt)
    return tmp

def geom_mesh(m, d, gi):
    t = m.geom_type[gi]
    pos = d.geom_xpos[gi]; R = d.geom_xmat[gi].reshape(3,3); size = m.geom_size[gi]
    tm = None
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[gi]
        va = m.mesh_vertadr[mid]; vn = m.mesh_vertnum[mid]
        fa = m.mesh_faceadr[mid]; fn = m.mesh_facenum[mid]
        verts = m.mesh_vert[va:va+vn].reshape(-1,3).copy()
        faces = m.mesh_face[fa:fa+fn].reshape(-1,3).copy()
        tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    elif t == mujoco.mjtGeom.mjGEOM_BOX:
        tm = trimesh.creation.box(extents=2*size)
    elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        tm = trimesh.creation.capsule(height=2*size[1], radius=size[0])
    elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        tm = trimesh.creation.cylinder(radius=size[0], height=2*size[1])
    elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
        tm = trimesh.creation.icosphere(radius=size[0])
    if tm is None: return None
    T = np.eye(4); T[:3,:3] = R; T[:3,3] = pos
    tm.apply_transform(T)
    return tm

done = []
for xml in sorted(glob.glob(f"{ART}/*.xml")):
    name = os.path.splitext(os.path.basename(xml))[0]
    if name == "revise_name" or name.endswith("._patched"): continue
    tmp = None
    try:
        try:
            m = mujoco.MjModel.from_xml_path(xml)
        except Exception:
            tmp = patched_xml(xml); m = mujoco.MjModel.from_xml_path(tmp)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        parts = []
        for gi in range(m.ngeom):
            if m.geom_group[gi] != 1:      # group 1 == visual in these files
                continue
            tm = geom_mesh(m, d, gi)
            if tm is not None and len(tm.vertices): parts.append(tm)
        if not parts:
            done.append(f"SKIP {name}: no visual geoms"); continue
        combined = trimesh.util.concatenate(parts)
        # recenter to origin, base on z=0
        b = combined.bounds
        combined.apply_translation([-(b[0][0]+b[1][0])/2, -(b[0][1]+b[1][1])/2, -b[0][2]])
        combined.export(f"{OUT}/{name}.obj")
        dims = (b[1]-b[0])
        done.append(f"OK   {name}: {len(parts)} geoms, {len(combined.vertices)}v, dims(mm)={tuple(round(x*1000) for x in dims)}")
    except Exception as e:
        done.append(f"FAIL {name}: {e}")

print("\n".join(done))
