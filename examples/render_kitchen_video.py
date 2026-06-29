#!/usr/bin/env python3
"""PBR render of the RoboLab kitchen FK-replay using Blender/Cycles (headless).
Imports HOPE object OBJs with their textures, the extracted kitchen + robot
meshes, assigns PBR materials, and renders the OSC-controller trajectory.
Blender is Z-up (same as RoboLab world) so poses are used directly.

Paths are resolved with this precedence: CLI flag > env var > sensible default
relative to repo root. See examples/README_kitchen_render.md for setup.
"""
import argparse
import bpy, pickle, math, sys, os, time
import numpy as np
from mathutils import Matrix, Quaternion, Vector

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))

# `--` separates Blender's own args from this script's args; argparse only
# sees what comes after it (Blender convention).
_argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
_p = argparse.ArgumentParser(description="Render the kitchen FK-replay")
_p.add_argument("--libero", default=os.environ.get("LIBERO_ROOT"),
                help="Path to LIBERO assets root (contains stable_hope_objects/, stable_scanned_objects/). "
                     "Falls back to $LIBERO_ROOT.")
_p.add_argument("--traj", default=os.environ.get("ROBOLAB_TRAJ",
                os.path.join(REPO_ROOT, "output", "osc_cream_cheese", "traj.npz")),
                help="Path to traj.npz produced by examples/run_osc_cream_cheese.py.")
_p.add_argument("--kitchen", default=os.environ.get("ROBOLAB_KITCHEN_USD",
                os.path.join(REPO_ROOT, "assets", "fixtures", "kitchen_single_wall.usd")),
                help="Path to the kitchen USD backdrop.")
_p.add_argument("--robot-cache", default=os.environ.get("ROBOLAB_ROBOT_MESHES",
                os.path.join(REPO_ROOT, "examples", "render_cache", "robot_meshes.pkl")),
                help="Pickled robot mesh cache.")
_p.add_argument("--frames-dir", default=os.environ.get("ROBOLAB_FRAMES_DIR",
                os.path.join(REPO_ROOT, "output", "kitchen_frames")),
                help="Output directory for rendered PNG frames.")
_p.add_argument("--test", action="store_true", help="Render a single mid-trajectory frame to /tmp.")
_p.add_argument("--eevee", action="store_true", help="Use EEVEE rasterizer instead of Cycles.")
_args = _p.parse_args(_argv)

if not _args.libero:
    sys.exit("ERROR: pass --libero <path> or set $LIBERO_ROOT. See examples/README_kitchen_render.md.")
LIBERO = _args.libero
HOPE   = f"{LIBERO}/stable_hope_objects"
TRAJ   = _args.traj
FRAMES_DIR = _args.frames_dir
os.makedirs(FRAMES_DIR, exist_ok=True)
KITCHEN_USD = _args.kitchen
ROBOT_CACHE = _args.robot_cache
for _label, _path in [("LIBERO", LIBERO), ("TRAJ", TRAJ), ("KITCHEN_USD", KITCHEN_USD), ("ROBOT_CACHE", ROBOT_CACHE)]:
    if not os.path.exists(_path):
        sys.exit(f"ERROR: {_label} not found at {_path}")
# MDL material name -> approximate PBR (base_rgb, metallic, roughness). Blender can't
# read MDL, but it imports the per-mesh material *names*, which we map here.
MDL_MAP = {
    "Paint_Eggshell_Vanilla":  ((0.93, 0.89, 0.79), 0.0, 0.55),  # cabinet doors / corpus
    "Aluminum_Brushed":        ((0.62, 0.62, 0.64), 0.9, 0.35),  # sink / fixtures
    "Ceramic_Smooth_Fired":    ((0.93, 0.93, 0.91), 0.0, 0.20),  # sink basin / ceramic
    "Porcelain_Tile_4_Linen":  ((0.86, 0.84, 0.79), 0.0, 0.45),  # countertop / tile
}
W, H, N_OUT, TRIM = 800, 500, 90, 366
TEST = _args.test
GROUND = -0.697

OFF = np.array([0.55,0,0])
def W3(x,y,z): return np.array([x,y,z])+OFF
# (name, obj, scale, xyz, wxyz)
DISTRACTORS = [
  ("alphabet_soup", f"{HOPE}/alphabet_soup/textured.obj", 0.01,  W3(-0.119094,-0.239781,0.038393),(-0.002259,0.002258,0.707706,0.7065)),
  ("milk",          f"{HOPE}/milk/textured.obj",          0.0075,W3(-0.152059,0.060646,0.069735),(0.5,0.5,0.5,0.5)),
  ("tomato_sauce",  f"{HOPE}/tomato_sauce/textured.obj",  0.01,  W3(0.100239,-0.199939,0.038393),(-0.002262,0.002262,0.707676,0.70653)),
  ("butter",        f"{HOPE}/butter/butter.obj",          0.0075,W3(0.147225,0.029249,0.008695),(1.,0.,0.,0.)),
  ("orange_juice",  f"{HOPE}/orange_juice/textured.obj",  0.0075,W3(-0.20045,-0.081263,0.069735),(0.5,0.5,0.5,0.5)),
]
BASKET = (f"{LIBERO}/stable_scanned_objects/basket/basket.obj", 1.0, W3(0.005672,0.267542,-0.004582),(0.707105,-0.001694,0.001694,0.707105))
CHEESE = (f"{HOPE}/cream_cheese/cream_cheese.obj", 0.008)

def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)

def mat_from_T(Tarr):
    return Matrix([[float(Tarr[r][c]) for c in range(4)] for r in range(4)])

def place(obj, xyz, wxyz, scale=1.0):
    obj.location = Vector([float(x) for x in xyz])
    obj.rotation_mode = 'QUATERNION'
    obj.rotation_quaternion = Quaternion([float(q) for q in wxyz])
    obj.scale = (scale,scale,scale)

def import_obj(path):
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    # join multiple parts
    if len(new) > 1:
        bpy.context.view_layer.objects.active = new[0]
        for o in new: o.select_set(True)
        bpy.ops.object.join()
        new = [bpy.context.view_layer.objects.active]
    return new[0]

def solid_mat(name, rgba, metallic=0.0, rough=0.5):
    m = bpy.data.materials.new(name); m.use_nodes=True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = rgba
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    return m

def mesh_obj(name, verts, faces, mat):
    me = bpy.data.meshes.new(name); me.from_pydata([list(map(float,v)) for v in verts],[],[list(map(int,f)) for f in faces]); me.update()
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    ob.data.materials.append(mat)
    return ob

def tris(fvc, fvi):
    faces=[]; i=0
    for c in fvc:
        idx=fvi[i:i+c]; i+=c
        for k in range(1,c-1): faces.append([idx[0],idx[k],idx[k+1]])
    return faces

# ── build scene ──────────────────────────────────────────────────────────────
reset()
sc = bpy.context.scene
EEVEE = _args.eevee   # GPU rasterizer via EGL context
if EEVEE:
    sc.render.engine='BLENDER_EEVEE'
    sc.eevee.taa_render_samples = 64
    try: sc.eevee.use_gtao = True          # ambient occlusion for depth
    except Exception: pass
else:
    sc.render.engine='CYCLES'; sc.cycles.device='CPU'
    sc.cycles.samples = 24 if not TEST else 12
    sc.cycles.use_denoising = True
sc.render.resolution_x=W; sc.render.resolution_y=H
sc.view_settings.view_transform='Filmic'

# world ambient (warm)
sc.world = bpy.data.worlds.new("W"); sc.world.use_nodes=True
bg = sc.world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value=(0.55,0.54,0.52,1); bg.inputs["Strength"].default_value=0.5

# lights
for loc,rot,e in [((1.0,-1.0,2.2),(0.5,0.2,0.3),700),((-0.5,1.0,2.0),(-0.4,-0.2,0.0),400)]:
    l=bpy.data.lights.new("A","AREA"); l.energy=e; l.size=2.0
    o=bpy.data.objects.new("A",l); sc.collection.objects.link(o); o.location=loc; o.rotation_euler=rot
sun=bpy.data.lights.new("S","SUN"); sun.energy=2.0
so=bpy.data.objects.new("S",sun); sc.collection.objects.link(so); so.rotation_euler=(0.5,0.1,0.2)

# camera (RoboLab Z-up world, LIBERO agentview)
eye=np.array([1.497,0.0,0.72]); tgt=np.array([0.45,0.05,0.10]); up=np.array([0,0,1.0])
f=tgt-eye; f/=np.linalg.norm(f); r=np.cross(f,up); r/=np.linalg.norm(r); u=np.cross(r,f)
camM=Matrix(((r[0],u[0],-f[0],eye[0]),(r[1],u[1],-f[1],eye[1]),(r[2],u[2],-f[2],eye[2]),(0,0,0,1)))
cam=bpy.data.cameras.new("C"); cam.angle_y=2*math.atan(H/2/(618.04*H/512)); cam.sensor_fit='VERTICAL'
co=bpy.data.objects.new("C",cam); sc.collection.objects.link(co); co.matrix_world=camM; sc.camera=co

# floor + table + pedestal
floor=mesh_obj("floor",[(-6,-6,GROUND),(6,-6,GROUND),(6,6,GROUND),(-6,6,GROUND)],[[0,1,2,3]],solid_mat("floorM",(0.22,0.20,0.18,1),0,0.7))
bpy.ops.mesh.primitive_cube_add(size=1); tb=bpy.context.active_object; tb.scale=(0.80,0.90,0.02); tb.location=(0.547,0,-0.012)
tb.data.materials.append(solid_mat("tableM",(0.42,0.28,0.16,1),0,0.45)); tb.name="table"
bpy.ops.mesh.primitive_cube_add(size=1); pd=bpy.context.active_object; pd.scale=(0.09,0.09,abs(GROUND)/2); pd.location=(0,0,GROUND/2)
pd.data.materials.append(solid_mat("pedM",(0.15,0.15,0.17,1),0.3,0.5)); pd.name="pedestal"

# kitchen backdrop (extracted meshes), placed behind robot
def Rz(deg):
    a=math.radians(deg); c,s=math.cos(a),math.sin(a)
    return Matrix(((c,-s,0,-1.0),(s,c,0,-1.6),(0,0,1,GROUND),(0,0,0,1)))
KIT=Rz(90)
_matcache={}
def usd_mat(color, metal=0.0, rough=0.45):
    key=(tuple(round(c,3) for c in color), metal, rough)
    if key not in _matcache:
        _matcache[key]=solid_mat(f"m{len(_matcache)}", (*color,1), metal, rough)
    return _matcache[key]

# --- Kitchen: DIRECT USD import (geometry + USD per-mesh material assignments),
#     then remap each imported MDL material name to a PBR material. ---
before = set(bpy.data.objects)
bpy.ops.wm.usd_import(filepath=KITCHEN_USD, import_materials=True)
kit_objs = [o for o in bpy.data.objects if o not in before and o.type=='MESH']
# remap materials by their (MDL) name
for o in kit_objs:
    for si in range(len(o.material_slots)):
        nm = o.material_slots[si].name
        base = nm.split('.')[0]  # strip Blender's .001 suffixes
        rgb, metal, rough = MDL_MAP.get(base, ((0.85,0.85,0.85), 0.0, 0.5))
        o.material_slots[si].material = usd_mat(rgb, metal, rough)
# parent all kitchen meshes to one empty and place it behind the robot (KIT)
kit_root = bpy.data.objects.new("kitchen_root", None)
bpy.context.scene.collection.objects.link(kit_root)
kit_root.matrix_world = KIT
for o in kit_objs:
    o.parent = kit_root          # leave matrix_parent_inverse = identity → world = KIT @ local

# distractor objects (textured)
for (name,obj,scale,xyz,wxyz) in DISTRACTORS:
    o=import_obj(obj); o.name=name; place(o,xyz,wxyz,scale)
# basket
bk=import_obj(BASKET[0]); bk.name="basket"; place(bk,BASKET[2],BASKET[3],BASKET[1])
# cheese (animated)
ch=import_obj(CHEESE[0]); ch.name="cheese"; ch.scale=(CHEESE[1],)*3

# robot bodies (animated) — bake mesh-in-body T into verts, animate object matrix
rm=pickle.load(open(ROBOT_CACHE,"rb"))
robot_objs=[]
for i,e in enumerate(rm):
    faces=tris(e["fvc"],e["fvi"])
    T=np.array(e["T"])
    vh=np.c_[e["pts"],np.ones(len(e["pts"]))]
    vw=(T@vh.T).T[:,:3]   # bake mesh-in-body
    # per-mesh material from the USD's diffuse_color_constant (black joints, grey links, ...)
    ob=mesh_obj(f"rob{i}_{e['body']}", vw, faces, usd_mat(e.get("color",(0.85,0.85,0.88)), metal=0.25, rough=0.35))
    robot_objs.append((ob, e["body"]))

# trajectory
d=np.load(TRAJ, allow_pickle=True)
bnames=list(d["body_names"]); bpos=d["body_pos"][:TRIM]; bquat=d["body_quat"][:TRIM]
cc=d["cc_pos"][:TRIM]; ccq=d["cc_quat"][:TRIM]; bidx={n:i for i,n in enumerate(bnames)}
idx=np.linspace(0,len(bpos)-1, N_OUT).astype(int)

def set_frame(t):
    for ob,bn in robot_objs:
        bi=bidx.get(bn)
        if bi is None: continue
        q=Quaternion([float(x) for x in bquat[t][bi]])
        M=q.to_matrix().to_4x4(); M.translation=Vector([float(x) for x in bpos[t][bi]])
        ob.matrix_world=M
    place(ch, cc[t], ccq[t], CHEESE[1])

if TEST:
    set_frame(idx[len(idx)//2]); sc.render.filepath="/tmp/kitchen_blender_test.png"
    t=time.time(); bpy.ops.render.render(write_still=True); print(f"test render {time.time()-t:.1f}s")
    sys.exit()

t0=time.time()
for fi,t in enumerate(idx):
    set_frame(t)
    sc.render.filepath=f"{FRAMES_DIR}/f{fi:04d}.png"
    bpy.ops.render.render(write_still=True)
    if fi%10==0: print(f"frame {fi}/{len(idx)}  {time.time()-t0:.0f}s", flush=True)
print(f"done {len(idx)} frames in {time.time()-t0:.0f}s")
