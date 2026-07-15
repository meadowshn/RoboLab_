#!/usr/bin/env python3
"""Render ALL LIBERO objects (45 rigid RoboLab USDs + articulated OBJs) at one
fixed viewing angle, and montage into a full labeled comparison sheet."""
import bpy, os, glob, sys
import numpy as np
from mathutils import Vector

RIGID = "/mnt/spare-ssd/meadowshen/RoboLab/assets/objects/libero"
ARTIC = "/tmp/articulated"
OUTD  = "/tmp/full_sheet"; os.makedirs(OUTD, exist_ok=True)
W = H = 360
FIT = 0.22

def reset(): bpy.ops.wm.read_factory_settings(use_empty=True)

def setup():
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_EEVEE"; sc.eevee.taa_render_samples = 48
    try: sc.eevee.use_gtao = True
    except Exception: pass
    sc.render.resolution_x = W; sc.render.resolution_y = H
    sc.view_settings.view_transform = "Filmic"
    sc.world = bpy.data.worlds.new("W"); sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.18,0.18,0.20,1); bg.inputs["Strength"].default_value = 0.65
    for loc,e in [((1.5,-1.5,2.0),500),((-1.2,-0.5,1.5),200),((0.5,1.5,1.5),200)]:
        l=bpy.data.lights.new("A","AREA"); l.energy=e; l.size=2.0
        o=bpy.data.objects.new("A",l); sc.collection.objects.link(o); o.location=loc
        o.rotation_euler=(-Vector(loc)).to_track_quat("-Z","Y").to_euler()
    eye=Vector((0.42,-0.42,0.32)); tgt=Vector((0,0,0.02))
    cam=bpy.data.cameras.new("C"); cam.lens=70
    co=bpy.data.objects.new("C",cam); sc.collection.objects.link(co); sc.camera=co
    co.location=eye; co.rotation_euler=(tgt-eye).to_track_quat("-Z","Y").to_euler()
    bpy.ops.mesh.primitive_plane_add(size=4); g=bpy.data.materials.new("g"); g.use_nodes=True
    g.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value=(0.30,0.30,0.33,1)
    bpy.context.active_object.data.materials.append(g)

def tex_mat(name, tp):
    m=bpy.data.materials.new(name); m.use_nodes=True; nt=m.node_tree; b=nt.nodes["Principled BSDF"]
    t=nt.nodes.new("ShaderNodeTexImage"); t.image=bpy.data.images.load(tp)
    nt.links.new(t.outputs["Color"], b.inputs["Base Color"]); b.inputs["Roughness"].default_value=0.5
    return m

def solid_mat(name, rgb, metal=0.1, rough=0.5):
    m=bpy.data.materials.new(name); m.use_nodes=True; b=m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value=(*rgb,1); b.inputs["Metallic"].default_value=metal; b.inputs["Roughness"].default_value=rough
    return m

def frame(obj):
    bpy.context.view_layer.update()
    def bb():
        cs=[obj.matrix_world@Vector(c) for c in obj.bound_box]
        return (Vector(min(c[i] for c in cs) for i in range(3)), Vector(max(c[i] for c in cs) for i in range(3)))
    mn,mx=bb(); dims=mx-mn; lo=max(dims); s=FIT/lo if lo>0 else 1
    obj.scale=(s,s,s); bpy.context.view_layer.update()
    mn,mx=bb(); ctr=(mn+mx)/2
    obj.location-=Vector((ctr[0],ctr[1],mn[2]))
    return dims

def render_rigid(name, usd, tex):
    before=set(bpy.data.objects); bpy.ops.wm.usd_import(filepath=usd)
    new=[o for o in bpy.data.objects if o not in before and o.type=='MESH']
    vis=[o for o in new if o.name.endswith("_vis")] or new
    for o in [o for o in new if o.name.endswith("_col")]: bpy.data.objects.remove(o, do_unlink=True)
    bpy.context.view_layer.objects.active=vis[0]
    for o in vis: o.select_set(True)
    if len(vis)>1: bpy.ops.object.join()
    obj=bpy.context.view_layer.objects.active; obj.data.materials.clear()
    obj.data.materials.append(tex_mat(name+"_m", tex) if tex else solid_mat(name+"_m",(0.7,0.7,0.72)))
    d=frame(obj); bpy.context.scene.render.filepath=f"{OUTD}/{name}.png"; bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(obj, do_unlink=True); return d

def render_obj(name, path):
    before=set(bpy.data.objects); bpy.ops.wm.obj_import(filepath=path)
    new=[o for o in bpy.data.objects if o not in before and o.type=='MESH']
    bpy.context.view_layer.objects.active=new[0]
    for o in new: o.select_set(True)
    if len(new)>1: bpy.ops.object.join()
    obj=bpy.context.view_layer.objects.active; obj.data.materials.clear()
    obj.data.materials.append(solid_mat(name+"_m",(0.72,0.70,0.66),0.2,0.45))
    d=frame(obj); bpy.context.scene.render.filepath=f"{OUTD}/{name}.png"; bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(obj, do_unlink=True); return d

reset(); setup()
info=[]
for d in sorted(glob.glob(f"{RIGID}/*/")):
    name=os.path.basename(d.rstrip("/")); usd=f"{d}/{name}.usd"
    if not os.path.exists(usd): continue
    texs=glob.glob(f"{d}/textures/*.png"); tex=texs[0] if texs else None
    dims=render_rigid(name, usd, tex); info.append((name,"rigid",tuple(round(x*1000) for x in dims)))
    print(f"rigid {name}", flush=True)
for p in sorted(glob.glob(f"{ARTIC}/*.obj")):
    name=os.path.basename(p)[:-4]
    dims=render_obj(name, p); info.append((name,"articulated",tuple(round(x*1000) for x in dims)))
    print(f"artic {name}", flush=True)
print("INFO", info)
