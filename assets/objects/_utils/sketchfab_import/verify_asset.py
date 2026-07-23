#!/usr/bin/env python3
"""Headless Isaac Sim check that a converted object asset is physically sane.

Drops the object onto a table, steps PhysX until it settles, and reports the
resting pose. A collider that is missing or broken shows up as the object
tunnelling through the table (final Z far below the surface); a correct
collider settles at roughly half the object's Z extent above the table top.

Usage:
  python verify_asset.py --usd <repo>/assets/objects/sketchfab/syringe.usd
"""
import argparse
import os
import sys

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--usd", required=True, help="Object USD to verify.")
parser.add_argument("--table", default=None, help="Table fixture USD (default: assets/fixtures/table_oak.usd).")
parser.add_argument("--drop-height", type=float, default=0.15, help="Z to drop the object from, in metres.")
parser.add_argument("--steps", type=int, default=600, help="Physics steps to simulate.")
parser.add_argument("--tolerance", type=float, default=0.01,
                    help="Allowed deviation, in metres, between resting Z and half the object's Z extent.")
parser.add_argument("--report", default=None,
                    help="Write the results as JSON here. Kit captures stdout, so this is the "
                         "reliable way to read the numbers back.")
args, _ = parser.parse_known_args()

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([os.pardir] * 4)))
TABLE = args.table or os.path.join(_REPO_ROOT, "assets", "fixtures", "table_oak.usd")

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.api import SimulationContext  # noqa: E402


def aligned_range(stage, prim, time=Usd.TimeCode.Default()):
    cache = UsdGeom.BBoxCache(time, [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide])
    return cache.ComputeWorldBound(prim).ComputeAlignedRange()


ctx = omni.usd.get_context()
ctx.new_stage()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)

UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr(1000.0)
UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")

# Static backstop. The table fixture's own /GroundPlane lives outside its defaultPrim
# (/Root), so a payload does not pull it in -- without this the table free-falls.
ground = UsdGeom.Plane.Define(stage, "/World/GroundPlane")
ground.CreateAxisAttr("Z")
ground.CreatePurposeAttr("guide")
ground.GetPrim().ApplyAPI(UsdPhysics.CollisionAPI)
UsdGeom.XformCommonAPI(ground).SetTranslate(Gf.Vec3d(0.0, 0.0, -0.7))

# Table, positioned exactly as in assets/scenes/base_empty.usda (top surface at z=0).
table = stage.DefinePrim("/World/table")
table.GetPayloads().AddPayload(TABLE)
UsdGeom.XformCommonAPI(UsdGeom.Xformable(table)).SetTranslate(Gf.Vec3d(0.0, 0.0, -0.35))
stage.Load()

# Pin the table: the fixture root is a dynamic rigid body, and we are testing the
# object's collider, not the table's dynamics.
UsdPhysics.RigidBodyAPI(table).CreateKinematicEnabledAttr(True)

table_top = aligned_range(stage, table).GetMax()[2]

obj = stage.DefinePrim("/World/object")
obj.GetPayloads().AddPayload(os.path.abspath(args.usd))
stage.Load()

# Measure the object's own extent before we move it.
obj_range = aligned_range(stage, obj)
extent = obj_range.GetMax() - obj_range.GetMin()
half_z = extent[2] / 2.0

UsdGeom.XformCommonAPI(UsdGeom.Xformable(obj)).SetTranslate(
    Gf.Vec3d(0.0, 0.0, table_top + args.drop_height))

sim = SimulationContext(physics_dt=1.0 / 240.0, rendering_dt=1.0 / 60.0, stage_units_in_meters=1.0)
sim.initialize_physics()
sim.play()
for _ in range(args.steps):
    sim.step(render=False)

final = aligned_range(stage, obj)
final_min_z = final.GetMin()[2]
final_centre_z = (final.GetMax()[2] + final.GetMin()[2]) / 2.0
penetration = table_top - final_min_z

print("\n================ verification ================")
print(f"asset            : {args.usd}")
print(f"table top z      : {table_top:.4f} m")
print(f"object extent    : {extent[0]:.4f} x {extent[1]:.4f} x {extent[2]:.4f} m (X, Y, Z)")
print(f"dropped from z   : {table_top + args.drop_height:.4f} m")
print(f"resting centre z : {final_centre_z:.4f} m")
print(f"resting min z    : {final_min_z:.4f} m")
print(f"penetration      : {penetration * 1000:.2f} mm into the table")

ok = True
if final_min_z < table_top - 0.05:
    print("\nFAIL: object fell through the table -> collider missing or not being parsed.")
    ok = False
elif abs(penetration) > args.tolerance:
    print(f"\nWARN: resting height is off by more than {args.tolerance * 1000:.0f} mm; "
          "the collider may be a coarse hull.")
else:
    print("\nPASS: object settled on the table surface; collision geometry is active.")

if extent[0] <= 0 or extent[1] <= 0 or extent[2] <= 0:
    print("FAIL: degenerate bounding box.")
    ok = False

print("=============================================\n")

if args.report:
    import json
    with open(args.report, "w") as fh:
        json.dump({
            "asset": os.path.abspath(args.usd),
            "table_top_z": table_top,
            "extent_xyz": [extent[0], extent[1], extent[2]],
            "half_z": half_z,
            "dropped_from_z": table_top + args.drop_height,
            "resting_centre_z": final_centre_z,
            "resting_min_z": final_min_z,
            "penetration_mm": penetration * 1000.0,
            "passed": ok,
        }, fh, indent=2)

app.close()
sys.exit(0 if ok else 1)
