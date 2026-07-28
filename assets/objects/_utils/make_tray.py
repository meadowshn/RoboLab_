#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate the instrument tray: a shallow open-topped rectangular pan, the kind
used to lay out syringes and small instruments on a bench.

Ported from VAB-industrial's ``assets/objects/_utils/make_tray.py``, which
authored it for the MuJoCo side of ``put_all_syringes_in_the_sharps_box``; the
geometry constants below are that file's, unchanged, so the two simulators hold
the same shape. What is new here is the USD output, for the Isaac/RoboLab side.
Unlike ``make_sharps_box.py`` this writes *only* the USD -- the .obj it would
otherwise emit is consumed by MuJoCo alone, and that copy already lives in the
VAB-industrial tree.

The lip is deliberately shallow -- 9 mm above the tray floor, against a syringe
13.6 mm thick -- so that more than half of each barrel stands proud of the rim
and the fingers close on the barrel rather than the wall. The span across the
lanes is set by the gripper: five syringes laid across it end up ~0.058 m apart,
and the fingers open to ~0.085 m, so a tighter tray puts the open fingers down on
the neighbouring syringes instead of straddling the target.

Collision differs from the sharps box, which needs an ``sdf`` collider because
any convex form of it seals the drop hole. A tray has no aperture and is exactly
a floor plus four walls, so it is collided as five box primitives instead. That
is exact rather than approximate, costs nothing to evaluate, and sidesteps the
resolution question an SDF would raise here: the tray is 0.4 m long with 3 mm
walls, so even a 256-voxel SDF would span each wall with barely two voxels.

Usage: make_tray.py [--usd <path.usd>]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from make_sharps_box import Mesh  # noqa: E402  (needs the path above)

# Outer half-extents: 0.32 x 0.21 m.
#
# Rotated relative to VAB-industrial's 0.20 x 0.40 tray, and smaller, because the
# two simulators stand the syringe up differently. MuJoCo's post_upright() turns
# the wrist about whatever axis the barrel needs, so the barrels there run along
# the tray's short axis; the Isaac demo instead uses one *fixed* stand-up pose
# (yaw 90 about z then 90 about x -- see run_osc_syringe_sharps_box.py, which
# explains why a bare rotation about y is a pose the Panda cannot hold out over
# the bench). That fixed rotation only stands up a barrel lying along world Y.
#
# So here the barrels run along Y and the lanes stack along X, which swaps the
# tray's proportions: it needs ~0.15 m of Y for a syringe's length and 4 x 0.058 m
# of X for the lane spacing, rather than the other way round. Smaller in total
# too, since the lanes no longer have to span a syringe length each.
HALF = np.array([0.160000, 0.105000, 0.006000])
WALL = 0.003  # wall and floor thickness

MASS = 0.6  # kg, as the MJCF declares
COLOR = (0.78, 0.80, 0.82)  # brushed stainless
# The pan is authored a shade darker than the rim, for the same reason the
# sharps box darkens its cavity: the tray floor and the rim share an up-facing
# normal and, at one flat colour, shade identically in a renderer without
# shadows or ambient occlusion -- the tray then reads as a plain flat plate and
# the 9 mm lip disappears. Albedo carries the depth cue where lighting cannot.
CAVITY_COLOR = (0.62, 0.65, 0.68)


def _rect_annulus(mesh, z, outer, inner, normal):
    """The flat rectangular ring between two concentric rectangles at height `z`.

    This is the tray's rim. Four quads rather than a triangulated ring: both
    rectangles are axis-aligned and share a centre, so each side of the ring is
    itself a rectangle, and the corners fall out of overlapping them at the
    diagonal.
    """
    ox, oy = outer
    ix, iy = inner
    for quad in (
        [(-ox, -oy), (ox, -oy), (ox, -iy), (-ox, -iy)],  # -y side, full width
        [(-ox, iy), (ox, iy), (ox, oy), (-ox, oy)],      # +y side, full width
        [(-ox, -iy), (-ix, -iy), (-ix, iy), (-ox, iy)],  # -x side, between them
        [(ix, -iy), (ox, -iy), (ox, iy), (ix, iy)],      # +x side, between them
    ):
        mesh.quad(*[mesh.vert([x, y, z]) for x, y in quad], np.array(normal))


def build(half=HALF, wall=WALL):
    hx, hy, hz = half
    ix, iy = hx - wall, hy - wall  # cavity half-extents
    floor_z = -hz + wall           # cavity floor
    m = Mesh()

    # --- outside: four walls and the base
    outer = {s: [m.vert(p) for p in pts] for s, pts in {
        "x+": [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)],
        "x-": [(-hx, -hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (-hx, -hy, hz)],
        "y+": [(-hx, hy, -hz), (hx, hy, -hz), (hx, hy, hz), (-hx, hy, hz)],
        "y-": [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)],
    }.items()}
    for side, normal in (("x+", [1, 0, 0]), ("x-", [-1, 0, 0]),
                         ("y+", [0, 1, 0]), ("y-", [0, -1, 0])):
        m.quad(*outer[side], np.array(normal))
    base = [m.vert(p) for p in [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz)]]
    m.quad(*base, np.array([0, 0, -1.0]))

    # --- the rim: the tray is open, so the top face is a ring, not a lid
    _rect_annulus(m, hz, (hx, hy), (ix, iy), [0, 0, 1.0])

    # --- inside: cavity walls up to the rim, and the floor
    m.inside = True
    inner = {s: [m.vert(p) for p in pts] for s, pts in {
        "x+": [(ix, -iy, floor_z), (ix, iy, floor_z), (ix, iy, hz), (ix, -iy, hz)],
        "x-": [(-ix, -iy, floor_z), (-ix, iy, floor_z), (-ix, iy, hz), (-ix, -iy, hz)],
        "y+": [(-ix, iy, floor_z), (ix, iy, floor_z), (ix, iy, hz), (-ix, iy, hz)],
        "y-": [(-ix, -iy, floor_z), (ix, -iy, floor_z), (ix, -iy, hz), (-ix, -iy, hz)],
    }.items()}
    for side, normal in (("x+", [-1, 0, 0]), ("x-", [1, 0, 0]),
                         ("y+", [0, -1, 0]), ("y-", [0, 1, 0])):
        m.quad(*inner[side], np.array(normal))
    cavity_floor = [m.vert(p) for p in
                    [(-ix, -iy, floor_z), (ix, -iy, floor_z), (ix, iy, floor_z), (-ix, iy, floor_z)]]
    m.quad(*cavity_floor, np.array([0, 0, 1.0]))
    m.inside = False
    return m


def collision_boxes(half=HALF, wall=WALL):
    """(centre, half-extents) of the five boxes the tray is collided as.

    The same decomposition MuJoCo's ``_container_collision_boxes`` builds from
    the cavity sites, so both simulators contact identical surfaces.
    """
    hx, hy, hz = half
    ix, iy = hx - wall, hy - wall
    floor_z = -hz + wall
    return [
        ("floor", (0.0, 0.0, (-hz + floor_z) / 2.0), (hx, hy, (floor_z + hz) / 2.0)),
        ("wall_xn", (-(hx + ix) / 2.0, 0.0, 0.0), ((hx - ix) / 2.0, hy, hz)),
        ("wall_xp", ((hx + ix) / 2.0, 0.0, 0.0), ((hx - ix) / 2.0, hy, hz)),
        ("wall_yn", (0.0, -(hy + iy) / 2.0, 0.0), (ix, (hy - iy) / 2.0, hz)),
        ("wall_yp", (0.0, (hy + iy) / 2.0, 0.0), (ix, (hy - iy) / 2.0, hz)),
    ]


def write_usd(mesh, path, name):
    """Author the RoboLab object USD: visual mesh, box colliders, rigid body.

    Layout mirrors the other object assets (root Xform carrying the rigid-body
    schemas, a `<name>_vis` mesh, a physics material), except that the collider
    is five `guide` cubes rather than a single approximated mesh -- see the
    module docstring.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, f"/{name}")
    prim = root.GetPrim()
    stage.SetDefaultPrim(prim)
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(MASS)
    prim.CreateAttribute("physics:kinematicEnabled", Sdf.ValueTypeNames.Bool).Set(False)
    for key, value in (("name", "Instrument Tray"), ("class", "tray"),
                       ("dataset", "basic"),
                       ("description",
                        "Shallow open-topped stainless instrument tray for laying out syringes")):
        prim.CreateAttribute(key, Sdf.ValueTypeNames.String).Set(value)

    points = Vt.Vec3fArray([Gf.Vec3f(*v) for v in mesh.verts])
    indices = Vt.IntArray([i - 1 for f in mesh.faces for i in f])  # .obj is 1-based
    counts = Vt.IntArray([3] * len(mesh.faces))
    lo = Gf.Vec3f(*np.min(mesh.verts, axis=0))
    hi = Gf.Vec3f(*np.max(mesh.verts, axis=0))

    geom = UsdGeom.Mesh.Define(stage, f"/{name}/{name}_vis")
    geom.CreatePointsAttr(points)
    geom.CreateFaceVertexIndicesAttr(indices)
    geom.CreateFaceVertexCountsAttr(counts)
    geom.CreateSubdivisionSchemeAttr("none")
    geom.CreateDoubleSidedAttr(False)
    geom.CreateExtentAttr(Vt.Vec3fArray([lo, hi]))
    # `uniform` = one value per face, so the pan can be darker than the rim
    # without splitting the mesh into two prims.
    pv = UsdGeom.PrimvarsAPI(geom.GetPrim()).CreatePrimvar(
        "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.uniform)
    pv.Set(Vt.Vec3fArray([Gf.Vec3f(*(CAVITY_COLOR if inner else COLOR))
                          for inner in mesh.interior]))

    collider_paths = []
    for box_name, centre, half_extents in collision_boxes():
        cube = UsdGeom.Cube.Define(stage, f"/{name}/{name}_col_{box_name}")
        # Cube's `size` is its edge length, so size=2 spans -1..1 and the scale
        # below is then exactly the box's half-extents.
        cube.CreateSizeAttr(2.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*centre))
        cube.AddScaleOp().Set(Gf.Vec3f(*half_extents))
        # `guide` keeps the collider out of renders, matching the other assets.
        cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        collider_paths.append(f"/{name}/{name}_col_{box_name}")

    material = UsdPhysics.MaterialAPI.Apply(
        stage.DefinePrim(f"/{name}/physics_material"))
    material.CreateStaticFrictionAttr(5.0)
    material.CreateDynamicFrictionAttr(5.0)
    material.CreateRestitutionAttr(0.1)

    prim.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)

    # As in make_sharps_box: the PhysX API schemas live in physxSchema, an
    # Omniverse module rather than part of pxr, so the names are appended to the
    # prims' apiSchemas list directly. Applying a schema is exactly this edit.
    layer = stage.GetRootLayer()
    for prim_path, schemas in ([(f"/{name}", ["PhysxRigidBodyAPI"])]
                               + [(p, ["PhysxCollisionAPI"]) for p in collider_paths]):
        spec = layer.GetPrimAtPath(prim_path)
        existing = list(spec.GetInfo("apiSchemas").prependedItems)
        spec.SetInfo("apiSchemas", Sdf.TokenListOp.CreateExplicit(existing + schemas))

    layer.Save()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default = os.path.join(os.path.dirname(here), "basic", "instrument_tray.usd")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--usd", default=default, help="output .usd path")
    args = ap.parse_args()

    name = os.path.splitext(os.path.basename(args.usd))[0]
    mesh = build()
    os.makedirs(os.path.dirname(os.path.abspath(args.usd)), exist_ok=True)
    if os.path.exists(args.usd):
        os.remove(args.usd)  # Usd.Stage.CreateNew refuses to overwrite
    write_usd(mesh, args.usd, name)
    print(f"{len(mesh.verts)} verts, {len(mesh.faces)} tris -> {args.usd}")
    print(f"cavity half-extents: {HALF[0] - WALL:.6f} {HALF[1] - WALL:.6f}, "
          f"floor z {-HALF[2] + WALL:.6f}, rim z {HALF[2]:.6f} "
          f"(lip {2 * HALF[2] - WALL:.4f} m above the floor)")


if __name__ == "__main__":
    main()
