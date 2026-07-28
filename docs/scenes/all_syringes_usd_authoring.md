# Authoring `all_syringes_in_sharps_box` in USD

Detailed notes on how the five-syringe Isaac scene, its tray asset and its task
were built. Companion to [`README.md`](README.md), which has the summary,
parameters and results.

Artifacts:

| Path | What |
| --- | --- |
| `assets/objects/_utils/make_tray.py` | Generates the tray asset |
| `assets/objects/basic/instrument_tray.usd` | The generated asset |
| `assets/scenes/vab/all_syringes_in_sharps_box.usda` | The scene |
| `robolab/tasks/benchmark/all_syringes_in_sharps_box_task.py` | `AllSyringesInSharpsBoxTask` |
| `examples/run_osc_all_syringes_sharps_box.py` | Scripted demonstrator |
---

## 1. The tray asset

No tray existed in the repo, so one was generated. `make_tray.py` is ported from
VAB-industrial's version, which authored the same shape for MuJoCo; the geometry
constants are that file's unchanged, so both simulators hold the same tray. What
is new on this side is the USD writer. Unlike `make_sharps_box.py` this emits
*only* a USD — the `.obj` it would otherwise write is consumed by MuJoCo alone,
and that copy already lives in the VAB-industrial tree.

### Mesh construction

A closed surface in five parts, 56 vertices / 28 triangles:

1. four outer walls and the base,
2. a **rectangular rim annulus** at the top — the tray is open, so its top face
   is a ring, not a lid. Four quads rather than a triangulated ring: both
   rectangles are axis-aligned and concentric, so each side of the ring is itself
   a rectangle and the corners fall out of overlapping them at the diagonal,
3. the inner cavity walls up to that rim, and the cavity floor.

The `Mesh` class is imported from `make_sharps_box.py` and carries an `interior`
flag per face, toggled by `m.inside` as `build()` moves from the outer shell to
the cavity. The USD writer uses it to shade the pan darker than the rim
(`CAVITY_COLOR` vs `COLOR`) through a single `uniform` `displayColor` primvar —
28 values, one per face — so the two shades live on one mesh prim rather than
splitting the geometry in two. That is not decoration: the render path has no
shadows or ambient occlusion, so the floor and the rim share an up-facing normal
and would shade identically at one flat colour, and the 9 mm lip would disappear.

`Mesh.write` (the `.obj` path) is never called here.

### Prim layout

```
/instrument_tray                          Xform   RigidBodyAPI, MassAPI(0.6), PhysxRigidBodyAPI
  /instrument_tray_vis                    Mesh    uniform displayColor (28 values)
  /instrument_tray_col_floor              Cube    guide, CollisionAPI, PhysxCollisionAPI
  /instrument_tray_col_wall_xn|xp|yn|yp   Cube    guide, CollisionAPI, PhysxCollisionAPI
  /physics_material                               MaterialAPI (5.0 / 5.0, restitution 0.1)
```

The root also carries `physics:kinematicEnabled = False` (the *scene* overrides
this to True), `physxRigidBody:enableCCD = True`, and the catalog metadata
strings `name` / `class` / `dataset` / `description` that the other object assets
carry.

### Collider: five boxes, not SDF

`collision_boxes()` returns the same decomposition MuJoCo's
`_container_collision_boxes` builds from the cavity sites — base plus four walls,
no lid — so both simulators contact identical surfaces:

| Box | Centre | Half-extents |
| --- | --- | --- |
| `floor` | (0, 0, -0.0045) | (0.160, 0.105, 0.0015) |
| `wall_xn` / `wall_xp` | (∓0.1585, 0, 0) | (0.0015, 0.105, 0.006) |
| `wall_yn` / `wall_yp` | (0, ∓0.1035, 0) | (0.157, 0.0015, 0.006) |

Boxes rather than the `sdf` collider the sharps box uses, because the shapes are
different problems. The box has a circular aperture that *no* convex form can
represent, so it needs SDF. A tray is exactly a floor and four walls — five
convex primitives describe it without approximation, cost nothing to evaluate,
and sidestep a resolution question the SDF would raise: at 256 voxels across a
0.32 m tray, each 3 mm wall spans barely two voxels.

`UsdGeom.Cube` has a `size` attribute meaning edge length. Setting `size = 2.0`
makes the cube span -1..1, so the `xformOp:scale` applied to it *is* the box's
half-extents — which is why the table above reads directly off the prims.

Colliders are `purpose = "guide"`, matching the other assets, so they never
render.

### The apiSchemas gotcha

The PhysX API schemas (`PhysxRigidBodyAPI`, `PhysxCollisionAPI`, and on the
sharps box `PhysxSDFMeshCollisionAPI`) are what make the PhysX-specific
attributes take effect — `physxSDFMeshCollision:sdfResolution` is inert without
its schema, and SDF collision silently falls back to a convex hull. But they live
in `physxSchema`, an Omniverse module rather than part of `pxr`, so they cannot
be applied with a typed wrapper outside Isaac. Applying a schema *is* an edit to
the prim's `apiSchemas` list, so the writer appends the tokens to that list op
directly. `make_sharps_box.py` does the same.

Consequence when inspecting the asset: **`prim.GetAppliedSchemas()` will not show
them outside Isaac**, because the schema registry does not know those names and
filters them. They are there — read the layer instead:

```python
layer.GetPrimAtPath("/instrument_tray").GetInfo("apiSchemas").explicitItems
# ['PhysicsRigidBodyAPI', 'PhysicsMassAPI', 'PhysxRigidBodyAPI']
```

Note also that the writer uses `Sdf.TokenListOp.CreateExplicit`, so the tokens
land in `explicitItems`, not `prependedItems` — which is where `Apply()` would
have put the standard ones before they were folded in.

---

## 2. The scene `.usda`

### Why it was hand-authored

The repo has a scene-generation skill that places catalog objects on
`base_empty.usda` with a predicate solver. It was not used, because this scene
inherits things that pipeline would discard: the industrial arena, and a
sharps-box placement already tuned for reach in the single-syringe scene. The
scene was mirrored from `syringe_in_sharps_box.usda` instead — same stage
metadata (`defaultPrim = "world"`, `metersPerUnit = 1`, `kilogramsPerUnit = 1`,
`upAxis = "Z"`), same `PhysicsMaterial` prim (friction 2/2,
`frictionCombineMode = "max"`), same arena / table / `GroundPlane` block.

Prim inventory under `/world`:

```
PhysicsMaterial   arena(payload)   table(payload)
instrument_tray(payload, kinematic)
syringe  syringe_1  syringe_2  syringe_3  syringe_4   (payloads)
sharps_box(payload, kinematic)
GroundPlane  (invisible Xform: CollisionMesh + guide CollisionPlane)
```

Objects are payload references carrying an explicit
`xformOp:translate / orient / scale` triple and `xformOpOrder`. The tray and box
add `bool physics:kinematicEnabled = 1` — the payloads already ship
`PhysicsRigidBodyAPI`, so only the flag is overridden, which welds them in place
so the arm cannot shove them.

Naming follows the repo convention for repeated objects: the first instance takes
the bare asset name and subsequent ones are suffixed — `syringe`, `syringe_1` …
`syringe_4`, the same as `hammer` / `hammer_1` in `tool_sort_four.usda`. This is
why the task's `SYRINGES` list starts with `syringe` and not `syringe_0`.

### Placement arithmetic

Everything chains off a table top at **z = 0**:

| Quantity | Value | Where from |
| --- | --- | --- |
| Tray origin z | 0.006 | its half-height, so the base sits on the table |
| Tray cavity floor | 0.003 | origin less the 3 mm floor |
| Syringe centre z | 0.0098 | cavity floor + the syringe's 0.0068 half-thickness |
| Settled centre z | 0.0087 | measured after PhysX settles it onto its finger flange |
| Box origin z | 0.09 | its half-height |
| Lid rim z | 0.180 | box origin + half-height |

Lanes: tray centre x = 0.47, five syringes at **x = 0.354, 0.412, 0.470, 0.528,
0.586** (pitch 0.058), all at y = 0.14. Syringe half-length 0.075 against a
cavity half-span of 0.102 in y leaves 0.027 at each end; the outermost lanes sit
0.041 inside the cavity's x walls. Reach runs 0.38–0.60 m, against 0.585 m to the
aperture and a Panda limit of ~0.855 m.

Composition and bounds were checked with a `UsdGeom.BBoxCache` before anything
was simulated — every syringe bounded z 0.003–0.017 (resting on the tray floor),
no pairwise overlaps, and 0.043 m of clearance between the tray and the box.

### Why the syringes are unrotated

They carry identity orientation, so the barrels run along world **y**. This is
forced by the demonstrator, not chosen: see §4.

---

## 3. The task

```python
SYRINGES = ["syringe", "syringe_1", "syringe_2", "syringe_3", "syringe_4"]
contact_object_list = SYRINGES + ["sharps_box", "instrument_tray", "table"]
scene = import_scene("vab/all_syringes_in_sharps_box.usda", contact_object_list)
```

**Success** is one `object_enclosed` over the list with `logical="all"` —
numerically the same conjunction as the BDDL's five `In` goals — plus
`require_contact_with=True` (each syringe has come to rest) and
`require_gripper_detached=True` (the gripper has let go). `object_enclosed`
rather than `object_inside` / `object_in_container` for the reason the
single-syringe task documents: both of those resolve to `planes_open_top`, under
which a syringe resting on the sealed lid counts as inside.

**Scoring** uses the `Subtask` dict-of-groups form, one group per syringe:

```python
conditions={syringe: [(object_grabbed, 0.0), (object_enclosed, 1.0)]
            for syringe in SYRINGES}
```

Within a group the conditions run sequentially (grab, then enclosed); between
groups `logical="all"` applies. The effect is partial credit — a run that posts
four of five scores proportionally rather than zero, matching the fraction the
MuJoCo runner reports. A single all-or-nothing condition would have thrown that
away.

`episode_length_s = 450`: five of the single-syringe task's 90 s picks back to
back. Budgeted at the full multiple rather than something tighter, because a
horizon that only fits an idealised run makes the last syringe unreachable rather
than hard.

No registration step is needed — `load_task_from_file` imports the module and
scans it for `Task` subclasses.

---

## 4. Validation, and the two bugs that changed the scene

Validated in layers, cheapest first, so that each failure was isolated:

1. **USD composition** — payloads resolve, prim names match the task's `SYRINGES`.
2. **World bounds** — `BBoxCache`, as above.
3. **Offline render** — `render_usd_pyrender.py`, to see it.
4. **PhysX probe** — physics-only, confirming all five rest on the tray at
   z 0.0087 in their lanes. Worth doing on its own, because the tray's box
   colliders were new and nothing had exercised them.
5. **Demonstrator** — which then forced two changes.

`settle_scenes.py` was *not* used. Its `--replace` exports the composed root
layer, which discards every comment in the file, and these scenes carry their
reasoning in comments. A throwaway copy was settled instead and the positions
compared.

### Bug 1 — the stand-up rotation fixes the barrel axis

The demonstrator's stand-up pose is a fixed `Rz(90)` then `Rx(90)`. A tip about
world **x** only lifts a barrel perpendicular to x — that is, lying along **y**.
The scene originally laid the barrels along x (tray 0.20 × 0.40, mirroring
MuJoCo), so the rotation spun the wrist about the barrel's own axis and twisted
each syringe out of the fingers; the first ended on the floor at z = -0.691.

The obvious fix — tip about y instead — is the one the single-syringe script
explicitly rejects: it swings the gripper round to reach in from +x, a pose the
Panda drifts a quarter of a metre out of. So the *scene* changed instead: the
tray was re-proportioned to 0.32 × 0.21 and the syringes unrotated, putting the
barrels along y and the lanes along x.

### Bug 2 — the grasp yaw's arbitrary half-turn

`grasp_from_obb` takes the barrel axis from an SVD, whose sign is not meaningful,
so the same syringe can come back as yaw +90 or -90. A parallel gripper grips
identically either way — the fingers just swap — but the stand-up snaps the wrist
in a single control step, and landing on the far half-turn makes that snap carry
an extra 180° of yaw on top of the tip, which whips the syringe out.

`align_grasp_yaw` folds the grasp yaw onto the half-turn nearest the upright
pose's own, making the stand-up a pure tip. After the fix the numbers match the
validated single-syringe run almost exactly: flange offset `(-0.001, +0.161)`
against its `(-0.001, +0.160)`, hang 0.080 against 0.078.

The single-syringe script never hit this because its one syringe happened to land
on the near half-turn. Its scene is unchanged and still passes.

---

## 5. Renderer support

`render_traj_pyrender.py` animated exactly one manipulated object. It now takes
N, driven by the trajectory log's shape:

* single-object runs log `s_pos` `(T, 3)` and `s_quat` `(T, 4)`,
* multi-object runs log `(T, N, 3)` / `(T, N, 4)` plus an `object_names` array.

The loader normalises the single form to the multi form, so **older `traj.npz`
files still play unchanged** — verified against the single-syringe trajectory.
Object names come from `--object` if given, else `object_names`, else a single
`syringe`; a mismatch between the number of names and the number of logged pose
tracks is an error rather than a silent misalignment. Object nodes are kept in a
dict separate from the robot's body nodes so an object sharing a name with a link
cannot collide with it.
