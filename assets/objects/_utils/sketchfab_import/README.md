# Sketchfab Import

Converts a Sketchfab download into a RoboLab object USD, and verifies the result
headlessly. Companion to `../libero_import/`, whose physics schema these scripts
follow.

## Why this exists

Sketchfab meshes need three fixes before they are usable as RoboLab objects:

1. **Units.** Sketchfab carries no reliable real-world scale — models arrive in
   arbitrary units. Scale is therefore set explicitly via `--target-size`
   (longest bbox dimension, in metres).
2. **Up-axis.** glTF/GLB/DAE/FBX are Y-up; RoboLab stages are Z-up.
3. **Collision.** Sketchfab models are visual-only and ship no collider.

## Prerequisites

`pxr` is not importable from a bare `.venv/bin/python` — it lives inside the
Isaac Sim extension cache. The conversion step needs it on the path:

```bash
USD_EXT=.venv/lib/python3.11/site-packages/isaacsim/extscache/omni.usd.libs-1.0.1+8131b85d.lx64.r.cp311
export PYTHONPATH=$USD_EXT
export LD_LIBRARY_PATH=$USD_EXT/bin:$(dirname $(dirname $(readlink -f .venv/bin/python)))/lib
```

`verify_asset.py` does *not* need this — it boots Isaac Sim, which patches the
paths itself.

## 1. Convert

Accepts a `.zip` (unpacked automatically), a directory, or a bare mesh file
(`.glb`, `.gltf`, `.obj`, `.fbx`, `.ply`, `.stl`, `.dae`).

```bash
python convert_sketchfab_to_usd.py ~/Downloads/syringe.glb \
    --name syringe --dataset sketchfab \
    --target-size 0.145 \
    --class-name syringe \
    --description "Disposable medical syringe" \
    --source-url https://sketchfab.com/3d-models/... \
    --author "Model Author"
```

Output: `assets/objects/<dataset>/<name>.usd`.

Key flags:

| Flag | Purpose |
|------|---------|
| `--target-size` | Longest bbox dimension in metres. A 10 ml syringe is ~0.145 m. |
| `--rotate RX,RY,RZ` | Extra degrees, applied after the up-axis fix. Use to set the rest pose. |
| `--up y\|z` | Override the source up-axis if auto-detection is wrong. |
| `--col-faces` | Decimate the collider (default 4000 tris). |
| `--col-purpose` | `guide` (default) keeps the collider out of the render. |
| `--mass` | Rigid-body mass, kg (default 0.05). |

The script prints the raw source extents, the scale factor applied, and the
final metre extents — check these before accepting the result.

## 2. Verify

Drops the object onto the standard table fixture, steps PhysX until it settles,
and reports the resting pose. This catches a missing or unparsed collider, which
shows up as the object tunnelling through the table.

```bash
python verify_asset.py --usd ../../sketchfab/syringe.usd --report /tmp/report.json
```

**Read `--report`, not the exit code or stdout.** Kit captures stdout, so the
printed banner is usually swallowed; and the process exits 0 even when the check
fails. The JSON is the only reliable channel.

## 3. Register

Follow the standard object workflow in `docs/objects.md`:

```bash
python ../generate_catalog.py --objects ../../sketchfab
python ../generate_object_screenshots.py --datasets sketchfab
python ../generate_readme.py --datasets sketchfab
```

## Conventions this follows

Derived by inspecting the shipped YCB/LIBERO assets rather than from the docs
alone:

- Z-up stage, `metersPerUnit = 1.0`, real-world metres.
- Geometry **centred on the origin** on all three axes (`mustard.usd`,
  `scissors.usd`, `banana.usd` all have symmetric bounds).
- `defaultPrim` is an Xform named after the file, carrying `RigidBodyAPI` +
  `MassAPI`, and the `class` / `dataset` / `name` / `description` attributes.
- Separate `<name>_vis` and `<name>_col` meshes, collider using PhysX convex
  decomposition and bound to a `physics_material` with friction 5.0/5.0.

## Gotchas found the hard way

- **The table fixture is a dynamic rigid body.** `assets/fixtures/table_oak.usd`
  applies `PhysicsRigidBodyAPI` to its root, and its stabilising `/GroundPlane`
  sits *outside* the defaultPrim `/Root`. A payload composes only the
  defaultPrim, so the ground plane is not pulled in and the table free-falls,
  taking the test object with it. `verify_asset.py` adds its own ground plane and
  pins the table kinematic.
- **`docs/objects.md` says not to use the `UsdPhysics` collision API**, but every
  shipped asset does exactly that (`PhysicsCollisionAPI` +
  `PhysicsMeshCollisionAPI`). These scripts match the shipped assets, since those
  are what the loader demonstrably works with.
- **MDL materials must be declared via `sourceAsset`, not `info:id`.** The LIBERO
  converter authors the OmniPBR shader with only `CreateIdAttr("OmniPBR")`, which
  leaves `info:implementationSource = "id"`. That never resolves to `OmniPBR.mdl`,
  so the diffuse texture is silently dropped and the object renders in a flat
  fallback colour — no warning, no error. The YCB assets get this right and also
  set `info:mdl:sourceAsset = @OmniPBR.mdl@` plus
  `info:mdl:sourceAsset:subIdentifier = "OmniPBR"`. This importer follows YCB.
  Always eyeball the rendered preview; a wrong-but-plausible flat colour is the
  only symptom.
- **Collider visibility.** The LIBERO assets leave `_col` at `purpose = "default"`,
  so the coarse collision hull renders on top of the visual mesh. This importer
  defaults to `purpose = "guide"` instead — matching what the repo's own ground
  planes already do.
