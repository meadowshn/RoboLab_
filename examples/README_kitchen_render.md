# Kitchen render pipeline

PBR render of the RoboLab cream-cheese-in-basket task: drive the Franka through
GaP's Cartesian waypoints in Isaac Sim (physics-only), then replay the recorded
trajectory in Blender/Cycles for a high-quality video.

End-to-end on a fresh machine:

```
Isaac Sim (PhysX)                  Blender (Cycles/EEVEE)
─────────────────                  ──────────────────────
run_osc_cream_cheese.py    ─┐
  → output/.../traj.npz     ├──→  render_kitchen_video.py
                            │       → output/kitchen_frames/f####.png
                            │     ffmpeg -i ... out.mp4
examples/render_cache/      │
  robot_meshes.pkl          │
  (shipped in repo)         │
                            │
assets/scenes/vab/          │
  cream_cheese_basket.usda  │
  + assets/objects/libero/*  ┘   (regenerate locally — see below)
```

## 1. Prereqs

- IsaacLab + Isaac Sim installed in a working venv (this repo's standard setup).
- Blender 4.x in your `PATH` (uses `bpy`, `wm.obj_import`, `wm.usd_import`).
- The upstream LIBERO assets, used by both the task USD and the renderer:
  - `stable_hope_objects/` (HOPE OBJ + textures: alphabet_soup, milk,
    tomato_sauce, butter, orange_juice, cream_cheese)
  - `stable_scanned_objects/basket/basket.obj`

  These ship with LIBERO; clone it once and remember the absolute path to its
  `libero/libero/assets/` directory. Set `LIBERO_ROOT` to that path.

## 2. Generate the libero USD objects (one-time)

The cream-cheese-in-basket scene USDs payload `assets/objects/libero/<obj>/*.usd`.
Those USDs are **not** committed (179 MB). Regenerate them from the LIBERO OBJs:

```bash
python assets/objects/_utils/libero_import/convert_rigid_to_usd.py \
    --libero "$LIBERO_ROOT"
```

This populates `assets/objects/libero/{alphabet_soup,basket,butter,cream_cheese,
milk,orange_juice,tomato_sauce}/...`. After it runs, `assets/scenes/vab/cream_cheese_basket.usda`
will resolve all its payload references.

## 3. Generate the trajectory

Runs the Droid arm under abs-IK in physics-only mode (no RTX, no cameras),
following 8 hard-coded Cartesian waypoints picking the cheese and dropping it
in the basket. Records arm joint state + cream-cheese pose at every step.

```bash
python examples/run_osc_cream_cheese.py --headless
# → output/osc_cream_cheese/traj.npz
```

Output `traj.npz` contains: `joint_pos`, `cc_pos`, `cc_quat`, `eef_pos`, `grip`,
`body_pos`, `body_quat`, `body_names`, `joint_names`.

## 4. Render

```bash
# Defaults assume LIBERO assets at $LIBERO_ROOT and traj.npz at the path above.
blender --background --python examples/render_kitchen_video.py -- \
    --libero "$LIBERO_ROOT"

# Single test frame (fastest sanity check; writes /tmp/kitchen_blender_test.png):
blender --background --python examples/render_kitchen_video.py -- \
    --libero "$LIBERO_ROOT" --test

# EEVEE rasterizer (much faster, needs a GPU + EGL context):
blender --background --python examples/render_kitchen_video.py -- \
    --libero "$LIBERO_ROOT" --eevee

# Full render → output/kitchen_frames/f0000.png ... f0089.png. Stitch with ffmpeg:
ffmpeg -framerate 30 -i output/kitchen_frames/f%04d.png \
       -c:v libx264 -pix_fmt yuv420p kitchen.mp4
```

All paths are overridable by CLI flag or env var:

| Flag             | Env var                  | Default                                                  |
| ---------------- | ------------------------ | -------------------------------------------------------- |
| `--libero`       | `LIBERO_ROOT`            | **required**                                             |
| `--traj`         | `ROBOLAB_TRAJ`           | `<repo>/output/osc_cream_cheese/traj.npz`                |
| `--kitchen`      | `ROBOLAB_KITCHEN_USD`    | `<repo>/assets/fixtures/kitchen_single_wall.usd`         |
| `--robot-cache`  | `ROBOLAB_ROBOT_MESHES`   | `<repo>/examples/render_cache/robot_meshes.pkl`          |
| `--frames-dir`   | `ROBOLAB_FRAMES_DIR`     | `<repo>/output/kitchen_frames`                           |

## Scene contents

6 objects on the table (5 distractors + cheese) + 1 basket:

| Object         | Role        |
| -------------- | ----------- |
| cream_cheese   | pick target |
| basket         | place goal  |
| alphabet_soup  | distractor  |
| milk           | distractor  |
| tomato_sauce   | distractor  |
| butter         | distractor  |
| orange_juice   | distractor  |

## Notes

- `robot_meshes.pkl` is a one-time bake of the Franka link meshes (vertices,
  triangulated faces, mesh-in-body transform, USD diffuse colors) so the renderer
  doesn't need IsaacSim. It's 4.7 MB and shipped in `examples/render_cache/`.
  If the robot URDF/USD changes, the cache must be regenerated.
- The IsaacSim step uses `enable_cameras=False` and `cameras=[]` because the RTX
  renderer crashes under DMA-FQ IOMMU on some hosts (see comment block in
  `examples/run_empty.py`). All visual rendering is done in Blender from the
  recorded physics trajectory.
