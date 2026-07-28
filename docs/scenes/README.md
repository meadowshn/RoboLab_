# Syringe / sharps-box scenes (Isaac)

Notes on the two `vab/` syringe scenes and their scripted demonstrators.

These live in `docs/` rather than beside their videos because the videos are
written to `output/`, which is gitignored. Regenerate them with the commands
below.

| | Scene | Task | Demonstrator |
| --- | --- | --- | --- |
| One syringe | `assets/scenes/vab/syringe_in_sharps_box.usda` | `SyringeInSharpsBoxTask` | `examples/run_osc_syringe_sharps_box.py` |
| Five syringes | `assets/scenes/vab/all_syringes_in_sharps_box.usda` | `AllSyringesInSharpsBoxTask` | `examples/run_osc_all_syringes_sharps_box.py` |

Both are ports of MuJoCo BDDL tasks in the VAB-industrial repo.

> **`--headless` is required on this class of host.** Without it Isaac tries to
> open a window, fails (no display), and the RTX scene renderer then segfaults in
> plugin pre-startup. It is a windowing failure, not a physics one — physics-only
> runs are fine, they just have to be asked for.

---

## 1. `SyringeInSharpsBoxTask` — one syringe

```bash
OMNI_KIT_ACCEPT_EULA=Y .venv/bin/python -u examples/run_osc_syringe_sharps_box.py --headless
```

Video: `output/osc_syringe_sharps_box/playback.mp4` (960x720, 428 frames, 30 fps,
14.3 s).

### How the scene was built

* **Ported the geometry, not just the layout.** The first version pointed at a
  Sketchfab STL of a *sealed* box — the same defect the MuJoCo side had already
  fixed — so the goal was unsatisfiable and the arm could only rest the syringe
  on the lid. It was repointed to the same `make_sharps_box.py` geometry via a
  new `--usd` writer, with an **`sdf` collider**, since any convex approximation
  closes the aperture and refills the cavity. The syringe was repointed too: the
  original was a different model 45% thicker through the barrel, which matters
  because its thinness is the entire reason the task is hard.

* **Chose the success predicate by testing candidates against real poses.**
  `object_inside` and `object_in_container` both resolve to `planes_open_top` —
  the hull with its upward-facing faces dropped — so a syringe lying flat on the
  sealed lid (centroid 0.0994 m up in the box frame) scores as "inside".
  `require_contact_with` does not catch it either, since a syringe on the lid
  *is* touching the box. Only `object_enclosed` scores the lid pose False and the
  posted pose True.

* **Rebuilt in Isaac idiom rather than transliterating.** The box became a
  kinematic rigid body standing on the table instead of being welded into a bin
  body. The subtask became a custom grab → enclosed sequence rather than the
  `pick_and_place` composite, so the placement check matches the success
  predicate instead of the composite's looser open-top containment. The
  demonstrator was tuned separately: the stand-up is `Rz(90)` then `Rx(90)`
  rather than a bare `Ry(90)`, which would swing the gripper round to reach in
  from +x — a pose the Panda drifts a quarter of a metre out of — and the release
  height is measured from the live bounding box after standing up, not predicted
  from the grasp.

Result: `object_enclosed` True, reproducibly, with the syringe settling at
(0.561, -0.208, 0.010) inside the cavity.

---

## 2. `AllSyringesInSharpsBoxTask` — five syringes

```bash
OMNI_KIT_ACCEPT_EULA=Y .venv/bin/python -u examples/run_osc_all_syringes_sharps_box.py --headless
```

Videos: `output/osc_all_syringes_sharps_box/playback.mp4` and
`playback_front.mp4` (960x720, 2700 frames, 30 fps, 90 s).

> For the full authoring detail — tray mesh and collider construction, the USD
> prim layout, the placement arithmetic, the task's scoring structure and the two
> bugs that forced the scene layout — see
> [`all_syringes_usd_authoring.md`](all_syringes_usd_authoring.md).

### How the scene was built

* **Mirrored the single-syringe scene rather than generating a new one.** That
  kept the industrial arena and the reach-validated sharps-box placement instead
  of re-deriving them from the scene-generation solver, which builds on
  `base_empty.usda`. `make_tray.py` was ported from VAB-industrial to emit a USD,
  choosing **5 primitive box colliders over SDF** — exact for a
  floor-plus-four-walls shape, where a 256-voxel SDF would span each 3 mm wall
  with barely two voxels.

* **Wrote the `.usda` and task, then validated in layers.** Success is
  `object_enclosed` over all five with `logical="all"` — the same conjunction as
  the BDDL's five `In` goals — with one subtask group per syringe so partial
  progress scores. Checked USD composition and world bounds, then an offline
  render, then a PhysX probe confirming all five actually rest on the tray, since
  the tray's box colliders were new and untested.

* **Let the demonstrator dictate the final layout.** Running it exposed that the
  fixed stand-up rotation only lifts a barrel lying along **y**, so the tray was
  re-proportioned 0.20 x 0.40 → 0.32 x 0.21 and the syringes unrotated.
  Separately, `grasp_from_obb` derives the barrel axis from an SVD whose sign is
  arbitrary, so the same syringe can come back as yaw +90 or -90 — the same grip,
  but a 180 deg different wrist pose. Landing on the far half-turn made the
  stand-up snap carry an extra half-turn and threw syringes out of the fingers
  (one ended on the floor at z = -0.691). `align_grasp_yaw` folds the grasp yaw
  onto the half-turn nearest the upright pose. The single-syringe script never
  hit this because its one syringe happened to land on the near half-turn.

### Physical parameters

| | |
| --- | --- |
| Syringe x5 | 0.150 x 0.0236 x 0.0136 m, 0.05 kg, `convexDecomposition` collider |
| Sharps box | 0.097 x 0.174 x 0.180 m outer, 4 mm walls, 0.4 kg, kinematic |
| Cavity / aperture | 0.089 x 0.166 x 0.172 m, 0.055 m drop hole |
| Box collider | **SDF mesh, 256 resolution** (~0.7 mm/voxel) |
| Instrument tray | 0.32 x 0.21 x 0.012 m outer, 3 mm walls, 0.6 kg, kinematic; floor 0.314 x 0.204 m, **9 mm lip** |
| Tray collider | 5 primitive boxes (floor + 4 walls) |
| Materials | assets 5.0/5.0 friction, restitution 0.1; scene material 2.0/2.0, combine `max`; CCD on box and tray |
| Robot | Franka Panda + Robotiq 2F-85 (~0.085 m span) |
| Control | absolute-IK waypoints; PhysX 1/120 s, decimation 8 → **15 Hz control** |

**Layout** (table top z = 0):

* Tray centre (0.47, 0.14, 0.006); tray floor z 0.003; syringes settle to z 0.0087.
* Five lanes at x = 0.354 → 0.586, **0.058 m pitch**, barrels along y. Fixed — no
  jitter, so the initial state is fully deterministic.
* Box centre (0.55, -0.20, 0.09), lid rim z 0.180.
* Reach: syringes 0.38-0.60 m, aperture 0.585 m, against a Panda limit of ~0.855 m.

The two numbers that carry the difficulty: the **9 mm lip against a 13.6 mm
barrel**, and the **0.058 m lane pitch against a ~0.085 m gripper span**.

### Result

**4/5 posted, reward 0.80.** Four syringes end inside the cavity at z 0.010-0.058.
The fifth ends at **z 0.185 against a 0.180 rim** — caught upright *in* the drop
hole, visible standing in the lid at the end of the video. Not a failed grasp:
all five were picked and stood up successfully. 10 waypoints per syringe x 60
steps x 5 = 2700 control steps ≈ 180 s of sim.

---

## Rendering

**These are not Isaac renders.** The RTX renderer will not start on this host, so
Isaac runs physics-only and logs a `traj.npz`; the video is produced offline by
`assets/scenes/_utils/render_traj_pyrender.py`, which rasterizes the logged poses
with pyrender/OpenGL via EGL. Nothing is re-simulated — the same USD geometry is
drawn with the robot links and syringes posed from their recorded per-step world
poses.

```bash
PYOPENGL_PLATFORM=egl .venv-mujoco/bin/python assets/scenes/_utils/render_traj_pyrender.py \
    --traj output/osc_all_syringes_sharps_box/traj.npz \
    --scene assets/scenes/vab/all_syringes_in_sharps_box.usda \
    --azimuth 0 --zoom 0.68 --elevation 0.40 \
    --out output/osc_all_syringes_sharps_box/playback_front.mp4
```

* 960x720, 30 fps, H.264 CRF 20, yuv420p. One frame per control step at 30 fps
  against 15 Hz control → **playback is roughly 2x real time**.
* Front camera: azimuth 0 deg, elevation 0.40, zoom 0.68 (in scene diagonals),
  matching robosuite's `frontview` framing. The module default is azimuth 60.
* Lighting is a key + fill directional rig (ambient 0.04, key 600, fill 8) with
  gamma 1.8. **No shadows or ambient occlusion** — which is why the box cavity
  and the tray pan are authored darker than their rims, or the drop hole and the
  9 mm lip vanish into flat shading.
* Only bodies present in the log animate; anything else draws at its rest pose.
  Harmless here, since the tray and box are kinematic.

## Comparing against the MuJoCo versions

The MuJoCo originals live in the VAB-industrial repo; see
`docs/generated_videos/all_syringes_sharps_box/README.md` there for the full
comparison table. The short version: the five-syringe results are **not directly
comparable as scalars**. This scene is deterministic, so its 0.80 is a single
sample with zero variance, and it sits inside the MuJoCo per-seed range of
0.40-1.00. The predicate here is also stricter (full bounding-box enclosure
versus a centroid-in-AABB test), the grippers differ, and the syringe mass
differs (0.05 kg here, 0.030 kg in the MJCF) despite the meshes being
vertex-for-vertex identical.

What is fair to say is qualitative: the two fail differently. MuJoCo loses one or
two syringes out of the fingers during the stand-upright rotation; Isaac holds all
five through the rotation and misses only the final release.
