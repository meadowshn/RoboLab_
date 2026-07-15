# LIBERO → RoboLab Port: Progress Notes

_Host: athena5 · Ubuntu 26.04 · kernel 7.0 · RTX 4090 · driver 595.71 · CUDA 13.2 · no sudo · no Docker · native uv venv_

## 0. Goal
Port the LIBERO task `pick_up_the_cream_cheese_and_place_it_in_the_basket` from
MuJoCo/VAB to RoboLab/Isaac Sim, run GaP's policy on both sides, and build
asset- and task-level comparisons between LIBERO, Isaac Lab Arena, and RoboLab.

---

## 1. The central blocker: Isaac Sim RTX renderer crashes (IOMMU)
- **Symptom:** any headless run with `enable_cameras=True` segfaults during Kit
  boot, in `librtx.scenedb.plugin` → `carbOnPluginStartup` (exit 139 / SIGSEGV),
  right after the log prints `IOMMU is enabled`.
- **Root cause:** the kernel IOMMU is in **DMA-FQ mode** (`iommu=soft` in
  `/proc/cmdline`, group type `DMA-FQ`). NVIDIA's RTX renderer needs **PCIe
  peer-to-peer DMA**, which that mode blocks. Corroborated by Warp's `CUDA
  error 36 (NOT_SUPPORTED)` and the binary's own string
  "Detected IOMMU is enabled. Running CUDA peer-to-peer … validation."
- **Not the cause:** missing display / EGL / GPU. Headless Vulkan context comes
  up fine without an X server; the crash is downstream at renderer init.
  Verified by running the canonical 6-step offscreen recipe and an explicit
  EGL-forced attempt — both crash at the same RTX plugin.
- **The one fix (needs sudo + reboot):** set `iommu=pt` (passthrough) in
  `/etc/default/grub` → `update-grub` → reboot. We have **no sudo** and
  `/etc/default/grub` is not writable, so this is pending a sysadmin.
- **Consequence:** physics/control run fine headless; **camera rendering does
  not**. All RoboLab visuals are produced with **offscreen software/GPU
  renderers (pyrender / Blender), not Isaac RTX.**

---

## 2. Task port (LIBERO/BDDL → RoboLab)
- Source spec = the VAB YAML (VAB's port of the LIBERO BDDL task).
- Mapping: `language:`→instruction dict; `objects:`→USD assets; per-seed
  `inits:`→scene transforms; `contained_in` predicate→RoboLab
  `object_in_container` termination (`tolerance=0.1`).
- **Coordinate transform:** LIBERO is robot-relative; RoboLab world =
  `robot_xyz + [0.55, 0, 0]`, quaternion `xyzw → wxyz`. (Both Z-up; pyrender is
  Y-up so render placement adds a Z-up→Y-up rotation.)
- **task_id gotcha:** in GaP/VAB classic LIBERO numbering, **cream cheese =
  task_id 1** (not the alphabetical index).
- Created `robolab/tasks/benchmark/vab_cream_cheese_task.py` and scene
  `assets/scenes/vab/cream_cheese_basket.usda` (table + Franka mount + all 6
  objects + basket at seed-0 layout).

---

## 3. Asset conversion (LIBERO meshes → RoboLab USD)
- Per-object converter: parses OBJ **or** MuJoCo `.msh`, bakes the MuJoCo
  `scale` (incl. non-uniform), applies RoboLab physics schema (RigidBodyAPI,
  MassAPI, convex-decomposition collision, friction 5.0), binds OmniPBR diffuse
  texture, relative paths.
- **Coverage: 56 of 57 LIBERO objects**
  - `stable_hope_objects` rigid: **29/29**
  - `stable_scanned_objects` rigid: **16/17** (skip `red_sticker`, a decal)
  - `articulated_objects`: **11/12** (skip `short_fridge`, MJCF schema element);
    rendered as static rest-pose geometry, not yet articulated USD.
- Catalog regenerated (357 objects total).

---

## 4. Policy / controller execution
- **LIBERO/MuJoCo:** GaP quickstart computation-graph policy (Grounding-DINO +
  SAM3 + VLM perception → top-down OBB grasp → transport), **OSC_POSE**
  controller, Gemini-2.5-pro VLM via Vertex. After pointing the graph at "cream
  cheese" and cherry-picking the upstream flat-object grasp fix (`2a813f0`), the
  run **succeeds** (reward 1.0).
- **RoboLab/Isaac Sim:** drove the Franka with RoboLab's **absolute
  differential-IK** controller (`DroidIKActionCfg`) using GaP's Cartesian
  waypoints, headless/physics-only (cameras off → no RTX). The **Robotiq 2F-85**
  gripper grasps the cream cheese and places it in the basket; the
  `object_in_container` success predicate fires.
  - Gripper note: RoboLab uses a Robotiq 2F-85, not the Panda parallel jaw.
  - Basket caveat: PhysX falls its collision back to a **convex hull** (no
    cavity), so the cheese rests at the rim rather than deep inside.

---

## 5. Rendering approaches & findings
- **pyrender (EGL, software):** first RoboLab renders; flat/washed-out (diffuse
  texture only, no PBR/tonemapping).
- **Blender/Cycles (CPU path-trace):** vivid PBR; ~215 s for 90 frames.
- **Blender/Eevee (EGL GPU):** vivid PBR, ~12 s for 90 frames — the practical
  choice. Confirms GPU/EGL rendering works on this host (it just isn't RTX).
- **Material findings:**
  - Robot/kitchen "missing textures" were **flat-material assignment on my
    side**, not a sim issue. Robot colors recovered from
    `diffuse_color_constant` (black joints, grey links).
  - **Direct Blender USD import does NOT translate the materials** — the assets
    use **NVIDIA MDL** (`Paint_Eggshell_Vanilla`, `Aluminum_Brushed`, …);
    Blender imports geometry + material *names/assignments* but empty shader
    node trees. Worked around by mapping each MDL material *name* → a PBR
    material. True MDL appearance is only reproducible in Isaac RTX.
  - The kitchen asset is genuinely mostly light/monochrome by design.

---

## 6. USD → MuJoCo round-trip (information loss)
- Converter writes MJCF + OBJ + texture per object; all load & render in MuJoCo.
- **Preserved (lossless):** visual mesh (full res), UVs, diffuse texture,
  collision mesh, mass, scale (geometry identical).
- **Lost / degraded:** OmniPBR material (roughness/metallic/specular → diffuse
  only); friction model (USD static+dynamic → single MuJoCo sliding coeff);
  restitution (→ solref/solimp, different model); convex-decomposition flag
  (→ single convex hull); USD metadata (class/dataset/description → dropped);
  CCD flag. **Net: geometrically lossless; physics-model + metadata lossy.**

---

## 7. Framework comparison

| | Embodiment | Physics | Controller | Rendering & cameras | Task spec |
|---|---|---|---|---|---|
| **LIBERO** | Franka Panda, fixed base, parallel-jaw | MuJoCo | OSC_POSE (ee-pose) | MuJoCo (OpenGL); fixed world cams `agentview` + `robot0_eye_in_hand` | BDDL files |
| **Isaac Lab Arena – LIBERO** | Multi-embodiment; canonical **PandaOmron** (Franka on wheeled Omron base); also DoublePiper/X7S/G1/DoublePanda | NVIDIA PhysX (Isaac Sim) | Differential IK (damped least-squares) | Isaac Sim; robot-mounted `agentview_left/right` on the mobile base | runtime Python class |
| **RoboLab (Isaac Sim)** | Franka Panda + **Robotiq 2F-85**, fixed base | NVIDIA PhysX (Isaac Sim) | Joint-position **and** absolute diff-IK (ee-pose) | Omniverse RTX (Hydra); TiledCamera presets¹ | Python `@configclass` + USD scene + predicates |

¹ RTX blocked on this host (IOMMU); physics/control run headless.

---

## 8. Deliverables (files)

**Videos**
- `libero_gap_cream_cheese.mp4` — real GaP success in MuJoCo
- `robolab_gap_cream_cheese_osc.mp4` — RoboLab IK controller, exact robot meshes
- `robolab_gap_cream_cheese_kitchen_egl.mp4` — full layout, kitchen, Eevee/EGL
- `robolab_gap_cream_cheese_kitchen_pbr.mp4` — same, Cycles path-traced
- `robolab_gap_cream_cheese_kitchen_usdmat.mp4` — kitchen via direct USD import + MDL-name material mapping
- `side_by_side_comparison.mp4` — earlier LIBERO vs RoboLab static comparison

**Object sheets**
- `robolab_object_sheet.png` — original 7 task objects
- `robolab_object_sheet_all.png` — all 56 objects (45 rigid + 11 articulated)

**Scripts (committable, not /tmp)**
- `examples/render_object_sheet.py` — the deliverable render script (rigid + articulated → labeled sheet); camera configurable to match LIBERO
- `examples/run_osc_cream_cheese.py` — RoboLab OSC/IK controller driver
- `assets/objects/_utils/libero_import/convert_rigid_to_usd.py` — rigid LIBERO → USD
- `assets/objects/_utils/libero_import/extract_articulated_meshes.py` — articulated MJCF → OBJ (MuJoCo)
- `assets/objects/_utils/libero_import/render_full_object_sheet.py` — full-sheet renderer
- `robolab/tasks/benchmark/vab_cream_cheese_task.py`, `assets/scenes/vab/cream_cheese_basket.usda`
- `assets/objects/libero/` — 45 converted rigid object USDs
- `assets/objects/libero_mjcf_roundtrip/` — USD→MuJoCo round-trip output + `roundtrip_report.json`

---

## 9. Open items / next steps
1. **Set `iommu=pt`** (sysadmin) → unlocks native Isaac RTX rendering; the
   canonical offscreen recipe should then run unchanged.
2. Articulated objects are static visual geometry — not yet articulated RoboLab
   USD (multi-link + joints).
3. `short_fridge` (MJCF schema) and `red_sticker` (decal) not converted.
4. Distractors in the kitchen videos are static props (controller sim scene had
   only cream cheese + basket); re-run against the full scene to simulate them.
5. True MDL material appearance needs RTX; Blender path uses name-mapped PBR.
