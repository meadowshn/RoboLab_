# MuJoCo / robosuite bin tasks

Two self-contained MuJoCo tasks on a Franka Panda, both using an
**oriented-bounding-box (OBB) grasp**:

1. **hammer pick-and-place** — one hammer, bin1 → bin2. The MuJoCo counterpart to
   the USD/IsaacLab `HammerInBinTask` (`robolab/tasks/benchmark/hammer_in_bin_task.py`).
2. **tool sorting** — four industrial tools piled in bin1, each sorted into the
   labelled compartment of bin2 that names it.

Both are built on **robosuite 1.4 + mujoco 3.9** (the LIBERO/VAB stack), reusing
robosuite's Panda, OSC controller and `BinsArena`.

## Files

- `hammer_pick_place_env.py` — `HammerPickPlace(SingleArmEnv)`: Panda + two bins +
  a hammer laid flat in bin1 (deterministic pose, tunable yaw). Success = hammer
  resting inside bin2.
- `run_hammer_pick_place.py` — scripted OSC policy. Computes the grasp from the
  hammer's OBB and runs approach → descend → close → lift → over-bin → release.
  Also home to the shared OBB helpers (`compute_obb`, `grasp_from_obb`,
  `top_down_grasp_quat`, `go_to`), which take an optional `body_id`.
- `tool_sort_env.py` — `ToolSortPickPlace(SingleArmEnv)`: tools dropped into a
  pile in bin1, sorted into bin2's four labelled compartments. Success = every
  tool in its own compartment; `reward()` is the fraction sorted.
- `run_tool_sort.py` — scripted OSC policy for the above; picks top-of-pile first.
- `render_tool_sort.py` — renders the setup to a PNG (birdseye by default; also
  `wide` / `bin2` / `pile`). Regenerates `tool_sort_setup.png` in the repo root.
- `bin_labels/make_bin_labels.py` — generates the compartment label textures.

## Tool instances

`n_per_tool` (default **2**) sets how many copies of each type go in bin1, so the
default scene has **8** tools. Instances are named `<type>_<k>` — `drill_0`,
`drill_1` — and the compartment mapping stays keyed by *type*, so every copy of a
tool targets the same labelled compartment. Use `env.compartment_of("drill_1")`
rather than indexing the mapping directly. `--only drill_0,clamp_1` sorts a
subset.

## Tool sorting

The four tools, and where each comes from:

| Tool | Source | Geoms |
| --- | --- | --- |
| `hammer` | robosuite `HammerObject` (procedural) | box + cylinder |
| `drill` | YCB `cordless_drill`, converted from USD | mesh |
| `round_nut` | robosuite `RoundNutObject` | box |
| `clamp` | YCB `clamp`, converted from USD | mesh |

The two YCB tools are generated into `assets/objects/ycb/mujoco/` with:

```bash
PY=.venv-mujoco/bin/python
$PY assets/objects/_utils/mujoco_export/usd_to_mjcf.py \
    --src assets/objects/ycb/cordless_drill.usd \
    --dst assets/objects/ycb/mujoco --flavor robosuite
```

`--flavor robosuite` emits the layout `MujocoXMLObject` requires (nested
`<body name="object">`, `bottom_site`/`top_site`/`horizontal_radius_site`, no
freejoint, asset paths relative to the xml folder). The default `standalone`
flavor is unchanged and still produces the `assets/objects/handal/mujoco/` style.

**Compartment mapping.** `bins_arena.xml` already splits bin2 into four
compartments with dividers at its local x=0 and y=0. Indices follow robosuite's
`PickPlace` convention (`pick_place.py::_setup_references`): compartments 0 and 2
sit at low x, compartments 0 and 1 at low y.

| Compartment | Tool | Center (world) |
| --- | --- | --- |
| 0 | hammer | (+0.003, +0.158) |
| 1 | drill | (+0.198, +0.158) |
| 2 | round_nut | (+0.003, +0.403) |
| 3 | clamp | (+0.198, +0.403) |

Labels are baked PNGs on thin visual-only plates — MuJoCo has no scene-graph
text. Regenerate them after editing `LABELS` in `make_bin_labels.py`, which is
the single source of truth for the mapping (`tool_sort_env.py` imports it and
asserts the slugs match its tool names).

The plates lie flat, so their text has no natural "up" in the world; `_LABEL_QUAT`
picks which way it reads and is set so the text is upright in the birdseye doc
render. Change it and the plates' `size` x/y must swap with it to keep the same
world footprint.

**The pile.** Tools are dropped, not placed: each spawns at a random yaw above
the last and falls, so the resting state is a real pile. Two things about the
drop stack matter, and both are handled in `_make_clutter_sampler`:

*Spacing.* Drop heights are spaced by each object's own height (`z_offset` is the
height of an object's *bottom* above the bin floor, so it's a running sum). A
fixed step does not scale past a few tools — the hammers stand ~24cm and the
clamps are ~6cm, so a step sized for the clamps lets the hammers interpenetrate
at spawn (MuJoCo resolves that by flinging them apart), while a step sized for
the hammers builds a tower tall enough that the top tools bounce out of the bin.

*Order.* The stack is built flattest-first. Everything spawns flat — the sampler
only randomises yaw — but a thin object dropped onto the lumpy top of the pile
slides off and comes to rest on its edge, which is what stood the 2cm round nuts
up (52°/74° off horizontal). Dropping the flat ones first lands them on the flat
bin floor and they stay flat (0.6°/1.2°).

*Spread.* Each tool drops into its own jittered grid cell of bin1
(`_drop_cells`), not a shared sampling box — with one box, two tools can draw the
same spot and fully occlude each other however wide the box is. Over 4 seeds the
grid leaves 3.0/8 tools stacked on another vs 4.0/8 for a shared box.
`clutter_spread` (default 1.0) scales the usable footprint; the ranges are
anisotropic because the bin is 0.39 x 0.49, so there is half again as much room
along y.

Eight tools **cannot** be spread without overlap: their circumscribed footprints
need ~0.325 m² against a 0.20 m² bin. Expect contact; `--n_per_tool 1` is the
option if you want them clearly separated.

⚠️ Roughly **one tool per episode ends up outside bin1** (7.75/8 over 4 seeds).
This is not the spread — it is non-monotonic in `clutter_spread` (7.25 / 7.00 /
7.75 at 0.70 / 0.85 / 1.00) — but the drop stack: the last hammer falls from
~0.78m and tools can bounce over the 10cm walls. The real fix is dropping
sequentially in *time* (place, settle, place) so nothing falls far, rather than
stacking them in space. Not implemented.

⚠️ **Do not sort by `top_offset - bottom_offset`.** Robosuite's declared offsets
need not agree with the geometry, and for these tools they invert the order:

| tool | `top - bottom_offset` | true z-extent |
| --- | --- | --- |
| hammer | 3.6cm (the handle *diameter*) | **23.9cm** |
| round_nut | 7.5cm | **2.0cm** |
| drill | 5.7cm | 6.7cm |
| clamp | 3.9cm | 5.7cm |

`HammerObject`'s offsets describe a hammer lying on its side, but its canonical
pose stands the handle up along local z. `_body_z_extent()` measures the real
height off the compiled model instead — which is why the clutter sampler is built
lazily in `_reset_internal` rather than `_load_model`: it needs `self.sim`.

**Scene dressing.** Two cosmetic options, both on by default and both verified to
leave the physics bit-identical (they only add static geometry under the bins and
swap materials):

- `add_workbench=True` — puts a solid bench under *both* bins and removes the
  per-bin visual legs `bins_arena.xml` stands each bin on (they would otherwise
  poke through the bench top).
- `industrial_finish=True` — concrete floor, scratched-steel walls, steel bench
  top, from robosuite's own texture assets. Note `steel-brushed` is a poor choice
  for large surfaces: its directional brushing smears into radial streaks under
  `texuniform`, so `steel-scratched` is used instead.

**Bin geometry is fixed.** `BinsArena` accepts `bin1_pos` and `table_full_size`
but `configure_location()` applies *neither* to the geometry — the bins are
hardcoded in `bins_arena.xml` (bin1 at `0.1 -0.25 0.8`, bin2 at `0.1 0.28 0.8`,
floor half-size `0.2 0.25 0.02`). `table_full_size` only feeds the success-check
math via `self.bin_size`, so changing it silently desyncs the check from the real
dividers rather than resizing anything. Widening the bins needs a custom arena.

This matters because each compartment is only ~19.5×24.5cm while three of the
four tools need more than that at arbitrary yaw (hammer 24.3cm across, round nut
22.0cm, drill ~26.7cm diagonal). They land crowded and overhanging; success is
scored on body center, not clean placement.

## Running

MuJoCo physics is CPU-based, so this runs headless without the GPU/RTX stack that
blocks the IsaacSim side.

Either the `vab` conda env, or a local venv (robosuite is *not* in this repo's
`pyproject.toml`, which installs the IsaacSim stack — keep them separate):

```bash
python3 -m venv .venv-mujoco
.venv-mujoco/bin/pip install "robosuite==1.4.1" "mujoco==3.9.0" usd-core numpy Pillow
```

`usd-core` is only needed to re-run the USD→MJCF conversion, not to run the tasks.
`.venv-mujoco` is gitignored.

```bash
PY=.venv-mujoco/bin/python   # or /mnt/spare-ssd/.../envs/vab/bin/python

# hammer: report the OBB-derived grasp, no motion
MUJOCO_GL=egl $PY mujoco/run_hammer_pick_place.py --probe

# hammer: full pick-and-place (headless), laid at 30 deg
MUJOCO_GL=egl $PY mujoco/run_hammer_pick_place.py --hammer_yaw 30 --hold 80

# tool sort: report the pile and per-tool grasps, no motion
MUJOCO_GL=egl $PY mujoco/run_tool_sort.py --probe

# tool sort: all 8 tools (2 of each type)
MUJOCO_GL=egl $PY mujoco/run_tool_sort.py --hold 60

# tool sort: one of each type instead of two
MUJOCO_GL=egl $PY mujoco/run_tool_sort.py --n_per_tool 1

# tool sort: one instance, tighter pile, recorded
MUJOCO_GL=egl $PY mujoco/run_tool_sort.py --only clamp_0 --clutter_spread 0.3 --video /tmp/sort.gif

# re-render the doc figure (repo-root tool_sort_setup.png)
MUJOCO_GL=egl $PY mujoco/render_tool_sort.py
```

Hammer: verified successful for yaws of 0/30/90/-60/150 degrees.

Tool sort, default 8 tools (`--hold 60 --handle_frac 0.5`): **1 of 8**.

That number is low, and the reason is a genuine trade-off rather than a bug —
worth understanding before tuning anything:

- Flattest-first drop order is what keeps the round nuts flat (see *The pile*),
  but landing flat means landing on the bin floor, which means being at the
  **bottom of the pile**. The descent is blind to neighbours, so the nuts are now
  buried and unreachable. With the old order they sat on top and both sorted.
  Flat and accessible are in tension here; `--clutter_spread` (spread the pile
  wider so fewer tools stack) is the knob that trades between them.
- Conversely, the hammers now land **flat** instead of on end, and `hammer_1`
  sorts — the first hammer ever to succeed. A flat hammer has an in-plane long
  axis, which is exactly what the OBB grasp needs.

For reference, earlier configurations: drop-order-by-declared-offset gave 3 of 8
(nuts on top, on edge); `--n_per_tool 1` gave 2 of 4; `--handle_frac 0` gave 1 of
4 (it fixes nothing and breaks round_nut, whose center is a hole).

None of these move much until `grasp_from_obb` is replaced — the scripted grasp
is the binding constraint, not the scene.

## The OBB grasp (the part to swap later)

`grasp_from_obb()` in `run_hammer_pick_place.py` is the placeholder grasp model
("use OBB for now"). It:

1. Builds the hammer's OBB from the simulator geometry (`compute_obb`).
2. Takes the **longest OBB axis** as the handle direction.
3. Uses the body **center of mass** (biased toward the heavy head) to pick the
   *free* handle end, and grasps partway down it.
4. Yaws the top-down gripper so the fingers close **across** the handle. The yaw
   is wrapped into [-90, 90] deg (the gripper is symmetric under a 180-deg flip)
   to keep the Panda wrist off its joint limit.

Replacing `grasp_from_obb` with a learned/analytic grasp model is the only change
needed to upgrade the grasp; the env and waypoint machinery stay the same.

### Where it breaks, as of the tool-sort task

Steps 2 and 3 above encode "this object is a hammer: a long handle with a heavy
head on one end". The sorting task is the first thing to put non-hammers through
it, and it fails on exactly the assumptions that don't transfer:

- **Long axis is 3D, but the gripper comes straight down.** In a pile the hammer
  settles on end, so its longest axis is *vertical*. Offsetting along it then
  raises the grasp into the air above the object (observed: closing 7.5cm high),
  and `arctan2(long_axis[1], long_axis[0])` is degenerate for a near-vertical
  axis. Using the longest **in-plane** axis would be the principled fix, and is a
  no-op for the hammer task, which lays the hammer flat.
- **A box has no handle.** The drill's in-plane OBB is near-isotropic
  (half-extents `[0.105, 0.110, 0.033]` — a 5mm margin), so `argmax` picks an axis
  from noise and the 50% offset lands off the object (observed: closing 7cm to
  the side).
- **No one `handle_frac` fits all.** round_nut needs an off-center grasp (its
  center is a through-hole); drill needs a centered one. 0.5 → 2/4, 0.0 → 1/4.

`_geom_corners_local` also had no `mjGEOM_MESH` branch and silently collapsed any
mesh to a cube of `geom_size[0]` — the YCB drill became 5.8cm on a side, erasing
the axis the grasp keys off. It now reads the real extents from `geom_aabb`. Any
mesh object added here before that fix would have been quietly mis-grasped.

## Notes

- The grasp yaw is held only for the pick; the carry to bin2 uses the neutral
  home orientation, because the yawed grasp pose is not reachable over bin2.
- `--yaw_offset_deg 90` flips the finger alignment if needed.
- **Rendering with a raw `mujoco.Renderer`**: pass a `MjvOption` with
  `geomgroup[0] = 0`. The default option renders *every* geom group, so the
  robot's collision meshes (group 0, `rgba=[0, 0.5, 0, 1]` per robosuite's
  `contact_geom_rgba`) draw on top of the visual meshes — the arm comes out
  bright green and torn with z-fighting. robosuite's own viewer already hides
  group 0 unless `render_collision_mesh=True`; a bare `mujoco.Renderer` does not.
  Objects are affected too: `duplicate_collision_geoms=True` gives each one a
  group-0 twin of its group-1 visual geom.
- Tools are picked top-of-pile first, but the descent is otherwise blind to
  neighbours — clutter-aware motion is not implemented.
