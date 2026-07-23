# MuJoCo tool-sort scene: asset provenance

Breakdown for `mujoco/tool_sort_env.py` (the `ToolSortPickPlace` scene).

## From robosuite (built-in)

| Asset | Class / file | Notes |
|---|---|---|
| Robot + gripper | `Panda` via `SingleArmEnv` | plus the default OSC controller |
| Bins + table + walls + floor | `BinsArena` (`bins_arena.xml`) | bin2's four-compartment dividers are already in that XML; `bin1_pos`/`table_full_size` don't move the geometry (`tool_sort_env.py:25`) |
| `hammer` tool | `HammerObject` | procedural — box + cylinder geoms, built with `handle_length=0.20, handle_radius=0.018` |
| `round_nut` tool | `RoundNutObject` | procedural box geoms |
| Textures for the industrial finish | `textures/gray-plaster.png`, `textures/steel-scratched.png` via `xml_path_completion` | floor → concrete, walls + workbench → scratched steel plate (`_apply_industrial_finish`, `tool_sort_env.py:412`) |
| `dark-wood` / `table_legs_metal` materials | declared by `bins_arena.xml` | used by the workbench when `industrial_finish=False` |
| Placement samplers | `SequentialCompositeSampler`, `UniformRandomSampler` | driven by a custom clutter sampler |

## Converted from RoboLab USD

| Asset | Source | Output |
|---|---|---|
| `drill` | `assets/objects/ycb/cordless_drill.usd` | `assets/objects/ycb/mujoco/cordless_drill/` — `.xml` + `meshes/cordless_drill.obj` + `textures/obj_000015.png` |
| `clamp` | `assets/objects/ycb/clamp.usd` | `assets/objects/ycb/mujoco/clamp/` — `.xml` + `meshes/clamp.obj` + `textures/obj_000019.png` |

Both go through `assets/objects/_utils/mujoco_export/usd_to_mjcf.py --flavor robosuite`, which emits
the layout `MujocoXMLObject` needs (nested `<body name="object">`, `bottom_site`/`top_site`/
`horizontal_radius_site`, no freejoint, xml-relative asset paths) and re-centers the geom on its
AABB center. They're loaded as `MujocoXMLObject` in `_make_tool` (`tool_sort_env.py:266`).

Regeneration command:

```bash
$PY assets/objects/_utils/mujoco_export/usd_to_mjcf.py \
    --src assets/objects/ycb/cordless_drill.usd \
    --dst assets/objects/ycb/mujoco --flavor robosuite
```

## Authored fresh for this scene (neither)

- **Compartment label plates** — `mujoco/bin_labels/make_bin_labels.py` bakes PNG text textures
  (HAMMER / DRILL / ROUND NUT / CLAMP) onto thin visual-only box geoms laid on bin2's floor, since
  MuJoCo has no scene-graph text primitive.
- **Workbench** — box top + four cylinder legs injected into the arena XML, replacing bins_arena's
  free-floating per-bin legs (`_add_workbench`, `tool_sort_env.py:375`).

## Summary

Of the four tool types it's a 50/50 split: hammer and round nut are robosuite procedural objects;
drill and clamp are YCB meshes converted out of RoboLab's USD library.
