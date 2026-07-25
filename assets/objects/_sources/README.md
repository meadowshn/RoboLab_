# MuJoCo Tool Assets

Industrial tools imported from downloaded 3D models (Sketchfab and similar),
converted straight to MJCF. Destined for the
[VAB-industrial](https://github.com/ehehee/VAB-industrial) benchmark.

Layout, one directory per tool:

```
MuJoCo/
  _sources/<name>.zip          # original download, kept so imports are reproducible
  <name>/
    <name>.xml                 # MJCF, robosuite flavor
    meshes/<name>.obj
    textures/<tex>.png
```

## Importing a zip

```bash
.venv/bin/python3 assets/objects/_utils/sketchfab_import/convert_sketchfab_to_mjcf.py \
    MuJoCo/_sources/pipe_wrench.zip \
    --name pipe_wrench \
    --target-size 0.25 \
    --mass 0.9 \
    --description "Steel pipe wrench with adjustable jaw" \
    --author "Model Author" \
    --source-url https://sketchfab.com/3d-models/...
```

The script prints the raw source extents, the scale factor, and the final metre
extents. **Check those before accepting the result** — `--target-size` is the
only thing standing between you and a 40-metre wrench, since downloaded models
carry no reliable real-world unit.

Key flags:

| Flag | Purpose |
|------|---------|
| `--target-size` | Longest bbox dimension in metres. Required in practice. |
| `--rotate RX,RY,RZ` | Extra degrees after the up-axis fix. Sets the rest pose. |
| `--up y\|z` | Override source up-axis if auto-detection is wrong. |
| `--mass` | Body mass in kg (default 0.05 — almost always worth setting). |
| `--split AXIS:POS` | Cut the collider into convex pieces. See below — often the difference between a usable tool and a blob. |
| `--texture` | Supply a diffuse texture the loader could not recover. |
| `--tex-max-size` | Downscale the texture (default 1024). Sketchfab ships 4K maps at ~7 MB each. |
| `--collision separate` | Full-res visual geom + decimated collider, instead of one geom doing both. |
| `--flavor standalone` | Plain freejoint body for bare MuJoCo instead of the robosuite layout. |

## Why not go through USD

`assets/objects/_utils/sketchfab_import/convert_sketchfab_to_usd.py` +
`assets/objects/_utils/mujoco_export/usd_to_mjcf.py` looks like the same trip in
two hops, but it is not. `usd_to_mjcf.py` emits **one geom per `Mesh` prim**, and
the USD importer writes two of them (`<name>_vis` and `<name>_col`). A
Sketchfab-sourced object therefore arrives with its collision hull overlapping
its visual mesh, and — because it now has two parts — its mass redistributed
across both by volume (`part_density`). The shipped YCB/HANDAL USDs are
single-mesh, which is why that path works for them and breaks here.

The direct path also needs only `trimesh` + `numpy`, where the USD path needs
`pxr` from the Isaac Sim extension cache.

Use the USD path when the asset is bound for **Isaac**; use this one when it is
bound for **MuJoCo**.

## Collision shape: the thing to watch

MuJoCo collides a mesh geom as its **convex hull**. For a hammer, a screwdriver
or a socket that is fine. For anything with an opening — an open-end wrench,
pliers, a C-clamp, a hook — the hull fills the gap, and the tool will never hook
or seat on anything in simulation.

`coacd` / VHACD are not installed, so there is no *automatic* decomposition.
`--split` is the manual answer: give it one or more axis-aligned planes (in final
metres, from the centred origin) and each region becomes its own geom, hulled
independently.

The flathead screwdriver is the worked example. Imported whole, the hull cones
straight from the handle to the tip and the 4.5 mm shaft collides at up to
23.7 mm — **5.2x oversize**, a solid cone no gripper could grasp and no slot
would accept. One cut at the shaft/handle boundary drops that to ~1.4x:

```bash
--split x:-0.012
```

To find the right plane, slice the mesh and compare diameters against the hull:

```python
import numpy as np, trimesh
mesh = trimesh.load("MuJoCo/<name>/meshes/<name>_vis.obj", process=False)
for x in np.linspace(-0.095, 0.095, 14):
    sec = mesh.section(plane_origin=[x,0,0], plane_normal=[1,0,0])
    v = np.array(sec.vertices)
    print(f"{x*1000:7.1f} mm  {np.linalg.norm(v[:,1:]-v[:,1:].mean(0),axis=1).max()*2*1000:6.1f} mm")
```

Cut where the profile steps sharply. Diminishing returns set in fast — a third
piece on the screwdriver bought no measurable improvement, because the remaining
error is a short flare collar that no axis-aligned plane isolates.

Mass is apportioned across pieces by hull volume, i.e. assuming uniform density.
For a steel-shaft/plastic-handle tool that slightly understates the shaft, but it
puts the centre of mass in the handle, which is where it belongs.

## Verifying an import

```bash
.venv/bin/python3 - <<'EOF'
import mujoco, numpy as np
m = mujoco.MjModel.from_xml_path("MuJoCo/pipe_wrench/pipe_wrench.xml")
print("geoms", m.ngeom, "mass", m.body_mass[1], "inertia", m.body_inertia[1])
EOF
```

Requires `mujoco` in the venv (`uv pip install mujoco --python .venv/bin/python3`).
It is not in `requirements.txt`, which covers the Isaac/USD side only.

## Wiring a tool into the sort task

`mujoco/tool_sort_env.py` resolves tool MJCFs through `TOOL_MJCF` and assigns
them to bin compartments via `COMPARTMENT_TO_TOOL`. A new tool needs an entry in
both, plus a label image under `mujoco/bin_labels/` if it is a sort target.
