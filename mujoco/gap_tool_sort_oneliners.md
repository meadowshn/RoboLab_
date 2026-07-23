# GaP on the RoboLab MuJoCo tool-sort scene — one-liners

8-tool variant (2 of each type — the full task):

```bash
cd ~/graph-as-policy && set -a && . ~/.config/gap/vlm.env && set +a && MUJOCO_GL=egl TOOL_SORT_N_PER_TOOL=2 TOOL_SORT_SPREAD=1 ROBOLAB_MUJOCO_PATH=$HOME/RoboLab/mujoco .venv/bin/gap run examples/tool_sort/sort_graph_8 --sim tool_sort/0
```

That's the command on a single line — no backslashes, so it pastes cleanly into
any terminal.

For the faster 2-tool variant, change `sort_graph_8` -> `sort_graph` and
`TOOL_SORT_N_PER_TOOL=2` -> `1`:

```bash
cd ~/graph-as-policy && set -a && . ~/.config/gap/vlm.env && set +a && MUJOCO_GL=egl TOOL_SORT_N_PER_TOOL=1 TOOL_SORT_SPREAD=1 ROBOLAB_MUJOCO_PATH=$HOME/RoboLab/mujoco .venv/bin/gap run examples/tool_sort/sort_graph --sim tool_sort/0
```

---

Equivalent wrapper script: `mujoco/run_gap_tool_sort.sh` (`8tool` | `2tool` |
`validate`), which documents the knobs and records observed results.

Observed 2026-07-21, seed 0, spread layout:

| variant | reward | sorted | wall time |
|---|---|---|---|
| 2tool | 0.2500 | 1 of 4 | 5.8 min |
| 8tool | 0.0000 | 0 of 8 | 17.7 min |

Trace and video land in `~/graph-as-policy/outputs/run_<timestamp>/`
(`run_video.mp4`, `dag_trace.json`, `node_data/`).
