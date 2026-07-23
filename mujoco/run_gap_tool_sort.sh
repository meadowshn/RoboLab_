#!/usr/bin/env bash
# Run GaP (graph-as-policy) on the RoboLab MuJoCo tool-sorting scene.
#
# This is the MuJoCo/robosuite path -- it works today and needs no Isaac Sim,
# no Isaac Lab Arena, and no GPU rendering stack. GaP drives
# mujoco/tool_sort_env.py::ToolSortPickPlace through gap/envs/tool_sort_env.py,
# which is registered in GaP's env registry as "tool_sort".
#
# Perception is Grounding-DINO + SAM3 + a Gemini VLM tournament via Vertex, so
# the run needs network access and the VLM credentials in ~/.config/gap/vlm.env.
#
# Usage:
#   ./run_gap_tool_sort.sh              # 8 tools, 2 of each type (the full task)
#   ./run_gap_tool_sort.sh 2tool        # 2 tools (hammer + drill) -- fastest
#   ./run_gap_tool_sort.sh validate     # parse/validate the graph, do not run
#
set -euo pipefail

GAP_ROOT="${GAP_ROOT:-$HOME/graph-as-policy}"
ROBOLAB_MUJOCO_PATH="${ROBOLAB_MUJOCO_PATH:-$HOME/RoboLab/mujoco}"
GAP_VLM_ENV="${GAP_VLM_ENV:-$HOME/.config/gap/vlm.env}"

# EGL keeps MuJoCo's offscreen rendering headless (no X display needed).
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export ROBOLAB_MUJOCO_PATH

# TOOL_SORT_N_PER_TOOL  copies of each of the 4 types (hammer/drill/round_nut/clamp)
# TOOL_SORT_SPREAD=1    lay the tools out on a separated grid in bin1 instead of
#                       dropping them into a pile -- each tool is then cleanly
#                       perceivable. =0 gives the cluttered pile.
MODE="${1:-8tool}"
case "$MODE" in
  8tool)
    GRAPH="$GAP_ROOT/examples/tool_sort/sort_graph_8"   # 8 branches, 2 passes x 4 types
    export TOOL_SORT_N_PER_TOOL=2
    ;;
  2tool)
    GRAPH="$GAP_ROOT/examples/tool_sort/sort_graph"     # hammer -> drill only
    export TOOL_SORT_N_PER_TOOL=1
    ;;
  validate)
    GRAPH="$GAP_ROOT/examples/tool_sort/sort_graph_8"
    export TOOL_SORT_N_PER_TOOL=2
    ;;
  *) echo "unknown mode: $MODE (use 8tool | 2tool | validate)" >&2; exit 2 ;;
esac
export TOOL_SORT_SPREAD="${TOOL_SORT_SPREAD:-1}"

[[ -f "$GAP_VLM_ENV" ]] || { echo "missing VLM env: $GAP_VLM_ENV" >&2; exit 1; }
set -a; . "$GAP_VLM_ENV"; set +a

cd "$GAP_ROOT"

if [[ "$MODE" == "validate" ]]; then
  exec .venv/bin/gap run "$GRAPH" --validate-only
fi

# --sim tool_sort/<task_id>; task_id seeds the clutter layout so runs repeat.
# Video records by default to <trace-dir>/run_video.mp4; pass --no-video to skip.
exec .venv/bin/gap run "$GRAPH" --sim tool_sort/0 "${@:2}"

# ---------------------------------------------------------------------------
# Observed results (2026-07-21, seed 0, spread layout)
#
#   2tool : reward 0.2500  success=False   -- 1 of 4 tools sorted, 5.8 min
#   8tool : reward 0.0000  success=False   -- 0 of 8 tools sorted, 17.7 min
#
# The 8-tool failure is NOT graph flow -- all 8 branches executed and the
# source-bin perception gate worked. The gripper closed on empty air in 7 of 8
# grasps (close_gripper position 0.0125 = fully shut, vs 0.9410 when actually
# holding a tool in the 2-tool run). The perceived OBBs are inflated by mask
# bleed from neighbouring tools, which puts the grasp above the object.
# Both clamp branches additionally failed motion planning: cuRobo could not
# reach compartment 3 (linear plan and plan_to_pose fallback both returned
# None).
#
# Trace + video land in $GAP_ROOT/outputs/run_<timestamp>/
#   run_video.mp4   dag_trace.json   node_data/
# ---------------------------------------------------------------------------
