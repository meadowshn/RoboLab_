# MuJoCo / robosuite hammer pick-and-place

A self-contained MuJoCo task where a Franka Panda picks a hammer out of one bin
and places it in another, using an **oriented-bounding-box (OBB) grasp**. This is
the MuJoCo counterpart to the USD/IsaacLab `HammerInBinTask`
(`robolab/tasks/benchmark/hammer_in_bin_task.py`).

It is built on **robosuite 1.4 + mujoco 3.9** (the LIBERO/VAB stack), reusing
robosuite's Panda, OSC controller, `BinsArena`, and the procedurally generated
`HammerObject` — so there is no external mesh or MJCF asset to manage.

## Files

- `hammer_pick_place_env.py` — `HammerPickPlace(SingleArmEnv)`: Panda + two bins +
  a hammer laid flat in bin1 (deterministic pose, tunable yaw). Success = hammer
  resting inside bin2.
- `run_hammer_pick_place.py` — scripted OSC policy. Computes the grasp from the
  hammer's OBB and runs approach → descend → close → lift → over-bin → release.

## Running

MuJoCo physics is CPU-based, so this runs headless without the GPU/RTX stack that
blocks the IsaacSim side. Use the `vab` conda env (has robosuite + mujoco):

```bash
PY=/mnt/spare-ssd/meadowshen/miniconda3/envs/vab/bin/python

# report the OBB-derived grasp, no motion
MUJOCO_GL=egl $PY mujoco/run_hammer_pick_place.py --probe

# full pick-and-place (headless), hammer laid at 30 deg
MUJOCO_GL=egl $PY mujoco/run_hammer_pick_place.py --hammer_yaw 30 --hold 80

# random hammer orientation each run
MUJOCO_GL=egl $PY mujoco/run_hammer_pick_place.py --randomize
```

Verified successful for hammer yaws of 0/30/90/-60/150 degrees.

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

## Notes

- The grasp yaw is held only for the pick; the carry to bin2 uses the neutral
  home orientation, because the yawed grasp pose is not reachable over bin2.
- `--yaw_offset_deg 90` flips the finger alignment if needed.
