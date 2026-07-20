# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Four-tool sort: the RoboLab/Isaac counterpart to ``ToolSortPickPlace`` in
``mujoco/tool_sort_env.py``.

Two each of hammer, cordless drill, clamp and round nut start cluttered in the
source bin and must be moved to the labelled compartments of the destination bin.

Asset provenance (see the scene file for detail) -- only two of the four are
literally the same asset as the MuJoCo task:
  * ``cordless_drill``, ``clamp`` -- MuJoCo loads MJCF that ``usd_to_mjcf.py``
    generated from these USD files, so they are identical.
  * ``round_nut`` -- an exact box-for-box USD transcription of robosuite's
    procedural ``RoundNutObject`` (same bounding box, verified).
  * ``hammer`` -- the HANDAL scanned mesh. MuJoCo uses robosuite's procedural
    ``HammerObject``, which has no USD equivalent, so this one genuinely differs.

KNOWN GAP -- this task does NOT check per-compartment sorting.
``mujoco/tool_sort_env.py`` scores each tool against its own labelled
compartment via ``COMPARTMENT_TO_TOOL``. RoboLab has no per-compartment
predicate: ``object_in_container`` bounds-checks the container's whole local
AABB, so all four compartments read as one container and any tool anywhere in
``bin_dest`` satisfies it. The task below therefore verifies transfer, not
sorting. Expressing the compartment target would mean conjoining
``object_in_container`` with the relational predicates (``object_left_of`` /
``object_in_front_of`` against ``bin_dest``) to pin a quadrant, which is
untested here -- their 45-degree cone plus the ``level()`` conjunct is not
obviously well-behaved for an object resting inside the reference container.
"""

from dataclasses import dataclass

import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from robolab.core.scenes.utils import import_scene
from robolab.core.task.conditionals import object_in_container, pick_and_place
from robolab.core.task.task import Task

# Two copies of each of the four tool types. Eight tools cannot lie flat in the
# source bin -- their footprints sum to ~0.159 m2 against a 0.1495 m2 interior --
# so the second copy of each spawns above the first and the settle pass drops it
# into a pile, mirroring the MuJoCo task's clutter sampler (n_per_tool=2).
TOOL_TYPES = ["hammer", "cordless_drill", "clamp", "round_nut"]
TOOLS = TOOL_TYPES + [f"{t}_1" for t in TOOL_TYPES]


@configclass
class ToolSortFourTerminations:
    """Termination configuration for the four-tool sort task."""
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(
        func=object_in_container,
        params={
            "object": TOOLS,
            "container": "bin_dest",
            "gripper_name": "gripper",
            # Every tool genuinely fits its compartment with >=21 mm margin, so
            # the containment check does not need slack to paper over geometry.
            "tolerance": 0.01,
            "require_contact_with": True,
            "require_gripper_detached": True,
            # Guards against scoring a tool that is still mid-settle, perched on
            # a divider rather than resting in a compartment.
            "require_stationary": True,
            "logical": "all",
        }
    )


@dataclass
class ToolSortFourTask(Task):
    contact_object_list = TOOLS + ["bin_source", "bin_dest", "table"]
    scene = import_scene("vab/tool_sort_four.usda", contact_object_list)
    terminations = ToolSortFourTerminations
    instruction = {
        "default": "Move all the tools from the left bin into the right bin",
        "vague": "Tidy the tools away into the other container",
        "specific": (
            "Pick up each tool from the cluttered left bin in turn and place it into "
            "the matching labelled compartment of the divided bin on the right"
        ),
    }
    # Eight picks rather than four, so double the horizon.
    episode_length_s: int = 480
    attributes = ["semantics", "long_horizon"]

    subtasks = [
        pick_and_place(
            object=TOOLS,
            container="bin_dest",
            logical="all",
            score=1.0,
        )
    ]
