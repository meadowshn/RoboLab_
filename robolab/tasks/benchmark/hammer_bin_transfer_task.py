# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two-bin hammer transfer: the RoboLab counterpart to the MuJoCo
``HammerPickPlace`` task in ``mujoco/hammer_pick_place_env.py``.

The hammer starts lying flat in the source bin at a 30-degree yaw and must be
moved to the compartmented destination bin. The yaw is what makes the OBB grasp
non-trivial -- the gripper has to rotate to align with the handle's principal
axis rather than grabbing along a world axis.

This is distinct from ``HammerInBinTask``, which starts the hammer loose on the
table with a single undivided bin.
"""

from dataclasses import dataclass

import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from robolab.core.scenes.utils import import_scene
from robolab.core.task.conditionals import object_in_container, pick_and_place
from robolab.core.task.task import Task


@configclass
class HammerBinTransferTerminations:
    """Termination configuration for the two-bin hammer transfer task."""
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(
        func=object_in_container,
        params={
            "object": "hammer",
            "container": "bin_dest",
            "gripper_name": "gripper",
            # The 0.5-scaled hammer genuinely fits inside bin_a06, so the loose
            # 0.1 slack HammerInBinTask needs (its 0.41 m hammer cannot fit in
            # bin_b04 at all) is not required here. 0.01 keeps the check honest:
            # with a 0.15 m container half-width, a 0.1 tolerance would accept a
            # centroid well outside the bin.
            "tolerance": 0.01,
            "require_contact_with": True,
            "require_gripper_detached": True,
            # The MuJoCo version of this task reported success for a hammer that
            # was still perched on a divider mid-settle. Requiring it to be at
            # rest closes that hole.
            "require_stationary": True,
        }
    )


@dataclass
class HammerBinTransferTask(Task):
    contact_object_list = ["hammer", "bin_source", "bin_dest", "table"]
    scene = import_scene("vab/hammer_two_bin.usda", contact_object_list)
    terminations = HammerBinTransferTerminations
    instruction = {
        "default": "Pick up the hammer from the left bin and place it in the right bin",
        "vague": "Move the tool to the other container",
        "specific": (
            "Grasp the hammer by its handle, lift it out of the left bin, and "
            "drop it into one of the compartments of the right bin"
        ),
    }
    episode_length_s: int = 60
    attributes = ["semantics", "simple"]

    subtasks = [
        pick_and_place(
            object=["hammer"],
            container="bin_dest",
            logical="all",
            score=1.0,
        )
    ]
