# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from robolab.core.scenes.utils import import_scene
from robolab.core.task.conditionals import object_in_container, pick_and_place
from robolab.core.task.task import Task


@configclass
class HammerInBinTerminations:
    """Termination configuration for the hammer pick-and-place task."""
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(
        func=object_in_container,
        params={
            "object": "hammer",
            "container": "bin",
            "gripper_name": "gripper",
            "tolerance": 0.1,
            "require_contact_with": True,
            "require_gripper_detached": True,
        }
    )


@dataclass
class HammerInBinTask(Task):
    contact_object_list = ["hammer", "bin", "table"]
    scene = import_scene("vab/hammer_bin.usda", contact_object_list)
    terminations = HammerInBinTerminations
    instruction = {
        "default": "Pick up the hammer and place it in the bin",
        "vague": "Put the tool in the container",
        "specific": "Grasp the hammer by its handle and place it inside the bin on the table",
    }
    episode_length_s: int = 60
    attributes = ["semantics", "simple"]

    subtasks = [
        pick_and_place(
            object=["hammer"],
            container="bin",
            logical="all",
            score=1.0,
        )
    ]
