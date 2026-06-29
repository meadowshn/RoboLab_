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
class CreamCheeseInBasketTerminations:
    """Termination configuration for VAB cream-cheese task."""
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(
        func=object_in_container,
        params={
            "object": "cream_cheese",
            "container": "basket",
            "gripper_name": "gripper",
            "tolerance": 0.1,
            "require_contact_with": True,
            "require_gripper_detached": True,
        }
    )


@dataclass
class CreamCheeseInBasketTask(Task):
    contact_object_list = ["cream_cheese", "basket", "table"]
    scene = import_scene("vab/cream_cheese_basket.usda", contact_object_list)
    terminations = CreamCheeseInBasketTerminations
    instruction = {
        "default": "Pick the cream cheese and place it in the basket",
        "vague": "Put the dairy product in the container",
        "specific": "Grasp the cream cheese block and place it inside the wicker basket on the table",
    }
    episode_length_s: int = 50
    attributes = ["semantics", "simple"]

    subtasks = [
        pick_and_place(
            object=["cream_cheese"],
            container="basket",
            logical="all",
            score=1.0,
        )
    ]
