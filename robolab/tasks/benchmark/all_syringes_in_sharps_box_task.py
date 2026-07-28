# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Put all five syringes in the sharps box: the RoboLab/Isaac counterpart to the
MuJoCo BDDL ``put_all_syringes_in_the_sharps_box`` task.

Five syringes lie in a shallow instrument tray; a sealed yellow sharps disposal
box stands beside it. Every syringe must end up inside the box's cavity, which
each can only reach by being posted through the drop hole in the lid.

This is the repeated form of ``syringe_in_sharps_box_task.py`` -- read that file
first, since the goal predicate, the asset provenance and the reasons behind both
are argued there and are unchanged here. What this task adds is the *sequence*:
the arm has to come back for the next syringe four more times, and every syringe
already posted has to stay posted while the rest go in.

Port notes vs. the MuJoCo BDDL:
  * SCENE -- the BDDL welds the tray into the bin1 body and the box into a bin2
    compartment; here both are kinematic (immovable) rigid bodies standing on the
    table, so the arm can shove neither. Bins are stripped in both.
  * TRAY -- new asset, ``assets/objects/_utils/make_tray.py``, shared with the
    MuJoCo side. Its size is not cosmetic: the lanes it spaces the syringes into
    are what make them individually graspable. At the 0.035 m spacing a shorter
    tray produces, the gripper's open fingers come down on the syringes either
    side of the target rather than straddling it, the descent stalls 6-8 mm high
    and the grasp closes on nothing -- measured on the MuJoCo side before the
    tray was lengthened to 0.40 m.
  * GOAL -- the BDDL goal is five ``(In syringe_k syringe_box_region)`` conjuncts.
    Here that is one ``object_enclosed`` over the list of five with
    ``logical="all"``, which is the same conjunction; see the single-syringe task
    for why ``object_enclosed`` rather than ``object_inside`` /
    ``object_in_container`` (both admit a syringe resting on the sealed lid).
  * SCORING -- the MuJoCo runner reports a fraction, and a run that posts four of
    the five scores 0.8 rather than 0. The subtask below preserves that: one
    group per syringe, so partial progress is visible, rather than a single
    all-or-nothing condition.
  * DEMONSTRATOR -- the MuJoCo scripted waypoints do NOT port; RoboLab tasks
    define success only, not how to achieve it. There is a scripted Isaac
    demonstrator alongside this task, ``examples/run_osc_all_syringes_sharps_box.py``,
    which scores 4/5 (reward 0.80): the fifth syringe ends caught upright in the
    drop hole rather than through it. For reference on difficulty, the MuJoCo
    baseline averages ~0.64 over seeds 0-4, and fails differently -- it loses one
    or two syringes out of the fingers during the stand-upright rotation, where
    the Isaac demonstrator holds all five and only misses the last release.
"""

from functools import partial
from dataclasses import dataclass

import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from robolab.core.scenes.utils import import_scene
from robolab.core.task.conditionals import object_enclosed, object_grabbed
from robolab.core.task.subtask import Subtask
from robolab.core.task.task import Task

#: Prim names of the five syringes, in tray order. USD prim naming puts the
#: first instance under the bare asset name, hence ``syringe`` and not
#: ``syringe_0``.
SYRINGES = ["syringe", "syringe_1", "syringe_2", "syringe_3", "syringe_4"]


@configclass
class AllSyringesInSharpsBoxTerminations:
    """Termination configuration for the all-syringes-in-sharps-box task."""
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(
        func=object_enclosed,
        params={
            "object": SYRINGES,
            "container": "sharps_box",
            # Every syringe, not any -- the BDDL goal is a conjunction of five.
            "logical": "all",
            # Centroid inside the box's closed hull, standing in for the BDDL
            # cavity region. No `tolerance`: the containment predicates take the
            # argument for backward compatibility but ignore it.
            #
            # Each syringe must have come to rest inside...
            "require_contact_with": True,
            # ...and the gripper must have let go.
            "require_gripper_detached": True,
            "gripper_name": "gripper",
        },
    )


@dataclass
class AllSyringesInSharpsBoxTask(Task):
    contact_object_list = SYRINGES + ["sharps_box", "instrument_tray", "table"]
    scene = import_scene("vab/all_syringes_in_sharps_box.usda", contact_object_list)
    terminations = AllSyringesInSharpsBoxTerminations
    instruction = {
        "default": (
            "Pick up each of the five syringes from the tray and drop them one at "
            "a time through the hole in the top of the yellow sharps disposal box"
        ),
        "vague": "Dispose of all the syringes in the sharps box",
        "specific": (
            "Grasp each of the five syringes lying in the instrument tray in turn, "
            "stand it upright, and post it through the circular hole in the lid of "
            "the yellow sealed sharps disposal box, until the tray is empty"
        ),
    }
    # Five of the single-syringe task's 90 s picks, run back to back. Budgeted at
    # the full multiple rather than something tighter: each pick needs the same
    # reorientation and posting as the one-syringe task, and a horizon that only
    # fits an idealised run makes the last syringe unreachable rather than hard.
    episode_length_s: int = 450
    # semantics: recognise the syringes, the tray and the sharps box.
    # affordance: understand the box is entered through the lid hole.
    # reorientation: each syringe must be stood upright to post it.
    # counting / long_horizon: all five, one at a time, without disturbing those
    # already posted.
    attributes = ["semantics", "affordance", "reorientation", "counting", "long_horizon"]

    # One group per syringe, each a grab -> enclosed sequence, so a run that
    # posts some of them scores proportionally. `logical="all"` across the groups
    # is the BDDL conjunction; the custom subtask (rather than the pick_and_place
    # composite) keeps the placement check matching the success predicate
    # (object_enclosed) rather than the composite's open-top object_in_container.
    subtasks = [
        Subtask(
            name="pick_and_post_all_syringes",
            conditions={
                syringe: [
                    (partial(object_grabbed, object=syringe), 0.0),
                    (
                        partial(
                            object_enclosed,
                            object=syringe,
                            container="sharps_box",
                            require_contact_with=True,
                            require_gripper_detached=True,
                        ),
                        1.0,
                    ),
                ]
                for syringe in SYRINGES
            },
            logical="all",
            score=1.0,
        )
    ]
