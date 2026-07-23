# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""All-USD flavor of the MuJoCo tool-sorting task: every tool is a mesh
converted out of RoboLab's USD library, none are robosuite primitives.

``tool_sort_env.ToolSortPickPlace`` mixes two procedural robosuite objects
(``HammerObject``, ``RoundNutObject``) with two converted YCB meshes. This
variant swaps the procedural pair for their USD counterparts, so the four tools
are exactly the ones the Isaac scene loads (``assets/scenes/vab/tool_sort_four.usda``):

  * hammer    -> ``assets/objects/handal/hammer.usd``               (HANDAL mesh)
  * drill     -> ``assets/objects/ycb/cordless_drill.usd``          (YCB mesh)
  * round_nut -> ``assets/objects/robosuite/round_nut/round_nut.usda`` (9 boxes)
  * clamp     -> ``assets/objects/ycb/clamp.usd``                   (YCB mesh)

Everything else -- arena, bins, compartment labels, sampler, success check -- is
inherited unchanged, so the two envs are directly comparable and the same
scripted policy drives both.

Regenerate the two extra MJCF assets with::

    $PY assets/objects/_utils/mujoco_export/usd_to_mjcf.py \
        --src assets/objects/handal/hammer.usd \
        --dst assets/objects/handal/mujoco_robosuite --flavor robosuite
    $PY assets/objects/_utils/mujoco_export/usd_to_mjcf.py \
        --src assets/objects/robosuite/round_nut/round_nut.usda \
        --dst assets/objects/robosuite/mujoco --flavor robosuite

(The handal export goes to ``mujoco_robosuite/`` rather than the existing
``handal/mujoco/``, which holds the ``standalone`` flavor of the same objects.)

How the tools differ from the procedural ones -- both are physics-relevant:

  * The **hammer** is a HANDAL scan whose canonical pose lies flat (3.8cm tall,
    21.5cm across) where ``HammerObject`` stands its handle up (24cm tall). It
    is therefore the *flattest* tool here rather than the bulkiest, which
    reverses its position in the drop order; ``_drop_order`` measures height off
    the compiled model, so this needs no change. It is also 0.50kg against the
    procedural hammer's 0.098kg.
  * The **round nut** is an exact box-for-box transcription (same 0.1391 x
    0.1077 x 0.0200 bounding box, hole intact -- the converter keeps the nine
    Mesh prims as nine geoms precisely so MuJoCo's per-geom convex hull does not
    fill the hole in). It carries the USD's 0.05kg rather than the MJCF's
    density-derived 0.019kg.

Run with the repo's MuJoCo venv:

    MUJOCO_GL=egl .venv-mujoco/bin/python mujoco/run_tool_sort.py --usd --probe
"""
import os

from tool_sort_env import _REPO, ToolSortPickPlace

HANDAL_MJCF_DIR = os.path.join(_REPO, "assets", "objects", "handal", "mujoco_robosuite")
ROBOSUITE_MJCF_DIR = os.path.join(_REPO, "assets", "objects", "robosuite", "mujoco")


class ToolSortPickPlaceUSD(ToolSortPickPlace):
    """ToolSortPickPlace with all four tools sourced from converted USD."""

    TOOL_MJCF = {
        **ToolSortPickPlace.TOOL_MJCF,
        "hammer": os.path.join(HANDAL_MJCF_DIR, "hammer", "hammer.xml"),
        "round_nut": os.path.join(ROBOSUITE_MJCF_DIR, "round_nut", "round_nut.xml"),
    }

    # Drop order is inherited: flattest first. Note this now puts the hammers at
    # the *bottom* of the pile -- the HANDAL hammer lies flat at 1.9cm where
    # HammerObject stands 24cm tall -- so they end up partly under the drills.
    # Dropping them last instead is worse, not better: they land on the 40cm
    # spawn tower and slide off, ending up perched on the bin rim with up to
    # 10cm hanging over the wall. Reordering only helps together with a
    # two-phase reset (settle the rest, then drop the hammers from just above
    # the settled pile), which the base env has no seam for.
