# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A MuJoCo / robosuite pick-and-place task: a single Franka Panda picks a hammer
out of one bin and drops it into a second bin.

This is the MuJoCo counterpart to the USD/IsaacLab ``HammerInBinTask``. It reuses
robosuite's Panda robot, OSC controller, ``BinsArena`` and the procedurally
generated ``HammerObject`` (no external mesh needed), so the whole task is
self-contained in code.

Run it with the ``vab`` conda env (which has robosuite 1.4 + mujoco), e.g.

    /mnt/spare-ssd/meadowshen/miniconda3/envs/vab/bin/python \
        mujoco/run_hammer_pick_place.py

MuJoCo physics is CPU-based, so unlike the IsaacSim side this runs headless
without touching the GPU/RTX stack.
"""
from collections import OrderedDict

import numpy as np

from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
from robosuite.models.arenas import BinsArena
from robosuite.models.objects import HammerObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.observables import Observable, sensor
from robosuite.utils.placement_samplers import UniformRandomSampler
from robosuite.utils.transform_utils import convert_quat, mat2quat


class HammerPickPlace(SingleArmEnv):
    """Pick a hammer from bin1 and place it in bin2 with a single arm.

    Args:
        hammer_yaw (float): yaw (rad) applied to the hammer's handle when it is
            laid flat in bin1 at reset. A non-zero value makes the OBB grasp
            non-trivial (the gripper must rotate to align with the handle).
        randomize_hammer (bool): if True, sample the hammer yaw uniformly each
            reset instead of using ``hammer_yaw``.
    """

    def __init__(
        self,
        robots="Panda",
        env_configuration="default",
        controller_configs=None,
        gripper_types="default",
        initialization_noise="default",
        table_full_size=(0.39, 0.49, 0.82),
        table_friction=(1, 0.005, 0.0001),
        bin1_pos=(0.1, -0.25, 0.8),
        bin2_pos=(0.1, 0.28, 0.8),
        hammer_yaw=np.pi / 6,
        randomize_hammer=False,
        use_camera_obs=False,
        use_object_obs=True,
        reward_scale=1.0,
        reward_shaping=False,
        placement_initializer=None,
        has_renderer=False,
        has_offscreen_renderer=False,
        render_camera="frontview",
        render_collision_mesh=False,
        render_visual_mesh=True,
        render_gpu_device_id=-1,
        control_freq=20,
        horizon=1000,
        ignore_done=False,
        hard_reset=True,
        camera_names="agentview",
        camera_heights=256,
        camera_widths=256,
        camera_depths=False,
        camera_segmentations=None,
        renderer="mujoco",
        renderer_config=None,
    ):
        self.table_full_size = table_full_size
        self.table_friction = table_friction
        self.bin1_pos = np.array(bin1_pos)
        self.bin2_pos = np.array(bin2_pos)
        self.hammer_yaw = hammer_yaw
        self.randomize_hammer = randomize_hammer

        self.use_object_obs = use_object_obs
        self.reward_scale = reward_scale
        self.reward_shaping = reward_shaping
        self.placement_initializer = placement_initializer

        super().__init__(
            robots=robots,
            env_configuration=env_configuration,
            controller_configs=controller_configs,
            mount_types="default",
            gripper_types=gripper_types,
            initialization_noise=initialization_noise,
            use_camera_obs=use_camera_obs,
            has_renderer=has_renderer,
            has_offscreen_renderer=has_offscreen_renderer,
            render_camera=render_camera,
            render_collision_mesh=render_collision_mesh,
            render_visual_mesh=render_visual_mesh,
            render_gpu_device_id=render_gpu_device_id,
            control_freq=control_freq,
            horizon=horizon,
            ignore_done=ignore_done,
            hard_reset=hard_reset,
            camera_names=camera_names,
            camera_heights=camera_heights,
            camera_widths=camera_widths,
            camera_depths=camera_depths,
            camera_segmentations=camera_segmentations,
            renderer=renderer,
            renderer_config=renderer_config,
        )

    # ------------------------------------------------------------------ reward
    def reward(self, action=None):
        """Sparse reward: 1.0 (scaled) when the hammer is in the target bin."""
        reward = 1.0 if self._check_success() else 0.0
        if self.reward_scale is not None:
            reward *= self.reward_scale
        return reward

    # ------------------------------------------------------------------- model
    def _load_model(self):
        super()._load_model()

        # Place the robot base for a bins workspace
        xpos = self.robots[0].robot_model.base_xpos_offset["bins"]
        self.robots[0].robot_model.set_base_xpos(xpos)

        mujoco_arena = BinsArena(
            bin1_pos=self.bin1_pos,
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
        )
        mujoco_arena.set_origin([0, 0, 0])
        self.bin_size = np.array(mujoco_arena.table_full_size)

        # Procedural hammer — fixed dimensions for a repeatable demo.
        self.hammer = HammerObject(
            name="hammer",
            handle_length=0.20,
            handle_radius=0.018,
            handle_shape="cylinder",
        )

        # A placement initializer is required by the base machinery; the actual
        # (deterministic) hammer pose is written in _reset_internal so we can lay
        # it flat with a chosen yaw. Sample it loosely inside bin1.
        if self.placement_initializer is not None:
            self.placement_initializer.reset()
            self.placement_initializer.add_objects(self.hammer)
        else:
            self.placement_initializer = UniformRandomSampler(
                name="ObjectSampler",
                mujoco_objects=self.hammer,
                x_range=[-0.03, 0.03],
                y_range=[-0.03, 0.03],
                rotation=0.0,
                rotation_axis="z",
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=False,
                reference_pos=self.bin1_pos,
                z_offset=0.05,
            )

        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=self.hammer,
        )

    def _setup_references(self):
        super()._setup_references()
        self.hammer_body_id = self.sim.model.body_name2id(self.hammer.root_body)

    def _setup_observables(self):
        observables = super()._setup_observables()
        if self.use_object_obs:
            pf = self.robots[0].robot_model.naming_prefix
            modality = "object"

            @sensor(modality=modality)
            def hammer_pos(obs_cache):
                return np.array(self.sim.data.body_xpos[self.hammer_body_id])

            @sensor(modality=modality)
            def hammer_quat(obs_cache):
                return convert_quat(np.array(self.sim.data.body_xquat[self.hammer_body_id]), to="xyzw")

            @sensor(modality=modality)
            def gripper_to_hammer_pos(obs_cache):
                return (
                    obs_cache[f"{pf}eef_pos"] - obs_cache["hammer_pos"]
                    if f"{pf}eef_pos" in obs_cache and "hammer_pos" in obs_cache
                    else np.zeros(3)
                )

            sensors = [hammer_pos, hammer_quat, gripper_to_hammer_pos]
            for s in sensors:
                observables[s.__name__] = Observable(
                    name=s.__name__, sensor=s, sampling_rate=self.control_freq
                )
        return observables

    def _reset_internal(self):
        super()._reset_internal()

        if not self.deterministic_reset:
            # Sample (mostly to satisfy the base machinery), then overwrite the
            # hammer pose with a deterministic, laid-flat pose in bin1.
            object_placements = self.placement_initializer.sample()
            for obj_pos, obj_quat, obj in object_placements.values():
                self.sim.data.set_joint_qpos(
                    obj.joints[0], np.concatenate([np.array(obj_pos), np.array(obj_quat)])
                )

            yaw = np.random.uniform(-np.pi, np.pi) if self.randomize_hammer else self.hammer_yaw
            self._laid_flat_qpos = self._hammer_flat_pose(yaw)
            self.sim.data.set_joint_qpos(self.hammer.joints[0], self._laid_flat_qpos)
            self.sim.forward()

    def _hammer_flat_pose(self, yaw):
        """qpos (7,) that lays the hammer on its side in bin1 with the handle
        rotated by ``yaw`` about world Z. The handle's long axis is the object's
        local +Z; rotating -90deg about Y lays that axis along +X, then yaw about
        Z orients it in the table plane."""
        from robosuite.utils.transform_utils import axisangle2quat, quat_multiply

        q_lay = axisangle2quat(np.array([0.0, -np.pi / 2.0, 0.0]))   # local +Z -> +X
        q_yaw = axisangle2quat(np.array([0.0, 0.0, yaw]))
        quat_xyzw = quat_multiply(q_yaw, q_lay)
        quat_wxyz = convert_quat(quat_xyzw, to="wxyz")

        pos = np.array([self.bin1_pos[0], self.bin1_pos[1],
                        self.bin1_pos[2] + self.hammer.head_halfsize + 0.01])
        return np.concatenate([pos, quat_wxyz])

    # ----------------------------------------------------------------- success
    def _check_success(self):
        """True when the hammer center is within bin2's xy footprint and resting
        near the bin floor."""
        hp = self.sim.data.body_xpos[self.hammer_body_id]
        return self._in_bin(hp, self.bin2_pos)

    def _in_bin(self, pos, bin_pos):
        bx, by = bin_pos[0], bin_pos[1]
        hx, hy = self.bin_size[0] / 2.0, self.bin_size[1] / 2.0
        return bool(
            bx - hx < pos[0] < bx + hx
            and by - hy < pos[1] < by + hy
            and bin_pos[2] < pos[2] < bin_pos[2] + 0.15
        )
