# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation,RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_mul, quat_from_angle_axis,quat_apply, quat_conjugate
from isaaclab.sensors import ContactSensor, RayCaster
if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv



def base_ang_vel_y(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward for y-axis base angular velocity during backflip phase."""
    asset = env.scene[asset_cfg.name]
    current_time = env.episode_length_buf * env.step_dt
    ang_vel = -asset.data.root_ang_vel_b[:, 1]  # Negative for backward rotation
    ang_vel = torch.clamp(ang_vel, min=-7.2, max=7.2)
    return ang_vel * torch.logical_and(current_time > 0.5, current_time < 1.0)

def base_ang_vel_z_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize z-axis base angular velocity using L1 norm."""
    asset = env.scene[asset_cfg.name]
    return torch.abs(asset.data.root_ang_vel_b[:, 2])

def base_ang_vel_x_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize z-axis base angular velocity using L1 norm."""
    asset = env.scene[asset_cfg.name]
    return torch.abs(asset.data.root_ang_vel_b[:, 0])


def base_lin_vel_z(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward for z-axis base linear velocity during takeoff phase."""
    asset = env.scene[asset_cfg.name]
    current_time = env.episode_length_buf* env.step_dt
    lin_vel = torch.clamp(asset.data.root_lin_vel_w[:, 2], max=3.0)
    return lin_vel * torch.logical_and(current_time > 0.5, current_time < 0.75)


def orientation_control_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize deviation from dynamic target orientation during backflip."""
    asset = env.scene[asset_cfg.name]
    current_time = env.episode_length_buf * env.step_dt
    
    # Compute dynamic pitch target for backflip
    phase = (current_time - 0.5).clamp(min=0, max=0.5)
    target_pitch_angle = 4 * phase * torch.pi
    
    # Create target quaternion with dynamic pitch
    target_pitch_quat = quat_from_angle_axis(
        target_pitch_angle,
        torch.tensor([0.0, 1.0, 0.0], device=env.device)
    )
    
    # Combine with initial orientation
    base_init_quat = asset.data.default_root_state[:, 3:7]
    desired_base_quat = quat_mul(target_pitch_quat, base_init_quat)
    
    # Compute desired projected gravity
    inv_desired_base_quat = quat_conjugate(desired_base_quat)
    global_gravity = torch.tensor([0.0, 0.0, -1.0], device=env.device).expand(env.num_envs, -1)
    desired_projected_gravity = quat_apply(inv_desired_base_quat, global_gravity)
    
    # Compute orientation error
    orientation_diff = torch.sum(torch.square(asset.data.projected_gravity_b - desired_projected_gravity), dim=1)
    return orientation_diff


def height_control_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize height deviation during non-flipping phases."""
    asset = env.scene[asset_cfg.name]
    current_time = env.episode_length_buf * env.step_dt
    target_height = 0.3
    height_diff = torch.square(target_height - asset.data.root_pos_w[:, 2])
    
    # Only apply penalty outside flipping phase (0.4-1.4s)
    non_flip_phase = torch.logical_or(current_time < 0.4, current_time > 1.4)
    return height_diff * non_flip_phase

def actions_symmetry_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize asymmetric actions using L2 squared kernel."""
    asset = env.scene[asset_cfg.name]
    actions = env.action_manager.action
    
    # Compute symmetry errors for all four legs
    actions_diff = torch.square(actions[:, 0] + actions[:, 3])  # FL + FR hip
    actions_diff += torch.square(actions[:, 1:3] - actions[:, 4:6]).sum(dim=-1)  # FL thigh/calf - FR thigh/calf
    actions_diff += torch.square(actions[:, 6] + actions[:, 9])  # RL + RR hip
    actions_diff += torch.square(actions[:, 7:9] - actions[:, 10:12]).sum(dim=-1)  # RL thigh/calf - RR thigh/calf
    
    return actions_diff

def gravity_y_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize lateral gravity component using L2 squared kernel."""
    asset = env.scene[asset_cfg.name]
    return torch.square(asset.data.projected_gravity_b[:, 1])


def feet_distance_y_exp(
    env: ManagerBasedRLEnv, stance_width: float, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    cur_footsteps_translated = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :] - asset.data.root_link_pos_w[
        :, :
    ].unsqueeze(1)
    footsteps_in_body_frame = torch.zeros(env.num_envs, 4, 3, device=env.device)
    for i in range(4):
        footsteps_in_body_frame[:, i, :] = quat_apply(
           quat_conjugate(asset.data.root_link_quat_w), cur_footsteps_translated[:, i, :]
        )
    stance_width_tensor = stance_width * torch.ones([env.num_envs, 1], device=env.device)
    desired_ys = torch.cat(
        [stance_width_tensor / 2, -stance_width_tensor / 2, stance_width_tensor / 2, -stance_width_tensor / 2], dim=1
    )
    stance_diff = torch.square(desired_ys - footsteps_in_body_frame[:, :, 1])
    reward = torch.exp(-torch.sum(stance_diff, dim=1) / std**2)
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def feet_distance_xy_exp(
    env: ManagerBasedRLEnv,
    stance_width: float,
    stance_length: float,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]

    # Compute the current footstep positions relative to the root
    cur_footsteps_translated = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :] - asset.data.root_link_pos_w[
        :, :
    ].unsqueeze(1)

    footsteps_in_body_frame = torch.zeros(env.num_envs, 4, 3, device=env.device)
    for i in range(4):
        footsteps_in_body_frame[:, i, :] = quat_apply(
        quat_conjugate(asset.data.root_link_quat_w), cur_footsteps_translated[:, i, :]
        )

    # Desired x and y positions for each foot
    stance_width_tensor = stance_width * torch.ones([env.num_envs, 1], device=env.device)
    stance_length_tensor = stance_length * torch.ones([env.num_envs, 1], device=env.device)

    desired_xs = torch.cat(
        [stance_length_tensor / 2, stance_length_tensor / 2, -stance_length_tensor / 2, -stance_length_tensor / 2],
        dim=1,
    )
    desired_ys = torch.cat(
        [stance_width_tensor / 2, -stance_width_tensor / 2, stance_width_tensor / 2, -stance_width_tensor / 2], dim=1
    )

    # Compute differences in x and y
    stance_diff_x = torch.square(desired_xs - footsteps_in_body_frame[:, :, 0])
    stance_diff_y = torch.square(desired_ys - footsteps_in_body_frame[:, :, 1])

    # Combine x and y differences and compute the exponential penalty
    stance_diff = stance_diff_x + stance_diff_y
    reward = torch.exp(-torch.sum(stance_diff, dim=1) / std**2)
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def feet_height_before_backflip_l1(
    env: ManagerBasedRLEnv,
    height_threshold: float = 0.02,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize foot lift-off before backflip phase using L1 norm."""
    asset: Articulation = env.scene[asset_cfg.name]
    current_time = env.episode_length_buf * env.step_dt
    
    # 使用资产数据接口获取脚部高度
    foot_height = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - height_threshold
    foot_height_penalty = foot_height.clamp(min=0).sum(dim=1)
    
    # 只在后空翻开始前惩罚
    before_backflip = current_time < 0.5
    
    return foot_height_penalty * before_backflip

def feet_height_after_backflip_l1(
    env: ManagerBasedRLEnv,
    height_threshold: float = 0.02,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize foot lift-off after backflip phase using L1 norm."""
    asset: Articulation = env.scene[asset_cfg.name]
    current_time = env.episode_length_buf * env.step_dt
    

    foot_height = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - height_threshold
    foot_height_penalty = foot_height.clamp(min=0).sum(dim=1)

    after_backflip = current_time > 1.5
    
    return foot_height_penalty * after_backflip


def undesired_contacts_foot(env: ManagerBasedRLEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize undesired contacts as the number of violations that are above a threshold."""
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # check if contact force is above threshold
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold
    # sum over contacts for each environment
    # print(torch.sum(is_contact, dim=1))
    return torch.sum(is_contact, dim=1)




