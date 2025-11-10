# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common functions that can be used to create observation terms.

The functions can be passed to the :class:`isaaclab.managers.ObservationTermCfg` object to enable
the observation introduced by the function.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.managers.manager_term_cfg import ObservationTermCfg
from isaaclab.sensors import Camera, Imu, RayCaster, RayCasterCamera, TiledCamera

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv

def phase(env: ManagerBasedRLEnv) -> torch.Tensor:
    """compute phase"""
    phase = torch.pi * env.episode_length_buf.unsqueeze(1) * env.step_dt/2

    return torch.cat([
        torch.sin(phase),
        torch.cos(phase),
        torch.sin(phase / 2),
        torch.cos(phase / 2),
        torch.sin(phase / 4),
        torch.cos(phase / 4),
    ],axis =-1)