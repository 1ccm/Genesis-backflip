# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab.sensors import ContactSensorCfg
from . import mdp

##
# Pre-defined configs
##
from go2backflip.assets import UNITREE_GO2_CFG

##
# Scene definition
##


@configclass
class Go2backflipSceneCfg(InteractiveSceneCfg):
    """Configuration for a cart-pole scene."""

    # ground plane
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )

    # robot
    robot: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    # sensor
    contact_forces: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*", history_length=3, update_period=0.005, track_air_time=True
    )

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )



##
# MDP settings
##


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=0.5, use_default_offset=True, clip=None, preserve_order=True
    )

@configclass
class ObservationsCfg:
    """Observation specifications for the MDP.
    """

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # observation terms (order preserved)
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            noise=Unoise(n_min=-0.1, n_max=0.1),
            scale=0.25,
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.02, n_max=0.02),
            scale=1.0,
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True)},
            noise=Unoise(n_min=-0.01, n_max=0.01),
            scale=1.0,
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True)},
            noise=Unoise(n_min=-0.5, n_max=0.5),
            scale=0.05,
        )
        last_actions = ObsTerm(
            func=mdp.last_action,
            scale=1.0,
        )
        phase = ObsTerm(
            func=mdp.phase,
            scale=1.0,
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Observations for critic group."""

        # observation terms (order preserved)

        base_pos_z = ObsTerm(
            func=mdp.base_pos_z,
            scale=1.0,
        )
        base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel,
            scale=2.0,
        )
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            noise=Unoise(n_min=-0.1, n_max=0.1),
            scale=0.25,
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.02, n_max=0.02),
            scale=1.0,
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True)},
            noise=Unoise(n_min=-0.01, n_max=0.01),
            scale=1.0,
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True)},
            noise=Unoise(n_min=-0.5, n_max=0.5),
            scale=0.05,
        )
        last_actions = ObsTerm(
            func=mdp.last_action,
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        phase = ObsTerm(
            func=mdp.phase,
            scale=1.0,
        )


        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()



@configclass
class EventCfg:
    """Configuration for events."""

    # reset joint pos
    randomize_reset_joints = EventTerm(
        # func=mdp.reset_joints_by_scale,
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.3, 0.3),
            "velocity_range": (-0.0, 0.0),
        },
    )
    # reset base pose and roll yaw pitch
    randomize_reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.0, 0.0),
                "y": (-0.0, 0.0),
                "z": (-0.0, 0.0),
                "roll": (-0.0, 0.0),
                "pitch": (-0.0, 0.0),
                "yaw": (-0.0, 0.0),
        },}
    )

@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    is_terminated = RewTerm(func=mdp.is_terminated, weight=-5000.0)

    orientation_control = RewTerm(func=mdp.orientation_control_l2, 
                                  weight=-2.0)
    
    angel_vel_x = RewTerm(func=mdp.base_ang_vel_x_l1, 
                         weight=-1.0)
    
    angel_vel_y = RewTerm(func=mdp.base_ang_vel_y, 
                         weight=25.0)
    
    angel_vel_z = RewTerm(func=mdp.base_ang_vel_z_l1, 
                          weight=-1.0)
    
    lin_vel_z = RewTerm(func=mdp.base_lin_vel_z, 
                         weight=35.0)
    
    height_control = RewTerm(func=mdp.height_control_l2, 
                         weight=-15.0)
    
    action_sym = RewTerm(func=mdp.actions_symmetry_l2, 
                         weight=-1.0)
    
    gravity_y =RewTerm(func=mdp.gravity_y_l2, 
                         weight=-10.0)
    
    feet_distance_y_exp = RewTerm(
        func=mdp.feet_distance_y_exp,
        weight=4.0,
        params={
            "std": math.sqrt(0.25),
            "asset_cfg": SceneEntityCfg("robot", body_names=""),
            "stance_width": 0.3,
        },
    )
    
    feet_height_before = RewTerm(func=mdp.feet_height_before_backflip_l1, 
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=""),
            "height_threshold":0.1,
        },
         weight=-30.0)
    
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts_foot,
        weight=-2.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[ 
                  'FL_hip', 'FL_thigh', 'FL_calf',
                  'FR_hip', 'FR_thigh', 'FR_calf', 
                  'RL_hip', 'RL_thigh', 'RL_calf',
                  'RR_hip', 'RR_thigh', 'RR_calf']), "threshold": 1.0},
    )

    undesired_contacts2 = RewTerm(
        func=mdp.undesired_contacts,
        weight=-10.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names='base'), "threshold": 1.0},
    )

    action_rate = RewTerm(func=mdp.action_rate_l2, 
                         weight=-0.001)
@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    # (1) Time out
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # (2) illegal contact
    # illegal_contact = DoneTerm(
    #     func=mdp.illegal_contact,
    #     params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names='base'), "threshold": 1.0},
    # )

##
# Environment configuration
##


@configclass
class Go2backflipEnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    scene: Go2backflipSceneCfg = Go2backflipSceneCfg(num_envs=4096, env_spacing=4.0)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()


    base_link_name = "base"
    foot_link_name = ".*_foot"
    # fmt: off
    joint_names = [
        "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
        "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
        "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
        "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    ]
    link_names = ['base', 
                  'FL_hip', 'FL_thigh', 'FL_calf',
                  'FR_hip', 'FR_thigh', 'FR_calf', 
                  'RL_hip', 'RL_thigh', 'RL_calf',
                  'RR_hip', 'RR_thigh', 'RR_calf']

    # Post initialization
    def __post_init__(self) -> None:
        """Post initialization."""
        # general settings
        self.decimation = 4
        self.episode_length_s = 2
        # viewer settings
        self.viewer.eye = (8.0, 0.0, 5.0)
        # simulation settings
        self.sim.dt = 1 / 200
        self.sim.render_interval = self.decimation

        self.rewards.feet_distance_y_exp.params["asset_cfg"].body_names = [self.foot_link_name]

        self.rewards.feet_height_before.params["asset_cfg"].body_names = [self.foot_link_name]

