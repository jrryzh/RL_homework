from time import time
from warnings import WarningMessage
import numpy as np
import os

from humanoidverse.utils.torch_utils import *
# from isaacgym import gymtorch, gymapi, gymutil

import torch
from torch import Tensor
from typing import Tuple, Dict
from rich.progress import Progress

from humanoidverse.envs.env_utils.general import class_to_dict
from humanoidverse.utils.spatial_utils.rotations import quat_apply_yaw, wrap_to_pi
from humanoidverse.envs.legged_base_task.legged_robot_base import LeggedRobotBase
# from humanoidverse.envs.env_utils.command_generator import CommandGenerator


class LeggedRobotLocomotion(LeggedRobotBase):
    def __init__(self, config, device):
        self.init_done = False
        super().__init__(config, device)
        self.init_done = True
        # import ipdb; ipdb.set_trace()
        if config.robot.get("motion", None) and config.robot.motion.get("hips_link", None):
            body_list = getattr(self.simulator, '_body_list', None) or self.simulator.body_names
            self.hips_dof_id = [body_list.index(link) - 1 for link in config.robot.motion.hips_link]

    def _init_buffers(self):
        super()._init_buffers()
        self.commands = torch.zeros(
            (self.num_envs, 4), dtype=torch.float32, device=self.device
        )
        self.command_ranges = self.config.locomotion_command_ranges

        # ---- gait clock (drives upper-body / arm synchronization) ----
        self.gait_phase = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.gait_period = self.config.rewards.get("gait_period", 0.7)
        self.arm_swing_amplitude = self.config.rewards.get("arm_swing_amplitude", 0.5)
        if self.config.robot.has_upper_body_dof:
            # joints driven by the gait clock are freed from the freeze penalty
            self.arm_swing_dof_names = self.config.rewards.get(
                "arm_swing_dof_names",
                ["left_shoulder_pitch_joint", "right_shoulder_pitch_joint"],
            )
            self.arm_swing_dof_id = [self.dof_names.index(n) for n in self.arm_swing_dof_names]
            self.upper_freeze_indices = [i for i in self.upper_dof_indices if i not in self.arm_swing_dof_id]
            # explicit L/R shoulder-pitch for contralateral arm swing
            self.left_shoulder_pitch_id = self.dof_names.index("left_shoulder_pitch_joint")
            self.right_shoulder_pitch_id = self.dof_names.index("right_shoulder_pitch_joint")
            # optional dance choreography: list of (dof_index, amplitude, phase_offset_fraction)
            self.dance_targets = []
            dance_spec = self.config.rewards.get("dance_dof_spec", None)
            if dance_spec is not None:
                for entry in dance_spec:
                    self.dance_targets.append(
                        (self.dof_names.index(entry["name"]), float(entry["amplitude"]), float(entry["phase"]))
                    )

    def _setup_simulator_control(self):
        self.simulator.commands = self.commands

    def _update_tasks_callback(self):
        """ Callback called before computing terminations, rewards, and observations
            Default behaviour: Compute ang vel command based on target and heading, compute measured terrain heights and randomly push robots
        """
        # 
        super()._update_tasks_callback()

        # commands
        if not self.is_evaluating:
            env_ids = (self.episode_length_buf % int(self.config.locomotion_command_resampling_time / self.dt)==0).nonzero(as_tuple=False).flatten()
            self._resample_commands(env_ids)
        forward = quat_apply(self.base_quat, self.forward_vec)
        heading = torch.atan2(forward[:, 1], forward[:, 0])
        self.commands[:, 2] = torch.clip(
            0.5 * wrap_to_pi(self.commands[:, 3] - heading),
            self.command_ranges["ang_vel_yaw"][0],
            self.command_ranges["ang_vel_yaw"][1]
        )

        # advance the gait clock every control step
        self.gait_phase = torch.remainder(self.gait_phase + self.dt / self.gait_period, 1.0)

    def _resample_commands(self, env_ids):
        self.commands[env_ids, 0] = torch_rand_float(self.command_ranges["lin_vel_x"][0], self.command_ranges["lin_vel_x"][1], (len(env_ids), 1), device=str(self.device)).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(self.command_ranges["lin_vel_y"][0], self.command_ranges["lin_vel_y"][1], (len(env_ids), 1), device=str(self.device)).squeeze(1)
        self.commands[env_ids, 3] = torch_rand_float(self.command_ranges["heading"][0], self.command_ranges["heading"][1], (len(env_ids), 1), device=self.device).squeeze(1)

        # set small commands to zero
        self.commands[env_ids, :2] *= (torch.norm(self.commands[env_ids, :2], dim=1) > 0.2).unsqueeze(1)


    def _reset_tasks_callback(self, env_ids):
        super()._reset_tasks_callback(env_ids)
        if not self.is_evaluating:
            self._resample_commands(env_ids)
        # randomize gait phase on reset to decorrelate envs
        if len(env_ids) > 0:
            self.gait_phase[env_ids] = torch_rand_float(
                0.0, 1.0, (len(env_ids), 1), device=str(self.device)
            ).squeeze(1)

    def set_is_evaluating(self, command=None):
        super().set_is_evaluating()
        self.commands = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
        if command is not None:
            self.commands[:, :3] = torch.tensor(command).to(self.device)  # only set the first 3 commands
        else:
            # walk forward a set distance by default during evaluation
            self.commands[:, 0] = self.config.rewards.get("eval_forward_command", 0.5)

    ########################### TRACKING REWARDS ###########################

    def _reward_tracking_lin_vel(self):
        # Tracking of linear velocity commands (xy axes)
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-lin_vel_error/self.config.rewards.reward_tracking_sigma.lin_vel)
    
    def _reward_tracking_ang_vel(self):
        # Tracking of angular velocity commands (yaw) 
        ang_vel_error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-ang_vel_error/self.config.rewards.reward_tracking_sigma.ang_vel)

    ########################### PENALTY REWARDS ###########################

    def _reward_penalty_lin_vel_z(self):
        # Penalize z axis base linear velocity
        return torch.square(self.base_lin_vel[:, 2])
    
    def _reward_penalty_ang_vel_xy(self):
        # Penalize xy axes base angular velocity
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_penalty_ang_vel_xy_torso(self):
        # Penalize xy axes base angular velocity

        torso_ang_vel = quat_rotate_inverse(self.simulator._rigid_body_rot[:, self.torso_index], self.simulator._rigid_body_ang_vel[:, self.torso_index])
        return torch.sum(torch.square(torso_ang_vel[:, :2]), dim=1)
    

    def _reward_penalty_feet_contact_forces(self):
        # penalize high contact forces
        return torch.sum((torch.norm(self.simulator.contact_forces[:, self.feet_indices, :], dim=-1) -  self.config.rewards.locomotion_max_contact_force).clip(min=0.), dim=1)

    ########################### FEET REWARDS ###########################

    def _reward_feet_air_time(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        contact = self.simulator.contact_forces[:, self.feet_indices, 2] > 1.
        contact_filt = torch.logical_or(contact, self.last_contacts) 
        self.last_contacts = contact
        first_contact = (self.feet_air_time > 0.) * contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.sum((self.feet_air_time - 0.5) * first_contact, dim=1) # reward only on first contact with the ground
        rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.1 #no reward for zero command
        self.feet_air_time *= ~contact_filt
        return rew_airTime
    
    def _reward_penalty_in_the_air(self):
        contact = self.simulator.contact_forces[:, self.feet_indices, 2] > 1.
        contact_filt = torch.logical_or(contact, self.last_contacts) 
        first_foot_contact = contact_filt[:,0]
        second_foot_contact = contact_filt[:,1]
        reward = ~(first_foot_contact | second_foot_contact)
        return reward



    def _reward_penalty_stumble(self):
        # Penalize feet hitting vertical surfaces
        return torch.any(torch.norm(self.simulator.contact_forces[:, self.feet_indices, :2], dim=2) >\
             5 *torch.abs(self.simulator.contact_forces[:, self.feet_indices, 2]), dim=1)


    def _reward_penalty_feet_ori(self):
        left_quat = self.simulator._rigid_body_rot[:, self.feet_indices[0]]
        left_gravity = quat_rotate_inverse(left_quat, self.gravity_vec)
        right_quat = self.simulator._rigid_body_rot[:, self.feet_indices[1]]
        right_gravity = quat_rotate_inverse(right_quat, self.gravity_vec)
        return torch.sum(torch.square(left_gravity[:, :2]), dim=1)**0.5 + torch.sum(torch.square(right_gravity[:, :2]), dim=1)**0.5 

    def _reward_base_height(self):
        # Penalize base height away from target

        base_height = self.simulator.robot_root_states[:, 2]
        return torch.square(base_height - self.config.rewards.desired_base_height)

    def _reward_penalty_hip_pos(self):
        # Penalize the hip joints (only roll and yaw)
        hips_roll_yaw_indices = self.hips_dof_id[1:3] + self.hips_dof_id[4:6]
        hip_pos = self.simulator.dof_pos[:, hips_roll_yaw_indices]
        return torch.sum(torch.square(hip_pos), dim=1)

    def _reward_feet_heading_alignment(self):
        left_quat = self.simulator._rigid_body_rot[:, self.feet_indices[0]]
        right_quat = self.simulator._rigid_body_rot[:, self.feet_indices[1]]

        forward_left_feet = quat_apply(left_quat, self.forward_vec)
        heading_left_feet = torch.atan2(forward_left_feet[:, 1], forward_left_feet[:, 0])
        forward_right_feet = quat_apply(right_quat, self.forward_vec)
        heading_right_feet = torch.atan2(forward_right_feet[:, 1], forward_right_feet[:, 0])


        root_forward = quat_apply(self.base_quat, self.forward_vec)
        heading_root = torch.atan2(root_forward[:, 1], root_forward[:, 0])

        heading_diff_left = torch.abs(wrap_to_pi(heading_left_feet - heading_root))
        heading_diff_right = torch.abs(wrap_to_pi(heading_right_feet - heading_root))
        
        return heading_diff_left + heading_diff_right
    
    def _reward_feet_ori(self):
        left_quat = self.simulator._rigid_body_rot[:, self.feet_indices[0]]
        left_gravity = quat_rotate_inverse(left_quat, self.gravity_vec)
        right_quat = self.simulator._rigid_body_rot[:, self.feet_indices[1]]
        right_gravity = quat_rotate_inverse(right_quat, self.gravity_vec)
        return torch.sum(torch.square(left_gravity[:, :2]), dim=1)**0.5 + torch.sum(torch.square(right_gravity[:, :2]), dim=1)**0.5 

    def _reward_penalty_feet_slippage(self):
        # assert self.simulator._rigid_body_vel.shape[1] == 20
        foot_vel = self.simulator._rigid_body_vel[:, self.feet_indices]
        return torch.sum(torch.norm(foot_vel, dim=-1) * (torch.norm(self.simulator.contact_forces[:, self.feet_indices, :], dim=-1) > 1.), dim=1)
    

    def _reward_penalty_feet_height(self):
        # Penalize base height away from target
        feet_height = self.simulator._rigid_body_pos[:,self.feet_indices, 2]
        dif = torch.abs(feet_height - self.config.rewards.feet_height_target)
        dif = torch.min(dif, dim=1).values # [num_env], # select the foot closer to target 
        return torch.clip(dif - 0.02, min=0.) # target - 0.02 ~ target + 0.02 is acceptable 
    
    def _reward_penalty_close_feet_xy(self):
        # returns 1 if two feet are too close
        left_foot_xy = self.simulator._rigid_body_pos[:, self.feet_indices[0], :2]
        right_foot_xy = self.simulator._rigid_body_pos[:, self.feet_indices[1], :2]
        feet_distance_xy = torch.norm(left_foot_xy - right_foot_xy, dim=1)
        return (feet_distance_xy < self.config.rewards.close_feet_threshold) * 1.0
    

    def _reward_penalty_close_knees_xy(self):
        # returns 1 if two knees are too close
        left_knee_xy = self.simulator._rigid_body_pos[:, self.knee_indices[0], :2]
        right_knee_xy = self.simulator._rigid_body_pos[:, self.knee_indices[1], :2]
        self.knee_distance_xy = torch.norm(left_knee_xy - right_knee_xy, dim=1)
        return (self.knee_distance_xy < self.config.rewards.close_knees_threshold)* 1.0
    

    def _reward_upperbody_joint_angle_freeze(self):
        # keep the upper body joints (except the clock-driven swing joints) close to default
        assert self.config.robot.has_upper_body_dof
        freeze_indices = getattr(self, "upper_freeze_indices", self.upper_dof_indices)
        deviation = torch.abs(self.simulator.dof_pos[:, freeze_indices] - self.default_dof_pos[:, freeze_indices])
        return torch.sum(deviation, dim=1)

    ########################### GAIT-CLOCK REWARDS ###########################

    def _reward_gait_contact(self):
        # Reward feet matching the periodic stance/swing schedule defined by the gait clock,
        # which locks leg cadence to the same phase that drives the arms.
        left_phase = self.gait_phase
        right_phase = torch.remainder(self.gait_phase + 0.5, 1.0)
        des_left_stance = left_phase < 0.5
        des_right_stance = right_phase < 0.5
        contact = self.simulator.contact_forces[:, self.feet_indices, 2] > 1.
        match = (contact[:, 0] == des_left_stance).float() + (contact[:, 1] == des_right_stance).float()
        match *= (torch.norm(self.commands[:, :2], dim=1) > 0.1)  # no schedule when standing
        return match

    def _reward_arm_swing(self):
        # Reward shoulder-pitch tracking a gait-phase sinusoid, anti-phase L/R and
        # contralateral to the legs (left arm forward when the right leg swings).
        assert self.config.robot.has_upper_body_dof
        swing = self.arm_swing_amplitude * torch.sin(2 * np.pi * self.gait_phase)
        cmd_mask = (torch.norm(self.commands[:, :2], dim=1) > 0.1).float()  # arms rest while standing
        target_l = self.default_dof_pos[:, self.left_shoulder_pitch_id] - cmd_mask * swing
        target_r = self.default_dof_pos[:, self.right_shoulder_pitch_id] + cmd_mask * swing
        err = torch.square(self.simulator.dof_pos[:, self.left_shoulder_pitch_id] - target_l) \
            + torch.square(self.simulator.dof_pos[:, self.right_shoulder_pitch_id] - target_r)
        return torch.exp(-err / self.config.rewards.get("reward_arm_swing_sigma", 0.25))

    def _reward_arm_dance(self):
        # Reward a richer clock-driven upper-body choreography (per-joint amplitude/phase),
        # layered on the walk. Driven by `dance_dof_spec` in the reward config.
        if not getattr(self, "dance_targets", []):
            return torch.zeros(self.num_envs, device=self.device)
        cmd_mask = (torch.norm(self.commands[:, :2], dim=1) > 0.1).float()
        err = torch.zeros(self.num_envs, device=self.device)
        for dof_id, amp, ph in self.dance_targets:
            target = self.default_dof_pos[:, dof_id] + cmd_mask * amp * torch.sin(2 * np.pi * (self.gait_phase + ph))
            err += torch.square(self.simulator.dof_pos[:, dof_id] - target)
        return torch.exp(-err / self.config.rewards.get("reward_arm_swing_sigma", 0.25))

    ######################### Observations #########################
    def _get_obs_gait_phase(self):
        return torch.stack(
            [torch.sin(2 * np.pi * self.gait_phase), torch.cos(2 * np.pi * self.gait_phase)],
            dim=-1,
        )

    def _get_obs_command_lin_vel(self):
        return self.commands[:, :2]
    
    def _get_obs_command_ang_vel(self):
        return self.commands[:, 2:3]