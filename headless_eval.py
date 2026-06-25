"""
Headless evaluation with detailed metrics, joint trajectory plots, and optional video recording.

Usage:
  # Metrics + plots only (works everywhere):
  python headless_eval.py <checkpoint> [--num_envs 4] [--num_steps 500]

  # With video recording (needs IsaacGym + GPU graphics):
  python headless_eval.py <checkpoint> [--record_video] [--video_fps 30]

  # Sim2sim (override simulator):
  python headless_eval.py <checkpoint> --simulator genesis
"""
import os, sys, math
import argparse
import numpy as np
from pathlib import Path

# parse args early to detect simulator before importing torch (IsaacGym must be imported first)
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("checkpoint", type=str)
_parser.add_argument("--simulator", type=str, default=None)
_pre_args, _ = _parser.parse_known_args()

_ckpt = Path(_pre_args.checkpoint)
_cfg_path = _ckpt.parent / "config.yaml"
if not _cfg_path.exists():
    _cfg_path = _ckpt.parent.parent / "config.yaml"
from omegaconf import OmegaConf as _OC
_cfg = _OC.load(_cfg_path)
_sim = _pre_args.simulator or _cfg.simulator.config.name
if _sim == "isaacgym":
    import isaacgym  # noqa: F401 — must be imported before torch

import torch
from omegaconf import OmegaConf
from humanoidverse.utils.config_utils import *  # noqa
from humanoidverse.utils.helpers import pre_process_config
from hydra.utils import instantiate


def main():
    parser = argparse.ArgumentParser(description="Headless eval with metrics, plots, and optional video")
    parser.add_argument("checkpoint", type=str)
    parser.add_argument("--simulator", type=str, default=None, help="Override simulator: isaacgym or genesis")
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--num_steps", type=int, default=500)
    parser.add_argument("--record_video", action="store_true", help="Record video via camera sensor (IsaacGym only)")
    parser.add_argument("--video_fps", type=int, default=30)
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory for plots/video")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    config_path = checkpoint.parent / "config.yaml"
    if not config_path.exists():
        config_path = checkpoint.parent.parent / "config.yaml"

    train_config = OmegaConf.load(config_path)
    if train_config.get("eval_overrides") is not None:
        train_config = OmegaConf.merge(train_config, train_config.eval_overrides)

    OmegaConf.set_struct(train_config, False)
    train_config.num_envs = args.num_envs
    train_config.headless = True

    sim_name = "isaacgym"
    if args.simulator:
        sim_name = args.simulator
        if args.simulator == "genesis":
            train_config.simulator._target_ = "humanoidverse.simulator.genesis.genesis.Genesis"
            train_config.simulator.config.name = "genesis"
        elif args.simulator == "isaacgym":
            train_config.simulator._target_ = "humanoidverse.simulator.isaacgym.isaacgym.IsaacGym"
            train_config.simulator.config.name = "isaacgym"
    else:
        sim_name = train_config.simulator.config.name

    if args.record_video and sim_name == "isaacgym":
        os.environ["HEADLESS_RECORD"] = "1"

    pre_process_config(train_config)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    env = instantiate(train_config.env, device=device)

    from humanoidverse.agents.base_algo.base_algo import BaseAlgo
    algo: BaseAlgo = instantiate(train_config.algo, env=env, device=device, log_dir=None)
    algo.setup()
    algo.load(str(checkpoint))

    algo._eval_mode()
    algo.eval_policy = algo._get_inference_policy()
    env.set_is_evaluating()

    # output directory
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = checkpoint.parent / "eval_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Discover joint names and indices ----
    dof_names = env.dof_names
    num_dofs = len(dof_names)

    # key joints to track
    key_joint_names = []
    key_joint_ids = []
    for name in ["left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
                  "left_hip_pitch_joint", "right_hip_pitch_joint",
                  "left_shoulder_roll_joint", "right_shoulder_roll_joint",
                  "left_elbow_joint", "right_elbow_joint",
                  "waist_yaw_joint"]:
        if name in dof_names:
            key_joint_names.append(name)
            key_joint_ids.append(dof_names.index(name))

    # ---- Set up video recording ----
    camera_handle = None
    video_frames = []
    if args.record_video and sim_name == "isaacgym":
        try:
            from isaacgym import gymapi
            gym = env.simulator.gym
            sim = env.simulator.sim
            cam_props = gymapi.CameraProperties()
            cam_props.width = 1280
            cam_props.height = 720
            cam_props.enable_tensors = False
            camera_handle = gym.create_camera_sensor(env.simulator.envs[0], cam_props)
            cam_pos = gymapi.Vec3(0.8, 0.5, 0.9)
            cam_target = gymapi.Vec3(0.0, 0.0, 0.5)
            gym.set_camera_location(camera_handle, env.simulator.envs[0], cam_pos, cam_target)
            print(f"Camera sensor created: {cam_props.width}x{cam_props.height}")
        except Exception as e:
            print(f"Warning: could not create camera sensor: {e}")
            camera_handle = None

    # ---- Run evaluation loop ----
    obs_dict = env.reset_all()
    init_actions = torch.zeros(env.num_envs, algo.num_act, device=device)
    actor_state = {"obs": obs_dict, "actions": init_actions, "done_indices": [], "stop": False}

    # tracking buffers
    total_reward = torch.zeros(env.num_envs, device=device)
    episode_lengths = torch.zeros(env.num_envs, device=device)
    completed_episodes = 0
    completed_rewards = []
    completed_lengths = []

    # per-step logs (env 0 only)
    log_joint_pos = []     # (T, num_key_joints)
    log_gait_phase = []    # (T,)
    log_root_pos = []      # (T, 3) — x,y,z
    log_root_vel = []      # (T, 3)
    log_step_reward = []   # (T,)
    log_foot_contact = []  # (T, 2) — left, right

    print(f"\n{'='*70}")
    print(f"Headless Evaluation — {sim_name}")
    print(f"Checkpoint: {checkpoint.name}")
    print(f"Num envs: {args.num_envs}, Num steps: {args.num_steps}")
    print(f"DoF names ({num_dofs}): {dof_names}")
    print(f"Key joints tracked: {key_joint_names}")
    print(f"{'='*70}\n")

    for step in range(args.num_steps):
        with torch.no_grad():
            actor_state = algo._pre_eval_env_step(actor_state)
            actor_state = algo.env_step(actor_state)

        total_reward += env.rew_buf
        episode_lengths += 1

        # log per-step data from env 0
        if hasattr(env.simulator, 'dof_pos'):
            jp = env.simulator.dof_pos[0, key_joint_ids].cpu().numpy()
            log_joint_pos.append(jp)
        if hasattr(env, 'gait_phase'):
            log_gait_phase.append(env.gait_phase[0].item())
        if hasattr(env.simulator, 'robot_root_states'):
            rpos = env.simulator.robot_root_states[0, :3].cpu().numpy()
            rvel = env.simulator.robot_root_states[0, 7:10].cpu().numpy()
            log_root_pos.append(rpos)
            log_root_vel.append(rvel)
        log_step_reward.append(env.rew_buf[0].item())
        if hasattr(env.simulator, 'contact_forces') and hasattr(env, 'feet_indices'):
            fc = (env.simulator.contact_forces[0, env.feet_indices, 2] > 1.).cpu().numpy().astype(float)
            log_foot_contact.append(fc)

        # capture video frame (camera follows robot)
        if camera_handle is not None:
            from isaacgym import gymapi
            gym = env.simulator.gym
            sim = env.simulator.sim
            if hasattr(env.simulator, 'robot_root_states'):
                rp = env.simulator.robot_root_states[0, :3].cpu().numpy()
                cam_offset = gymapi.Vec3(rp[0] - 1.5, rp[1] + 1.0, rp[2] + 0.8)
                cam_tgt = gymapi.Vec3(rp[0], rp[1], rp[2])
                gym.set_camera_location(camera_handle, env.simulator.envs[0], cam_offset, cam_tgt)
            gym.step_graphics(sim)
            gym.render_all_camera_sensors(sim)
            img = gym.get_camera_image(sim, env.simulator.envs[0], camera_handle, gymapi.IMAGE_COLOR)
            img = img.reshape(720, 1280, 4)[:, :, :3]  # RGBA -> RGB
            video_frames.append(img.copy())

        # handle resets
        dones = env.reset_buf.bool()
        if dones.any():
            completed_episodes += dones.sum().item()
            completed_rewards.extend(total_reward[dones].tolist())
            completed_lengths.extend(episode_lengths[dones].tolist())
            total_reward[dones] = 0
            episode_lengths[dones] = 0

        if step % 100 == 0:
            print(f"  step {step}/{args.num_steps} | episodes completed: {completed_episodes} | "
                  f"mean step reward: {np.mean(log_step_reward[-100:]):.3f}")

    # ---- Compute and print metrics ----
    all_rewards = completed_rewards + total_reward.tolist()
    all_lengths = completed_lengths + episode_lengths.tolist()

    print(f"\n{'='*70}")
    print(f"EVALUATION RESULTS — {sim_name}")
    print(f"{'='*70}")
    print(f"Checkpoint: {checkpoint}")
    print(f"Simulator: {sim_name}")
    print(f"Num envs: {args.num_envs}, Num steps: {args.num_steps}")
    print(f"")
    print(f"--- Episode Statistics ---")
    print(f"Completed episodes: {completed_episodes}")
    if completed_rewards:
        print(f"Mean episode reward: {np.mean(completed_rewards):.2f} +/- {np.std(completed_rewards):.2f}")
        print(f"Mean episode length: {np.mean(completed_lengths):.1f} +/- {np.std(completed_lengths):.1f}")
    print(f"Mean reward (incl. running): {np.mean(all_rewards):.2f}")
    print(f"Mean length (incl. running): {np.mean(all_lengths):.1f}")

    # root displacement
    if log_root_pos:
        start = log_root_pos[0]
        end = log_root_pos[-1]
        displacement = np.linalg.norm(end[:2] - start[:2])
        print(f"")
        print(f"--- Locomotion Statistics ---")
        print(f"Forward displacement (X): {end[0] - start[0]:.3f} m")
        print(f"Lateral displacement (Y): {end[1] - start[1]:.3f} m")
        print(f"Total XY displacement: {displacement:.3f} m")
        print(f"Mean base height: {np.mean([p[2] for p in log_root_pos]):.3f} m")
        print(f"Mean forward velocity: {np.mean([v[0] for v in log_root_vel]):.3f} m/s")

    # joint range statistics
    if log_joint_pos:
        jp = np.array(log_joint_pos)
        print(f"")
        print(f"--- Joint Motion Range (rad) ---")
        print(f"{'Joint':<35s} {'Min':>8s} {'Max':>8s} {'Range':>8s} {'Mean':>8s}")
        for i, name in enumerate(key_joint_names):
            jmin, jmax = jp[:, i].min(), jp[:, i].max()
            print(f"{name:<35s} {jmin:>8.3f} {jmax:>8.3f} {jmax-jmin:>8.3f} {jp[:, i].mean():>8.3f}")

    # contralateral correlation
    if log_joint_pos and "left_shoulder_pitch_joint" in key_joint_names and "right_hip_pitch_joint" in key_joint_names:
        jp = np.array(log_joint_pos)
        l_sh_idx = key_joint_names.index("left_shoulder_pitch_joint")
        r_hip_idx = key_joint_names.index("right_hip_pitch_joint")
        r_sh_idx = key_joint_names.index("right_shoulder_pitch_joint")
        l_hip_idx = key_joint_names.index("left_hip_pitch_joint")
        # correlation: contralateral means left_shoulder anti-correlates with left_hip
        corr_l = np.corrcoef(jp[:, l_sh_idx], jp[:, r_hip_idx])[0, 1]
        corr_r = np.corrcoef(jp[:, r_sh_idx], jp[:, l_hip_idx])[0, 1]
        print(f"")
        print(f"--- Contralateral Coupling ---")
        print(f"Corr(left_shoulder_pitch, right_hip_pitch): {corr_l:+.3f}  (should be negative for contralateral)")
        print(f"Corr(right_shoulder_pitch, left_hip_pitch): {corr_r:+.3f}  (should be negative for contralateral)")

    # foot contact statistics
    if log_foot_contact:
        fc = np.array(log_foot_contact)
        print(f"")
        print(f"--- Foot Contact ---")
        print(f"Left foot contact ratio:  {fc[:, 0].mean():.3f}")
        print(f"Right foot contact ratio: {fc[:, 1].mean():.3f}")
        # alternation: fraction of time exactly one foot is on the ground
        single_support = ((fc[:, 0] > 0.5) ^ (fc[:, 1] > 0.5)).mean()
        double_support = ((fc[:, 0] > 0.5) & (fc[:, 1] > 0.5)).mean()
        flight = ((fc[:, 0] < 0.5) & (fc[:, 1] < 0.5)).mean()
        print(f"Single support ratio: {single_support:.3f}")
        print(f"Double support ratio: {double_support:.3f}")
        print(f"Flight ratio: {flight:.3f}")

    print(f"{'='*70}")

    # ---- Generate plots ----
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    timesteps = np.arange(len(log_step_reward))
    dt = 0.02  # typical sim dt
    time_sec = timesteps * dt

    # Plot 1: Joint trajectories (shoulder pitch + hip pitch)
    if log_joint_pos and len(log_joint_pos) > 10:
        jp = np.array(log_joint_pos)

        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

        # Shoulder pitches vs hip pitches
        ax = axes[0]
        if "left_shoulder_pitch_joint" in key_joint_names:
            idx = key_joint_names.index("left_shoulder_pitch_joint")
            ax.plot(time_sec, jp[:, idx], label="L shoulder pitch", color='blue', linewidth=1.5)
        if "right_shoulder_pitch_joint" in key_joint_names:
            idx = key_joint_names.index("right_shoulder_pitch_joint")
            ax.plot(time_sec, jp[:, idx], label="R shoulder pitch", color='red', linewidth=1.5)
        if "left_hip_pitch_joint" in key_joint_names:
            idx = key_joint_names.index("left_hip_pitch_joint")
            ax.plot(time_sec, jp[:, idx], '--', label="L hip pitch", color='blue', alpha=0.6)
        if "right_hip_pitch_joint" in key_joint_names:
            idx = key_joint_names.index("right_hip_pitch_joint")
            ax.plot(time_sec, jp[:, idx], '--', label="R hip pitch", color='red', alpha=0.6)
        ax.set_ylabel("Joint angle (rad)")
        ax.set_title("Contralateral Arm Swing: Shoulder pitch vs Hip pitch")
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

        # Gait phase
        ax = axes[1]
        if log_gait_phase:
            gp = np.array(log_gait_phase)
            ax.plot(time_sec, np.sin(2 * np.pi * gp), label="sin(2πφ)", color='green')
            ax.plot(time_sec, np.cos(2 * np.pi * gp), label="cos(2πφ)", color='orange')
        ax.set_ylabel("Gait clock signal")
        ax.set_title("Gait Phase Clock")
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

        # Foot contacts
        ax = axes[2]
        if log_foot_contact:
            fc = np.array(log_foot_contact)
            ax.fill_between(time_sec, 0, fc[:, 0], alpha=0.3, label="L foot contact", color='blue')
            ax.fill_between(time_sec, 0, fc[:, 1], alpha=0.3, label="R foot contact", color='red')
        ax.set_ylabel("Contact")
        ax.set_xlabel("Time (s)")
        ax.set_title("Foot Contact Pattern")
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = out_dir / "joint_trajectories.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"\nSaved joint trajectory plot: {plot_path}")

    # Plot 2: Dance joints (if dance spec present)
    dance_joints = ["left_shoulder_roll_joint", "right_shoulder_roll_joint",
                     "left_elbow_joint", "right_elbow_joint", "waist_yaw_joint"]
    has_dance = any(n in key_joint_names for n in dance_joints)
    if has_dance and log_joint_pos and len(log_joint_pos) > 10:
        jp = np.array(log_joint_pos)
        fig, ax = plt.subplots(1, 1, figsize=(14, 5))
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        ci = 0
        for name in dance_joints:
            if name in key_joint_names:
                idx = key_joint_names.index(name)
                range_val = jp[:, idx].max() - jp[:, idx].min()
                ax.plot(time_sec, jp[:, idx], label=f"{name} (range={range_val:.2f})", color=colors[ci % len(colors)])
                ci += 1
        ax.set_ylabel("Joint angle (rad)")
        ax.set_xlabel("Time (s)")
        ax.set_title("Dance Joints: Upper-Body Choreography")
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plot_path = out_dir / "dance_joints.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"Saved dance joints plot: {plot_path}")

    # Plot 3: Root trajectory (top-down)
    if log_root_pos and len(log_root_pos) > 10:
        rp = np.array(log_root_pos)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Top-down view
        ax = axes[0]
        ax.plot(rp[:, 0], rp[:, 1], 'b-', linewidth=1)
        ax.plot(rp[0, 0], rp[0, 1], 'go', markersize=10, label='Start')
        ax.plot(rp[-1, 0], rp[-1, 1], 'r*', markersize=15, label='End')
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_title("Root Trajectory (Top-Down)")
        ax.set_aspect('equal')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Height + reward over time
        ax = axes[1]
        ax.plot(time_sec, rp[:, 2], 'b-', label='Base height (m)')
        ax.set_ylabel("Height (m)", color='blue')
        ax.set_xlabel("Time (s)")
        ax2 = ax.twinx()
        if log_step_reward:
            # smoothed reward
            kernel = 20
            rew = np.array(log_step_reward)
            if len(rew) > kernel:
                rew_smooth = np.convolve(rew, np.ones(kernel)/kernel, mode='valid')
                ax2.plot(time_sec[:len(rew_smooth)], rew_smooth, 'r-', alpha=0.7, label='Reward (smoothed)')
            ax2.set_ylabel("Reward", color='red')
        ax.set_title("Base Height & Reward Over Time")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = out_dir / "root_trajectory.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"Saved root trajectory plot: {plot_path}")

    # ---- Save video ----
    if video_frames:
        import cv2
        video_path = str(out_dir / "eval_video.mp4")
        h, w = video_frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(video_path, fourcc, args.video_fps, (w, h))
        for frame in video_frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        print(f"Saved video ({len(video_frames)} frames, {args.video_fps} fps): {video_path}")

    # ---- Save metrics to text file ----
    metrics_path = out_dir / "eval_metrics.txt"
    with open(metrics_path, 'w') as f:
        f.write(f"Checkpoint: {checkpoint}\n")
        f.write(f"Simulator: {sim_name}\n")
        f.write(f"Num envs: {args.num_envs}, Num steps: {args.num_steps}\n")
        f.write(f"Completed episodes: {completed_episodes}\n")
        if completed_rewards:
            f.write(f"Mean episode reward: {np.mean(completed_rewards):.2f} +/- {np.std(completed_rewards):.2f}\n")
            f.write(f"Mean episode length: {np.mean(completed_lengths):.1f} +/- {np.std(completed_lengths):.1f}\n")
        f.write(f"Mean reward (all): {np.mean(all_rewards):.2f}\n")
        f.write(f"Mean length (all): {np.mean(all_lengths):.1f}\n")
        if log_root_pos:
            start, end = log_root_pos[0], log_root_pos[-1]
            f.write(f"Forward displacement: {end[0]-start[0]:.3f} m\n")
            f.write(f"Mean forward vel: {np.mean([v[0] for v in log_root_vel]):.3f} m/s\n")
            f.write(f"Mean base height: {np.mean([p[2] for p in log_root_pos]):.3f} m\n")
        if log_joint_pos and "left_shoulder_pitch_joint" in key_joint_names:
            jp = np.array(log_joint_pos)
            l_sh_idx = key_joint_names.index("left_shoulder_pitch_joint")
            r_sh_idx = key_joint_names.index("right_shoulder_pitch_joint")
            f.write(f"L shoulder pitch range: {jp[:,l_sh_idx].max()-jp[:,l_sh_idx].min():.3f} rad\n")
            f.write(f"R shoulder pitch range: {jp[:,r_sh_idx].max()-jp[:,r_sh_idx].min():.3f} rad\n")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
