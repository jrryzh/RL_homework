"""Headless sim2sim evaluation: load a checkpoint trained in one simulator, run N steps in another, report metrics."""
import os, sys, torch
from pathlib import Path
from omegaconf import OmegaConf
from humanoidverse.utils.config_utils import *  # noqa
from humanoidverse.utils.helpers import pre_process_config
from hydra.utils import instantiate

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=str)
    parser.add_argument("--simulator", type=str, default="genesis")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--num_steps", type=int, default=1000)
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

    if args.simulator == "genesis":
        train_config.simulator._target_ = "humanoidverse.simulator.genesis.genesis.Genesis"
        train_config.simulator.config.name = "genesis"
    elif args.simulator == "isaacgym":
        train_config.simulator._target_ = "humanoidverse.simulator.isaacgym.isaacgym.IsaacGym"
        train_config.simulator.config.name = "isaacgym"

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

    obs_dict = env.reset_all()
    init_actions = torch.zeros(env.num_envs, algo.num_act, device=device)

    actor_state = {"obs": obs_dict, "actions": init_actions, "done_indices": [], "stop": False}

    total_reward = torch.zeros(env.num_envs, device=device)
    episode_lengths = torch.zeros(env.num_envs, device=device)
    completed_episodes = 0
    completed_rewards = []
    completed_lengths = []

    print(f"Running {args.num_steps} steps in {args.simulator} with checkpoint {checkpoint.name}...")
    for step in range(args.num_steps):
        with torch.no_grad():
            actor_state = algo._pre_eval_env_step(actor_state)
            actor_state = algo.env_step(actor_state)

        total_reward += env.rew_buf
        episode_lengths += 1

        dones = env.reset_buf.bool()
        if dones.any():
            completed_episodes += dones.sum().item()
            completed_rewards.extend(total_reward[dones].tolist())
            completed_lengths.extend(episode_lengths[dones].tolist())
            total_reward[dones] = 0
            episode_lengths[dones] = 0

        if step % 200 == 0:
            print(f"  step {step}/{args.num_steps}, completed episodes: {completed_episodes}")

    # Include still-running episodes
    all_rewards = completed_rewards + total_reward.tolist()
    all_lengths = completed_lengths + episode_lengths.tolist()

    import numpy as np
    print(f"\n{'='*60}")
    print(f"Sim2Sim Evaluation Results ({args.simulator})")
    print(f"{'='*60}")
    print(f"Checkpoint: {checkpoint}")
    print(f"Simulator: {args.simulator}")
    print(f"Num envs: {args.num_envs}, Num steps: {args.num_steps}")
    print(f"Completed episodes: {completed_episodes}")
    if completed_rewards:
        print(f"Mean episode reward (completed): {np.mean(completed_rewards):.2f} +/- {np.std(completed_rewards):.2f}")
        print(f"Mean episode length (completed): {np.mean(completed_lengths):.1f} +/- {np.std(completed_lengths):.1f}")
    print(f"Mean reward (all, incl. running): {np.mean(all_rewards):.2f}")
    print(f"Mean length (all, incl. running): {np.mean(all_lengths):.1f}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
