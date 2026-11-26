"""Resume Crafter PPO and save complete, action-labeled training episodes."""

from pathlib import Path
from shutil import copyfile
from time import monotonic
from uuid import uuid4

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO


START_STEPS = 102_400
MILESTONES = (204_800, 500_224, 999_936)
CHECKPOINT_INTERVAL = 25_088


class EpisodeSampler(gym.Wrapper):
    """Sample whole episodes before SB3 replaces terminal frames with resets."""

    def __init__(self, env, *, training_seed, start_step):
        super().__init__(env)
        self.training_seed = training_seed
        self.step_count = start_step
        self.episode_index = -1
        self.rng = np.random.default_rng(training_seed)
        self.active = None
        self.completed = []

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.episode_index += 1
        self.active = None
        if self.rng.random() < 1 / 6:
            self.active = {
                "observations": [observation.copy()],
                "actions": [],
                "rewards": [],
                "terminated": [],
                "truncated": [],
                "episode_index": self.episode_index,
                "episode_start_step": self.step_count,
            }
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.step_count += 1
        episode = self.active
        if episode is not None:
            episode["observations"].append(observation.copy())
            episode["actions"].append(action)
            episode["rewards"].append(reward)
            episode["terminated"].append(terminated)
            episode["truncated"].append(truncated)
            if terminated or truncated:
                self.completed.append(episode)
                self.active = None
        return observation, reward, terminated, truncated, info

    def save_completed(self, path):
        """Write a shard with separate observation and transition offsets."""
        episodes = self.completed
        lengths = np.array([len(episode["actions"]) for episode in episodes], dtype=np.int64)
        fields = {
            "observation_offsets": np.r_[0, np.cumsum(lengths + 1)],
            "transition_offsets": np.r_[0, np.cumsum(lengths)],
            "episode_index": np.array([ep["episode_index"] for ep in episodes], dtype=np.int64),
            "episode_start_step": np.array([ep["episode_start_step"] for ep in episodes], dtype=np.int64),
            "training_seed": np.full(len(episodes), self.training_seed, dtype=np.int64),
        }
        for name, dtype, shape in (
            ("observations", np.uint8, (64, 64, 3)),
            ("actions", np.uint8, ()),
            ("rewards", np.float32, ()),
            ("terminated", np.bool_, ()),
            ("truncated", np.bool_, ()),
        ):
            fields[name] = (
                np.concatenate([np.asarray(ep[name], dtype=dtype) for ep in episodes])
                if episodes else np.empty((0, *shape), dtype=dtype)
            )
        write_file(path, lambda temp: np.savez_compressed(temp, **fields))
        self.completed = []
        return len(episodes), int(lengths.sum())


def write_file(path, writer):
    """Publish a completed file using a rename within its destination folder."""
    temp = path.with_name(f".{path.stem}-{uuid4().hex}{path.suffix}")
    try:
        writer(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def run_long_training(base_checkpoint, output_dir, make_env, evaluate_checkpoint):
    """Continue from the highest saved step and report results at milestones."""
    output_dir = Path(output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    dataset_dir = output_dir / "episodes"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(exist_ok=True)

    def checkpoint_at(step):
        return checkpoint_dir / f"ppo_{step}.zip"

    baseline = checkpoint_at(START_STEPS)
    if not baseline.exists():
        base_checkpoint = Path(base_checkpoint)
        model = PPO.load(base_checkpoint, device="cpu")
        if model.num_timesteps != START_STEPS:
            raise ValueError(f"Expected a {START_STEPS:,}-step checkpoint at {base_checkpoint}")
        write_file(baseline, lambda temp: copyfile(base_checkpoint, temp))

    saved_steps = [int(path.stem.removeprefix("ppo_")) for path in checkpoint_dir.glob("ppo_[0-9]*.zip")
                   if path.stem.removeprefix("ppo_").isdigit()]
    current_step = max(saved_steps)
    if current_step > MILESTONES[-1] or current_step % 512:
        raise ValueError(f"Unexpected checkpoint step count {current_step:,} in {checkpoint_dir}")

    for step in (START_STEPS, *MILESTONES):
        if checkpoint_at(step).exists():
            evaluate_checkpoint(step, checkpoint_at(step), output_dir)

    if current_step == MILESTONES[-1]:
        print(f"Training already complete at {current_step:,} steps.")
        return checkpoint_at(current_step)

    # A resumed Colab session starts a fresh world stream.
    training_seed = 1_000_000 + current_step
    env = EpisodeSampler(make_env(), training_seed=training_seed, start_step=current_step)
    model = PPO.load(checkpoint_at(current_step), env=env, device="cpu", seed=training_seed)
    if model.num_timesteps != current_step or model.n_steps != 512:
        raise ValueError(f"Unexpected PPO training state in {checkpoint_at(current_step)}")

    while current_step < MILESTONES[-1]:
        milestone = next(step for step in MILESTONES if step > current_step)
        next_step = min(current_step + CHECKPOINT_INTERVAL, milestone)
        started = monotonic()
        model.learn(total_timesteps=next_step - current_step, reset_num_timesteps=False)
        if model.num_timesteps != next_step or env.step_count != next_step:
            raise RuntimeError(f"Training did not stop at the planned {next_step:,} steps")

        # Publish the shard first. A checkpoint commits the matching shard for this step.
        count, transitions = env.save_completed(dataset_dir / f"episodes_{next_step}.npz")
        write_file(checkpoint_at(next_step), model.save)
        fps = (next_step - current_step) / max(monotonic() - started, 1e-6)
        remaining_hours = (MILESTONES[-1] - next_step) / fps / 3600
        print(
            f"{next_step:,} steps saved | {fps:.1f} steps/sec | "
            f"~{remaining_hours:.1f} h remaining at this rate | "
            f"{count} episodes, {transitions:,} transitions saved",
            flush=True,
        )
        current_step = next_step
        if current_step == milestone:
            evaluate_checkpoint(current_step, checkpoint_at(current_step), output_dir)

    return checkpoint_at(current_step)
