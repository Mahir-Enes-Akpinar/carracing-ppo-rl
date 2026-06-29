from __future__ import annotations

from pathlib import Path

import gymnasium as gym
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage


def make_carracing_env(
    env_id: str,
    seed: int,
    continuous: bool = True,
    render_mode: str | None = None,
    record_video: bool = False,
    video_dir: str | Path | None = None,
    video_prefix: str = "carracing",
) -> gym.Env:
    env = gym.make(env_id, continuous=continuous, render_mode=render_mode)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)

    if record_video:
        if video_dir is None:
            raise ValueError("video_dir is required when record_video=True")
        Path(video_dir).mkdir(parents=True, exist_ok=True)
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=str(video_dir),
            name_prefix=video_prefix,
            episode_trigger=lambda episode_id: True,
        )

    return Monitor(env)


def make_vec_env(
    env_id: str,
    seed: int,
    continuous: bool = True,
    render_mode: str | None = None,
) -> VecTransposeImage:
    def _init() -> gym.Env:
        return make_carracing_env(
            env_id=env_id,
            seed=seed,
            continuous=continuous,
            render_mode=render_mode,
        )

    return VecTransposeImage(DummyVecEnv([_init]))
