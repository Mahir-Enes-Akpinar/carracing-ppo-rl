from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from common import (
    append_csv_row,
    checkpoint_dir,
    device_name,
    ensure_project_dirs,
    episode_log_file,
    existing_episode_count,
    latest_checkpoint,
    load_config,
    make_rng,
    model_file,
    read_seeds,
    tensorboard_dir,
)
from env.carracing_env import make_vec_env


EPISODE_FIELDS = ["algorithm", "seed", "timestep", "episode", "episode_reward", "episode_length"]


class EpisodeCSVCallback(BaseCallback):
    def __init__(
        self,
        algorithm: str,
        seed: int,
        log_file: Path,
        max_episodes: int,
        checkpoint_path: Path,
        checkpoint_freq_episodes: int,
        starting_episode: int = 0,
    ) -> None:
        super().__init__()
        self.algorithm = algorithm
        self.seed = seed
        self.log_file = log_file
        self.max_episodes = max_episodes
        self.checkpoint_path = checkpoint_path
        self.checkpoint_freq_episodes = max(1, checkpoint_freq_episodes)
        self.episode_count = starting_episode
        self.checkpoint_path.mkdir(parents=True, exist_ok=True)

    def _on_step(self) -> bool:
        dones = self.locals.get("dones", [])
        infos = self.locals.get("infos", [])
        for done, info in zip(dones, infos):
            if not done or "episode" not in info:
                continue
            row = {
                "algorithm": self.algorithm,
                "seed": self.seed,
                "timestep": self.num_timesteps,
                "episode": self.episode_count,
                "episode_reward": float(info["episode"]["r"]),
                "episode_length": int(info["episode"]["l"]),
            }
            append_csv_row(self.log_file, EPISODE_FIELDS, row)
            self.episode_count += 1
            print(
                f"[{self.algorithm} seed={self.seed}] episode "
                f"{self.episode_count}/{self.max_episodes} reward={row['episode_reward']:.2f}"
            )
            if self.episode_count % self.checkpoint_freq_episodes == 0:
                self.model.save(self.checkpoint_path / f"{self.algorithm}_seed_{self.seed}_episode_{self.episode_count}")
            if self.episode_count >= self.max_episodes:
                return False
        return True


def build_model(algorithm: str, config: dict, env, seed: int, project_dir: str | Path):
    training = config["algorithms"][algorithm]
    tb_dir = tensorboard_dir(project_dir, algorithm, seed)
    kwargs = {
        "policy": training["policy"],
        "env": env,
        "gamma": training["gamma"],
        "learning_rate": training["learning_rate"],
        "tensorboard_log": str(tb_dir),
        "seed": seed,
        "verbose": 1,
        "device": device_name(),
    }
    kwargs.update(
        n_steps=training["n_steps"],
        batch_size=training["batch_size"],
        n_epochs=training["n_epochs"],
        gae_lambda=training["gae_lambda"],
        clip_range=training["clip_range"],
        ent_coef=training["ent_coef"],
        vf_coef=training["vf_coef"],
    )
    return PPO(**kwargs)


def train_seed(algorithm: str, seed: int, config: dict, project_dir: str | Path, resume: bool = True) -> None:
    make_rng(seed)
    env_cfg = config["env"]
    training = config["algorithms"][algorithm]
    max_episodes = int(training["max_episodes"])
    log_file = episode_log_file(project_dir, algorithm, seed)
    start_episode = existing_episode_count(log_file)
    if start_episode >= max_episodes and model_file(project_dir, algorithm, seed).exists():
        print(f"[{algorithm} seed={seed}] already complete; skipping.")
        return

    env = make_vec_env(env_cfg["env_id"], seed, env_cfg["continuous"], render_mode=None)
    ckpt_dir = checkpoint_dir(project_dir, algorithm, seed)
    checkpoint = latest_checkpoint(ckpt_dir) if resume else None
    if checkpoint is not None:
        print(f"[{algorithm} seed={seed}] resuming from {checkpoint}")
        model = PPO.load(checkpoint, env=env, device=device_name())
    else:
        print(f"[{algorithm} seed={seed}] starting new training run.")
        model = build_model(algorithm, config, env, seed, project_dir)

    callback = EpisodeCSVCallback(
        algorithm=algorithm,
        seed=seed,
        log_file=log_file,
        max_episodes=max_episodes,
        checkpoint_path=ckpt_dir,
        checkpoint_freq_episodes=int(config["checkpoint_freq_episodes"]),
        starting_episode=start_episode,
    )
    model.learn(
        total_timesteps=int(training["total_timesteps"]),
        callback=callback,
        tb_log_name=f"{algorithm}_seed_{seed}",
        reset_num_timesteps=checkpoint is None,
    )
    model.save(model_file(project_dir, algorithm, seed))
    env.close()
    print(f"[{algorithm} seed={seed}] saved final model to {model_file(project_dir, algorithm, seed)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=("ppo",), default="ppo")
    parser.add_argument("--config", default="kod/config.yaml")
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--seeds", nargs="*", type=int)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    ensure_project_dirs(args.project_dir)
    seeds = args.seeds if args.seeds else read_seeds(config)
    print(f"Using device: {device_name()}")
    for seed in seeds:
        train_seed(args.algo, seed, config, args.project_dir, resume=not args.no_resume)


if __name__ == "__main__":
    main()
