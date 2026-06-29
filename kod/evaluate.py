from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from common import (
    SUCCESS_THRESHOLD,
    ensure_project_dirs,
    load_config,
    make_rng,
    model_file,
    project_path,
    read_seeds,
    summarize_evaluation,
)
from env.carracing_env import make_carracing_env


ALGORITHM_CLASSES = {"ppo": PPO}
EVAL_FIELDS = ["algorithm", "seed", "eval_episode", "track_seed", "episode_reward", "episode_length", "success"]


def policy_observation(observation: np.ndarray) -> np.ndarray:
    return np.transpose(observation, (2, 0, 1))


def run_episode(env, model, track_seed: int) -> tuple[float, int]:
    observation, _ = env.reset(seed=track_seed)
    terminated = False
    truncated = False
    episode_reward = 0.0
    episode_length = 0
    while not (terminated or truncated):
        action, _ = model.predict(policy_observation(observation), deterministic=True)
        observation, reward, terminated, truncated, _ = env.step(action)
        episode_reward += float(reward)
        episode_length += 1
    return episode_reward, episode_length


def evaluate_algorithm(algorithm: str, config: dict, project_dir: str | Path, seeds: list[int]) -> pd.DataFrame:
    env_cfg = config["env"]
    eval_cfg = config["evaluation"]
    rows: list[dict] = []
    for seed in seeds:
        make_rng(seed)
        model_path = model_file(project_dir, algorithm, seed)
        if not model_path.exists():
            print(f"[eval warning] missing model for {algorithm} seed={seed}; skipping: {model_path}")
            continue
        model = ALGORITHM_CLASSES[algorithm].load(model_path)
        env = make_carracing_env(
            env_id=env_cfg["env_id"],
            seed=seed,
            continuous=env_cfg["continuous"],
            render_mode=None,
        )
        for eval_episode in range(int(eval_cfg["episodes_per_seed"])):
            track_seed = int(eval_cfg["track_seed_start"]) + seed * int(eval_cfg["episodes_per_seed"]) + eval_episode
            reward, length = run_episode(env, model, track_seed)
            rows.append(
                {
                    "algorithm": algorithm,
                    "seed": seed,
                    "eval_episode": eval_episode,
                    "track_seed": track_seed,
                    "episode_reward": reward,
                    "episode_length": length,
                    "success": reward >= float(eval_cfg.get("success_threshold", SUCCESS_THRESHOLD)),
                }
            )
            print(f"[eval {algorithm} seed={seed}] episode={eval_episode} reward={reward:.2f}")
        env.close()
    return pd.DataFrame(rows, columns=EVAL_FIELDS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="kod/config.yaml")
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--algos", nargs="*", choices=("ppo",), default=["ppo"])
    parser.add_argument("--seeds", nargs="*", type=int)
    args = parser.parse_args()

    config = load_config(args.config)
    ensure_project_dirs(args.project_dir)
    seeds = args.seeds if args.seeds else read_seeds(config)
    frames = [evaluate_algorithm(algo, config, args.project_dir, seeds) for algo in args.algos]
    results = pd.concat(frames, ignore_index=True)
    if results.empty:
        raise RuntimeError("No evaluation results were produced. Check model files and seed list.")
    output = project_path(args.project_dir, "sonuclar", "evaluation_results.csv")
    results.to_csv(output, index=False)
    summarize_evaluation(args.project_dir)
    print(f"Saved evaluation results to {output}")


if __name__ == "__main__":
    main()
