from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import (
    SUCCESS_THRESHOLD,
    ensure_project_dirs,
    load_config,
    make_rng,
    project_path,
    read_seeds,
    summarize_evaluation,
)
from env.carracing_env import make_carracing_env


BASELINE_FIELDS = ["algorithm", "seed", "eval_episode", "track_seed", "episode_reward", "episode_length", "success"]


def run_random_episode(env, track_seed: int) -> tuple[float, int]:
    observation, _ = env.reset(seed=track_seed)
    del observation
    terminated = False
    truncated = False
    episode_reward = 0.0
    episode_length = 0
    while not (terminated or truncated):
        action = env.action_space.sample()
        _, reward, terminated, truncated, _ = env.step(action)
        episode_reward += float(reward)
        episode_length += 1
    return episode_reward, episode_length


def evaluate_random(config: dict, project_dir: str | Path, seeds: list[int]) -> pd.DataFrame:
    env_cfg = config["env"]
    baseline_cfg = config["baseline"]
    rows: list[dict] = []
    for seed in seeds:
        make_rng(seed)
        env = make_carracing_env(
            env_id=env_cfg["env_id"],
            seed=seed,
            continuous=env_cfg["continuous"],
            render_mode=None,
        )
        for eval_episode in range(int(baseline_cfg["episodes_per_seed"])):
            track_seed = int(baseline_cfg["track_seed_start"]) + seed * int(baseline_cfg["episodes_per_seed"]) + eval_episode
            env.action_space.seed(track_seed)
            reward, length = run_random_episode(env, track_seed)
            rows.append(
                {
                    "algorithm": "random",
                    "seed": seed,
                    "eval_episode": eval_episode,
                    "track_seed": track_seed,
                    "episode_reward": reward,
                    "episode_length": length,
                    "success": reward >= float(baseline_cfg.get("success_threshold", SUCCESS_THRESHOLD)),
                }
            )
            print(f"[random seed={seed}] episode={eval_episode} reward={reward:.2f}")
        env.close()
    return pd.DataFrame(rows, columns=BASELINE_FIELDS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="kod/config.yaml")
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--seeds", nargs="*", type=int)
    args = parser.parse_args()

    config = load_config(args.config)
    ensure_project_dirs(args.project_dir)
    seeds = args.seeds if args.seeds else read_seeds(config)
    results = evaluate_random(config, args.project_dir, seeds)
    output = project_path(args.project_dir, "sonuclar", "baseline_random_results.csv")
    results.to_csv(output, index=False)
    summarize_evaluation(args.project_dir)
    print(f"Saved random baseline results to {output}")


if __name__ == "__main__":
    main()
