from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from common import (
    SUCCESS_THRESHOLD,
    device_name,
    ensure_project_dirs,
    episode_log_file,
    load_config,
    make_rng,
    model_file,
    project_path,
    read_seeds,
)
from env.carracing_env import make_carracing_env


ALGORITHM_CLASSES = {"ppo": PPO}
CHECKPOINT_PATTERN = re.compile(r"^(?P<algorithm>ppo)_seed_(?P<seed>\d+)_episode_(?P<episode>\d+)\.zip$")
DETAIL_COLUMNS = [
    "algorithm",
    "seed",
    "checkpoint_episode",
    "checkpoint_path",
    "candidate_rank",
    "eval_episode",
    "track_seed",
    "episode_reward",
    "episode_length",
    "success",
]
SUMMARY_COLUMNS = [
    "algorithm",
    "seed",
    "checkpoint_episode",
    "checkpoint_path",
    "candidate_rank",
    "mean_reward",
    "std_reward",
    "success_rate",
    "mean_episode_length",
    "best_reward",
    "worst_reward",
]
BEST_COLUMNS = [
    "algorithm",
    "seed",
    "best_checkpoint_episode",
    "best_checkpoint_path",
    "mean_reward",
    "std_reward",
    "success_rate",
    "mean_episode_length",
    "best_reward",
    "worst_reward",
]


def checkpoint_root(project_dir: str | Path, algorithm: str, seed: int) -> Path:
    return project_path(project_dir, "models", "checkpoints", algorithm, f"seed_{seed}")


def parse_checkpoint(path: Path, algorithm: str, seed: int) -> dict[str, Any] | None:
    match = CHECKPOINT_PATTERN.match(path.name)
    if not match:
        return None
    if match.group("algorithm") != algorithm or int(match.group("seed")) != seed:
        return None
    return {
        "algorithm": algorithm,
        "seed": seed,
        "checkpoint_episode": int(match.group("episode")),
        "checkpoint_path": path,
    }


def list_checkpoints(project_dir: str | Path, algorithm: str, seed: int) -> list[dict[str, Any]]:
    root = checkpoint_root(project_dir, algorithm, seed)
    if not root.exists():
        return []
    parsed = [parse_checkpoint(path, algorithm, seed) for path in root.glob("*.zip")]
    checkpoints = [item for item in parsed if item is not None]
    return sorted(checkpoints, key=lambda item: item["checkpoint_episode"])


def read_episode_log(project_dir: str | Path, algorithm: str, seed: int) -> pd.DataFrame | None:
    path = episode_log_file(project_dir, algorithm, seed)
    if not path.exists():
        return None
    try:
        data = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None
    required = {"episode", "episode_reward"}
    if data.empty or not required.issubset(data.columns):
        return None
    return data


def checkpoint_window_score(log_data: pd.DataFrame, checkpoint_episode: int, window: int = 50) -> float:
    # Training logs are zero-indexed; checkpoint episode 50 corresponds to logged episodes 0..49.
    end_episode = checkpoint_episode - 1
    start_episode = max(0, checkpoint_episode - window)
    window_data = log_data[(log_data["episode"] >= start_episode) & (log_data["episode"] <= end_episode)]
    if window_data.empty:
        return float("-inf")
    return float(window_data["episode_reward"].mean())


def select_candidates(
    project_dir: str | Path,
    algorithm: str,
    seed: int,
    top_k: int,
) -> list[dict[str, Any]]:
    checkpoints = list_checkpoints(project_dir, algorithm, seed)
    if not checkpoints:
        print(f"[checkpoint candidates] {algorithm} seed={seed} no checkpoints found; skipping.")
        return []

    log_data = read_episode_log(project_dir, algorithm, seed)
    if log_data is None:
        selected = checkpoints[-5:]
        selected = list(reversed(selected))
        print(
            f"[checkpoint candidates] {algorithm} seed={seed} no usable episode log; "
            f"selected latest episodes: {', '.join(str(item['checkpoint_episode']) for item in selected)}"
        )
    else:
        scored: list[dict[str, Any]] = []
        for checkpoint in checkpoints:
            item = dict(checkpoint)
            item["preselection_score"] = checkpoint_window_score(log_data, item["checkpoint_episode"])
            scored.append(item)
        selected = sorted(scored, key=lambda item: item["preselection_score"], reverse=True)[:top_k]
        print(
            f"[checkpoint candidates] {algorithm} seed={seed} selected episodes: "
            f"{', '.join(str(item['checkpoint_episode']) for item in selected)}"
        )

    for rank, item in enumerate(selected, start=1):
        item["candidate_rank"] = rank
    return selected


def policy_observation(observation: np.ndarray, model) -> np.ndarray:
    expected_shape = model.observation_space.shape
    if observation.shape == expected_shape:
        return observation
    if observation.shape == (96, 96, 3) and expected_shape == (3, 96, 96):
        return np.transpose(observation, (2, 0, 1))
    raise ValueError(
        f"Unsupported observation shape {observation.shape}; model expects {expected_shape}."
    )


def run_eval_episode(env, model, track_seed: int) -> tuple[float, int]:
    observation, _ = env.reset(seed=track_seed)
    terminated = False
    truncated = False
    episode_reward = 0.0
    episode_length = 0
    while not (terminated or truncated):
        action, _ = model.predict(policy_observation(observation, model), deterministic=True)
        observation, reward, terminated, truncated, _ = env.step(action)
        episode_reward += float(reward)
        episode_length += 1
    return episode_reward, episode_length


def evaluate_candidate(
    candidate: dict[str, Any],
    config: dict[str, Any],
    project_dir: str | Path,
    eval_episodes: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    algorithm = candidate["algorithm"]
    seed = int(candidate["seed"])
    make_rng(seed)
    env_cfg = config["env"]
    eval_cfg = config["evaluation"]
    success_threshold = float(eval_cfg.get("success_threshold", SUCCESS_THRESHOLD))
    track_seed_start = int(eval_cfg["track_seed_start"])
    model = ALGORITHM_CLASSES[algorithm].load(candidate["checkpoint_path"], device=device_name())
    env = make_carracing_env(
        env_id=env_cfg["env_id"],
        seed=seed,
        continuous=env_cfg["continuous"],
        render_mode=None,
    )

    rows: list[dict[str, Any]] = []
    for eval_episode in range(eval_episodes):
        track_seed = track_seed_start + seed * eval_episodes + eval_episode
        reward, length = run_eval_episode(env, model, track_seed)
        rows.append(
            {
                "algorithm": algorithm,
                "seed": seed,
                "checkpoint_episode": candidate["checkpoint_episode"],
                "checkpoint_path": str(candidate["checkpoint_path"]),
                "candidate_rank": candidate["candidate_rank"],
                "eval_episode": eval_episode,
                "track_seed": track_seed,
                "episode_reward": reward,
                "episode_length": length,
                "success": reward >= success_threshold,
            }
        )
    env.close()

    details = pd.DataFrame(rows, columns=DETAIL_COLUMNS)
    summary = {
        "algorithm": algorithm,
        "seed": seed,
        "checkpoint_episode": candidate["checkpoint_episode"],
        "checkpoint_path": str(candidate["checkpoint_path"]),
        "candidate_rank": candidate["candidate_rank"],
        "mean_reward": float(details["episode_reward"].mean()),
        "std_reward": float(details["episode_reward"].std(ddof=0)),
        "success_rate": float(details["success"].mean()),
        "mean_episode_length": float(details["episode_length"].mean()),
        "best_reward": float(details["episode_reward"].max()),
        "worst_reward": float(details["episode_reward"].min()),
    }
    print(
        f"[checkpoint eval] {algorithm} seed={seed} episode={candidate['checkpoint_episode']} "
        f"mean_reward={summary['mean_reward']:.2f} success_rate={summary['success_rate']:.2f}"
    )
    return details, summary


def copy_best_checkpoints(project_dir: str | Path, best_rows: list[dict[str, Any]]) -> None:
    best_dir = project_path(project_dir, "models", "best_checkpoints")
    best_dir.mkdir(parents=True, exist_ok=True)
    for row in best_rows:
        algorithm = row["algorithm"]
        seed = int(row["seed"])
        source = Path(row["best_checkpoint_path"])
        best_target = best_dir / f"{algorithm}_carracing_seed_{seed}_best.zip"
        final_target = model_file(project_dir, algorithm, seed)
        shutil.copy2(source, best_target)
        shutil.copy2(source, final_target)
        print(
            f"[best checkpoint] {algorithm} seed={seed} best_episode={row['best_checkpoint_episode']} "
            f"copied to {final_target}"
        )


def build_best_rows(summary: pd.DataFrame) -> list[dict[str, Any]]:
    best_rows: list[dict[str, Any]] = []
    if summary.empty:
        return best_rows
    for (_, _), group in summary.groupby(["algorithm", "seed"], sort=False):
        best = group.sort_values(
            ["mean_reward", "success_rate", "checkpoint_episode"],
            ascending=[False, False, False],
        ).iloc[0]
        best_rows.append(
            {
                "algorithm": best["algorithm"],
                "seed": int(best["seed"]),
                "best_checkpoint_episode": int(best["checkpoint_episode"]),
                "best_checkpoint_path": best["checkpoint_path"],
                "mean_reward": float(best["mean_reward"]),
                "std_reward": float(best["std_reward"]),
                "success_rate": float(best["success_rate"]),
                "mean_episode_length": float(best["mean_episode_length"]),
                "best_reward": float(best["best_reward"]),
                "worst_reward": float(best["worst_reward"]),
            }
        )
    return best_rows


def plot_checkpoint_selection(summary: pd.DataFrame, project_dir: str | Path) -> None:
    output = project_path(project_dir, "sunum", "grafikler", "00_checkpoint_selection_curve.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 6))
    if summary.empty:
        plt.text(0.5, 0.5, "No checkpoint evaluation data", ha="center", va="center")
    else:
        aggregate = (
            summary.groupby(["algorithm", "checkpoint_episode"])["mean_reward"]
            .agg(["mean", "std"])
            .reset_index()
            .sort_values(["algorithm", "checkpoint_episode"])
        )
        for algorithm, group in aggregate.groupby("algorithm"):
            x = group["checkpoint_episode"].to_numpy(dtype=float)
            y = group["mean"].to_numpy(dtype=float)
            std = group["std"].fillna(0.0).to_numpy(dtype=float)
            plt.plot(x, y, marker="o", label=f"{algorithm.upper()} mean across seeds")
            plt.fill_between(x, y - std, y + std, alpha=0.2)
    plt.title("Checkpoint Selection: Short Deterministic Evaluation")
    plt.xlabel("Checkpoint Episode (training episode)")
    plt.ylabel("Mean Evaluation Reward (CarRacing reward units)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output, dpi=300)
    plt.close()
    print(f"Saved checkpoint selection plot to {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="kod/config.yaml")
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--algos", nargs="*", choices=("ppo",), default=["ppo"])
    parser.add_argument("--seeds", nargs="*", type=int)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--eval-episodes", type=int, default=20)
    args = parser.parse_args()

    config = load_config(args.config)
    ensure_project_dirs(args.project_dir)
    seeds = args.seeds if args.seeds else read_seeds(config)
    all_details: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []

    for algorithm in args.algos:
        for seed in seeds:
            candidates = select_candidates(args.project_dir, algorithm, int(seed), args.top_k)
            for candidate in candidates:
                details, summary = evaluate_candidate(candidate, config, args.project_dir, args.eval_episodes)
                all_details.append(details)
                summary_rows.append(summary)

    details_output = project_path(args.project_dir, "sonuclar", "checkpoint_evaluation_results.csv")
    summary_output = project_path(args.project_dir, "sonuclar", "checkpoint_evaluation_summary.csv")
    best_output = project_path(args.project_dir, "sonuclar", "best_checkpoint_summary.csv")

    details = pd.concat(all_details, ignore_index=True) if all_details else pd.DataFrame(columns=DETAIL_COLUMNS)
    summary = pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS)
    best_rows = build_best_rows(summary)
    best = pd.DataFrame(best_rows, columns=BEST_COLUMNS)

    details.to_csv(details_output, index=False)
    summary.to_csv(summary_output, index=False)
    best.to_csv(best_output, index=False)
    if best_rows:
        copy_best_checkpoints(args.project_dir, best_rows)
    plot_checkpoint_selection(summary, args.project_dir)
    print(f"Saved checkpoint evaluation details to {details_output}")
    print(f"Saved checkpoint evaluation summary to {summary_output}")
    print(f"Saved best checkpoint summary to {best_output}")


if __name__ == "__main__":
    main()
