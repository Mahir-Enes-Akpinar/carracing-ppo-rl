from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from common import SUCCESS_THRESHOLD, append_csv_row, device_name, ensure_project_dirs, load_config, make_rng, project_path
from env.carracing_env import make_carracing_env, make_vec_env
from train import EpisodeCSVCallback


ALGORITHM_CLASSES = {"ppo": PPO}
RESULT_COLUMNS = [
    "algorithm",
    "parameter",
    "value",
    "seed",
    "eval_episodes",
    "max_episodes",
    "total_timesteps",
    "eval_mean_reward",
    "eval_std_reward",
    "success_rate",
]


def value_label(value: float) -> str:
    normalized = f"{value:.10f}".rstrip("0").rstrip(".")
    return normalized.replace(".", "p").replace("-", "m")


def run_name(algorithm: str, parameter: str, value: float, seed: int) -> str:
    return f"{algorithm}_{parameter}_{value_label(value)}_seed_{seed}"


def result_key(algorithm: str, parameter: str, value: float, seed: int) -> tuple[str, str, str, int]:
    return (algorithm, parameter, value_label(value), seed)


def completed_results(path: Path) -> set[tuple[str, str, str, int]]:
    if not path.exists():
        return set()
    try:
        data = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return set()
    required = {"algorithm", "parameter", "value", "seed"}
    if data.empty or not required.issubset(data.columns):
        return set()
    return {
        result_key(str(row.algorithm), str(row.parameter), float(row.value), int(row.seed))
        for row in data.itertuples(index=False)
    }


def policy_observation(observation: np.ndarray, model) -> np.ndarray:
    expected_shape = model.observation_space.shape
    if observation.shape == expected_shape:
        return observation
    if observation.shape == (96, 96, 3) and expected_shape == (3, 96, 96):
        return np.transpose(observation, (2, 0, 1))
    raise ValueError(f"Observation shape mismatch: env={observation.shape}, model={expected_shape}")


def sensitivity_training_config(
    config: dict[str, Any],
    algorithm: str,
    parameter: str,
    value: float,
    fixed: dict[str, Any],
) -> dict[str, Any]:
    training = dict(config["algorithms"][algorithm])
    training.update(fixed)
    training[parameter] = value
    training["max_episodes"] = int(config["sensitivity"]["max_episodes"])
    training["total_timesteps"] = int(config["sensitivity"]["total_timesteps"])
    return training


def build_model(algorithm: str, training: dict[str, Any], env, seed: int, project_dir: str | Path, name: str):
    common_kwargs = {
        "policy": training["policy"],
        "env": env,
        "gamma": training["gamma"],
        "learning_rate": training["learning_rate"],
        "tensorboard_log": str(project_path(project_dir, "sonuclar", "loglar", "tensorboard", "sensitivity", name)),
        "seed": seed,
        "verbose": 1,
        "device": device_name(),
    }
    return PPO(
        **common_kwargs,
        n_steps=training["n_steps"],
        batch_size=training["batch_size"],
        n_epochs=training["n_epochs"],
        gae_lambda=training["gae_lambda"],
        clip_range=training["clip_range"],
        ent_coef=training["ent_coef"],
        vf_coef=training["vf_coef"],
    )


def train_variant(
    config: dict[str, Any],
    project_dir: str | Path,
    algorithm: str,
    parameter: str,
    value: float,
    fixed: dict[str, Any],
    seed: int,
) -> Path:
    make_rng(seed)
    env_cfg = config["env"]
    training = sensitivity_training_config(config, algorithm, parameter, value, fixed)
    name = run_name(algorithm, parameter, value, seed)
    model_path = project_path(project_dir, "models", "sensitivity", f"{name}.zip")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if model_path.exists():
        print(f"[sensitivity] using existing model {model_path}")
        return model_path

    env = make_vec_env(env_cfg["env_id"], seed, env_cfg["continuous"], render_mode=None)
    model = build_model(algorithm, training, env, seed, project_dir, name)
    log_file = project_path(project_dir, "sonuclar", "loglar", f"sensitivity_{name}_episodes.csv")
    callback = EpisodeCSVCallback(
        algorithm=f"sensitivity_{algorithm}_{parameter}_{value_label(value)}",
        seed=seed,
        log_file=log_file,
        max_episodes=training["max_episodes"],
        checkpoint_path=project_path(project_dir, "models", "checkpoints", "sensitivity", name),
        checkpoint_freq_episodes=int(config["checkpoint_freq_episodes"]),
    )
    model.learn(
        total_timesteps=training["total_timesteps"],
        callback=callback,
        tb_log_name=name,
    )
    model.save(model_path)
    env.close()
    return model_path


def evaluate_variant(
    config: dict[str, Any],
    model_path: Path,
    algorithm: str,
    parameter: str,
    value: float,
    seed: int,
) -> tuple[float, float, float]:
    env_cfg = config["env"]
    sens_cfg = config["sensitivity"]
    model = ALGORITHM_CLASSES[algorithm].load(model_path, device=device_name())
    env = make_carracing_env(env_cfg["env_id"], seed, env_cfg["continuous"], render_mode=None)
    rewards: list[float] = []
    successes = 0
    eval_episodes = int(sens_cfg["eval_episodes"])
    success_threshold = float(sens_cfg.get("success_threshold", SUCCESS_THRESHOLD))
    for eval_episode in range(eval_episodes):
        track_seed = int(sens_cfg["track_seed_start"]) + seed * eval_episodes + eval_episode
        observation, _ = env.reset(seed=track_seed)
        terminated = False
        truncated = False
        total_reward = 0.0
        while not (terminated or truncated):
            action, _ = model.predict(policy_observation(observation, model), deterministic=True)
            observation, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
        rewards.append(total_reward)
        successes += int(total_reward >= success_threshold)
        print(
            f"[sensitivity eval] {algorithm.upper()} {parameter}={value:g} seed={seed} "
            f"episode={eval_episode + 1}/{eval_episodes} reward={total_reward:.2f}"
        )
    env.close()
    return float(np.mean(rewards)), float(np.std(rewards)), successes / eval_episodes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="kod/config.yaml")
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--algos", nargs="*", choices=("ppo",))
    parser.add_argument("--seeds", nargs="*", type=int)
    args = parser.parse_args()

    config = load_config(args.config)
    ensure_project_dirs(args.project_dir)
    sens_cfg = config["sensitivity"]
    algorithms = args.algos if args.algos else list(sens_cfg["algorithms"].keys())
    seeds = args.seeds if args.seeds else [int(seed) for seed in sens_cfg["seeds"]]
    output = project_path(args.project_dir, "sonuclar", "sensitivity_results.csv")
    done = completed_results(output)

    for algorithm in algorithms:
        for parameter, parameter_cfg in sens_cfg["algorithms"][algorithm].items():
            fixed = dict(parameter_cfg.get("fixed", {}))
            for raw_value in parameter_cfg["values"]:
                value = float(raw_value)
                for seed in seeds:
                    key = result_key(algorithm, parameter, value, int(seed))
                    if key in done:
                        print(f"[sensitivity] skip completed {algorithm.upper()} {parameter}={value:g} seed={seed}")
                        continue
                    model_path = train_variant(config, args.project_dir, algorithm, parameter, value, fixed, int(seed))
                    mean_reward, std_reward, success_rate = evaluate_variant(
                        config,
                        model_path,
                        algorithm,
                        parameter,
                        value,
                        int(seed),
                    )
                    row = {
                        "algorithm": algorithm,
                        "parameter": parameter,
                        "value": value,
                        "seed": int(seed),
                        "eval_episodes": int(sens_cfg["eval_episodes"]),
                        "max_episodes": int(sens_cfg["max_episodes"]),
                        "total_timesteps": int(sens_cfg["total_timesteps"]),
                        "eval_mean_reward": mean_reward,
                        "eval_std_reward": std_reward,
                        "success_rate": success_rate,
                    }
                    append_csv_row(output, RESULT_COLUMNS, row)
                    done.add(key)
                    print(
                        f"[sensitivity] {algorithm.upper()} {parameter}={value:g} seed={seed} "
                        f"mean_reward={mean_reward:.2f} success_rate={success_rate:.2f}"
                    )

    print(f"Saved sensitivity results to {output}")


if __name__ == "__main__":
    main()
