from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml


ALGORITHMS = ("ppo",)
SUCCESS_THRESHOLD = 800.0


def load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def project_path(project_dir: str | Path, *parts: str) -> Path:
    return Path(project_dir).expanduser().resolve().joinpath(*parts)


def ensure_project_dirs(project_dir: str | Path) -> None:
    for relative in (
        "models",
        "models/checkpoints",
        "sonuclar",
        "sonuclar/loglar",
        "sunum/grafikler",
        "videos",
    ):
        project_path(project_dir, relative).mkdir(parents=True, exist_ok=True)


def read_seeds(config: dict[str, Any]) -> list[int]:
    return [int(seed) for seed in config["seeds"]]


def make_rng(seed: int) -> np.random.Generator:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return np.random.default_rng(seed)


def device_name() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def model_file(project_dir: str | Path, algorithm: str, seed: int) -> Path:
    return project_path(project_dir, "models", f"{algorithm}_carracing_seed_{seed}.zip")


def checkpoint_dir(project_dir: str | Path, algorithm: str, seed: int) -> Path:
    path = project_path(project_dir, "models", "checkpoints", algorithm, f"seed_{seed}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def tensorboard_dir(project_dir: str | Path, algorithm: str, seed: int) -> Path:
    path = project_path(project_dir, "sonuclar", "loglar", "tensorboard", algorithm, f"seed_{seed}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def episode_log_file(project_dir: str | Path, algorithm: str, seed: int) -> Path:
    return project_path(project_dir, "sonuclar", "loglar", f"{algorithm}_seed_{seed}_episodes.csv")


def append_csv_row(path: Path, fieldnames: list[str], row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def existing_episode_count(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        return int(pd.read_csv(path)["episode"].max()) + 1
    except (pd.errors.EmptyDataError, KeyError, ValueError):
        return 0


def latest_checkpoint(path: Path) -> Path | None:
    checkpoints = sorted(path.glob("*.zip"), key=lambda item: item.stat().st_mtime)
    return checkpoints[-1] if checkpoints else None


def summarize_evaluation(project_dir: str | Path) -> None:
    results_file = project_path(project_dir, "sonuclar", "evaluation_results.csv")
    baseline_file = project_path(project_dir, "sonuclar", "baseline_random_results.csv")
    frames: list[pd.DataFrame] = []
    for file_path in (results_file, baseline_file):
        if file_path.exists():
            frames.append(pd.read_csv(file_path))
    if not frames:
        return

    data = pd.concat(frames, ignore_index=True)
    grouped = data.groupby("algorithm", sort=False)
    summary = grouped.agg(
        seed_count=("seed", "nunique"),
        mean_reward=("episode_reward", "mean"),
        std_reward=("episode_reward", "std"),
        mean_episode_length=("episode_length", "mean"),
        success_rate=("success", "mean"),
        best_reward=("episode_reward", "max"),
        worst_reward=("episode_reward", "min"),
    ).reset_index()
    summary.to_csv(project_path(project_dir, "sonuclar", "sonuclar.csv"), index=False)
