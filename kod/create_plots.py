from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from common import ensure_project_dirs, load_config, project_path, summarize_evaluation


def save_figure(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved figure: {path}")


def moving_average(values: pd.Series, window: int) -> pd.Series:
    return values.rolling(window=window, min_periods=1).mean()


def load_episode_logs(project_dir: str | Path) -> pd.DataFrame:
    files = sorted(project_path(project_dir, "sonuclar", "loglar").glob("*_episodes.csv"))
    frames = [pd.read_csv(file_path) for file_path in files if not file_path.name.startswith("sensitivity_")]
    if not frames:
        raise FileNotFoundError("No main episode logs found under sonuclar/loglar.")
    return pd.concat(frames, ignore_index=True)


def aggregate_curve(data: pd.DataFrame, x_col: str, y_col: str, window: int) -> pd.DataFrame:
    smoothed = data.copy()
    smoothed["smoothed"] = (
        smoothed.sort_values(x_col)
        .groupby(["algorithm", "seed"], group_keys=False)[y_col]
        .apply(lambda values: moving_average(values, window))
    )
    return (
        smoothed.groupby(["algorithm", x_col])["smoothed"]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values(["algorithm", x_col])
    )


def plot_learning_curve(project_dir: str | Path, config: dict) -> None:
    data = load_episode_logs(project_dir)
    data = data[data["algorithm"].isin(["ppo"])]
    window = int(config["plots"]["moving_average_window"])
    agg = aggregate_curve(data, "episode", "episode_reward", window)
    plt.figure(figsize=(10, 6))
    for algorithm, group in agg.groupby("algorithm"):
        x = group["episode"].to_numpy(dtype=float)
        y = group["mean"].to_numpy(dtype=float)
        std = group["std"].fillna(0.0).to_numpy(dtype=float)
        plt.plot(x, y, label=f"{algorithm.upper()} mean, seeds, MA={window}")
        plt.fill_between(x, y - std, y + std, alpha=0.2)
    plt.title("Learning Curve: Episode Return by Training Episode")
    plt.xlabel("Episode (count)")
    plt.ylabel("Episode Return (CarRacing reward units)")
    plt.legend()
    plt.grid(alpha=0.3)
    save_figure(project_path(project_dir, "sunum", "grafikler", "01_learning_curve.png"))


def plot_eval_curve(project_dir: str | Path, config: dict) -> None:
    data = pd.read_csv(project_path(project_dir, "sonuclar", "evaluation_results.csv"))
    window = int(config["plots"]["moving_average_window"])
    agg = aggregate_curve(data, "eval_episode", "episode_reward", window)
    plt.figure(figsize=(10, 6))
    for algorithm, group in agg.groupby("algorithm"):
        x = group["eval_episode"].to_numpy(dtype=float)
        y = group["mean"].to_numpy(dtype=float)
        std = group["std"].fillna(0.0).to_numpy(dtype=float)
        plt.plot(x, y, label=f"{algorithm.upper()} deterministic, seeds=0-4, MA={window}")
        plt.fill_between(x, y - std, y + std, alpha=0.2)
    plt.title("Evaluation Curve: Deterministic Episode Return")
    plt.xlabel("Evaluation Episode (count)")
    plt.ylabel("Evaluation Episode Return (CarRacing reward units)")
    plt.legend()
    plt.grid(alpha=0.3)
    save_figure(project_path(project_dir, "sunum", "grafikler", "02_eval_curve.png"))


def read_tensorboard_scalars(project_dir: str | Path) -> pd.DataFrame:
    tb_root = project_path(project_dir, "sonuclar", "loglar", "tensorboard")
    event_files = sorted(tb_root.rglob("events.out.tfevents.*"))
    rows: list[dict] = []
    for event_file in event_files:
        parts = event_file.relative_to(tb_root).parts
        algorithm = parts[0] if parts else "unknown"
        if algorithm not in {"ppo"}:
            continue
        accumulator = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
        accumulator.Reload()
        for tag in accumulator.Tags().get("scalars", []):
            if "loss" not in tag:
                continue
            for event in accumulator.Scalars(tag):
                rows.append(
                    {
                        "algorithm": algorithm,
                        "tag": tag,
                        "step": event.step,
                        "value": event.value,
                    }
                )
    return pd.DataFrame(rows)


def plot_loss_curve(project_dir: str | Path, config: dict) -> None:
    data = read_tensorboard_scalars(project_dir)
    plt.figure(figsize=(10, 6))
    if data.empty:
        plt.text(0.5, 0.5, "No TensorBoard loss metrics found", ha="center", va="center")
        plt.title("Loss Curve: No Loss Metrics Available")
        plt.xlabel("Training Step (timestep)")
        plt.ylabel("Loss (arbitrary units)")
    else:
        window = int(config["plots"]["loss_moving_average_window"])
        for (algorithm, tag), group in data.groupby(["algorithm", "tag"]):
            group = group.sort_values("step")
            y = moving_average(group["value"], window)
            plt.plot(group["step"], y, label=f"{algorithm.upper()} {tag}, MA={window}")
        plt.title("Loss Curve from TensorBoard Training Metrics")
        plt.xlabel("Training Step (timestep)")
        plt.ylabel("Loss (logged value)")
        plt.legend()
        plt.grid(alpha=0.3)
    save_figure(project_path(project_dir, "sunum", "grafikler", "03_loss_curve.png"))


def plot_sensitivity(project_dir: str | Path) -> None:
    data = pd.read_csv(project_path(project_dir, "sonuclar", "sensitivity_results.csv"))
    panels = [
        ("ppo", "gamma", "PPO gamma"),
        ("ppo", "clip_range", "PPO clip_range"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), squeeze=False)
    fig.suptitle("Hyperparameter Sensitivity (single seed, short training)")
    for axis, (algorithm, parameter, title) in zip(axes.ravel(), panels):
        group = data[(data["algorithm"] == algorithm) & (data["parameter"] == parameter)].sort_values("value")
        if group.empty:
            axis.text(0.5, 0.5, "No data", ha="center", va="center")
        else:
            axis.plot(group["value"], group["eval_mean_reward"], marker="o", label="mean eval reward")
            if "eval_std_reward" in group.columns:
                for _, row in group.iterrows():
                    axis.errorbar(row["value"], row["eval_mean_reward"], yerr=row["eval_std_reward"], fmt="none", alpha=0.4)
            axis.legend()
        axis.set_title(f"{title} (single seed)")
        axis.set_xlabel(f"{parameter} (value)")
        axis.set_ylabel("Mean Evaluation Reward (CarRacing reward units)")
        axis.grid(alpha=0.3)
    save_figure(project_path(project_dir, "sunum", "grafikler", "04_hyperparameter_sensitivity.png"))


def plot_baseline_comparison(project_dir: str | Path) -> None:
    eval_data = pd.read_csv(project_path(project_dir, "sonuclar", "evaluation_results.csv"))
    baseline_data = pd.read_csv(project_path(project_dir, "sonuclar", "baseline_random_results.csv"))
    data = pd.concat([eval_data, baseline_data], ignore_index=True)
    summary = data.groupby("algorithm")["episode_reward"].agg(["mean", "std"]).reset_index()
    order = ["random", "ppo"]
    summary["order"] = summary["algorithm"].map({name: index for index, name in enumerate(order)})
    summary = summary.sort_values("order")
    plt.figure(figsize=(8, 6))
    plt.bar(summary["algorithm"].str.upper(), summary["mean"], yerr=summary["std"].fillna(0.0), capsize=5)
    plt.title("Baseline Comparison: Random Policy vs PPO Agent")
    plt.xlabel("Algorithm (policy)")
    plt.ylabel("Mean Evaluation Reward (CarRacing reward units)")
    plt.legend(["mean +/- std across evaluation episodes, seeds=0-4"])
    plt.grid(axis="y", alpha=0.3)
    save_figure(project_path(project_dir, "sunum", "grafikler", "05_baseline_comparison.png"))


def write_comments(project_dir: str | Path) -> None:
    comments = """# Grafik Yorumlari

## 01_learning_curve.png
Gozlem: PPO egitimi episode return uzerinden izlenir ve hareketli ortalama kisa vadeli dalgalanmalari azaltir.
Karsilastirma: Seed ortalamasi ve standart sapma bandi PPO'nun ortalama performansini ve seed duyarliligini birlikte gosterir.
Aciklama: CarRacing-v3 goruntu tabanli ve surekli aksiyonlu oldugu icin kesif davranisi ile politika guncellemeleri episode getirilerinde yuksek varyans yaratabilir.
Sonuc: Nihai yorum tek bir seed yerine bes seed ortalamasi ve std bandi uzerinden yapilmalidir.

## 02_eval_curve.png
Gozlem: Deterministic evaluation egrisi egitim sirasindaki kesif davranisindan ayrilmis politika performansini gosterir.
Karsilastirma: PPO ayni track seed duzeniyle test edildigi icin egitim disi deterministic performans ayri olarak gorulur.
Aciklama: PPO on-policy oldugu icin evaluation sonucu, egitim sirasindaki kesif davranisindan ayrilmis politika kalitesini gosterir.
Sonuc: Rapor performans iddiasini egitim egrisine degil bu deterministic evaluation sonuclarina dayandirmalidir.

## 03_loss_curve.png
Gozlem: Loss grafigi TensorBoard'da bulunan PPO policy/value loss metriklerini egitim adimina gore gosterir.
Karsilastirma: Policy ve value loss farkli optimizasyon sinyalleri oldugu icin episode return ile birlikte yorumlanir.
Aciklama: Loss egrileri optimizasyon kararliligi hakkinda ipucu verir, fakat RL'de dusuk loss her zaman yuksek episode return anlamina gelmez.
Sonuc: Loss yorumu episode return ve evaluation grafigi ile birlikte okunmalidir.

## 04_hyperparameter_sensitivity.png
Gozlem: PPO icin gamma ve clip_range parametreleri tek seed uzerinde incelenmistir.
Karsilastirma: Her deneyde yalnizca bir parametre degistirilmis, diger kritik parametre ana config degerinde sabit tutulmustur.
Aciklama: Gamma uzun vadeli odul etkisini, clip_range ise PPO guncelleme buyuklugunu ve kararliligini etkiler.
Sonuc: Bu grafik nihai performans iddiasi degil, hiperparametrelerin egilimsel etkisini gosteren yardimci analiz olarak yorumlanmistir.

## 05_baseline_comparison.png
Gozlem: Random policy baseline egitilmis PPO ajaniyla ayni evaluation odul olceginde karsilastirilir.
Karsilastirma: Egitilmis ajanlar random baseline'i asiyorsa ogrenmenin yalnizca ortam sansindan gelmedigi desteklenir.
Aciklama: CarRacing-v3'te surekli kontrol ve gecikmeli odul yapisi rastgele aksiyonlarla tutarli pist takibini zorlastirir.
Sonuc: Baseline grafigi RL ajanlarinin pratik faydasini gosteren ana kontrol deneyidir.
"""
    output = project_path(project_dir, "sunum", "grafikler", "grafik_yorumlari.md")
    output.write_text(comments, encoding="utf-8")
    print(f"Saved comments: {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="kod/config.yaml")
    parser.add_argument("--project-dir", default=".")
    args = parser.parse_args()

    config = load_config(args.config)
    ensure_project_dirs(args.project_dir)
    summarize_evaluation(args.project_dir)
    plot_learning_curve(args.project_dir, config)
    plot_eval_curve(args.project_dir, config)
    plot_loss_curve(args.project_dir, config)
    plot_sensitivity(args.project_dir)
    plot_baseline_comparison(args.project_dir)
    write_comments(args.project_dir)


if __name__ == "__main__":
    main()
