#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CONFIG="${CONFIG:-$PROJECT_DIR/kod/config.yaml}"
python "$PROJECT_DIR/kod/baseline_random.py" --config "$CONFIG" --project-dir "$PROJECT_DIR"
python "$PROJECT_DIR/kod/run_sensitivity.py" --config "$CONFIG" --project-dir "$PROJECT_DIR"
python "$PROJECT_DIR/kod/train.py" --algo ppo --config "$CONFIG" --project-dir "$PROJECT_DIR"
python "$PROJECT_DIR/kod/evaluate_checkpoints.py" --config "$CONFIG" --project-dir "$PROJECT_DIR" --top-k 3 --eval-episodes 20
python "$PROJECT_DIR/kod/evaluate.py" --config "$CONFIG" --project-dir "$PROJECT_DIR"
python "$PROJECT_DIR/kod/create_plots.py" --config "$CONFIG" --project-dir "$PROJECT_DIR"
