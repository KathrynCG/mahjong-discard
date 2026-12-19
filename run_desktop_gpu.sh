#!/bin/bash
# 桌面机 GPU 一键跑（不含 Mortal，Mortal 见 mortal_eval/MORTAL_SETUP.md）
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results/logs results/ablation results/scaling results/reading results/analysis results/figures

python scripts/run_mlp_sweep.py --device cuda --seeds 1,2,3 2>&1 | tee results/logs/mlp_sweep.log
python scripts/train_transformer.py --device cuda --seeds 1,2,3 --tag transformer_full 2>&1 | tee results/logs/transformer_full.log
python scripts/run_reading_experiment.py --device cuda --max-train-games 1000 --seeds 1,2,3 2>&1 | tee results/logs/reading.log
python scripts/run_ablation.py 2>&1 | tee results/logs/ablation.log
python scripts/run_scaling.py 2>&1 | tee results/logs/scaling.log
python scripts/analyze_lightgbm.py 2>&1 | tee results/logs/analysis.log
python scripts/make_figures.py --results-dir results --out-dir results/figures 2>&1 | tee results/logs/figures.log
python collect_results.py
