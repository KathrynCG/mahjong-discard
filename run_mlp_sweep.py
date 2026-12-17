#!/usr/bin/env python3
"""Run a small MLP hyperparameter sweep, 3 seeds per config."""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

CONFIGS = [
    {"name": "h256_lr1e-3", "hidden": "256,128", "dropout": "0.1", "lr": "1e-3"},
    {"name": "h512_lr1e-3", "hidden": "512,256,128", "dropout": "0.1", "lr": "1e-3"},
    {"name": "h512_do02_lr5e-4", "hidden": "512,256,128", "dropout": "0.2", "lr": "5e-4"},
    {"name": "h1024_lr1e-3", "hidden": "1024,512,256", "dropout": "0.1", "lr": "1e-3"},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--max-train-games", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    summaries = []
    for cfg in CONFIGS:
        tag = "mlp_" + cfg["name"]
        cmd = [
            sys.executable, os.path.join(HERE, "train_mlp.py"),
            "--data-dir", args.data_dir, "--out-dir", args.out_dir,
            "--seeds", args.seeds, "--device", args.device, "--epochs", str(args.epochs),
            "--max-train-games", str(args.max_train_games),
            "--hidden", cfg["hidden"], "--dropout", cfg["dropout"], "--lr", cfg["lr"],
            "--tag", tag,
        ]
        print("RUN", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        with open(os.path.join(args.out_dir, f"{tag}.json"), encoding="utf-8") as f:
            s = json.load(f)
        summaries.append({k: s[k] for k in ("tag", "config", "top1_mean", "top1_std", "top3_mean", "top3_std")})
    out = os.path.join(args.out_dir, "mlp_sweep_summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
