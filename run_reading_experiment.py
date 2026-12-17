#!/usr/bin/env python3
"""Reading-report small-data behavior-cloning experiment (MLP vs Transformer)."""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "..", "results", "reading"))
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-train-games", type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    common = [
        "--data-dir", args.data_dir, "--out-dir", args.out_dir,
        "--seeds", args.seeds, "--device", args.device,
        "--max-train-games", str(args.max_train_games),
    ]
    cmds = [
        [sys.executable, os.path.join(HERE, "train_mlp.py"), *common, "--tag", f"reading_mlp_{args.max_train_games}g"],
        [sys.executable, os.path.join(HERE, "train_transformer.py"), *common, "--tag", f"reading_transformer_{args.max_train_games}g"],
    ]
    for cmd in cmds:
        print("RUN", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    print("done")


if __name__ == "__main__":
    main()
