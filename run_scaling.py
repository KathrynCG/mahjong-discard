#!/usr/bin/env python3
"""E4: data-size scaling curve with LightGBM (prefix of training games)."""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "..", "results", "scaling"))
    ap.add_argument("--game-counts", default="100,200,400,800,1356")
    ap.add_argument("--force", action="store_true", help="重跑已有结果")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    counts = [int(x) for x in args.game_counts.split(",") if x.strip()]
    summaries = []
    for n in counts:
        tag = f"scaling_{n}g"
        res_path = os.path.join(args.out_dir, f"baseline_results_{tag}.json")
        cmd = [
            sys.executable, os.path.join(HERE, "train_baselines.py"),
            "--data-dir", args.data_dir, "--out-dir", args.out_dir,
            "--models", "lightgbm", "--max-train-games", str(n),
            "--tag", tag,
        ]
        if args.force or not os.path.exists(res_path):
            print("RUN", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)
        else:
            print("SKIP existing", res_path, flush=True)
        with open(res_path, encoding="utf-8") as f:
            r = json.load(f)
        res = r["models"]["lightgbm"]
        summaries.append({
            "train_games": n,
            "n_train": r["n_train"],
            "top1": res["top1"],
            "top3": res["top3"],
            "seconds": res["seconds"],
        })
    out = os.path.join(args.out_dir, "scaling_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    lines = [
        "# E4 数据量曲线（LightGBM，测试集固定为后 340 局）",
        "",
        "| 训练局数 | 训练样本数 | Top-1 | Top-3 |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        lines.append(f"| {s['train_games']} | {s['n_train']} | {s['top1']:.4f} | {s['top3']:.4f} |")
    md = os.path.join(args.out_dir, "scaling_results.md")
    with open(md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    print("saved", out, md)


if __name__ == "__main__":
    main()
