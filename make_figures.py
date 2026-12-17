#!/usr/bin/env python3
"""Generate report figures from the saved E3/E4/analysis JSON and prediction arrays."""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "..", "results", "figures"))
    args = ap.parse_args()
    rd = args.results_dir
    os.makedirs(args.out_dir, exist_ok=True)

    # E4 scaling
    scaling_path = os.path.join(rd, "scaling", "scaling_results.json")
    if os.path.exists(scaling_path):
        s = json.load(open(scaling_path, encoding="utf-8"))
        x = [r["train_games"] for r in s]
        top1 = [r["top1"] * 100 for r in s]
        top3 = [r["top3"] * 100 for r in s]
        plt.figure(figsize=(6, 4))
        plt.plot(x, top1, marker="o", label="Top-1")
        plt.plot(x, top3, marker="s", label="Top-3")
        for xi, yi in zip(x, top1):
            plt.annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=8)
        plt.xlabel("Training games")
        plt.ylabel("Accuracy (%)")
        plt.title("Data scaling (LightGBM, fixed test set)")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "e4_scaling.png"), dpi=160)
        plt.close()

    # E3 ablation
    abl_path = os.path.join(rd, "ablation", "ablation_results.json")
    if os.path.exists(abl_path):
        a = json.load(open(abl_path, encoding="utf-8"))
        names = [r["name"] for r in a]
        vals = [r["top1"] * 100 for r in a]
        full = vals[0] if vals else 0
        colors = ["#4c72b0" if v >= full - 0.05 else "#c44e52" for v in vals]
        plt.figure(figsize=(8, 4))
        bars = plt.bar(names, vals, color=colors)
        for bar, v in zip(bars, vals):
            plt.text(bar.get_x() + bar.get_width() / 2, v + 0.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        plt.ylim(max(0, min(vals) - 5), max(vals) + 3)
        plt.ylabel("Top-1 (%)")
        plt.title("E3 feature-group ablation (LightGBM)")
        plt.xticks(rotation=20)
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "e3_ablation.png"), dpi=160)
        plt.close()

    analysis_path = os.path.join(rd, "analysis", "analysis_results.json")
    if os.path.exists(analysis_path):
        an = json.load(open(analysis_path, encoding="utf-8"))
        # calibration
        cal = [c for c in an["calibration"] if c["n"] > 0]
        if cal:
            xs = [c["mean_conf"] * 100 for c in cal]
            ys = [c["accuracy"] * 100 for c in cal]
            plt.figure(figsize=(5, 5))
            plt.plot([0, 100], [0, 100], "--", color="gray", label="perfect")
            plt.plot(xs, ys, marker="o", label="LightGBM")
            for c in cal:
                if c["n"] > 0:
                    plt.annotate(str(c["n"]), (c["mean_conf"] * 100, c["accuracy"] * 100),
                                 textcoords="offset points", xytext=(3, 3), fontsize=7)
            plt.xlabel("Mean confidence (%)")
            plt.ylabel("Accuracy (%)")
            plt.title("Calibration (test set)")
            plt.grid(alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(args.out_dir, "calibration.png"), dpi=160)
            plt.close()

        # group accuracy
        g = an["groups"]
        labels, vals, ns = [], [], []
        for key, items in g.items():
            for it in items:
                labels.append(f"{key}:{it['name']}")
                vals.append(it["top1"] * 100)
                ns.append(it["n"])
        plt.figure(figsize=(9, 4))
        bars = plt.bar(labels, vals, color="#55a868")
        for bar, v, n in zip(bars, vals, ns):
            plt.text(bar.get_x() + bar.get_width() / 2, v + 0.3, f"{v:.1f}\n(n={n})", ha="center", va="bottom", fontsize=7)
        plt.ylim(max(0, min(vals) - 8), max(vals) + 8)
        plt.ylabel("Top-1 (%)")
        plt.title("Grouped Top-1 accuracy")
        plt.xticks(rotation=30, ha="right")
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "group_accuracy.png"), dpi=160)
        plt.close()

    pred_path = os.path.join(rd, "analysis", "test_predictions.npz")
    if os.path.exists(pred_path):
        d = np.load(pred_path)
        cm = d["confusion"].astype(float)
        row = cm.sum(1, keepdims=True)
        cmn = np.divide(cm, row, out=np.zeros_like(cm), where=row > 0)
        tiles = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + ["E", "S", "W", "N", "P", "F", "C"]
        plt.figure(figsize=(8, 7))
        plt.imshow(cmn, aspect="auto", interpolation="nearest")
        plt.colorbar(label="P(pred | true)")
        plt.xticks(range(34), tiles, rotation=90, fontsize=6)
        plt.yticks(range(34), tiles, fontsize=6)
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.title("Confusion matrix (normalized by true tile)")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "confusion_matrix.png"), dpi=160)
        plt.close()

    print("figures saved to", args.out_dir)


if __name__ == "__main__":
    main()
