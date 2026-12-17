#!/usr/bin/env python3
"""E3: leave-one-feature-group-out ablation with LightGBM."""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GROUPS = ["hand", "river", "meld", "state", "dora", "points"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "..", "results", "ablation"))
    ap.add_argument("--drop-groups", default="river,points,meld,state,dora")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="重跑已有结果")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    drop_groups = [g.strip() for g in args.drop_groups.split(",") if g.strip()]
    variants = [("full", GROUPS)] + [
        (f"no_{g}", [x for x in GROUPS if x != g]) for g in drop_groups
    ]
    summaries = []
    for name, groups in variants:
        tag = f"ablation_{name}"
        res_path = os.path.join(args.out_dir, f"baseline_results_{tag}.json")
        cmd = [
            sys.executable, os.path.join(HERE, "train_baselines.py"),
            "--data-dir", args.data_dir, "--out-dir", args.out_dir,
            "--models", "lightgbm", "--feature-groups", ",".join(groups),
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
            "name": name,
            "dropped": [] if name == "full" else [name.removeprefix("no_")],
            "n_features": r["n_features"],
            "top1": res["top1"],
            "top3": res["top3"],
            "seconds": res["seconds"],
        })
    out = os.path.join(args.out_dir, "ablation_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    lines = [
        "# E3 特征组消融（LightGBM）",
        "",
        "| 变体 | 去掉 | 特征数 | Top-1 | Top-3 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for s in summaries:
        lines.append(
            f"| {s['name']} | {', '.join(s['dropped']) or '—'} | {s['n_features']} | "
            f"{s['top1']:.4f} | {s['top3']:.4f} |"
        )
    md = os.path.join(args.out_dir, "ablation_results.md")
    with open(md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    print("saved", out, md)


if __name__ == "__main__":
    main()
