#!/usr/bin/env python3
"""Train LightGBM on the time split and save grouped accuracy / calibration / confusion analysis."""
import argparse
import json
import os
import time

import numpy as np
import lightgbm as lgb


def acc(y, pred):
    return float((y == pred).mean()) if len(y) else 0.0


def top3_acc(y, proba):
    idx = np.argpartition(-proba, 2, axis=1)[:, :3]
    return float(np.any(idx == y[:, None], axis=1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(os.path.dirname(__file__), "..", "data"))
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "..", "results", "analysis"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    d = np.load(os.path.join(args.data_dir, "features.npz"))
    X, y, gi = d["X"], d["y"], d["game_idx"]
    with open(os.path.join(args.data_dir, "features_meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    split = meta["split_game_idx"]
    gs = meta["group_slices"]
    tr = gi < split
    te = ~tr
    Xtr, ytr = X[tr], y[tr].astype(np.int64)
    Xte, yte = X[te], y[te].astype(np.int64)

    t0 = time.time()
    clf = lgb.LGBMClassifier(
        objective="multiclass", num_class=34, n_estimators=300, learning_rate=0.05,
        num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        n_jobs=-1, random_state=42, verbose=-1,
    )
    clf.fit(Xtr, ytr)
    proba = clf.predict_proba(Xte)
    pred = proba.argmax(1)
    conf = proba.max(1)
    correct = pred == yte
    top3 = np.argpartition(-proba, 2, axis=1)[:, :3]
    top3_correct = np.any(top3 == yte[:, None], axis=1)
    print("trained", round(time.time() - t0, 1), "s; top1", acc(yte, pred), "top3", top3_correct.mean(), flush=True)

    # 分组分析（从原特征读取）
    st = gs["state"][0]
    junme = Xte[:, st + 0]
    oya = Xte[:, st + 4]
    self_riichi = Xte[:, st + 5]
    opp_riichi = Xte[:, st + 6]
    meld_count = Xte[:, gs["meld"][0] + 34]

    groups = {}
    junme_groups = [
        ("0-5", junme <= 5),
        ("6-10", (junme > 5) & (junme <= 10)),
        ("11-15", (junme > 10) & (junme <= 15)),
        ("16+", junme > 15),
    ]
    groups["junme"] = [
        {"name": n, "n": int(m.sum()), "top1": acc(yte[m], pred[m]), "top3": float(top3_correct[m].mean()) if m.any() else 0.0}
        for n, m in junme_groups
    ]
    riichi_groups = [
        ("no_riichi", (self_riichi == 0) & (opp_riichi == 0)),
        ("opp_riichi", (self_riichi == 0) & (opp_riichi > 0)),
        ("self_riichi", self_riichi > 0),
    ]
    groups["riichi"] = [
        {"name": n, "n": int(m.sum()), "top1": acc(yte[m], pred[m]), "top3": float(top3_correct[m].mean()) if m.any() else 0.0}
        for n, m in riichi_groups
    ]
    groups["seat"] = [
        {"name": n, "n": int(m.sum()), "top1": acc(yte[m], pred[m]), "top3": float(top3_correct[m].mean()) if m.any() else 0.0}
        for n, m in [("dealer", oya > 0.5), ("non_dealer", oya <= 0.5)]
    ]
    groups["meld"] = [
        {"name": n, "n": int(m.sum()), "top1": acc(yte[m], pred[m]), "top3": float(top3_correct[m].mean()) if m.any() else 0.0}
        for n, m in [("closed", meld_count == 0), ("open", meld_count > 0)]
    ]

    # 校准：置信度分桶
    edges = np.linspace(0, 1, 11)
    calib = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        m = (conf >= lo) & (conf < hi if i < len(edges) - 2 else conf <= hi)
        calib.append({
            "lo": float(lo), "hi": float(hi), "n": int(m.sum()),
            "mean_conf": float(conf[m].mean()) if m.any() else 0.0,
            "accuracy": float(correct[m].mean()) if m.any() else 0.0,
        })

    # 混淆矩阵与最常见混淆对
    cm = np.zeros((34, 34), dtype=np.int64)
    for t, p in zip(yte, pred):
        cm[t, p] += 1
    pairs = []
    for t in range(34):
        for p in range(34):
            if t != p and cm[t, p] > 0:
                pairs.append({
                    "true": meta["tiles"][t], "pred": meta["tiles"][p],
                    "count": int(cm[t, p]), "rate": float(cm[t, p] / cm[t].sum()),
                })
    pairs.sort(key=lambda x: -x["count"])

    result = {
        "n_train": int(len(ytr)), "n_test": int(len(yte)),
        "top1": acc(yte, pred), "top3": float(top3_correct.mean()),
        "groups": groups,
        "calibration": calib,
        "top_confusions": pairs[:20],
        "n_errors": int((~correct).sum()),
    }
    with open(os.path.join(args.out_dir, "analysis_results.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    np.savez_compressed(
        os.path.join(args.out_dir, "test_predictions.npz"),
        y_true=yte.astype(np.int8), pred=pred.astype(np.int8),
        confidence=conf.astype(np.float32), correct=correct,
        top3_correct=top3_correct,
        junme=junme.astype(np.float32), oya=oya.astype(np.float32),
        self_riichi=self_riichi.astype(np.float32), opp_riichi=opp_riichi.astype(np.float32),
        meld_count=meld_count.astype(np.float32),
        confusion=cm,
    )
    # 简单 markdown 摘要
    lines = [
        "# LightGBM 测试集分析（时间切分后 340 局）",
        "",
        f"- Top-1: {result['top1']:.4f}；Top-3: {result['top3']:.4f}；错误数: {result['n_errors']}",
        "",
        "## 分组准确率",
        "",
        "| 分组类型 | 组 | 样本数 | Top-1 | Top-3 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for gname, items in groups.items():
        for it in items:
            lines.append(f"| {gname} | {it['name']} | {it['n']} | {it['top1']:.4f} | {it['top3']:.4f} |")
    lines += ["", "## 校准", "", "| 置信度桶 | 样本数 | 平均置信度 | 实际命中率 |", "| --- | ---: | ---: | ---: |"]
    for c in calib:
        lines.append(f"| {c['lo']:.1f}-{c['hi']:.1f} | {c['n']} | {c['mean_conf']:.4f} | {c['accuracy']:.4f} |")
    lines += ["", "## 最常见混淆对（真实 → 预测）", "", "| 真实 | 预测 | 次数 | 占该真实牌比例 |", "| --- | --- | ---: | ---: |"]
    for p in pairs[:15]:
        lines.append(f"| {p['true']} | {p['pred']} | {p['count']} | {p['rate']:.4f} |")
    with open(os.path.join(args.out_dir, "analysis_results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("saved", args.out_dir)


if __name__ == "__main__":
    main()
