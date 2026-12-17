#!/usr/bin/env python3
"""在 features.npz 上按时间切分训练基线模型（多数类 / 逻辑回归）。"""
import argparse
import json
import os
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def topk_acc(y_true, scores, k):
    if k == 1:
        return float(np.mean(np.argmax(scores, axis=1) == y_true))
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    return float(np.mean(np.any(idx == y_true[:, None], axis=1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--models", default="majority,logreg")
    ap.add_argument("--feature-groups", default="", help="逗号分隔的特征组，默认全部")
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--max-train-games", type=int, default=0, help="只使用前 N 局训练，0=全部")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    data_dir = args.data_dir
    out_dir = args.out_dir or data_dir
    os.makedirs(out_dir, exist_ok=True)
    d = np.load(os.path.join(data_dir, "features.npz"))
    X, y, game_idx = d["X"], d["y"], d["game_idx"]
    with open(os.path.join(data_dir, "features_meta.json"), encoding="utf-8") as f:
        meta = json.load(f)

    groups = [g.strip() for g in args.feature_groups.split(",") if g.strip()]
    if groups:
        cols = []
        for g in groups:
            a, b = meta["group_slices"][g]
            cols.extend(range(a, b))
        X = X[:, cols]

    split_game = meta["split_game_idx"]
    train_mask = game_idx < split_game
    test_mask = ~train_mask
    if args.max_train_games > 0:
        train_mask &= game_idx < args.max_train_games
    if args.train_limit:
        idx = np.where(train_mask)[0][: args.train_limit]
    else:
        idx = np.where(train_mask)[0]
    Xtr, ytr = X[idx], y[idx].astype(np.int64)
    Xte, yte = X[test_mask], y[test_mask].astype(np.int64)

    results = {
        "tag": args.tag,
        "feature_groups": groups or "all",
        "n_features": int(X.shape[1]),
        "n_train": int(len(ytr)),
        "n_test": int(len(yte)),
        "split_game_idx": split_game,
        "n_train_games": meta["train_games"],
        "n_test_games": meta["test_games"],
        "train_date_range": meta["train_date_range"],
        "test_date_range": meta["test_date_range"],
        "models": {},
    }
    counts = np.bincount(ytr, minlength=34)
    results["train_label_top5"] = [
        {"tile": meta["tiles"][int(i)], "count": int(counts[i])}
        for i in np.argsort(-counts)[:5]
    ]

    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in model_names:
        t0 = time.time()
        if m == "majority":
            order = np.argsort(-counts)
            scores = np.zeros((len(yte), 34), dtype=np.float32)
            scores[:, order] = np.arange(34, 0, -1, dtype=np.float32)
            pred = np.full(len(yte), order[0], dtype=np.int64)
            res = {
                "top1": float(np.mean(pred == yte)),
                "top3": float(np.mean(np.isin(yte, order[:3]))),
                "majority_tile": meta["tiles"][int(order[0])],
            }
        elif m == "logreg":
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=0.5,
                    max_iter=150,
                    solver="lbfgs",
                    tol=1e-3,
                    verbose=0,
                ),
            )
            clf.fit(Xtr, ytr)
            scores = clf.predict_proba(Xte)
            res = {
                "top1": topk_acc(yte, scores, 1),
                "top3": topk_acc(yte, scores, 3),
            }
            # 模型参数规模，便于写报告
            lr = clf.named_steps["logisticregression"]
            res["n_iter"] = int(np.max(lr.n_iter_))
        elif m in ("lightgbm", "lgbm"):
            import lightgbm as lgb

            clf = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=34,
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=63,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                n_jobs=-1,
                random_state=42,
                verbose=-1,
            )
            clf.fit(Xtr, ytr)
            pred = clf.predict(Xte)
            proba = clf.predict_proba(Xte)
            res = {
                "top1": float(np.mean(pred == yte)),
                "top3": topk_acc(yte, proba, 3),
            }
        elif m == "hgb":
            from sklearn.ensemble import HistGradientBoostingClassifier

            clf = HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.08, max_leaf_nodes=63, random_state=42
            )
            clf.fit(Xtr, ytr)
            proba = clf.predict_proba(Xte)
            res = {
                "top1": topk_acc(yte, proba, 1),
                "top3": topk_acc(yte, proba, 3),
            }
        else:
            raise ValueError(f"unknown model: {m}")
        res["seconds"] = round(time.time() - t0, 2)
        results["models"][m] = res
        print(m, res, flush=True)

    suffix = f"_{args.tag}" if args.tag else ""
    out_path = os.path.join(out_dir, f"baseline_results{suffix}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("saved", out_path)


if __name__ == "__main__":
    main()
