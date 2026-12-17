#!/usr/bin/env python3
"""MLP baseline on the 188-d mahjong discard features (supports multi-seed)."""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def topk_acc(logits, y, k):
    if k == 1:
        return float((logits.argmax(1) == y).float().mean())
    idx = logits.topk(k, dim=1).indices
    return float((idx == y[:, None]).any(1).float().mean())


class MLP(nn.Module):
    def __init__(self, in_dim, hidden, dropout):
        super().__init__()
        layers = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 34))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def run_seed(Xtr, ytr, Xte, yte, args, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))

    # 用训练集统计量做标准化
    mean = Xtr.mean(axis=0, keepdims=True)
    std = Xtr.std(axis=0, keepdims=True) + 1e-6
    Xtr_n = ((Xtr - mean) / std).astype(np.float32)
    Xte_n = ((Xte - mean) / std).astype(np.float32)

    train_ds = TensorDataset(torch.from_numpy(Xtr_n), torch.from_numpy(ytr.astype(np.int64)))
    g = torch.Generator()
    g.manual_seed(seed)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=g, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    model = MLP(Xtr.shape[1], [int(h) for h in args.hidden.split(",")], args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    t0 = time.time()
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n = 0
        for xb, yb in train_dl:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.detach()) * len(yb)
            n += len(yb)
        rec = {"epoch": ep, "train_loss": total_loss / max(n, 1)}
        history.append(rec)
        print(f"  seed {seed} epoch {ep}/{args.epochs} loss={rec['train_loss']:.4f}", flush=True)

    model.eval()
    outs = []
    with torch.inference_mode():
        for i in range(0, len(Xte_n), 4096):
            xb = torch.from_numpy(Xte_n[i:i + 4096]).to(device)
            outs.append(model(xb).cpu())
    logits = torch.cat(outs)
    yte_t = torch.from_numpy(yte.astype(np.int64))
    res = {
        "seed": seed,
        "top1": topk_acc(logits, yte_t, 1),
        "top3": topk_acc(logits, yte_t, 3),
        "seconds": round(time.time() - t0, 2),
        "history": history,
    }
    print("  result", {k: res[k] for k in ("seed", "top1", "top3", "seconds")}, flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(os.path.dirname(__file__), "..", "data"))
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--hidden", default="512,256,128")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-train-games", type=int, default=0, help="只使用前 N 局训练，0=全部")
    ap.add_argument("--tag", default="mlp")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    d = np.load(os.path.join(args.data_dir, "features.npz"))
    X, y, gi = d["X"], d["y"], d["game_idx"]
    with open(os.path.join(args.data_dir, "features_meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    split = meta["split_game_idx"]
    tr_mask = gi < split
    if args.max_train_games > 0:
        tr_mask &= gi < args.max_train_games
    te_mask = gi >= split
    Xtr, ytr = X[tr_mask], y[tr_mask].astype(np.int64)
    Xte, yte = X[te_mask], y[te_mask].astype(np.int64)
    print(f"train={len(ytr)} test={len(yte)} features={X.shape[1]} device={args.device}", flush=True)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    runs = []
    for seed in seeds:
        runs.append(run_seed(Xtr, ytr, Xte, yte, args, seed))
    top1 = np.array([r["top1"] for r in runs])
    top3 = np.array([r["top3"] for r in runs])
    summary = {
        "tag": args.tag,
        "config": {
            "hidden": args.hidden, "dropout": args.dropout, "lr": args.lr,
            "weight_decay": args.weight_decay, "label_smoothing": args.label_smoothing,
            "epochs": args.epochs, "batch_size": args.batch_size,
            "max_train_games": args.max_train_games,
        },
        "n_train": int(len(ytr)), "n_test": int(len(yte)),
        "seeds": seeds,
        "top1_mean": float(top1.mean()), "top1_std": float(top1.std()),
        "top3_mean": float(top3.mean()), "top3_std": float(top3.std()),
        "runs": runs,
    }
    out = os.path.join(args.out_dir, f"{args.tag}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"saved {out}: top1={summary['top1_mean']:.4f}±{summary['top1_std']:.4f}, top3={summary['top3_mean']:.4f}±{summary['top3_std']:.4f}")


if __name__ == "__main__":
    main()
