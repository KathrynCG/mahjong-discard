#!/usr/bin/env python3
"""Small Transformer over 34 tile tokens for mahjong discard prediction."""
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


class TileTransformer(nn.Module):
    def __init__(self, token_dim, global_dim, d_model, nhead, n_layers, dim_ff, dropout):
        super().__init__()
        self.tok = nn.Linear(token_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, 34, d_model) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.glob = nn.Linear(global_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 34)

    def forward(self, tokens, glob):
        x = self.tok(tokens) + self.pos
        cls = self.cls.expand(x.size(0), -1, -1) + self.glob(glob).unsqueeze(1)
        x = torch.cat([cls, x], dim=1)
        x = self.encoder(x)
        return self.head(self.norm(x[:, 0]))


def split_features(X, meta):
    gs = meta["group_slices"]

    def sl(g):
        a, b = gs[g]
        return X[:, a:b]

    hand = sl("hand")
    river = sl("river")
    own, other = river[:, :34], river[:, 34:]
    meld = sl("meld")
    meld_tiles, meld_extra = meld[:, :34], meld[:, 34:]
    state = sl("state")
    dora = sl("dora")
    dora_count, dora_ind = dora[:, :1], dora[:, 1:]
    points = sl("points")
    tokens = np.stack([hand, own, other, meld_tiles, dora_ind], axis=-1).astype(np.float32)
    glob = np.concatenate([state, meld_extra, dora_count, points], axis=1).astype(np.float32)
    return tokens, glob


def run_seed(tokens_tr, glob_tr, ytr, tokens_te, glob_te, yte, args, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))

    mean_t = tokens_tr.mean(axis=(0, 1), keepdims=True)
    std_t = tokens_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    mean_g = glob_tr.mean(axis=0, keepdims=True)
    std_g = glob_tr.std(axis=0, keepdims=True) + 1e-6
    tokens_tr = (tokens_tr - mean_t) / std_t
    tokens_te = (tokens_te - mean_t) / std_t
    glob_tr = (glob_tr - mean_g) / std_g
    glob_te = (glob_te - mean_g) / std_g

    train_ds = TensorDataset(
        torch.from_numpy(tokens_tr), torch.from_numpy(glob_tr), torch.from_numpy(ytr.astype(np.int64))
    )
    g = torch.Generator()
    g.manual_seed(seed)
    pin = device.type == "cuda"
    train_dl = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, generator=g,
        num_workers=args.num_workers, pin_memory=pin,
    )

    model = TileTransformer(
        token_dim=tokens_tr.shape[-1],
        global_dim=glob_tr.shape[1],
        d_model=args.d_model,
        nhead=args.nhead,
        n_layers=args.n_layers,
        dim_ff=args.dim_ff,
        dropout=args.dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    t0 = time.time()
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n = 0
        for tb, gb, yb in train_dl:
            tb, gb, yb = tb.to(device, non_blocking=True), gb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(tb, gb)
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
        for i in range(0, len(tokens_te), 2048):
            tb = torch.from_numpy(tokens_te[i:i + 2048]).to(device)
            gb = torch.from_numpy(glob_te[i:i + 2048]).to(device)
            outs.append(model(tb, gb).cpu())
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
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--nhead", type=int, default=4)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--dim-ff", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-train-games", type=int, default=0, help="只使用前 N 局训练，0=全部")
    ap.add_argument("--tag", default="transformer")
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
    tokens, glob = split_features(X, meta)
    tokens_tr, glob_tr, ytr = tokens[tr_mask], glob[tr_mask], y[tr_mask].astype(np.int64)
    tokens_te, glob_te, yte = tokens[te_mask], glob[te_mask], y[te_mask].astype(np.int64)
    print(
        f"train={len(ytr)} test={len(yte)} tokens={tokens.shape[1:]} glob={glob.shape[1]} device={args.device}",
        flush=True,
    )

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    runs = []
    for seed in seeds:
        runs.append(run_seed(tokens_tr, glob_tr, ytr, tokens_te, glob_te, yte, args, seed))
    top1 = np.array([r["top1"] for r in runs])
    top3 = np.array([r["top3"] for r in runs])
    summary = {
        "tag": args.tag,
        "config": {
            "d_model": args.d_model, "nhead": args.nhead, "n_layers": args.n_layers,
            "dim_ff": args.dim_ff, "dropout": args.dropout, "lr": args.lr,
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
