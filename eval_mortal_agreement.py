#!/usr/bin/env python3
"""用 Mortal 权重回放 mjai 牌谱，收集测试集上固定玩家的打牌预测。"""
import argparse
import json
import os
import sys
import time

import torch

from config import config
from engine import MortalEngine
from model import Brain, DQN
from libriichi.mjai import Bot

PLAYER = "吃貨小北北"
TILES = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + ["E", "S", "W", "N", "P", "F", "C"]
TILE_INDEX = {t: i for i, t in enumerate(TILES)}


def tid(p):
    if not p or p == "?":
        return -1
    base = p[:-1] if p.endswith("r") else p
    return TILE_INDEX.get(base, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/home/kathryn/cakegao/mahjong-data")
    ap.add_argument("--mjai-dir", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start-offset", type=int, default=0)
    ap.add_argument("--n-games", type=int, default=20)
    args = ap.parse_args()
    mjai_dir = args.mjai_dir or os.path.join(args.data_dir, "mjai")

    meta_path = os.path.join(args.data_dir, "features_meta.json")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    split = meta["split_game_idx"]
    game_indices = list(range(split + args.start_offset, min(meta["n_games"], split + args.start_offset + args.n_games)))

    device = torch.device("cpu")
    state = torch.load(config["control"]["state_file"], weights_only=True, map_location=device)
    cfg = state["config"]
    version = cfg["control"].get("version", 1)
    num_blocks = cfg["resnet"]["num_blocks"]
    conv_channels = cfg["resnet"]["conv_channels"]
    mortal = Brain(version=version, num_blocks=num_blocks, conv_channels=conv_channels).eval()
    dqn = DQN(version=version).eval()
    mortal.load_state_dict(state["mortal"])
    dqn.load_state_dict(state["current_dqn"])
    engine = MortalEngine(
        mortal,
        dqn,
        version=version,
        is_oracle=False,
        device=device,
        enable_amp=False,
        enable_quick_eval=True,
        enable_rule_based_agari_guard=True,
        name="mortal",
    )

    all_records = []
    game_stats = []
    t0 = time.time()
    for n, gi in enumerate(game_indices):
        gid = meta["game_ids"][gi]
        path = os.path.join(mjai_dir, f"{gid}.json")
        events = []
        seat = None
        with open(path, encoding="utf-8") as f:
            for line in f:
                ev = json.loads(line)
                events.append(ev)
                if ev.get("type") == "start_game" and seat is None:
                    names = ev["names"]
                    seat = names.index(PLAYER) if PLAYER in names else None
        if seat is None:
            continue
        bot = Bot(engine, seat)
        pending = None
        recs = []
        decision_idx = 0
        for ev in events:
            reaction = bot.react(json.dumps(ev, ensure_ascii=False))
            if reaction:
                r = json.loads(reaction)
                if r.get("type") == "dahai":
                    pending = tid(r.get("pai"))
            if ev.get("type") == "dahai" and ev.get("actor") == seat:
                actual = tid(ev.get("pai"))
                recs.append({"game_idx": gi, "decision_idx": decision_idx, "actual": actual, "mortal": pending})
                decision_idx += 1
                pending = None
        for r in recs:
            all_records.append(r)
        valid = [r for r in recs if r["mortal"] is not None]
        agree = sum(r["actual"] == r["mortal"] for r in valid) / len(valid) if valid else 0
        game_stats.append({"game_idx": gi, "game_id": gid, "n": len(recs), "agree": round(agree, 4)})
        if (n + 1) % 5 == 0 or n + 1 == len(game_indices):
            print(f"{n + 1}/{len(game_indices)} games, {len(all_records)} decisions, {time.time() - t0:.1f}s", flush=True)

    valid_records = [r for r in all_records if r["mortal"] is not None]
    total = len(valid_records)
    agree = sum(r["actual"] == r["mortal"] for r in valid_records) / total if total else 0
    out = {
        "model": "Mortal v4 (Yuchen1457/mortal-582500)",
        "n_games": len(game_stats),
        "n_decisions": total,
        "n_total_actual": len(all_records),
        "n_missing": len(all_records) - total,
        "top1_agreement": agree,
        "game_stats": game_stats,
        "records": all_records,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"saved {args.out}: {total} decisions, agreement={agree:.4f}", flush=True)


if __name__ == "__main__":
    main()
