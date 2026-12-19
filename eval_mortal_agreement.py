#!/usr/bin/env python3
"""Replay mjai games with Mortal and collect its discard decisions.

Run inside a Python environment with torch + toml, and after building libriichi.
Use --device cuda on the desktop GPU, or --device cpu on the laptop.
"""
import argparse
import gzip
import json
import os
import sys
import time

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
    ap.add_argument("--meta", default=os.path.join(os.path.dirname(__file__), "..", "data", "features_meta.json"))
    ap.add_argument("--mjai-dir", required=True, help="目录，含 <game_id>.json")
    ap.add_argument("--mortal-dir", default=os.path.expanduser("~/Mortal/mortal"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--start-offset", type=int, default=0)
    ap.add_argument("--n-games", type=int, default=0, help="0=全部测试局")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args()

    mortal_dir = os.path.abspath(args.mortal_dir)
    sys.path.insert(0, mortal_dir)
    os.environ.setdefault("MORTAL_CFG", os.path.join(mortal_dir, "config.toml"))

    import torch
    from config import config
    from engine import MortalEngine
    from model import Brain, DQN
    from libriichi.mjai import Bot

    with open(args.meta, encoding="utf-8") as f:
        meta = json.load(f)
    split = meta["split_game_idx"]
    total_test = meta["n_games"] - split
    n_games = args.n_games if args.n_games > 0 else total_test
    start = split + args.start_offset
    end = min(meta["n_games"], start + n_games)
    game_indices = list(range(start, end))
    if not game_indices:
        raise SystemExit("no games selected")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"device={device} games={len(game_indices)} ({start}..{end - 1})", flush=True)

    state = torch.load(config["control"]["state_file"], weights_only=True, map_location="cpu")
    cfg = state["config"]
    version = cfg["control"].get("version", 1)
    num_blocks = cfg["resnet"]["num_blocks"]
    conv_channels = cfg["resnet"]["conv_channels"]
    mortal = Brain(version=version, num_blocks=num_blocks, conv_channels=conv_channels).eval().to(device)
    dqn = DQN(version=version).eval().to(device)
    mortal.load_state_dict(state["mortal"])
    dqn.load_state_dict(state["current_dqn"])
    engine = MortalEngine(
        mortal,
        dqn,
        version=version,
        is_oracle=False,
        device=device,
        enable_amp=args.amp and device.type == "cuda",
        enable_quick_eval=True,
        enable_rule_based_agari_guard=True,
        name="mortal",
    )

    all_records = []
    game_stats = []
    t0 = time.time()
    for n, gi in enumerate(game_indices):
        gid = meta["game_ids"][gi]
        path = os.path.join(args.mjai_dir, f"{gid}.json")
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
        game_stats.append({"game_idx": gi, "game_id": gid, "n": len(recs), "n_valid": len(valid), "agree": round(agree, 4)})
        if (n + 1) % 10 == 0 or n + 1 == len(game_indices):
            print(f"{n + 1}/{len(game_indices)} games, {len(all_records)} decisions, {time.time() - t0:.1f}s", flush=True)

    valid_records = [r for r in all_records if r["mortal"] is not None]
    total = len(valid_records)
    agree = sum(r["actual"] == r["mortal"] for r in valid_records) / total if total else 0
    summary = {
        "model": "Mortal v4 (Yuchen1457/mortal-582500)",
        "device": str(device),
        "n_games": len(game_stats),
        "n_decisions": total,
        "n_total_actual": len(all_records),
        "n_missing": len(all_records) - total,
        "top1_agreement": agree,
        "game_stats": game_stats,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    records_path = args.out + ".records.jsonl.gz"
    with gzip.open(records_path, "wt", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"saved {args.out} + {records_path}: {total} decisions, agreement={agree:.4f}", flush=True)


if __name__ == "__main__":
    main()
