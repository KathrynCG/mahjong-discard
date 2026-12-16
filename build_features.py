#!/usr/bin/env python3
"""从 mjai 牌谱构建固定玩家的何切る特征表。

输出 features.npz + features_meta.json：
  X          float32 [N, 188]
  y          int8    [N]      实际打出的牌 0..33
  game_idx   int32   [N]      按文件时间排序的牌谱序号（用于按时间切分）

用法：
  python3 build_features.py [--data-dir .] [--limit-games N]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

PLAYER = "吃貨小北北"
TILES = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + ["E", "S", "W", "N", "P", "F", "C"]
TILE_INDEX = {t: i for i, t in enumerate(TILES)}


def tid(p):
    if not p or p == "?":
        return -1
    base = p[:-1] if p.endswith("r") else p
    return TILE_INDEX.get(base, -1)


def next_dora(idx):
    """宝牌指示牌 -> 宝牌。数牌循环 1-9，风牌东南西北，三元牌白绿红。"""
    if idx < 27:
        return (idx // 9) * 9 + (idx % 9 + 1) % 9
    if idx < 31:
        return 27 + (idx - 27 + 1) % 4
    return 31 + (idx - 31 + 1) % 3


FEATURE_GROUPS = {
    "hand": [f"hand_{t}" for t in TILES],
    "river": [f"own_river_{t}" for t in TILES] + [f"other_river_{t}" for t in TILES],
    "meld": [f"meld_{t}" for t in TILES] + ["meld_count", "kan_count"],
    "state": ["junme", "kyoku", "honba", "kyotaku", "is_oya", "self_riichi", "opp_riichi_count", "is_south"],
    "dora": ["dora_in_hand"] + [f"dora_ind_{t}" for t in TILES],
    "points": ["score0", "score1", "score2", "score3", "rank", "diff_max", "diff_min"],
}
FEATURE_NAMES = [n for g in FEATURE_GROUPS.values() for n in g]
GROUP_SLICES = {}
_pos = 0
for _g, _names in FEATURE_GROUPS.items():
    GROUP_SLICES[_g] = [_pos, _pos + len(_names)]
    _pos += len(_names)
assert _pos == 188, _pos


def make_features(
    hands, meld_tiles, meld_count, kan_count, rivers, riichi,
    dora_markers, scores, kyoku, honba, kyotaku, oya, bakaze, junme, actor,
):
    h = hands[actor]
    own_r = rivers[actor]
    other_r = rivers[0] + rivers[1] + rivers[2] + rivers[3] - own_r
    mt = meld_tiles[actor]

    dora_tiles = [next_dora(m) for m in dora_markers if m >= 0]
    dora_count = float(sum(h[d] for d in dora_tiles) + sum(mt[d] for d in dora_tiles))
    dora_ind = np.zeros(34, dtype=np.float32)
    for m in dora_markers:
        if m >= 0:
            dora_ind[m] += 1.0

    state = np.array(
        [
            junme[actor],
            kyoku,
            honba,
            kyotaku,
            1.0 if actor == oya else 0.0,
            1.0 if riichi[actor] else 0.0,
            float(sum(1 for j in range(4) if j != actor and riichi[j])),
            1.0 if bakaze == "S" else 0.0,
        ],
        dtype=np.float32,
    )

    pts = np.asarray(scores, dtype=np.float32) / 1000.0
    order = sorted(range(4), key=lambda i: scores[i], reverse=True)
    rank = float(order.index(actor) + 1)
    points = np.concatenate(
        [pts, np.array([rank, (scores[actor] - max(scores)) / 1000.0, (scores[actor] - min(scores)) / 1000.0], dtype=np.float32)]
    )

    row = np.concatenate(
        [
            h.astype(np.float32),
            own_r.astype(np.float32),
            other_r.astype(np.float32),
            mt.astype(np.float32),
            np.array([meld_count[actor], kan_count[actor]], dtype=np.float32),
            state,
            np.array([dora_count], dtype=np.float32),
            dora_ind,
            points,
        ]
    )
    assert row.shape[0] == len(FEATURE_NAMES), row.shape
    return row


def process_game(path, fixed_seat):
    rows, labels = [], []
    alive = True
    hands = meld_tiles = rivers = None
    meld_count = kan_count = riichi = None
    scores = [25000, 25000, 25000, 25000]
    kyoku = honba = kyotaku = oya = 0
    bakaze = "E"
    junme = [0, 0, 0, 0]
    dora_markers = []

    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                ev = json.loads(line)
            except Exception:
                continue
            t = ev.get("type")
            if t == "start_kyoku":
                hands = [np.zeros(34, dtype=np.int16) for _ in range(4)]
                for i, th in enumerate(ev["tehais"]):
                    for p in th:
                        k = tid(p)
                        if k >= 0:
                            hands[i][k] += 1
                meld_tiles = [np.zeros(34, dtype=np.int16) for _ in range(4)]
                meld_count = [0, 0, 0, 0]
                kan_count = [0, 0, 0, 0]
                rivers = [np.zeros(34, dtype=np.int16) for _ in range(4)]
                riichi = [False, False, False, False]
                scores = list(ev["scores"])
                kyoku, honba, kyotaku = ev["kyoku"], ev["honba"], ev["kyotaku"]
                oya = ev["oya"]
                bakaze = ev.get("bakaze", "E")
                junme = [0, 0, 0, 0]
                dm = tid(ev.get("dora_marker"))
                dora_markers = [dm] if dm >= 0 else []
                alive = True
            elif t == "tsumo":
                if alive:
                    k = tid(ev["pai"])
                    if k >= 0:
                        hands[ev["actor"]][k] += 1
            elif t == "dahai":
                if not alive:
                    continue
                a = ev["actor"]
                k = tid(ev["pai"])
                if k < 0 or hands[a][k] <= 0:
                    alive = False
                    continue
                if a == fixed_seat:
                    rows.append(
                        make_features(
                            hands, meld_tiles, meld_count, kan_count, rivers, riichi,
                            dora_markers, scores, kyoku, honba, kyotaku, oya, bakaze, junme, a,
                        )
                    )
                    labels.append(k)
                hands[a][k] -= 1
                rivers[a][k] += 1
                junme[a] += 1
            elif t == "reach":
                if alive:
                    riichi[ev["actor"]] = True
            elif t in ("chi", "pon", "daiminkan"):
                if not alive:
                    continue
                a = ev["actor"]
                consumed = [tid(p) for p in ev.get("consumed", [])]
                for k in consumed:
                    if k >= 0:
                        hands[a][k] -= 1
                        meld_tiles[a][k] += 1
                k = tid(ev.get("pai"))
                if k >= 0:
                    meld_tiles[a][k] += 1
                tgt = ev.get("target")
                if tgt is not None and k >= 0 and rivers[tgt][k] > 0:
                    rivers[tgt][k] -= 1
                meld_count[a] += 1
                if t == "daiminkan":
                    kan_count[a] += 1
            elif t == "ankan":
                if not alive:
                    continue
                a = ev["actor"]
                for p in ev.get("consumed", []):
                    k = tid(p)
                    if k >= 0:
                        hands[a][k] -= 1
                        meld_tiles[a][k] += 1
                meld_count[a] += 1
                kan_count[a] += 1
            elif t == "kakan":
                if not alive:
                    continue
                a = ev["actor"]
                k = tid(ev.get("pai"))
                if k >= 0:
                    hands[a][k] -= 1
                    meld_tiles[a][k] += 1
                kan_count[a] += 1
            elif t == "dora":
                if alive:
                    k = tid(ev.get("dora_marker"))
                    if k >= 0:
                        dora_markers.append(k)
    return rows, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--limit-games", type=int, default=0)
    args = ap.parse_args()
    out_dir = args.out_dir or args.data_dir
    os.makedirs(out_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.data_dir, "mjai", "*.json")))
    if args.limit_games:
        files = files[: args.limit_games]
    if not files:
        sys.exit("找不到 mjai/*.json")

    all_rows, all_y, all_game = [], [], []
    game_ids, game_dates = [], []
    skipped = []
    total_games = len(files)
    for gi, path in enumerate(files):
        gid = os.path.basename(path).removesuffix(".json")
        fixed_seat = None
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                if ev.get("type") == "start_game":
                    names = ev.get("names", [])
                    fixed_seat = names.index(PLAYER) if PLAYER in names else None
                    break
        if fixed_seat is None:
            skipped.append(gid)
            continue
        rows, labels = process_game(path, fixed_seat)
        if rows:
            all_rows.extend(rows)
            all_y.extend(labels)
            all_game.extend([len(game_ids)] * len(labels))
            game_ids.append(gid)
            game_dates.append(gid[:8])
        if (gi + 1) % 200 == 0 or gi + 1 == total_games:
            print(f"{gi + 1}/{total_games} games, {len(all_y)} samples", file=sys.stderr)

    X = np.stack(all_rows).astype(np.float32)
    y = np.asarray(all_y, dtype=np.int8)
    game_idx = np.asarray(all_game, dtype=np.int32)
    n_games = len(game_ids)
    split_game_idx = int(n_games * 0.8)
    meta = {
        "player": PLAYER,
        "n_samples": int(len(y)),
        "n_games": n_games,
        "n_skipped": len(skipped),
        "skipped_games": skipped,
        "feature_names": FEATURE_NAMES,
        "group_slices": GROUP_SLICES,
        "tiles": TILES,
        "split_game_idx": split_game_idx,
        "train_games": split_game_idx,
        "test_games": n_games - split_game_idx,
        "train_date_range": [game_dates[0], game_dates[split_game_idx - 1]] if split_game_idx else None,
        "test_date_range": [game_dates[split_game_idx], game_dates[-1]] if split_game_idx < n_games else None,
        "game_ids": game_ids,
    }
    np.savez_compressed(
        os.path.join(out_dir, "features.npz"),
        X=X, y=y, game_idx=game_idx,
    )
    with open(os.path.join(out_dir, "features_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(
        f"saved {len(y)} samples, {n_games} games "
        f"(train games 0..{split_game_idx - 1}, test {split_game_idx}..{n_games - 1}); "
        f"skipped {len(skipped)}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
