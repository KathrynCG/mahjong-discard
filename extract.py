"""mjai JSONL -> 何切る样本（每个打牌决策一条）"""
import json, sys, glob, gzip, os

TILES = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + ["E", "S", "W", "N", "P", "F", "C"]

def tid(p):
    if not p or p == "?": return -1
    base = p.rstrip("r")          # 5mr -> 5m
    return TILES.index(base) if base in TILES else -1

def empty_hand(): return [0] * 34

def run(path, out):
    for line in open(path, encoding="utf-8"):
        try: ev = json.loads(line)
        except Exception: continue
        t = ev.get("type")
        if t == "start_kyoku":
            hands = [empty_hand() for _ in range(4)]
            for i, h in enumerate(ev["tehais"]):
                for p in h: hands[i][tid(p)] += 1
            melds = [[] for _ in range(4)]
            rivers = [[] for _ in range(4)]
            riichi = [False] * 4
            dora = [tid(ev["dora_marker"])]
            scores = ev["scores"][:]
            kyoku, honba, kyotaku, oya = ev["kyoku"], ev["honba"], ev["kyotaku"], ev["oya"]
            junme = [0] * 4
        elif t == "tsumo":
            a = ev["actor"]; hands[a][tid(ev["pai"])] += 1
        elif t == "dahai":
            a = ev["actor"]; k = tid(ev["pai"])
            if hands[a][k] <= 0:      # 状态失配，跳过该局
                hands = None; continue
            if hands is not None:
                rec = {"p": a, "hand": hands[a][:], "melds": melds[a], "rivers": rivers,
                       "dora": dora[:], "scores": scores, "kyoku": kyoku, "honba": honba,
                       "kyotaku": kyotaku, "junme": junme[a], "riichi": riichi[:],
                       "label": k}
                out.write(json.dumps(rec, separators=(",", ":")) + "\n")
            hands[a][k] -= 1
            rivers[a].append(k); junme[a] += 1
        elif t in ("chi", "pon", "kan"):
            a = ev["actor"]
            for p in ev.get("consumed", []):
                hands[a][tid(p)] -= 1
            melds[a].append([t] + [tid(x) for x in ev.get("consumed", [])] + [tid(ev.get("pai",""))])
            # 被吃/碰的那张从对方河里移除
            tgt = ev.get("target")
            if tgt is not None and rivers[tgt] and rivers[tgt][-1] == tid(ev.get("pai","")):
                rivers[tgt].pop()
        elif t == "reach":
            riichi[ev["actor"]] = True
        elif t == "dora":
            dora.append(tid(ev["dora_marker"]))

def main():
    files = sorted(glob.glob("mjai/*.json"))
    print("文件", len(files), file=sys.stderr)
    n = 0
    with gzip.open("samples.jsonl.gz", "wt", encoding="utf-8") as out:
        for i, f in enumerate(files):
            run(f, out)
            if i % 100 == 0: print(f"{i}/{len(files)}", file=sys.stderr)
    print("done", file=sys.stderr)

if __name__ == "__main__":
    main()
