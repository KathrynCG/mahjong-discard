# 立直麻将牌谱 → 何切る样本

## 数据
- `mjlog_pf4-20_n24/`：1696 个天凤牌谱（gzip XML，16MB）
- `mjai/`：转换后的 mjai JSONL（91MB）
- `samples.jsonl.gz`：抽取出的决策样本，**856,934 条**（13.7MB gzip）

## 流程
1. `ids.txt`：从文件名取 log id
2. `convert.sh`：调 `mjai-reviewer -t <id> --mjai-out ... --no-review`（走 tenhou 下载 + 转 mjai）
3. `extract.py`：mjai → 样本（每次打牌一条，含手牌 34 维计数、副露、四家河、宝牌、点数、巡目、立直）

## 样本字段
`p` 打牌者；`hand` 34 维计数（含刚摸的牌）；`melds` 副露；`rivers` 四家牌河；
`dora` 宝牌指示牌；`scores` 点数；`kyoku/honba/kyotaku`；`junme` 该家第几巡；`riichi` 立直标记；`label` 实际打出的牌（0–33）

## 校验
- 857k 条，标签不在手牌里的 **0 条**
- 手牌张数分布 14（无副露）/11/8/5（1–3 组副露）/15（杠后）符合规则
- 34 类标签全部出现

## 复现
```bash
xargs -a ids.txt -P 8 -I{} ./convert.sh {}   # 约 10 分钟
python3 extract.py                            # 约 45 秒
```

## 建模特征表

```bash
python3 build_features.py                     # mjai -> features.npz，约 15 秒
python3 train_baselines.py --models majority,logreg,lightgbm
```

- 只取固定玩家「吃貨小北北」的决策，共 214,426 条、1696 局
- 特征 188 维，组：hand / river / meld / state / dora / points
- 按牌谱时间前 80% 训练、后 20% 测试（1356 / 340 局）
- 基线结果见 `baseline_results.md`
- 与 Mortal 的一致率对比见 `agreement_results.md`
