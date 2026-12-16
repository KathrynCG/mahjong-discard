# 何切る基线结果（按时间切分）

- 数据：1696 局天凤牌谱，固定玩家「吃貨小北北」的决策样本 **214,426** 条
- 切分：按文件时间排序，前 1356 局训练 / 后 340 局测试
- 特征：188 维，6 组：hand(34) / river(68) / meld(36) / state(8) / dora(35) / points(7)

| 模型 | Top-1 | Top-3 |
| --- | ---: | ---: |
| 多数类（西） | 4.66% | 13.97% |
| 逻辑回归（标准化，C=0.5） | 13.77% | 57.78% |
| LightGBM（300 棵，lr=0.05，63 叶） | **63.00%** | **90.25%** |

命令：

```bash
python3 build_features.py
python3 train_baselines.py --models majority,logreg,lightgbm
```
