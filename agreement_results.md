# 与 Mortal 的一致率对比

- 权重：Mortal v4，`Yuchen1457/mortal-582500`（Hugging Face 镜像下载，125 MB）
- 数据：时间切分测试集最前 20 局（game_idx 1356–1375），固定玩家决策点 2383 个；Mortal 有效输出 2374 个
- 方法：按原 mjai 牌谱回放，Mortal 用 CPU 推理，取 argmax 打牌；与人类实际打牌比较

| 模型 | 与人类实际打牌一致率（Top-1） |
| --- | ---: |
| Mortal v4（40 block / 192 通道） | **81.13%** |
| LightGBM 基线（同 2374 个决策点） | 64.41% |

补充：
- Mortal 与 LightGBM 互相一致率：67.48%
- LightGBM 错的局面里，Mortal 仍对的比例：62.13%
- Mortal 错的局面里，LightGBM 对的比例：28.57%

说明：只比较「打哪张牌」，不含立直/鸣牌决策；Mortal 仅作为外部强参照，不参与训练。
