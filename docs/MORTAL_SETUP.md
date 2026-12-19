# Mortal 推理环境（桌面机）

1. 准备 Mortal 代码（你已有 fork：`KathrynCG/Mortal`，上游 `Equim-chan/Mortal`）：

```bash
git clone https://github.com/KathrynCG/Mortal.git ~/Mortal
cd ~/Mortal
cargo build -p libriichi --lib --release
cp target/release/libriichi.so mortal/libriichi.so
```

2. 准备 Python 环境（建议 Python 3.12 + CUDA 版 torch）：

```bash
cd ~/Mortal
conda create -n mortal python=3.12 -y
conda activate mortal
pip install numpy toml tensorboard
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

3. 下载 Mortal v4 权重（125 MB，走 hf-mirror）：

```bash
cd ~/Mortal/mortal
sh /path/to/mahjong-desktop-pack/mortal_eval/fetch_mortal_weights.sh ./mortal.pth
```

4. 配置 `config.toml`：

```bash
cp /path/to/mahjong-desktop-pack/mortal_eval/config.example.toml ~/Mortal/mortal/config.toml
# 把 state_file / best_state_file 改成实际的 /path/to/mortal.pth
```

5. 跑全测试集一致率（340 局，约 4.3 万决策点）：

```bash
cd /path/to/mahjong-desktop-pack
python mortal_eval/eval_mortal_agreement.py \
  --mjai-dir /path/to/mahjong-data/mjai \
  --mortal-dir ~/Mortal/mortal \
  --out results/mortal_agreement_full.json \
  --device cuda --amp

# 汇总所有结果成一个可回传的压缩包
python collect_results.py
```

说明：
- `--mjai-dir` 需要原始 `mjai/*.json`（1696 局，91 MB）；如果只做 MLP/Transformer 实验，不需要它。
- 如果 `mortal/prelude.py` 报 `No module named 'tensorboard'`，装上 tensorboard，或删掉其中 `import torch.utils.tensorboard` 一行。
- 只比较打牌（不含立直/鸣牌），CPU 笔记本上 20 局约 1 分钟，GPU 上全量会快很多。
- `results/mortal_agreement_full.json` 是汇总（可直接读）；逐决策记录另存为同目录 `.records.jsonl.gz`。
