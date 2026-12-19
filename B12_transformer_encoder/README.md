# B12 · Transformer 编码器

- 平台题目 ID：`V3-261012-B12`
- **平台得分：91.21**
- 技术要点：Token/Position Embedding + 2×EncoderLayer + mean pooling

## 实现说明

- `self.embedding = nn.Embedding(vocab_size, 128)`、`self.position_embedding = nn.Embedding(64, 128)`、
  `self.layers = nn.ModuleList([TransformerEncoderLayer(128, 4, 256) for _ in range(2)])`、`self.classifier = nn.Linear(128, 4)`；
- `forward`：embedding + position → 逐层 → `x.mean(dim=1)` → classifier；
- 训练五步 + Adam(1e-3)、batch 64。

## 结果

AG News 测试集（平台）准确率 **91.21** 分（自定义词表 42254，6 epochs）

## 文件

- `student.py`：提交到平台的完整实现（已补全全部 TODO）。
- `results/`：本地训练指标记录。

## 本地复现

```bash
python student.py            # 训练/评测，产出 results/
python local_train_basic.py --problem B12 --results-dir results --out model.pt   # 若该题需要权重
```
