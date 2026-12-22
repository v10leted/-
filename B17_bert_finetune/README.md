# B17 · 预训练 BERT 微调

- 平台题目 ID：`V3-261012-B17`
- **平台得分：90.04**
- 技术要点：bert-base-uncased + Dropout + 线性分类头（AG News 4 分类）

## 实现说明

- `self.bert = BertModel.from_pretrained(MODEL_NAME)`（带 `local_files_only=True` 与 `BertConfig()` 离线兜底）、`self.dropout = nn.Dropout(0.3)`、`self.classifier = nn.Linear(768, 4)`；
- 前向取 `outputs.pooler_output` → dropout → classifier；
- `AGNewsDataset.__getitem__`：`tokenizer(text, padding="max_length", truncation=True, max_length=128, return_tensors="pt")`；
- 微调五步（AdamW，lr=2e-5，4000 条训练样本，2 epochs）。

## 结果

平台 AG News 固定子集（1024）准确率 **90.04** 分（4 epochs；原 2 epochs 为 89.55）；model.pt 438MB（GitHub 仓库不含权重）

## 文件

- `student.py`：提交到平台的完整实现（已补全全部 TODO）。
- `results/`：本地训练指标记录。

## 本地复现

```bash
python student.py            # 训练/评测，产出 results/
python local_train_basic.py --problem B17 --results-dir results --out model.pt   # 若该题需要权重
```
