# B05 · 基础 RNN 实现

- 平台题目 ID：`V3-261012-B05`
- **平台得分：94.65**
- 技术要点：nn.RNN(1→64) + 线性分类头，梯度裁剪

## 实现说明

- `self.rnn = nn.RNN(input_size=1, hidden_size=64, batch_first=True)`，`self.fc = nn.Linear(64, 2)`；
- `forward`：`output, hidden = self.rnn(x)`，取 `hidden[-1]` 送入 `self.fc`；
- 训练五步 + `nn.utils.clip_grad_norm_(model.parameters(), grad_clip)` 梯度裁剪。

## 结果

本地 96.1%（lr=5e-4、60 epochs；原 30 epochs 为 93.3%）；平台 2000 条 **94.65** 分（原 91.95）

## 文件

- `student.py`：提交到平台的完整实现（已补全全部 TODO）。
- `results/`：本地训练指标记录。

## 本地复现

```bash
python student.py            # 训练/评测，产出 results/
python local_train_basic.py --problem B05 --results-dir results --out model.pt   # 若该题需要权重
```
