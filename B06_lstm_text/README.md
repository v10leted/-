# B06 · LSTM 文本生成

- 平台题目 ID：`V3-261012-B06`
- **平台得分：51.58**
- 技术要点：字符级 LSTM 语言模型 + 温度采样

## 实现说明

- `Embedding(65,64)` → `LSTM(64,128,batch_first=True)` → `Linear(128,65)`；
- `generate_text` 中：`logits = out[0, -1] / temperature` → `softmax` → `torch.multinomial(prob, 1)` 采样下一个字符。

## 结果

Tiny Shakespeare 字符级，本地 PPL 5.87；平台 next-token 准确率 **51.58**（PPL 6.28）

## 文件

- `student.py`：提交到平台的完整实现（已补全全部 TODO）。
- `results/`：本地训练指标记录。

## 本地复现

```bash
python student.py            # 训练/评测，产出 results/
python local_train_basic.py --problem B06 --results-dir results --out model.pt   # 若该题需要权重
```
