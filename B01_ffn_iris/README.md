# B01 · 前馈神经网络实现

- 平台题目 ID：`V3-261012-B01`
- **平台得分：100.0**
- 技术要点：PyTorch 全连接网络 4→16→8→3、交叉熵、Adam

## 实现说明

- `FeedForwardNN.__init__`：`self.network = nn.Sequential(nn.Linear(4,16), nn.ReLU(), nn.Linear(16,8), nn.ReLU(), nn.Linear(8,3))`，末层只输出 logits，**不加 Softmax**；
- `train_model` 单 batch 五步：`optimizer.zero_grad()` → `output = model(features)` → `loss = criterion(output, labels)` → `loss.backward()` → `optimizer.step()`。

## 结果

Iris 测试集 30 条：**100%**（本地/平台均 100），参数量 243；平台得分 **100**

## 文件

- `student.py`：提交到平台的完整实现（已补全全部 TODO）。
- `results/`：本地训练指标记录。

## 本地复现

```bash
python student.py            # 训练/评测，产出 results/
python local_train_basic.py --problem B01 --results-dir results --out model.pt   # 若该题需要权重
```
