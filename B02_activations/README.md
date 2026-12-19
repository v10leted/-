# B02 · 激活函数对比可视化

- 平台题目 ID：`V3-261012-B02`
- **平台得分：100.0**
- 技术要点：手写 Sigmoid/Tanh/ReLU/LeakyReLU + autograd 求梯度

## 实现说明

- 只用基础张量运算手写四个激活函数（禁止调用 `torch.sigmoid/tanh`、`nn.ReLU`、`F.relu` 等）：
  - `sigmoid(x) = 1/(1+exp(-x))`
  - `tanh(x) = (e^x - e^-x)/(e^x + e^-x)`
  - `relu(x) = torch.where(x > 0, x, 0)`（保证 x=0 处梯度为 0）
  - `leaky_relu(x) = torch.where(x > 0, x, alpha*x)`（alpha=0.01，x=0 处梯度取 alpha）
- 梯度由 `torch.autograd.grad(y, x, torch.ones_like(y))` 计算。

## 结果

四函数函数值/梯度最大误差 ≤1.6e-7（容差 1e-4）；平台 8/8 检查项通过，得分 **100**

## 文件

- `student.py`：提交到平台的完整实现（已补全全部 TODO）。
- `results/`：本地训练指标记录。

## 本地复现

```bash
python student.py            # 训练/评测，产出 results/
python local_train_basic.py --problem B02 --results-dir results --out model.pt   # 若该题需要权重
```
