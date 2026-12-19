# B13 · 多头注意力可视化

- 平台题目 ID：`V3-261012-B13`
- **平台得分：100.0**
- 技术要点：手写多头自注意力（Q/K/V 拆分、缩放点积、合并）

## 实现说明

- 拆分：`Q = Q.view(B, -1, num_heads, head_dim).transpose(1, 2)`（K、V 同理）；
- 注意力：`scores = Q @ Kᵀ / sqrt(head_dim)` → `softmax(dim=-1)` → `@ V`；
- 合并：`output.transpose(1, 2).contiguous().view(B, -1, embed_dim)` → `out_linear`。

## 结果

平台 5/5 项检查通过（输出形状/数值、注意力形状/数值、行和=1），得分 **100**

## 文件

- `student.py`：提交到平台的完整实现（已补全全部 TODO）。
- `results/`：本地训练指标记录。

## 本地复现

```bash
python student.py            # 训练/评测，产出 results/
python local_train_basic.py --problem B13 --results-dir results --out model.pt   # 若该题需要权重
```
