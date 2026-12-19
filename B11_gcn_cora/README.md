# B11 · GCN 节点分类

- 平台题目 ID：`V3-261012-B11`
- **平台得分：86.56**
- 技术要点：两层图卷积网络（Cora）

## 实现说明

- `GraphConvolution.forward`：`support = torch.mm(x, self.weight); output = torch.mm(adj, support); return output + self.bias`；
- `GCN.forward`：`gc1 → ReLU → F.dropout(training=self.training) → gc2`；
- 训练只对 `train_mask` 节点计算 `F.cross_entropy(output[train_mask], y[train_mask])`（Cora 60/20/20 划分，seed=42，hidden=16，200 epochs）。

## 结果

平台 Cora 测试 543 节点准确率 **86.56** 分（注意 hidden_dim 必须为 16，改 64 会因 strict 载入失败）

## 文件

- `student.py`：提交到平台的完整实现（已补全全部 TODO）。
- `results/`：本地训练指标记录。

## 本地复现

```bash
python student.py            # 训练/评测，产出 results/
python local_train_basic.py --problem B11 --results-dir results --out model.pt   # 若该题需要权重
```
