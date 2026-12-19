# B15 · 数据增强对比

- 平台题目 ID：`V3-261012-B15`
- **平台得分：96.3**
- 技术要点：RandomAffine 增强流水线 vs 基线（控制变量）

## 实现说明

- `make_augment_transform()`：`transforms.Compose([transforms.RandomAffine(degrees=10, translate=(0.1,0.1), scale=(0.90,1.10)), transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])`；
- `train_one` 单 batch 训练五步（基线与增强共用同一函数，仅 train_loader 不同）。

## 结果

平台 baseline 96.3 / augmented 96.3，平均 **96.30** 分

## 文件

- `student.py`：提交到平台的完整实现（已补全全部 TODO）。
- `results/`：本地训练指标记录。

## 本地复现

```bash
python student.py            # 训练/评测，产出 results/
python local_train_basic.py --problem B15 --results-dir results --out model.pt   # 若该题需要权重
```
