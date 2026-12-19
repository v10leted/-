# B16 · 经典 CNN 图像分类架构对比

- 平台题目 ID：`V3-261012-B16`
- **平台得分：96.12**
- 技术要点：LeNet / AlexNetMini / VGGNetMini 三模型对比

## 实现说明

- LeNet：`Conv(1,6,5,p2)-ReLU-Pool-Conv(6,16,5)-ReLU-Pool` + `Flatten-400-120-84-10`；
- AlexNetMini：`Conv(1,32,5,p2)-Pool-Conv(32,64,3,p1)-Pool-Conv(64,128,3,p1)-AdaptiveAvgPool(3)` + `Flatten-1152-256-128-10`（Dropout 0.5）；
- VGGNetMini：3 组连续 3×3 卷积（32/64/128）+ MaxPool + AdaptiveAvgPool(3) + `Flatten-1152-256-10`；
- 三模型共用 `train_one_model` 五步训练。

## 结果

平台 LeNet 95.3 / AlexNetMini 96.5 / VGGNetMini 96.55，平均 **96.12** 分

## 文件

- `student.py`：提交到平台的完整实现（已补全全部 TODO）。
- `results/`：本地训练指标记录。

## 本地复现

```bash
python student.py            # 训练/评测，产出 results/
python local_train_basic.py --problem B16 --results-dir results --out model.pt   # 若该题需要权重
```
