# B03 · LeNet 手写数字识别

- 平台题目 ID：`V3-261012-B03`
- **平台得分：96.3**
- 技术要点：LeNet-5（2 卷积 + 2 池化 + 3 全连接）

## 实现说明

- `LeNet.features`：`Conv2d(1,6,5,padding=2) → ReLU → MaxPool2d(2,2) → Conv2d(6,16,5) → ReLU → MaxPool2d(2,2)`（28→14→5）；
- `LeNet.classifier`：`Flatten → Linear(400,120) → ReLU → Linear(120,84) → ReLU → Linear(84,10)`；
- 训练五步 + Adam(lr=1e-3)、batch 64、10 epochs。

## 结果

本地 8000/2000 划分准确率 99.2%；平台 2000 条测试集 **96.3** 分

## 文件

- `student.py`：提交到平台的完整实现（已补全全部 TODO）。
- `results/`：本地训练指标记录。

## 本地复现

```bash
python student.py            # 训练/评测，产出 results/
python local_train_basic.py --problem B03 --results-dir results --out model.pt   # 若该题需要权重
```
