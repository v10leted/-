# B14 · PyTorch 训练流程与 TensorBoard

- 平台题目 ID：`V3-261012-B14`
- **平台得分：99.09**
- 技术要点：CNN 训练 + SummaryWriter（标量 / 直方图 / 图片）

## 实现说明

- 训练五步（zero_grad → forward → CE → backward → step）；
- TensorBoard：`writer.add_scalar("Train/Loss", avg_loss, epoch)`、`writer.add_scalar("Test/Accuracy", test_acc, epoch)`、
  `for name, p in model.named_parameters(): writer.add_histogram(name, p, epoch)`；
- `writer.add_images("MNIST/Samples", next(iter(train_loader))[0][:16], epoch)`。

## 结果

平台 MNIST 测试集 10000 条准确率 **99.09** 分

## 文件

- `student.py`：提交到平台的完整实现（已补全全部 TODO）。
- `results/`：本地训练指标记录。

## 本地复现

```bash
python student.py            # 训练/评测，产出 results/
python local_train_basic.py --problem B14 --results-dir results --out model.pt   # 若该题需要权重
```
