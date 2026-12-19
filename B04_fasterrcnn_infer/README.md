# B04 · 预训练目标检测模型推理

- 平台题目 ID：`V3-261012-B04`
- **平台得分：100.0**
- 技术要点：torchvision Faster R-CNN (COCO 预训练) 纯推理 + 置信度过滤

## 实现说明

- `run_inference`：`image_tensor` 搬到设备，`torch.inference_mode()` 下 `prediction = model([image_tensor])[0]`，前后 `torch.cuda.synchronize`（若 CUDA）+ `time.perf_counter()` 计时；
- `filter_predictions`：`score_value + 1e-6 < threshold` 则跳过，否则把 box 转 `(x1,y1,x2,y2)` 四个 float，输出 `{label_id, score, box}`。

## 结果

本地 10 张 COCO 图、阈值 0.5 检出 118 个目标；平台一致率 1/1，得分 **100**

## 文件

- `student.py`：提交到平台的完整实现（已补全全部 TODO）。
- `results/`：本地训练指标记录。

## 本地复现

```bash
python student.py            # 训练/评测，产出 results/
python local_train_basic.py --problem B04 --results-dir results --out model.pt   # 若该题需要权重
```
