# B08 · GAN 训练稳定性对比

- 平台题目 ID：`V3-261012-B08`
- **平台得分：45.7**
- 技术要点：Vanilla / Label Smoothing / WGAN-GP 三种策略对比

## 实现说明

- `gradient_penalty`：随机 alpha 插值 `interpolates = alpha*real + (1-alpha)*fake`，`requires_grad_(True)`，
  `torch.autograd.grad(d_interpolates, interpolates, ones_like, create_graph=True, retain_graph=True)`，
  `gp = ((||∇D||₂ - 1)^2).mean()`；
- `train_gan` 判别器损失：`loss_D_cls = (CE(D(real), real_label) + CE(D(fake), fake_label))/2`；Label Smoothing 把 `real_label *= 0.9`；Gradient Penalty 加 `10.0 * gp`；
- 生成器损失：`loss_G = criterion(D(fake), real_label)`。

## 结果

本地：D 纯分类损失 std 0.030/0.024/0.137（Vanilla/LS/GP）；平台 20 epochs→40.04，50 epochs→**45.70** 分

## 文件

- `student.py`：提交到平台的完整实现（已补全全部 TODO）。
- `results/`：本地训练指标记录。

## 本地复现

```bash
python student.py            # 训练/评测，产出 results/
python local_train_basic.py --problem B08 --results-dir results --out model.pt   # 若该题需要权重
```
