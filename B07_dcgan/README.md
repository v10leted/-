# B07 · DCGAN 图像生成

- 平台题目 ID：`V3-261012-B07`
- **平台得分：52.72**
- 技术要点：DCGAN（4 层转置卷积生成器 + 卷积判别器）

## 实现说明

- Generator：`ConvTranspose2d(100,256,7) → BN → ReLU → ConvTranspose2d(256,128,4,2,1) → BN → ReLU → ConvTranspose2d(128,64,4,2,1) → BN → ReLU → Conv2d(64,1,3,1,1) → Tanh`；
- Discriminator：`Conv2d(1,64,4,2,1) → LeakyReLU(0.2) → Conv2d(64,128,4,2,1) → BN → LeakyReLU(0.2) → Conv2d(128,1,7) → Sigmoid`；
- 单步训练：先 D（`D(fake_img.detach())` 切断 G 的梯度），再 G（把假样本判为真）。

## 结果

生成器 1.91M / 判别器 138.8K 参数；20 epochs → 50.13，50 epochs → 52.19，80 epochs → **52.72** 分

## 文件

- `student.py`：提交到平台的完整实现（已补全全部 TODO）。
- `results/`：本地训练指标记录。

## 本地复现

```bash
python student.py            # 训练/评测，产出 results/
python local_train_basic.py --problem B07 --results-dir results --out model.pt   # 若该题需要权重
```
