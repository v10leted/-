# ai-basic-practice

《人工智能基础》（2026—2027 学年第一学期）**人工智能实战网站**（[rgznaq.com](https://www.rgznaq.com)）
基础题库 17 道题的个人实现与训练记录。

- 姓名：**钱亦文**
- 学号：**1120241849**
- 学校：北京理工大学
- 平台账号：`jsdhwdmaX`
- GitHub 仓库：https://github.com/v10leted/-

## 完成情况

| 题号 | 题目 | 平台得分 | 主要技术 |
| --- | --- | --- | --- |
| B01 | 前馈神经网络实现 | **100.00** | PyTorch 全连接网络 4→16→8→3、交叉熵、Adam |
| B02 | 激活函数对比可视化 | **100.00** | 手写 Sigmoid/Tanh/ReLU/LeakyReLU + autograd 求梯度 |
| B03 | LeNet 手写数字识别 | **96.30** | LeNet-5（2 卷积 + 2 池化 + 3 全连接） |
| B04 | 预训练目标检测模型推理 | **100.00** | torchvision Faster R-CNN (COCO 预训练) 纯推理 + 置信度过滤 |
| B05 | 基础 RNN 实现 | **94.65** | nn.RNN(1→64) + 线性分类头，梯度裁剪 |
| B06 | LSTM 文本生成 | **56.66** | 字符级 LSTM 语言模型 + 温度采样 |
| B07 | DCGAN 图像生成 | **52.72** | DCGAN（4 层转置卷积生成器 + 卷积判别器） |
| B08 | GAN 训练稳定性对比 | **48.46** | Vanilla / Label Smoothing / WGAN-GP 三种策略对比 |
| B09 | Q-Learning 走迷宫 | **100.00** | 表格型 Q-Learning（ε-greedy + Bellman） |
| B10 | DQN CartPole | **100.00** | DQN（MLP 4→128→128→2 + 经验回放 + 目标网络） |
| B11 | GCN 节点分类 | **86.56** | 两层图卷积网络（Cora） |
| B12 | Transformer 编码器 | **91.21** | Token/Position Embedding + 2×EncoderLayer + mean pooling |
| B13 | 多头注意力可视化 | **100.00** | 手写多头自注意力（Q/K/V 拆分、缩放点积、合并） |
| B14 | PyTorch 训练流程与 TensorBoard | **99.09** | CNN 训练 + SummaryWriter（标量 / 直方图 / 图片） |
| B15 | 数据增强对比 | **96.30** | RandomAffine 增强流水线 vs 基线（控制变量） |
| B16 | 经典 CNN 图像分类架构对比 | **96.12** | LeNet / AlexNetMini / VGGNetMini 三模型对比 |
| B17 | 预训练 BERT 微调 | **90.04** | bert-base-uncased + Dropout + 线性分类头（AG News 4 分类） |
| **合计** | **17 / 17 题** | **1508.10 / 1700** | 平均 88.71 |

> 注：各题得分为平台精确分四舍五入保留两位，合计按原始精确分计算（1508.10）。
> 平台评分口径：本地训练/实现 + 上传代码（及导出权重）→ 平台隔离环境做纯推理/数值对照。
> 权重文件 `model.pt` 未纳入仓库（B17 的 BERT 权重约 438 MB，超过 GitHub 单文件限制），
> 各题 `README.md` 给出了本地复现训练的命令。

## 目录结构

```
├── README.md
├── LICENSE           # MIT License
├── B01_ffn_iris/   # 前馈神经网络实现  100.00 分
├── B02_activations/   # 激活函数对比可视化  100.00 分
├── B03_lenet_mnist/   # LeNet 手写数字识别  96.30 分
├── B04_fasterrcnn_infer/   # 预训练目标检测模型推理  100.00 分
├── B05_rnn_sequence/   # 基础 RNN 实现  94.65 分
├── B06_lstm_text/   # LSTM 文本生成  56.66 分
├── B07_dcgan/   # DCGAN 图像生成  52.72 分
├── B08_gan_stability/   # GAN 训练稳定性对比  48.46 分
├── B09_qlearning_maze/   # Q-Learning 走迷宫  100.00 分
├── B10_dqn_cartpole/   # DQN CartPole  100.00 分
├── B11_gcn_cora/   # GCN 节点分类  86.56 分
├── B12_transformer_encoder/   # Transformer 编码器  91.21 分
├── B13_multihead_attention/   # 多头注意力可视化  100.00 分
├── B14_tensorboard_mnist/   # PyTorch 训练流程与 TensorBoard  99.09 分
├── B15_data_augmentation/   # 数据增强对比  96.30 分
├── B16_cnn_compare/   # 经典 CNN 图像分类架构对比  96.12 分
├── B17_bert_finetune/   # 预训练 BERT 微调  90.04 分
└── docs/               # 文档说明（报告单独随邮件提交）
```

## 运行环境

```
Python 3.11
torch==2.5.1+cpu        torchvision==0.20.1+cpu
numpy==1.26.4           pandas  matplotlib  pillow
scikit-learn==1.6.1     scipy==1.15.1
tensorboard             gymnasium (CartPole-v1)
transformers==4.46.3    （B17 需要 bert-base-uncased 权重）
```

## 每题如何复现

```bash
# 1) 题目自带 dataset.py / data/ 在平台「题目资料」中下载，放到本题同一目录
# 2) 训练 + 生成 results/
python student.py
# 3) 导出平台要求的 model.pt（部分题目需要，见各题 README）
python local_train_basic.py --problem B01 --results-dir results --out model.pt
```

## 开源报告

`docs/人工智能基础_钱亦文_1120241849_开源报告.docx` —— 课程要求的开源报告（完成情况、实现说明、问题与总结）。

## 说明

- 每题目录下的 `student.py` 是最终提交到平台的版本（已完成全部 TODO）。
- `results/` 为本地训练指标（JSON/CSV），仅作记录，平台评测时不会读取。
- 所有代码仅用于课程与教学研究，未对任何未授权系统进行真实攻击或测试。
