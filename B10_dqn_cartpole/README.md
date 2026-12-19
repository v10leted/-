# B10 · DQN CartPole

- 平台题目 ID：`V3-261012-B10`
- **平台得分：100.0**
- 技术要点：DQN（MLP 4→128→128→2 + 经验回放 + 目标网络）

## 实现说明

- `select_action`：`eps = EPS_END + (EPS_START-EPS_END)*exp(-steps_done/EPS_DECAY)`，`random() < eps` 探索，否则 `argmax Q(s)`；
- `optimize_model`：`q = policy_net(states).gather(1, actions).squeeze(1)`；
  `target = rewards + GAMMA * target_net(next_states).max(1)[0] * (1 - dones)`；MSE + Adam 更新；
- 调参后（3000 episodes / memory 50k / eps_decay 2000 / target_update 10 / lr 2e-4 / batch 128 / seed 7）稳定收敛。

## 结果

默认 300 epochs 只有 37.44 分；最终调参版本地评估平均回报 **500/500**，平台 **100** 分

## 文件

- `student.py`：提交到平台的完整实现（已补全全部 TODO）。
- `results/`：本地训练指标记录。

## 本地复现

```bash
python student.py            # 训练/评测，产出 results/
python local_train_basic.py --problem B10 --results-dir results --out model.pt   # 若该题需要权重
```
