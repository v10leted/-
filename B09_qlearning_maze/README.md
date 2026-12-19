# B09 · Q-Learning 走迷宫

- 平台题目 ID：`V3-261012-B09`
- **平台得分：100.0**
- 技术要点：表格型 Q-Learning（ε-greedy + Bellman）

## 实现说明

- `choose_action`：`training and random() < epsilon` 时随机；否则在 `q_table[state]` 的并列最优动作中随机选一个（`np.flatnonzero(np.isclose(q, max))`）；
- `update`：`target = reward`（done）或 `reward + gamma * max Q[next]`，`Q ← Q + lr*(target - Q)`；
- `decay_epsilon`：`epsilon = max(epsilon_min, epsilon * decay)`。

## 结果

贪心路径 22 步 = BFS 最短路 22 步，成功率 100%；平台 **100** 分

## 文件

- `student.py`：提交到平台的完整实现（已补全全部 TODO）。
- `results/`：本地训练指标记录。

## 本地复现

```bash
python student.py            # 训练/评测，产出 results/
python local_train_basic.py --problem B09 --results-dir results --out model.pt   # 若该题需要权重
```
