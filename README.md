# VLA-RL：π0.5 在 LIBERO Goal-9 上的在线强化学习与优势条件微调

本项目基于 [RLinf](https://github.com/RLinf/RLinf) 和 π0.5，在 LIBERO-Goal Task 9
`put the wine bottle on the rack` 上实现并对比两条单任务策略提升路线：

1. **Flow-SDE + PPO**：在线采样、GAE、PPO clipped objective，直接优化策略。
2. **ValueNet + Advantage + CFG**：冻结 SFT 策略自主采集轨迹，训练独立视觉语言
   ValueNet，将局部 Advantage 转成 positive/negative 条件，再做 advantage-conditioned
   flow-matching 微调。

所有训练数据均由仿真环境自动生成，不依赖人工纠错。仓库只保存可复现代码、配置、
启动器、测试与实验结论；数据、权重、checkpoint、视频和 TensorBoard 日志不进入 Git。

## 实验结论

统一使用历史 Goal-9 K=5 协议，每个模型运行两次、每次 50 条轨迹。算法结论只看
`success_at_end`，`success_once` 仅用于诊断：

| 模型 | 两次各 50 条 | 合并成功率 | 相对 SFT |
| --- | --- | ---: | ---: |
| π0.5 SFT | 33/50、34/50 | **67/100（67%）** | 基线 |
| PPO step-40 | 42/50、43/50 | **85/100（85%）** | **+18pp** |
| CFG epoch-5 | 36/50、33/50 | **69/100（69%）** | **+2pp** |

最终结论：PPO 在该任务上取得大幅提升；优势条件 CFG 取得小幅提升。两条路线均完成了
从数据、训练、checkpoint 到统一评测的闭环。

评测协议：K=5、5 个 denoise steps、320 步 horizon、50 个 fixed reset states、
`env.seed=0`、Flow-SDE noise level 0.3。SFT/PPO 数字为冻结历史结果，CFG 使用相同
协议补测；不要与仓库内其他 ordered-state 或 stable-success 诊断协议混合。

## 方法一：Flow-SDE + PPO

π0.5 原始 Flow Matching 策略生成 10 步 action chunk，环境只执行前 5 步后重新规划。
为了获得可用于 PPO 的概率密度，rollout 使用 Flow-SDE，在每个去噪转移上构造高斯
随机变量并保存旧策略 log-prob、Value、reward 和 done。

对同一个采样转移计算：

```text
ratio = exp(log π_new - log π_old)
TD residual = r + γ V_old(s') - V_old(s)
GAE = δ + γ λ A_next
return target = V_old + GAE
```

策略使用 PPO clipped objective；Value Head 使用固定 return target、Huber loss 和
value clipping。Goal-9 主配置：

| 配置 | 数值 |
| --- | ---: |
| 并行环境 | 16 |
| rollout epochs | 2（每个外层 step 共 32 条轨迹） |
| PPO update epochs | 3 |
| global / micro batch | 256 / 32 |
| action expert LR | 1e-6 |
| Value Head LR | 1e-4 |
| GAE γ / λ | 0.99 / 0.95 |
| 主训练预算 | 50 个 rollout-update cycles |

训练入口：

```bash
bash task9_ft/run_train.sh smoke
bash task9_ft/run_train.sh pilot
bash task9_ft/run_train.sh main
```

从完整 checkpoint 恢复：

```bash
RESUME_DIR=/path/to/global_step_N bash task9_ft/run_train.sh resume runner.max_steps=70
```

评测：

```bash
TOTAL_NUM_ENVS=50 bash task9_ft/run_eval.sh baseline
TOTAL_NUM_ENVS=50 bash task9_ft/run_eval.sh /path/to/full_weights.pt
```

## 方法二：ValueNet、局部 Advantage 与 CFG

### 1. 自主采集与格式转换

冻结官方 SFT，在 50 个官方初始状态上各运行 8 个独立动作噪声 seed：

```text
50 reset states × 8 repeats × 320 steps = 400 episodes / 128,000 frames
```

原始 pickle 每条对应一个完整 episode，关键时序关系为：

```text
observations: T + 1
actions:      T
transition t = observations[t] + actions[t] + infos/reward/done[t+1]
```

`observations[320]` 没有对应动作，只用于终止审计，不写入 LeRobot policy row。转换后
使用 `(episode_index, frame_index)` 作为 Return、Value prediction 和 Advantage
sidecar 的稳定复合主键。

采集：

```bash
bash task9_recap/scripts/collect_goal9.sh smoke
bash task9_recap/scripts/collect_goal9.sh pilot
bash task9_recap/scripts/collect_goal9.sh main
```

转换器及严格校验器位于 `task9_recap/tools/convert_raw_to_lerobot.py` 和
`task9_recap/tools/validate_raw_rollouts.py`。数据划分为：

| Split | Episodes | Frames | 用途 |
| --- | ---: | ---: | --- |
| value_train | 300 | 96,000 | ValueNet 训练 |
| value_val | 50 | 16,000 | ValueNet checkpoint 选择 |
| holdout | 50 | 16,000 | 选模后用于 Advantage/Policy 数据 |

### 2. Monte Carlo Return 监督

每个普通步骤 reward 为 -1；stable-success episode 最后一步 reward 为 0；失败
episode 最后一步 reward 为 -320。使用 `γ=1`：

```text
G_t = r_t + G_{t+1}
```

成功轨迹 Return 范围为 `[-319, 0]`，失败轨迹为 `[-639, -320]`，全局归一化为：

```text
target_value = G_t / 639 ∈ [-1, 0]
```

生成 Return：

```bash
bash task9_recap/scripts/compute_returns_goal9.sh
```

### 3. 独立分布式 ValueNet

ValueNet 输入两路有效图像和任务文本，不输入 proprio state、action 或 frame index：

```text
SigLIP2-so400m（冻结）
  → fresh 1152→640 multimodal projection
  → Gemma3-270M（训练）
  → gemma_1m Value Expert + learned CLS
  → 201-bin distribution over [-1, 0]
```

连续 Return target 线性投影到相邻两个 bin，使用 two-hot categorical cross entropy；
推理 Value 为分布期望 `Σ p_i z_i`，而不是 argmax bin。

正式配置：global batch 64、micro batch 4、每 epoch 1500 updates、5 epochs、共 7500
updates。ValueNet 最终选择 `global_step_7500`：全帧 expected-value MAE 0.113434，
相对 train-mean 常数基线改善 51.92%，frame-0 success AUC 0.852431。

训练入口：

```bash
bash task9_recap/scripts/train_value_overfit_smoke_goal9.sh
bash task9_recap/scripts/train_value_goal9.sh
```

### 4. N=50 局部 Advantage

对每个状态取 `k=min(50, T-t)`：

```text
A_t = normalized_reward_sum(t:k) + γ^k V(o_{t+k}) - V(o_t)
```

越过 episode 尾部时令 bootstrap Value 为 0，禁止读取下一条轨迹。合并 128,000 个
连续 Advantage，使用统一 70 分位阈值 `0.0269510758`，top 30% 为 positive：

```text
positive = 38,400
negative = 89,600
```

生成入口：

```bash
bash task9_recap/scripts/generate_value_predictions_goal9.sh --help
bash task9_recap/scripts/evaluate_value_checkpoints_goal9.sh --help
bash task9_recap/scripts/compute_advantages_goal9.sh --help
```

### 5. Advantage-conditioned policy fine-tuning

Policy target 仍是原 rollout 的 10-step action chunk，loss 仍是 Flow Matching；
positive/negative 只是动作生成条件，因此这一步属于 reward-informed conditional IL，
不是 PPO。每条 320-step episode 只保留 311 个完整 action-window anchor，共 124,400
个训练 anchor。

CFG 正式训练使用 global batch 64、5 个 nominal mixture epochs，共 9,715 optimizer
updates；初始化始终是原始 SFT checkpoint，而不是 PPO checkpoint。

```bash
bash task9_recap/scripts/smoke_goal9_cfg_r1.sh
bash task9_recap/scripts/train_goal9_cfg_r1.sh
bash task9_benchmark/scripts/evaluate_cfg_legacy50x2.sh
```

## 环境与资产

推荐单卡 H20 级别 GPU。安装 RLinf 的 OpenPI + LIBERO 环境：

```bash
bash requirements/install.sh embodied --model openpi --env libero
```

本项目启动器默认使用仓库根目录下的 `.venv-openpi-libero`，并要求：

```text
checkpoints/RLinf-Pi05-LIBERO-SFT/
task9_recap/artifacts/pretrained/gemma-3-270m/
task9_recap/artifacts/pretrained/siglip2-so400m-patch14-224/
```

这些第三方模型不随仓库分发。ValueNet 资产只服务独立 critic，不改变 π0.5 baseline。
缓存默认写入 `task9_recap/cache/`；DataLoader IPC socket 使用 `/tmp/t9v`、`/tmp/t9a`
和 `/tmp/t9c`，避免深层 NAS 路径超过 Linux AF_UNIX 长度限制。

## 代码结构

```text
task9_ft/             PPO 配置、训练/评测启动器、指标汇总
task9_recap/configs/  采集、Return、ValueNet、Advantage、CFG 配置
task9_recap/scripts/  fail-closed 分阶段启动器
task9_recap/tools/    转换、校验、选模、发布与诊断工具
task9_recap/tests/    数据与训练基础设施回归测试
task9_benchmark/      统一评测协议和结果汇总工具
rlinf/...             ValueNet/CFG 数据与 worker 的核心实现
```

关键新增实现包括：

- `rlinf/data/datasets/recap/value_model.py`
- `rlinf/data/datasets/recap/cfg_model.py`
- `rlinf/models/embodiment/value_model/`
- `rlinf/models/embodiment/openpi_cfg/`
- `rlinf/workers/sft/fsdp_value_sft_worker.py`
- `rlinf/workers/sft/fsdp_cfg_worker.py`

## 测试

无需模型权重的 CPU 回归测试：

```bash
python -m pytest task9_recap/tests task9_benchmark/tests \
  tests/unit_tests/test_openpi_cfg_norm_stats_path.py
```

GPU smoke、数据 preflight 和正式 launcher 均采用 fail-closed 设计：输入数据、sidecar、
checkpoint identity、归一化统计或协议字段不一致时，在训练前直接退出。

## 限制

- 这是固定 Goal-9 与固定官方 reset-state 集合上的单任务提升，不代表跨任务泛化。
- ValueNet 学到的是冻结 SFT 行为分布下的 `V^π(o)`，不是最优 Value，也不是 `Q(o,a)`。
- CFG 的 +2pp 小于 PPO 的 +18pp；需要更多任务与独立 seed 才能比较算法普适性。
- checkpoint、原始轨迹和视频体积约数百 GB，均由 `.gitignore` 排除。

## 致谢与许可

代码建立在 RLinf、OpenPI/π0.5、LIBERO 及其依赖项目之上。上游 RLinf 说明保存在
其[官方仓库](https://github.com/RLinf/RLinf)。本仓库沿用上游 Apache-2.0 License；
使用模型与数据时还需遵守各自许可证。
