# CS336 Spring 2025 Assignment 5: Alignment

For a full description of the assignment, see the assignment handout at
[cs336_spring2025_assignment5_alignment.pdf](./cs336_spring2025_assignment5_alignment.pdf)

We include a supplemental (and completely optional) assignment on safety alignment, instruction tuning, and RLHF at [cs336_spring2025_assignment5_supplement_safety_rlhf.pdf](./cs336_spring2025_assignment5_supplement_safety_rlhf.pdf)

If you see any issues with the assignment handout or code, please feel free to
raise a GitHub issue or open a pull request with a fix.

## Setup

As in previous assignments, we use `uv` to manage dependencies.

1. Install all packages except `flash-attn`, then all packages (`flash-attn` is weird)
```
uv sync --no-install-package flash-attn
uv sync
```

2. Run unit tests:

``` sh
uv run pytest
```

---

## CS336作业五（从原理到 PyTorch 实现）

这篇文章会给你三件可以直接拿去用的东西：

1. 一张完整的作业五算法地图：SFT -> EI -> DPO -> GRPO。
2. 每个算法在这个项目里的代码落点、输入输出张量语义、损失函数形状和训练循环细节。
3. 工程视角的关键实现点：vLLM 采样和训练模型如何协同，梯度累积如何落地，为什么会有看似小但影响很大的配置细节。

如果你已经在跑这份仓库，但感觉“我会调参，不会解释原理”，或者“我懂公式，不知道代码为什么这么写”，这篇就是给你的。

## 先看一个最小可运行心智模型

先别急着看公式，先看训练主线。这个仓库的训练入口非常清晰：

- SFT 入口：[train_sft.py](train_sft.py)
- EI 入口：[train_ei.py](train_ei.py)
- DPO 入口：[train_dpo.py](train_dpo.py)
- GRPO 入口：[train_grpo.py](train_grpo.py)

四个入口结构几乎一致：

1. 读配置。
2. 初始化 vLLM（用于生成和评估）。
3. 初始化 PyTorch 训练模型（用于反向传播更新参数）。
4. 构建 Trainer，进入训练循环。

这就解释了一个工程设计选择：

- 训练模型负责 forward/backward/optimizer.step。
- vLLM 实例负责高吞吐 rollout 和评估生成。
- 每轮关键节点把最新策略权重同步到 vLLM。

对应实现在 [cs336_alignment/vllm_utils.py](cs336_alignment/vllm_utils.py) 里，核心函数是 load_policy_into_vllm_instance。

## 数据和 token 对齐：所有算法都共用的一层抽象

在这个项目里，很多算法虽然名字不同，但都依赖同一套 token 对齐工具：

- 数据预处理入口：[preprocess.py](preprocess.py)
- 统一 token 化实现：[cs336_alignment/algs/utils.py](cs336_alignment/algs/utils.py)

关键函数 tokenize_prompt_and_output 做了三件事：

1. 分别 tokenize prompt 和 output。
2. 拼接后构建 response_mask（prompt 部分是 False，response 部分是 True）。
3. 右移构造自回归训练输入：
	- input_ids = full[:, :-1]
	- labels = full[:, 1:]
	- response_mask = response_mask[:, 1:]

这一步决定了后续所有 loss 都只在 response token 上计算，而不是把 prompt token 也当作监督目标。

### 直观代码注释版

```python
# prompt: "题目..."
# output: "推理过程 + 答案"
combined = prompt_ids + output_ids

# 只在输出段监督
mask = [0] * len(prompt_ids) + [1] * len(output_ids)

# 自回归右移
input_ids = combined[:-1]
labels = combined[1:]
response_mask = mask[1:]
```

这套接口在 SFT、DPO、GRPO 中都反复出现，是你读懂训练细节的第一把钥匙。

## 奖励函数和评估：为什么“格式正确”也很重要

评估入口在 [cs336_alignment/eval.py](cs336_alignment/eval.py)。

它使用 r1_zero_reward_fn 统计：

- answer_correct
- format_correct
- reward_1
- formatted_but_answer_wrong

这不是“多打几个日志字段”这么简单，它体现了推理模型训练中的一个现实：

- 先学会按约定格式输出（例如标签包裹）。
- 再把答案正确率推上去。

奖励函数具体实现较长，位于 [cs336_alignment/drgrpo_grader.py](cs336_alignment/drgrpo_grader.py)。它包含数学答案解析与归一化逻辑，用于提高判分鲁棒性。

## SFT：所有对齐算法的起点

SFT 核心实现位于 [cs336_alignment/algs/sft.py](cs336_alignment/algs/sft.py)。

### 原理

SFT 本质上是条件语言建模：最大化参考答案 token 的对数似然。

在 response token 上，目标可写作：

$$
\max_\theta \sum_t \log \pi_\theta(y_t \mid x, y_{<t})
$$

实现上等价于最小化负对数似然。

### 代码里怎么落地

sft_microbatch_train_step 逻辑非常干净：

1. 用 masked_normalize 在 response_mask 为 1 的 token 上聚合 log_probs。
2. 取负号得到 loss_unscaled。
3. 除以 gradient_accumulation_steps 得到 loss_scaled。
4. 直接 backward。

这意味着梯度累积不是外层“手动平均梯度”，而是每个 micro-batch 先做缩放，再累积到参数梯度。

### 训练循环关键点

- 梯度裁剪：clip_grad_norm_。
- 学习率更新：update_learning_rate。
- 定期把 policy 同步到 vLLM 后做 sample + evaluate。

这三步在 [cs336_alignment/algs/sft.py](cs336_alignment/algs/sft.py) 训练循环中都能看到。

## EI：把“筛选高奖励样本”嵌进 SFT

EI 实现在 [cs336_alignment/algs/ei.py](cs336_alignment/algs/ei.py)。

如果用一句话概括 EI：

先让当前策略采样一批答案，只保留奖励为 1 的样本，再对这些样本继续做 SFT。

### 代码流程对应

1. get_ei_batch 采样 prompt，并按 num_responses_per_prompt 复制。
2. 用 vLLM 生成 responses。
3. compute_rewards_from_responses 计算奖励。
4. filter_by_reward 保留 reward == 1 的样本。
5. 对筛选后的数据执行 sft_train_step。

从优化视角看，它是“策略诱导数据重加权”的简化版本：

- 好样本被保留并反复强化。
- 差样本被丢弃，不参与梯度更新。

这类方法训练起来通常更稳定，但也更依赖 reward 设计质量。

## DPO：不训练奖励模型，直接做偏好优化

DPO 主要在 [cs336_alignment/algs/dpo.py](cs336_alignment/algs/dpo.py)。

### 核心思想

对同一个 prompt，给定 chosen 和 rejected 两个回复，DPO 优化目标是让策略模型相对参考模型更偏向 chosen。

常见写法：

$$
\mathcal{L}_{DPO} = -\log \sigma\left(\beta\left[(\log \pi_\theta(y^+\mid x)-\log \pi_\theta(y^-\mid x))-(\log \pi_{ref}(y^+\mid x)-\log \pi_{ref}(y^-\mid x))\right]\right)
$$

### 代码实现要点

compute_dpo_loss_from_log_probs 做了完全同构的计算：

1. 先把 token 级 log_probs 按 response_mask 求和成序列级分数。
2. 计算 policy_logratios 与 ref_logratios。
3. logits = beta * (policy_logratios - ref_logratios)。
4. loss = -logsigmoid(logits)。

数据集结构使用 DPOPreferenceDataset，支持 prompt/chosen/rejected 或 question/chosen/rejected 两类字段。

### 工程细节

- 参考模型 model_ref 固定为 eval 模式，且 requires_grad=False。
- 只更新 policy 模型参数。
- 与 SFT 一样使用梯度累积和梯度裁剪。

## GRPO：组归一化优势 + 可选 clip 目标

GRPO 实现在 [cs336_alignment/algs/grpo.py](cs336_alignment/algs/grpo.py)。

它是作业五中最容易“公式看懂，代码写错”的部分。

### 第一步：group normalized rewards

compute_group_normalized_rewards 对每个 group_size 分组：

1. 计算组内均值。
2. 可选除以组内标准差（加 advantage_eps 防止除零）。

得到的就是 advantage（或去均值后的奖励信号）。

### 第二步：三种 policy gradient loss

compute_policy_gradient_loss 支持三种模式：

1. no_baseline
2. reinforce_with_baseline
3. grpo_clip

其中 grpo_clip 是最接近 PPO 风格约束的目标：

- ratio = exp(policy_log_probs - old_log_probs)
- unclipped = -A * ratio
- clipped = -A * clip(ratio, 1-c, 1+c)
- token loss = max(unclipped, clipped)

### 第三步：mask + microbatch 反向传播

grpo_microbatch_train_step 流程：

1. 先按 loss_type 生成 token-level loss。
2. masked_mean 只在 response token 上取均值。
3. 再按 gradient_accumulation_steps 缩放并 backward。

### 第四步：rollout -> old_log_probs -> update

GRPOTrainer.grpo_train_step 是完整闭环：

1. 采样问题。
2. 用 vLLM rollout。
3. 计算奖励和优势。
4. 用当前模型无梯度计算 old_log_probs。
5. 多步微批训练更新策略。

这个顺序非常关键。old_log_probs 一旦和 rollout 不同步，clip 比率就会失真。

## 一些非常实用的代码阅读注释

### 1. 为什么 response_mask 要右移后再用

因为 labels 已经是右移后的 next-token 目标。若 mask 不右移，会把“当前 token 属于 prompt 还是 response”的对齐关系打乱。

### 2. 为什么 loss 在 microbatch 里先除 accumulation steps

这样每个 microbatch 的梯度贡献是平均后的，累积完成后等价于大 batch 梯度，避免梯度量级随累积步数线性放大。

### 3. 为什么训练和生成分两个引擎

vLLM 生成吞吐高、缓存友好，但训练反向传播要走标准 PyTorch。两者分离再同步权重，是 RLHF/对齐训练里很常见的工程折中。

### 4. 一个容易忽略的配置细节

配置解析基类 [cs336_alignment/base_config.py](cs336_alignment/base_config.py) 默认会忽略未知字段。

这意味着如果 JSON 写了 dataclass 里不存在的键，程序不会报错，而是静默忽略。调参时建议重点核对“配置键名是否与 dataclass 字段一致”。

## 结语：把这份作业当作一套可复用的对齐脚手架

如果只把作业五当“交作业”，你会得到几个能过测试的函数。

如果把它当作对齐训练脚手架，你会得到一条可复用路线：

- 用 SFT 建立基础行为。
- 用 DPO 注入偏好信号。
- 用 EI 做高奖励样本自举。
- 用 GRPO 做稳定策略优化。

这条路线的价值不在于某个公式有多新，而在于你能把“数学目标 -> 张量实现 -> 工程训练循环 -> 评估闭环”完整打通。打通一次，后面换模型、换数据、换奖励函数，本质都是同一个问题。

