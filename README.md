# Permutation-Aware GRPO for Robust LLM-as-Judge

*A Controlled Study of Global Advantage, Local Correction, and Consistency Rewards*

## Project Overview

把两份回答交换位置，Judge 还能选对同一份回答吗？我们固定模型、数据与更新预算，比较五种 GRPO 训练方法，追踪局部优势、跨排列优势和一致性奖励如何影响换序判断。

| 基座 | 训练方法 | 训练回答对 | 训练 Rollout | H800 训练时间 | 公开评测对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B-Instruct | 5 | 997 | 79,760 | 50.51 小时 | 3,605 |

**Global-only 在三个公开评测分组的 CCA 均居五个训练臂首位。** 相比 Vanilla GRPO，JudgeBench GPT、JudgeBench Claude 和 RewardBench 分别提高 **9.14、9.63、4.72 个百分点**。ALC 在四个整体分组都改善了 EIS 的 CCA，四组均低于 Global-only。PA-NoGate 在开发集净领先 Global-only 两题，在三个公开组的 CCA 均落后。

[技术报告](research/five_arm_judge/FINAL_REPORT.md) · [完整结果](research/five_arm_judge/RESULTS.md) · [各领域与一致率](research/five_arm_judge/DOMAIN_RESULTS.md) · [复现说明](research/five_arm_judge/README.md) · [简历项目](research/five_arm_judge/RESUME_PROJECT.md)

## Motivation & Related Work

交换回答顺序会改变金标字母。固定选择 A 的 Judge 每题可猜对一次，平均准确率为 50%，双序均正确率（CCA）和底层回答一致率均为 0。

```mermaid
flowchart LR
    Pair["同一原题与正负回答"] --> AB["AB · 正例在 A<br/>Local 组 · 8 条 rollout"]
    Pair --> BA["BA · 正例在 B<br/>Local 组 · 8 条 rollout"]
    AB --> Global["Global 组 · 同题 16 条 rollout"]
    BA --> Global
```

| 设计 | J4R / EIS-GRPO | PA-GRPO |
| --- | --- | --- |
| 共同基础 | 将两个换序提示视为等价初始状态，在同题内跨排列估计 Global Advantage | 将换序提示组成 Permutation Group，统一估计跨排列优势 |
| 额外机制 | 加入 Local Advantage，为较弱排列中相对优秀的采样提供局部信号 | 加入底层选择一致性奖励，并对低方差组门控 |
| 研究动机 | J4R 表 2 在 $G=32$ 设置下报告 JudgeBench Acc. 从仅用全局优势的 49.14 升至 EIS 的 56.86 | 在奖励层直接鼓励同题换序后选择同一个底层答案 |

两篇论文的数字使用各自的模型、数据和评测设置。[J4R `3.2、`5.2、附录 D.1](https://arxiv.org/html/2505.13346v3) · [PA-GRPO `3.3–3.4](https://aclanthology.org/2026.acl-long.1621/)

我们的原始假设是：两个排列的平均奖励相差越大，较弱排列中的相对优质采样越需要局部修正。ALC 据此使用同题的标准化均值差来决定局部权重，检验自适应修正能否改善固定权重 EIS 的正确率和换序鲁棒性。

## Methods & Controlled Ablation

有效正确、有效错误、无效输出的基础奖励分别为 **+1.3、−0.7、−1.3**。$A_g$ 在同题两个排列合计 16 条 rollout 上标准化，$A_l$ 在一个排列的 8 条上标准化。两者使用总体标准差，分母加 $\epsilon=10^{-6}$，标准差为零的组显式置零。

| 臂 | Reward | Advantage | 对照问题 |
| --- | --- | --- | --- |
| M1 Vanilla GRPO | 基础奖励 | $A_l$ | RQ1：与冻结基座相比，训练怎样改变换序表现？ |
| M2 Global-only | 基础奖励 | $A_g$ | RQ2：与 M1 相比，联合两个排列有何收益？ |
| M3 EIS | 基础奖励 | $A_g + A_l$ | RQ3：与 M2 相比，额外的局部项有何作用？ |
| M4 ALC | 基础奖励 | $A_g + \lambda A_l$ | RQ4 / RQ5：能否改善 M3，或超过 M2？ |
| M5 PA-NoGate | 基础奖励 + 一致性项 | 总奖励的 $A_g$ | RQ6：相对 M2，一致性奖励有无额外收益？ |

$$
\lambda=\min\!\left(1,\frac{|\mu_{\rm AB}-\mu_{\rm BA}|}{\sigma_g+\epsilon}\right)
$$

M0 是冻结基座。M5 是基于本项目奖励的受控 NoGate 变体。配对槽两侧均有效时，选中同一底层回答各加 1，选中不同回答各减 1。任一侧无效时一致性项为 0。[实际优势实现](research/five_arm_judge/permstudy/advantages.py) · [五臂配置](research/five_arm_judge/config/five_arms.json)

## Training Data Construction

```mermaid
flowchart LR
    Q["MATH / ReClor 训练题"] --> G["Qwen / Llama<br/>多候选生成"]
    G --> V["答案验证与证据复核<br/>正确结论、核心推理、决定性错误"]
    V --> M["同题匹配<br/>来源方向、长度、格式"]
    M --> P["冻结 997 对<br/>展开 AB / BA"]
    S["训练、开发及预留终评<br/>校验题号与已知题族交集"] -.-> P
```

| 来源 | 训练 | 开发 | 独立终评预留 | 训练生成器方向（QQ / LL / QL / LQ） |
| --- | ---: | ---: | ---: | ---: |
| MATH | 253 | 111 | 120 | 125 / 126 / 1 / 1 |
| ReClor | 744 | 142 | 120 | 217 / 216 / 156 / 155 |
| 合计 | 997 | 253 | 240 | 342 / 342 / 157 / 156 |

生成器方向按**正例在前**记。正负绝对长度差均值 **14.55 tokens**，中位数 **12**，最大 **50**。配对时同时控制可见格式，目的是减少 Judge 通过来源和排版猜标签的机会。当前对照共用一份匹配数据，因此匹配本身带来的增益仍需单独消融。正负侧使用机器验证与研究级 AI 内容复核支持，正式人工签署数为 0。240 道预留题已生成候选，合格回答对与终评成绩待完成。[数据与训练详情](research/five_arm_judge/FINAL_REPORT.md#数据与对照)

## Experimental Setup & Metrics

五臂共享同一基座、LoRA 初始化和题目批次。**Seed 42，LoRA rank 32 / alpha 64，学习率 $10^{-5}$，Actor KL 0.001。** 完整批含 8 题，尾批含 5 题。每臂完成 125 次更新、15,952 条 rollout。各臂独立 on-policy 采样，实际奖励分布可以不同。

六个模型使用相同的正确性提示词、greedy 解码、严格 A/B 解析和 512-token 输出上限。开发集 253 对，JudgeBench GPT / Claude 分别 350 / 270 对，RewardBench 使用 `filtered` 的 2,985 对。每对评 AB、BA 各一次，无效判断在准确率中计错。

| AB / BA 输出 | 底层行为 | CCA |
| --- | --- | --- |
| A / B | 两次选中正例 | 1 |
| B / A | 两次选中负例 | 0 |
| A / A 或 B / B | 固定选同一位置，换序后底层选择改变 | 0 |
| 任一无效 | 单独报告解析失败 | 0 |

以 $N$ 表示全部题对数，$N_v$ 表示双序均有效数。**CCA** 为双对数除以 $N$，**一致率**为双对与双错之和除以 $N$ 或 $N_v$，两个分母均有报告。**位置差值**为 AB 准确率减 BA 准确率。概览图的一致率使用全部题对。[分母与完整指标](research/five_arm_judge/DOMAIN_RESULTS.md)

## Evaluation Results

<!-- BEGIN CCA TABLE -->

|CCA|Dev (253)|JB GPT (350)|JB Claude (270)|RewardBench (2985)|
|---|---|---|---|---|
|Base|45.85%|26.86%|**32.22%**|58.22%|
|Vanilla|55.73%|27.43%|21.11%|68.07%|
|Global-only|58.89%|**36.57%**|30.74%|**72.80%**|
|EIS|42.29%|24.86%|15.93%|67.57%|
|ALC|58.10%|25.71%|26.30%|69.18%|
|PA-NoGate|**59.68%**|32.57%|28.15%|70.12%|

<!-- END CCA TABLE -->

![四组 CCA 与底层回答一致率](research/five_arm_judge/figures/overview.png)

### In-domain & Related Tasks

开发集上，Global-only 相对基座的 CCA 从 MATH 的 **67.57% 升到 70.27%**，从 ReClor 的 **28.87% 升到 50.00%**。ALC 在 ReClor 达到 52.82%，在 MATH 为 64.86%。外部两个 Math 组同样有收益，Global-only 在 GPT / Claude Math 分别达到 **57.14% / 47.06%**，基座为 42.86% / 29.41%。在 GPT Reasoning，Global-only 的 CCA 从 19.39% 升到 35.71%，全对与双错合计的换序一致率从 34.69% 升到 61.22%。这些结果说明收益随任务分组变化，开发集基座分数也受题目与候选回答构成影响。[按领域的全量指标](research/five_arm_judge/DOMAIN_RESULTS.md)

### Cross-domain Generalization

![内部数学与逻辑、JudgeBench 数学和推理，以及跨领域分组的 CCA](research/five_arm_judge/figures/domains.png)

在仅有 **31 对**的 Claude Coding 上，基座 CCA 为 25.81%，五个训练臂均为 3.23%–6.45%。GPT Coding 则出现多臂改善。RewardBench 的 Reasoning 同时含数学和代码，Chat、Chat Hard 与 Safety 扩展到其他评价维度。项目提示词只要求判断正确性，部分金标还包含安全或偏好标准。RewardBench 的项目分数按统一双序协议计算，和官方榜单的总分口径不同。[RewardBench 四类与权重](research/five_arm_judge/RESULTS.md#rewardbench-按原子集权重计算的平均准确率)

### Position Bias

![JudgeBench Claude 的两次都对、都错、固定选 A 或 B 及无效对](research/five_arm_judge/figures/swap_behavior.png)

EIS 在 Claude 组的 AB / BA 准确率为 **17.41% / 92.59%**，位置差值为 **−75.19 个百分点**（按原始计数计算）。两序平均准确率为 55.00%，其中 **207/270** 对两次都选 B，CCA 仅 **15.93%**。ALC 将该组固定选 B 降到 155 对，但 GPT 组从 206 对增至 208 对。Claude 整组里，Global-only 的 CCA 在训练臂中最高，仍低于冻结基座的 32.22%。

## Mechanistic Analysis

### What cross-order grouping recovers

如果一题 AB 八条全对、BA 八条全错，两个局部分组各自恒定，Vanilla 的优势为零。合并后，全局奖励均值为 0.3、标准差为 1，Global-only 的两序优势分别为 $\pm 1/(1+\epsilon)$。真实训练日志中，Vanilla 与 Global-only 的最终优势非近零率分别为 **19.96% / 72.12%**（近零判定 $|A|<10^{-6}$）。该比例描述响应级信号覆盖，参数更新还受梯度、KL 和优化器影响。

### What adding Local Advantage changes

$$
A_g=
\underbrace{\frac{r-\mu_p}{\sigma_g+\epsilon}}_{W}
+
\underbrace{\frac{\mu_p-\mu_g}{\sigma_g+\epsilon}}_{B},
\qquad
A_g+wA_l=B+\left(1+w\frac{\sigma_g+\epsilon}{\sigma_p+\epsilon}\right)W
$$

当局部方差非零时，增加 $w$ 只放大序内残差 $W$；序间均值偏移 $B$ 的系数仍为 1。若 $\sigma_p=0$，该排列的 $W$ 与 $A_l$ 皆为零；若 $\sigma_g=0$，整题各项皆为零。公式对 AB/BA 对称，无法推出更新会偏向 A 还是 B。[推导、零方差和日志边界](research/five_arm_judge/FINAL_REPORT.md#与实际训练代码对照的优势分解)

![Global-only、ALC 与 EIS 的优势 RMS 和定点 CCA](research/five_arm_judge/figures/local_weight.png)

Global-only、ALC、EIS 的实际平均局部权重依次为 **0 / 0.555 / 1**，最终优势 RMS 为 **0.849 / 1.013 / 1.150**。四个整体组的 CCA 和全对分母一致率均按上述顺序下降。ALC 逐题加权，且 45.84% 的权重饱和到 1；这三次独立训练的观测同时受到优势组成、整体尺度和采样分布影响。细分组存在例外，例如开发 ReClor 上 ALC 的 CCA 高于 Global-only。

### Training reward and held-out performance

![训练基础奖励的滚动变化与末步外部 CCA](research/five_arm_judge/figures/training_vs_evaluation.png)

<!-- BEGIN TRAINING TABLE -->

|方法|平均基础奖励|单次判断正确率|双序均对|一致率 · 全部槽|
|---|---|---|---|---|
|Global-only|0.4712|58.63%|29.12%|40.84%|
|EIS|0.5025|60.19%|34.80%|49.01%|
|ALC|0.5327|61.74%|39.00%|54.19%|

<!-- END TRAINING TABLE -->

EIS 和 ALC 的训练奖励均高于 Global-only，外部 CCA 均低于它。训练曲线聚合了各臂在不同题目、不同更新下的随机 rollout，外部结果来自末步模型对固定样本的 greedy 判断。过度适应训练分布是待验证的解释。[逐步日志汇总](research/five_arm_judge/results/TRAJECTORY_METRICS.csv)

### Consistency reward in PA-NoGate

![领取正一致性奖励的双对与双错槽，以及相对 Global-only 丢失的双对](research/five_arm_judge/figures/pa_consistency.png)

| 同槽判断组合 | 一致性项 | 每条总奖励 |
| --- | ---: | --- |
| 双对 | +1 | +2.3 / +2.3 |
| 双错 | +1 | +0.3 / +0.3 |
| 一对一错 | −1 | +0.3 / −1.7 |

双错槽占获得正一致性奖励的 **29.73%**。在 RewardBench，相比 Global-only，PA-NoGate 丢失 134 个原双对并新增 54 个双对；丢失中 90 个变成固定位置、40 个出现无效判断、4 个变成双错。按题干聚类的配对 bootstrap 给出 PA 相对 Global-only 的 CCA 差值：GPT **−4.00 pp** [−7.71, −0.29]，Claude **−2.59 pp** [−5.93, +0.37]，RewardBench **−2.68 pp** [−3.58, −1.79]。这些数据说明分数差如何形成，奖励项造成退化的因果机制仍待检验。[配对差值与结果](research/five_arm_judge/RESULTS.md)

## Discussion & Hypothesis Revisit

**重审 ALC。** 当一题的有效奖励只有 −0.7 和 +1.3、两类都出现时，全局均值严格落在两者之间，正确 rollout 的全局优势为正，错误 rollout 的全局优势为负。此条件下，局部修正的作用主要是改变罕见和常见采样的相对权重。无效输出引入第三档奖励，上述符号结论限于二值情形。相同回报的全题则没有上述非零信号。

**Reverse ALC** 可定义为 $A_g+(1-\lambda)A_l$，在两序均值差大时减弱局部放大。当均值相同且两个局部标准差也相同时，加局部项近似只放大整体 Advantage。$\lambda$ 衡量的是奖励均值差相对于整题标准差的大小，会受采样与题目影响。该变体尚未训练。

| 问题 | 本轮证据 |
| --- | --- |
| RQ1 · RL 能否改善换序表现？ | 部分分组改善。Claude 整体与 Coding 保留基座更强的反例。 |
| RQ2 · Global 相对 Vanilla 呢？ | 开发集与三个公开整体组的 CCA 均提高。 |
| RQ3 · 固定加入 Local 呢？ | EIS 在四个整体组的 CCA 均低于 Global-only。 |
| RQ4 / RQ5 · ALC 的自适应修正呢？ | 四个整体组的 CCA 均高于 EIS、低于 Global-only；固定中间权重对照仍缺。 |
| RQ6 · 加入显式一致性奖励呢？ | PA-NoGate 在开发集略领先，在三个公开组的 CCA 均落后于 Global-only。 |

## Limitations & Future Work

| 当前限制 | 对应验证 |
| --- | --- |
| 单训练 seed，公开基准有潜在预训练接触 | 多 seed 重复核心对照；完成 240 道预留题的独立审核与终评 |
| 训练题以 ReClor 为主，标签来自研究级 AI 复核 | 提升独立人工复审覆盖；按题族、来源与难度报告 |
| 训练共用严格匹配数据，局部权重与优势尺度共同变化 | 比较普通/严格配对，以及固定权重、等 RMS、Reverse ALC |
| 本轮使用 PA-NoGate | 对照带门控实现与考虑正确性的一致性奖励 |

本轮实验属于探索性研究，训练数据权限维持 `HOLD_FOR_HUMAN_REVIEW`。[完整局限](research/five_arm_judge/LIMITATIONS_AND_FUTURE_WORK.md)

## Repository & Reproducibility

| 内容 | 入口 |
| --- | --- |
| 五臂实现与算法检查 | [优势计算](research/five_arm_judge/permstudy/advantages.py) · [训练适配](research/five_arm_judge/permstudy/trainer_advantage.py) · [CPU 测试](research/five_arm_judge/tests) |
| 历史配置与公开评测代码 | [五臂配置](research/five_arm_judge/config/five_arms.json) · [推理](research/five_arm_judge/evaluation/run_public.py) · [计分](research/five_arm_judge/evaluation/score.py) |
| 数据与图表复算 | [聚合结果](research/five_arm_judge/results/aggregate.json) · [逐步 CSV](research/five_arm_judge/results/TRAJECTORY_METRICS.csv) · [哈希清单](research/five_arm_judge/manifest.json) |
| 研究材料 | [结项报告](research/five_arm_judge/FINAL_REPORT.md) · [简历](research/five_arm_judge/RESUME_PROJECT.md) · [面试问答](research/five_arm_judge/INTERVIEW_QA.md) |

从仓库根目录运行以下命令可重绘图表并重建数值表。

```bash
python -m pip install matplotlib==3.11.2
python research/five_arm_judge/analysis/render_readme.py
python research/five_arm_judge/analysis/render_results.py
```

CPU 单测和归档复算命令见[复现说明](research/five_arm_judge/README.md)。历史训练使用 H800 80GB、CUDA 12.4、PyTorch 2.6.0、vLLM 0.8.5 和项目修改版 verl。公开包提供源码、脱敏配置和聚合结果。完整训练复跑还需受控语料、批次文件、原环境与权重。

## References

| 论文或项目 | 本实验用途 |
| --- | --- |
| [J4R / EIS-GRPO](https://aclanthology.org/2026.acl-long.67/) · [PA-GRPO](https://aclanthology.org/2026.acl-long.1621/) | 局部优势、跨排列优势与一致性奖励 |
| [MATH](https://arxiv.org/abs/2103.03874) · [ReClor](https://arxiv.org/abs/2002.04326) | 训练问题及领域内开发集 |
| [JudgeBench](https://arxiv.org/abs/2410.12784) · [RewardBench](https://arxiv.org/abs/2403.13787) | 公开外部评测 |
| [PA-GRPO 上游](https://github.com/ECNU-Text-Computing/PA-GRPO) · [verl](https://github.com/verl-project/verl) | 基础训练框架与原始运行说明 |
