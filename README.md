# LLM-as-Judge 的位置偏差与换序鲁棒性

本项目研究如何通过 GRPO 减少 LLM-as-Judge 在成对回答评测中的位置偏差。以 [J4R（EIS-GRPO）](https://arxiv.org/abs/2505.13346v3) 和 [PA-GRPO](https://aclanthology.org/2026.acl-long.1621/) 为基础，在统一训练条件下比较跨排列优势、局部优势和一致性奖励的作用，并提出自适应局部修正方法（Adaptive Local Correction，ALC）。

| 基座 | 训练方法 | 训练回答对 | Rollout 总数 | H800 训练时间 | 外部评测对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B-Instruct | 5 | 997 | 79,760 | 50.51 小时 | 3,605 |

[完整结果](research/five_arm_judge/RESULTS.md) · [领域指标](research/five_arm_judge/DOMAIN_RESULTS.md) · [技术报告](research/five_arm_judge/FINAL_REPORT.md) · [复现说明](research/five_arm_judge/README.md)

## 1. 研究背景

在 Pairwise Evaluation 中，交换两份回答的位置不应改变 Judge 对其正确性的判断。假设 AB 排列中正确回答位于 A，BA 排列中正确回答位于 B。一个始终选择 A 的 Judge 仍能取得 50% 的平均准确率，但双序一致率和双序均正确率（CCA）均为 0。因此，减少位置偏差需要同时关注判断正确性与换序稳定性。

J4R 和 PA-GRPO 都利用同一道题的不同排列进行强化学习，但对 Advantage 和 Reward 的处理有所不同。

| 机制 | J4R / EIS-GRPO | PA-GRPO |
| --- | --- | --- |
| 跨排列 Global Advantage | ✓ | ✓ |
| 排列内 Local Advantage | ✓ | — |
| 显式一致性奖励 | — | ✓ |
| 低方差门控 | — | ✓ |

J4R 将 AB 和 BA 视为等价初始状态，在全局优势上叠加局部优势。其附录 D.1 指出，当两个排列的奖励分布相差较大时，弱排列中的相对优秀采样可能被全局基准低估。原论文表 2 在 G=32 的设置下，加入 Local Advantage 后，JudgeBench Acc. 由 49.14 提高至 56.86。

PA-GRPO 则将不同排列组成 Permutation Group，通过跨排列优势和一致性奖励，鼓励模型在交换位置后选择同一底层回答。

两篇论文采用不同的实验条件。为了区分全局优势、局部修正和一致性奖励各自的贡献，本项目引入普通 GRPO 和 Global-only 两个对照，并在 EIS 的基础上提出 ALC：**如果弱排列中的优秀采样确实需要额外的局部修正，那么这种修正应随排列间的奖励差异增大，而非对所有题目使用固定权重。**

论文依据：[J4R §3.2、§5.2、附录 D.1](https://arxiv.org/html/2505.13346v3)；[PA-GRPO](https://aclanthology.org/2026.acl-long.1621/)。

## 2. 方法设计

### 2.1 Reward 与 Advantage

每道题构造 AB、BA 两个排列，各采样 8 次。基础奖励根据 Judge 输出的正确性与有效性确定：

| 输出 | Reward |
| --- | ---: |
| 有效且正确 | +1.3 |
| 有效但错误 | −0.7 |
| 无效 | −1.3 |

```mermaid
flowchart LR
    Pair["同一题目与正负回答"] --> AB["AB · 正例在 A<br/>Local Group · 8 条采样"]
    Pair --> BA["BA · 正例在 B<br/>Local Group · 8 条采样"]
    AB --> Global["Global Group · 16 条采样"]
    BA --> Global
```

设 p 为排列编号，i 为采样编号。Local Advantage 在同一排列内标准化，Global Advantage 则使用两个排列的联合奖励统计量：

```math
A_\ell=\frac{r_{pi}-\mu_p}{\sigma_p+\epsilon},\qquad
A_g=\frac{r_{pi}-\mu_g}{\sigma_g+\epsilon}
```

采用总体标准差，ε=10⁻⁶；恒定奖励组的优势置零。

### 2.2 五种训练方法

| 方法 | Reward | Advantage |
| --- | --- | --- |
| M1 Vanilla GRPO | 基础奖励 | $A_\ell$ |
| M2 Global-only | 基础奖励 | $A_g$ |
| M3 EIS | 基础奖励 | $A_g+A_\ell$ |
| M4 ALC | 基础奖励 | $A_g+\lambda A_\ell$ |
| M5 PA-NoGate | 基础奖励 + 一致性项 | 基于总奖励计算 $A_g$ |

**Vanilla GRPO。** 两个排列均参与训练，但独立计算优势。如果 Judge 始终选择 A，AB 全对、BA 全错，两个局部组的奖励方差均为零，位置偏差产生的奖励差异无法形成非零优势。M1 用于观察普通 GRPO 在换序数据增强下的表现。

**Global-only。** 将同一道题的 16 条采样合并计算优势，使两个排列之间的奖励差异得以保留。与 M1 的对照用于检验跨排列分组本身的作用。

**EIS。** 在 Global Advantage 上增加 Local Advantage，以强化弱排列中相对优秀的采样。例如，AB 七对一错、BA 一对七错时，Global 对所有正确采样赋予约 +1 的优势，而 EIS 将 BA 中唯一正确采样的优势提高至约 +3.646。这种额外加权可能有助于强化罕见的正确行为。

**ALC。** 根据两个排列的标准化奖励均值差，自适应调整局部优势权重：

```math
\lambda=\min\left(1,\frac{|\mu_{\rm AB}-\mu_{\rm BA}|}{\sigma_g+\epsilon}\right)
```

两序均值相同时，ALC 退化为 Global-only；标准化差距达到 1 时，ALC 等价于 EIS。与 EIS 和 Global-only 的对照分别用于检验自适应修正的效果和额外局部优势的必要性。

**PA-NoGate。** 在基础奖励中加入同槽两序的一致性奖励。两侧选择同一底层回答时各加 1，选择不同回答时各减 1；任一侧无效则一致性项为 0。随后对总奖励计算 Global Advantage，以检验显式一致性奖励的作用。本项目使用受控 NoGate 变体，原论文的低方差门控留待单独验证。

M0 为冻结基座。[优势实现](research/five_arm_judge/permstudy/advantages.py) · [五臂配置](research/five_arm_judge/config/five_arms.json)

## 3. 数据构建与实验设置

### 3.1 训练数据

训练题来自 MATH 和 ReClor。使用 Qwen、Llama 生成候选回答，验证最终答案和核心推理，并定位负例中的决定性错误。随后对同一道题的正负回答进行匹配。

```mermaid
flowchart LR
    Q["MATH / ReClor"] --> G["多候选生成"] --> V["正确性验证与复核"] --> M["长度、来源及格式匹配"] --> P["997 对 · AB / BA"]
```

除了位置，回答长度、生成器风格和排版也可能成为 Judge 猜测标签的依据。为减少这类非语义捷径，训练数据控制正负回答的长度和可见格式，并通过同生成器匹配和跨生成器方向平衡减少来源偏差。

| 来源 | 训练 | 开发 | 独立终评预留 | QQ / LL / QL / LQ |
| --- | ---: | ---: | ---: | ---: |
| MATH | 253 | 111 | 120 | 125 / 126 / 1 / 1 |
| ReClor | 744 | 142 | 120 | 217 / 216 / 156 / 155 |
| 合计 | 997 | 253 | 240 | 342 / 342 / 157 / 156 |

Q、L 分别表示 Qwen、Llama，正例来源在前。正负回答的绝对长度差平均为 14.55 tokens，中位数为 12，最大为 50。跨生成器方向的平衡主要来自 ReClor。标签经过机器验证和研究级 AI 复核，正式人工签署待完成；数据权限保持 `HOLD_FOR_HUMAN_REVIEW`。240 道预留题已生成候选，终评结果待补充。

### 3.2 训练与评测协议

| 配置 | 取值 |
| --- | --- |
| 基座 / 框架 | Qwen2.5-7B-Instruct / verl + LoRA |
| LoRA rank / alpha | 32 / 64 |
| 学习率 / Actor KL | 1e−5 / 0.001 |
| 每排列采样数 / 完整批大小 | 8 / 8 对 |
| 每臂更新次数 / Rollout | 125 / 15,952 |
| 随机种子 / GPU | 42 / H800 80GB |

五臂共享初始化、训练数据、题目顺序和更新预算，各自进行 on-policy 采样。公开评测统一采用正确性提示词、greedy 解码、严格 A/B 解析及 512-token 输出上限。开发集 253 对，外部使用 JudgeBench GPT（350 对）、JudgeBench Claude（270 对）和 RewardBench filtered（2,985 对）。

### 3.3 指标

| AB / BA 输出 | 判断行为 | 一致 | CCA |
| --- | --- | --- | --- |
| A / B | 双对 | ✓ | ✓ |
| B / A | 双错 | ✓ | — |
| A / A 或 B / B | 固定选位 | — | — |
| 任一无效 | 解析失败 | — | — |

平均准确率按全部单次判断计算；CCA 为双对数除以全部回答对数；一致率为双对与双错数之和除以全部回答对数。另报告以双序均有效对为分母的条件一致率和无效率。位置差值定义为 AB Accuracy − BA Accuracy，反映总体偏向 A 或 B 的程度。下文统一使用全部对或全部采样槽作为一致率分母。

## 4. 实验结果

### 4.1 整体表现

<!-- BEGIN CCA TABLE -->

|CCA|开发集 (253)|JudgeBench GPT (350)|JudgeBench Claude (270)|RewardBench (2985)|
|---|---|---|---|---|
|基座|45.85%|26.86%|**32.22%**|58.22%|
|Vanilla GRPO|55.73%|27.43%|21.11%|68.07%|
|Global-only|58.89%|**36.57%**|30.74%|**72.80%**|
|EIS|42.29%|24.86%|15.93%|67.57%|
|ALC|58.10%|25.71%|26.30%|69.18%|
|PA-NoGate|**59.68%**|32.57%|28.15%|70.12%|

<!-- END CCA TABLE -->

![四组 CCA 与底层回答一致率](research/five_arm_judge/figures/overview.png)

Global-only 在四个整体组的 CCA 和一致率均优于 Vanilla，三个外部组 CCA 分别提高 9.14、9.63、4.72 pp。ALC 在四组中均改善了 EIS，但仍低于 Global-only；PA-NoGate 在开发集略有优势，外部成绩则低于 Global-only。值得注意的是，Claude 整组的冻结基座仍优于全部训练方法。下面按领域拆分这一结果。

### 4.2 内部开发集与外部相关领域

表中为 **CCA / 一致率（%）**。

| 方法 | Dev MATH (111) | Dev ReClor (142) | GPT Math (56) | Claude Math (34) |
| --- | ---: | ---: | ---: | ---: |
| Base | 67.57 / 71.17 | 28.87 / 42.25 | 42.86 / 51.79 | 29.41 / 50.00 |
| Vanilla | 66.67 / 76.58 | 47.18 / 62.68 | 55.36 / 66.07 | 38.24 / 58.82 |
| Global-only | 70.27 / 75.68 | 50.00 / 69.01 | 57.14 / 64.29 | 47.06 / 73.53 |
| EIS | 67.57 / 72.97 | 22.54 / 31.69 | 46.43 / 55.36 | 35.29 / 50.00 |
| ALC | 64.86 / 70.27 | 52.82 / 72.54 | 50.00 / 60.71 | 47.06 / 70.59 |
| PA-NoGate | 68.47 / 73.87 | 52.82 / 71.13 | 46.43 / 58.93 | 47.06 / 70.59 |

**数学。** 内部 MATH 与 LiveBench Math 均涉及数学推理，但基座平均准确率分别为 81.53%（内部）、66.96%（GPT）和 54.41%（Claude）。内部回答对对当前 Judge 相对容易，训练的边际收益可能较小。外部数学组则在五种训练方法下均取得 CCA 提升，其中 Global-only 分别提升 14.28 和 17.65 pp。

这一结果与训练数据的匹配动机相符：减少非语义差异可能有利于学习可迁移的正确性判断方式。不过，实际 Judge 难度还受候选回答及错误类型影响，匹配策略本身的收益仍需独立消融。

| 方法 | GPT Reasoning (98) | Claude Reasoning (51) |
| --- | ---: | ---: |
| Base | 19.39 / 34.69 | 43.14 / 56.86 |
| Vanilla | 23.47 / 41.84 | 41.18 / 52.94 |
| Global-only | 35.71 / 61.22 | 49.02 / 70.59 |
| EIS | 22.45 / 37.76 | 35.29 / 45.10 |
| ALC | 20.41 / 34.69 | 43.14 / 62.75 |
| PA-NoGate | 23.47 / 38.78 | 43.14 / 60.78 |

**推理。** ReClor 侧重论证推理，LiveBench Reasoning 包含真假话、约束推理和空间推理等任务。Global-only 在 GPT Reasoning 上的平均准确率仅提高 3.06 pp，一致率却提高 26.53 pp；Claude Reasoning 的平均准确率下降 0.98 pp，一致率提高 13.73 pp，其中双错数由 7 增至 11。这说明换序稳定性和推理正确性需要分别评价。

ALC 在内部 ReClor 的 CCA 和一致率略高于 Global-only，但在两个外部 Reasoning 组均落后。这为后续分析训练分布适应与泛化之间的关系提供了线索。

### 4.3 跨领域泛化

![内部及外部各领域 CCA](research/five_arm_judge/figures/domains.png)

知识问答与代码评估并非本项目的直接训练任务。以下为 Base 与 Global-only 的 CCA / 一致率（%）：

| 子集 | 样本量 | Base | Global-only |
| --- | ---: | ---: | ---: |
| GPT Knowledge | 154 | 26.62 / 42.21 | 29.22 / 45.45 |
| Claude Knowledge | 154 | 30.52 / 44.81 | 25.97 / 39.61 |
| GPT Coding | 42 | 23.81 / 33.33 | 38.10 / 54.76 |
| Claude Coding | 31 | 25.81 / 38.71 | 6.45 / 19.35 |

Claude 整组的下降主要来自知识和编程任务，而数学与推理的双对数仍高于基座。GPT Coding 在五种训练方法下均有所改善，Claude Coding 的 CCA 却均降至 3.23%–6.45%。两个生成器组的题目构成、回答风格和错误分布不同，且编程样本较少，目前难以将差异归因于单一因素。

RewardBench 进一步覆盖对话、困难对话、安全与推理。Global-only 在四类的 CCA 均有所提高（分别由 79.05%、48.25%、75.41%、47.31% 提高至 91.34%、53.29%、78.92%、71.21%）。其中 Reasoning 混合数学和代码；部分对话与安全标签涉及偏好和安全标准，与本项目的正确性提示词存在目标差异，成绩用于统一双序协议下的对照，官方排行榜采用不同口径。

各方法的完整指标见[领域结果](research/five_arm_judge/DOMAIN_RESULTS.md)。

### 4.4 位置偏差

![JudgeBench Claude 的换序行为分布](research/five_arm_judge/figures/swap_behavior.png)

EIS 在 Claude 组的平均准确率为 55.00%，AB / BA 准确率分别为 17.41% / 92.59%，207/270 对在两个排列中均选择 B，CCA 仅为 15.93%。ALC 将固定选 B 的题对数降至 155，但 GPT 组从 206 增至 208。Global-only 虽然在三个外部组的一致率均居训练方法首位，Claude 组仍略低于基座。可见训练对位置偏差的改善具有领域和数据分布依赖性。

## 5. 机制分析

### 5.1 跨排列分组如何恢复优势信号

回到 Vanilla 中 AB 全对、BA 全错的情况：局部优势全部为零，而联合计算后的全局奖励均值为 0.3，标准差为 1，两序分别获得约 +1 和 −1 的优势。

训练日志中，Vanilla 和 Global-only 的非近零优势比例分别为 19.96% 和 72.12%。跨排列分组扩大了非零优势的覆盖范围，与 Global-only 相对 Vanilla 的评测收益相符。实际策略更新还受梯度、KL 和优化器影响，因此非零优势只是训练信号恢复的证据。

### 5.2 EIS 与 ALC 的局部修正

将 Global Advantage 分解为序内残差 W 和序间均值偏移 B：

```math
A_g=\underbrace{\frac{r-\mu_p}{\sigma_g+\epsilon}}_{W}
+\underbrace{\frac{\mu_p-\mu_g}{\sigma_g+\epsilon}}_{B}
```

```math
A_g+wA_\ell=B+\left(1+w\frac{\sigma_g+\epsilon}{\sigma_p+\epsilon}\right)W
```

Global-only、ALC、EIS 分别取 w=0、λ、1。额外 Local Advantage 放大序内残差，序间均值偏移的系数保持为 1。局部方差为零时 W 与 Local 均为零；全局方差为零时各项均为零。B 在同一排列内为常数，不能直接等同于纠正位置偏差的梯度。

![局部权重、优势 RMS 与 CCA](research/five_arm_judge/figures/local_weight.png)

| 方法 | 平均额外 Local 权重 | 最终 Advantage RMS | 优势近零率 |
| --- | ---: | ---: | ---: |
| Global-only | 0 | 0.8492 | 27.88% |
| ALC | 0.5552 | 1.0129 | 39.02% |
| EIS | 1 | 1.1498 | 31.29% |

随额外局部权重增大，实际 Advantage RMS 增大，而四个整体组的 CCA 和一致率均呈 Global-only > ALC > EIS 的排序。ALC 的权重逐题变化，45.84% 的题达到 λ=1。内部 ReClor 等细分组存在例外；三次训练的采样分布也不相同，因此优势组成、尺度和自适应规则的作用仍需分别验证。

### 5.3 训练奖励与外部泛化

![训练奖励与末步外部 CCA](research/five_arm_judge/figures/training_vs_evaluation.png)

<!-- BEGIN TRAINING TABLE -->

|方法|平均基础奖励|单次判断正确率|双序均对|一致率 · 全部槽|
|---|---|---|---|---|
|Global-only|0.4712|58.63%|29.12%|40.84%|
|EIS|0.5025|60.19%|34.80%|49.01%|
|ALC|0.5327|61.74%|39.00%|54.19%|

<!-- END TRAINING TABLE -->

EIS 和 ALC 的训练期奖励、准确率及一致率均高于 Global-only，但最终外部 CCA 更低。结合 ALC 在内部 ReClor 和外部 Reasoning 上的差异，额外局部优势可能强化了对训练分布的适应，而这些收益未能充分迁移至外部任务。

训练指标来自不同更新阶段的随机采样，外部指标来自最终模型的 greedy 判断。过拟合是可能的解释，需通过固定训练集、验证集和外部集上的多 Checkpoint 评测确认。

### 5.4 PA-NoGate 的一致性奖励

| 同槽判断组合 | 一致性项 | 两条采样的总奖励 |
| --- | ---: | --- |
| 双对 | +1 | +2.3 / +2.3 |
| 双错 | +1 | +0.3 / +0.3 |
| 一对一错 | −1 | +0.3 / −1.7 |

当另一侧已经判断错误时，当前侧正确与错误的总奖励均为 0.3，一致性项恰好抵消了正确性奖励差异。在 4,843 个获得正一致性奖励的训练槽中，1,440 个为双错，占 29.73%。

![PA 一致性奖励与行为转移](research/five_arm_judge/figures/pa_consistency.png)

RewardBench 中，PA-NoGate 相对 Global-only 丢失 134 个原双对、新增 54 个双对；丢失中 90 个转为固定选位、40 个出现无效判断、4 个转为双错。固定选位实际受到一致性惩罚，不能直接将其增加解释为奖励鼓励。

| PA−Global CCA 差值 | 差值 (pp) | 题干聚类 bootstrap 95% 区间 |
| --- | ---: | --- |
| JudgeBench GPT | −4.00 | [−7.71, −0.29] |
| JudgeBench Claude | −2.59 | [−5.93, +0.37] |
| RewardBench | −2.68 | [−3.58, −1.79] |

奖励公式揭示了正确性与一致性之间的潜在冲突，但最终优势仍取决于组内奖励分布，以上区间仅反映题目抽样波动。

## 6. 讨论与后续工作

ALC 最初希望救援被全局基准低估的局部优秀采样。然而，在本项目以正确和错误两档奖励为主的场景中，只要整题同时存在两类奖励，正确采样的 Global Advantage 就为正，错误采样则为负。局部修正的主要作用实际上是改变采样之间的相对权重。加入无效输出后，有效错误采样可能出现符号冲突，但实际无效采样占比很低。

另一种思路是反向 ALC：

```math
A_{\rm Reverse}=A_g+(1-\lambda)A_\ell
```

两序差距较大时减少额外局部增强，以保留 Global-only 的优势结构。但两序均值相同并不意味着逐题换序一致；二值奖励下，两序均值相同且方差非零时，该方法仅将原优势放大至两倍。原始 ALC 对弱排列罕见正确采样的强化也可能具有纠偏价值。反向设计目前尚未训练。

综合现有结果，跨排列联合优势相对于普通 GRPO 的收益较稳定，额外局部修正和当前一致性奖励则未取得稳定的外部增益。后续实验将重点区分优势组成、整体尺度和训练分布适应的影响。

| 待验证问题 | 后续实验 |
| --- | --- |
| 训练收益与外部退化是否源于过拟合 | 固定样本、多 Checkpoint 评测 |
| ALC 的收益来自自适应还是平均权重降低 | 固定 Local 权重、Reverse ALC |
| 局部优势组成与整体尺度的独立作用 | RMS 匹配消融 |
| 数据匹配及一致性奖励的独立贡献 | 普通配对对照、正确性感知奖励、带门控 PA |
| 结果稳定性与标签可靠性 | 多种子、人工复审、240 道独立终评 |

当前为单种子探索性实验，公开基准还可能存在预训练接触。[详细局限](research/five_arm_judge/LIMITATIONS_AND_FUTURE_WORK.md)

## 7. 代码与复现

| 内容 | 入口 |
| --- | --- |
| 算法 | [优势计算](research/five_arm_judge/permstudy/advantages.py) · [训练适配](research/five_arm_judge/permstudy/trainer_advantage.py) · [CPU 测试](research/five_arm_judge/tests) |
| 配置与评测 | [五臂配置](research/five_arm_judge/config/five_arms.json) · [推理](research/five_arm_judge/evaluation/run_public.py) · [计分](research/five_arm_judge/evaluation/score.py) |
| 数据与日志 | [aggregate.json](research/five_arm_judge/results/aggregate.json) · [训练 CSV](research/five_arm_judge/results/TRAJECTORY_METRICS.csv) · [哈希清单](research/five_arm_judge/manifest.json) |
| 研究材料 | [技术报告](research/five_arm_judge/FINAL_REPORT.md) · [复现说明](research/five_arm_judge/README.md) · [项目摘要](research/five_arm_judge/RESUME_PROJECT.md) · [面试问答](research/five_arm_judge/INTERVIEW_QA.md) |

安装 Noto Sans CJK SC 等中文字体后，从仓库根目录执行以下命令重绘图表、更新自动生成的表格：

```bash
python -m pip install matplotlib==3.11.2
python research/five_arm_judge/analysis/render_readme.py
python research/five_arm_judge/analysis/render_results.py
```

历史环境为 H800 80GB、CUDA 12.4、PyTorch 2.6.0、vLLM 0.8.5 和项目修改版 verl。公开包支持源码检查、CPU 单测与聚合结果复算；完整训练还需要受控语料、原批次文件、环境及模型权重。

## 参考文献

- [Learning to Judge with Equivalent Initial State Group Relative Policy Optimization](https://aclanthology.org/2026.acl-long.67/)
- [Mitigating Selection Bias in Large Language Models via Permutation-Aware GRPO](https://aclanthology.org/2026.acl-long.1621/)
- [MATH](https://arxiv.org/abs/2103.03874) · [ReClor](https://arxiv.org/abs/2002.04326)
- [JudgeBench](https://arxiv.org/abs/2410.12784) · [RewardBench](https://arxiv.org/abs/2403.13787)
- [PA-GRPO 上游](https://github.com/ECNU-Text-Computing/PA-GRPO) · [verl](https://github.com/verl-project/verl)
