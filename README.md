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

**ALC。** EIS 对每道题固定加入 Local Advantage，但局部救援的必要性可能因题而异。如果两个排列的平均奖励相近，全局与局部奖励基准也较为接近，额外修正可能并无必要；如果均值相差较大，弱排列中的相对优秀采样可能被全局基准低估，因而需要更强的局部修正。基于这一假设，ALC 使用标准化奖励均值差作为局部权重：

```math
\lambda=\min\left(1,\frac{|\mu_{\rm AB}-\mu_{\rm BA}|}{\sigma_g+\epsilon}\right)
```

分母使用全局标准差，使权重反映两序均值差相对于整题奖励波动的大小，并将权重限制在 [0, 1]。两序均值相同时退化为 Global-only，标准化差距达到 1 时等价于 EIS。例如，弱排列仅有少数正确采样时，ALC 试图有针对性地强化这些纠错行为。与 EIS 和 Global-only 的对照分别检验自适应修正能否改善固定局部增强，以及额外局部优势是否带来收益。

**PA-NoGate。** 在基础奖励中加入同槽两序的一致性奖励。两侧选择同一底层回答时各加 1，选择不同回答时各减 1；任一侧无效则一致性项为 0。随后对总奖励计算 Global Advantage，以检验显式一致性奖励的作用。本项目采用关闭低方差门控的 PA-NoGate 变体。

M0 为冻结基座。[优势实现](research/five_arm_judge/permstudy/advantages.py) · [五臂配置](research/five_arm_judge/config/five_arms.json)

## 3. 数据构建与实验设置

### 3.1 训练数据

训练题来自 MATH 和 ReClor。使用 Qwen、Llama 生成候选回答，验证最终答案和核心推理，并定位负例中的决定性错误。随后对同一道题的正负回答进行匹配。

```mermaid
flowchart LR
    Q["MATH / ReClor"] --> G["多候选生成"] --> V["正确性验证与复核"] --> M["长度、来源及格式匹配"] --> P["997 对 · AB / BA"]
```

除了位置，回答长度、生成器风格和排版也可能成为 Judge 猜测标签的依据。我们在同题且语义标签合格的候选中进行匹配，使正负回答尽可能只在正确性上存在差异。严格匹配阶段的设计如下：

- **回答长度。** 使用统一的 Qwen2.5-7B-Instruct tokenizer 统计回答 token 数，同时控制绝对长度差和相对长度差。严格长度标准为绝对差不超过 50 tokens，且绝对差除以两侧较长回答的 token 数不超过 20%，避免相同的绝对差在短回答中造成更大的相对偏差。
- **生成器风格。** 同源配对（QQ、LL）使正负例来自同一个生成器；跨源配对（QL、LQ）则控制两个方向的数量，使模型难以仅凭生成器身份猜测正负标签。MATH 以同源配对为主，ReClor 同时保留了大量跨源配对。
- **回答格式。** 将可见结构表示为十项特征：非空行、段落、LaTeX 命令、display-math 闭合符、美元符号、项目列表行、编号列表行、标题行、代码围栏、每千字符标点数。对每项特征计算相对差异，再对十项取平均：

```math
d_j=\frac{|f_j^+-f_j^-|}{\max(f_j^+,f_j^-,1)},\qquad
D_{\rm format}=\frac{1}{10}\sum_{j=1}^{10}d_j
```

严格格式标准为平均距离不超过 0.10、单项距离不超过 0.50，且两侧代码围栏的存在性相同。通过筛选原始候选而非改写回答，尽量避免为匹配格式引入新的语义错误。上述阈值为严格匹配阶段采用的筛选标准。

| 来源 | 训练 | 开发 | 独立终评预留 | QQ / LL / QL / LQ |
| --- | ---: | ---: | ---: | ---: |
| MATH | 253 | 111 | 120 | 125 / 126 / 1 / 1 |
| ReClor | 744 | 142 | 120 | 217 / 216 / 156 / 155 |
| 合计 | 997 | 253 | 240 | 342 / 342 / 157 / 156 |

Q、L 分别表示 Qwen、Llama，正例来源在前。最终 997 对的绝对长度差平均为 **14.55 tokens**，中位数 **12**，最大 **50**；684 对为同源配对，跨源两个方向分别为 157 和 156 对。MATH 仅有两对跨源样本，因此整体跨源平衡主要由 ReClor 提供。这种配对方式从长度、来源和可见结构三个层面压缩正负回答的非语义差异。

标签采用机器验证与研究级 AI 复核。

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

![六个模型在四个整体评测组上的 CCA 与一致率横向柱状对比](research/five_arm_judge/figures/overall_bars.svg)

<details>
<summary>查看精确 CCA 数值</summary>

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

</details>

- **Global-only 的外部表现最稳定。** 相比 Vanilla，三个外部组的 CCA 分别提高 9.14、9.63、4.72 pp。
- **额外 Local Advantage 的收益有限。** 四个整体组均呈 Global-only > ALC > EIS 的排序。
- **训练收益具有领域差异。** PA-NoGate 在开发集领先，Claude 整组则以基座表现最好。

训练数据仅来自 MATH 和 ReClor，因此下面分别考察相关领域的能力迁移和知识、编程、对话等跨领域泛化。

### 4.2 内部开发集与外部相关领域

开发集与训练集同源，JudgeBench 的 Math、Reasoning 用于检验相关领域迁移。内外部样本分别来自 Qwen/Llama 和 GPT/Claude 生成的回答，题目来源、回答风格与错误类型均有差异。

#### 数学

![内部 MATH 与外部 GPT、Claude Math 的 CCA 和一致率](research/five_arm_judge/figures/math_bars.svg)

MATH 以竞赛数学为主，LiveBench Math 同样涉及数学解题与计算推理，但题目来源和错误类型不同。

- **内部数学收益较小。** 基座在内部 MATH 的平均准确率已达 81.53%，高于 GPT Math 的 66.96% 和 Claude Math 的 54.41%，相对容易的回答对可能限制训练的边际收益。
- **外部数学迁移明显。** 五种方法在两个外部 Math 组的 CCA 均有提升，Global-only 分别提高 14.28、17.65 pp。这与数据匹配的设计动机相符：减少非语义捷径，促进正确性判断的迁移。

#### 逻辑推理

![内部 ReClor 与外部 GPT、Claude Reasoning 的 CCA 和一致率](research/five_arm_judge/figures/reasoning_bars.svg)

ReClor 侧重自然语言论证，LiveBench Reasoning 则包含真假话、约束推理和空间推理，适合检验跨任务形式的逻辑判断迁移。

- **换序稳定性的收益大于准确率。** Global-only 在 GPT / Claude Reasoning 的一致率分别提高 26.53、13.73 pp，而平均准确率仅变化 +3.06、−0.98 pp。
- **ALC 的内部收益未充分迁移。** ALC 在开发集 ReClor 上优于 Global-only，却在两个外部 Reasoning 组落后。

### 4.3 跨领域泛化

知识、编程、对话和安全任务用于考察跨领域泛化。

![JudgeBench 知识与代码任务的 CCA 和一致率](research/five_arm_judge/figures/cross_domain_bars.svg)

- **Claude 整组的退化主要来自知识和编程。** Global-only 在 Math、Reasoning 的双对数仍高于基座。
- **编程任务的收益因生成器而异。** 五种方法在 GPT Coding（42 对）的 CCA 均提高，在 Claude Coding（31 对）则从基座的 25.81% 降至 3.23%–6.45%。

![RewardBench 四类任务的 CCA 与一致率](research/five_arm_judge/figures/rewardbench_bars.svg)

- **RewardBench 的四类任务均有收益。** Global-only 在 Chat、Chat Hard、Safety、Reasoning 的 CCA 均高于基座，其中 Reasoning 提升 23.90 pp。这里统一采用正确性提示词与双序评测协议，部分对话、安全标签还涉及偏好和安全标准。

[完整领域指标](research/five_arm_judge/DOMAIN_RESULTS.md)

### 4.4 位置偏差与换序鲁棒性

#### 固定位置选择率

设双序均有效的题对数量为 $N_v$，两次均选择 A、B 的题对数量分别为 $N_{AA}$、$N_{BB}$：

```math
P_{\rm fixed}=\frac{N_{AA}+N_{BB}}{N_v}
```

![四个评测组的固定位置选择率](research/five_arm_judge/figures/fixed_position_bars.svg)

- **Global-only 的逐题纠偏效果最稳定。** 相比基座，四组中三组的固定位置选择率下降，Claude 组由 51.89% 小幅升至 52.59%。PA-NoGate 同样改善三组。
- **额外 Local Advantage 与更高的不一致率相伴。** 四组固定位置选择率均呈 Global-only < ALC < EIS 的排序。EIS 四组均比基座更差，ALC 的改善集中在开发集。

#### 整体 A/B 位置偏好

```math
D_{\rm pos}=Acc_{\rm AB}-Acc_{\rm BA}
```

正值表示偏 A，负值表示偏 B。该指标反映两序准确率的净差；固定位置选择率衡量逐题不一致的总量。

![四个评测组的整体位置偏好](research/five_arm_judge/figures/position_gap_bars.svg)

- **训练后外部评测普遍偏向 B。** 五种训练方法在三个外部组的差值均为负；Claude 和 RewardBench 的基座整体位置偏好绝对值小于所有训练方法。
- **任务难度可能放大位置偏好。** [J4R §4、图 3](https://arxiv.org/html/2505.13346v3#S4) 发现困难推理任务更易出现猜测式判断和换序不一致；[PA-GRPO](https://aclanthology.org/2026.acl-long.1621/) 也讨论了复杂判断的顺序敏感性。[JudgeBench §4.4](https://arxiv.org/html/2410.12784v2#S4.SS4) 的作者认为 Claude 生成的回答对整体更难区分。本实验基座在 Claude Math 的准确率低于 GPT Math（54.41% / 66.96%），Reasoning 则相反。一种可能机制是：语义判断越困难，已有位置偏好越容易影响选择。
- **EIS 的 B 偏好最为突出。** Claude 组有 207/270 对固定选 B，CCA 仅 15.93%。局部优势增强的机制见 §5.2。
- **PA 的净偏好改善具有领域差异。** 相比 Global-only，PA-NoGate 在开发集、RewardBench 上更接近零，两个 JudgeBench 组则退化；三个外部组的固定位置选择率均更高。奖励冲突见 §5.4。

## 5. 机制分析

### 5.1 跨排列分组如何恢复优势信号

- **局部零方差导致优势信号消失。** AB 全对、BA 全错时，Vanilla 的优势全部为零；合并后全局均值为 0.3、标准差为 1，两序优势约为 +1 和 −1。
- **全局分组恢复非零优势。** 训练中 Vanilla 与 Global-only 的非近零优势比例分别为 19.96% 和 72.12%，与 Global-only 的评测收益相符。

### 5.2 EIS 与 ALC 的局部修正

将 Global Advantage 分解为序内残差 W 和序间均值偏移 B：

```math
A_g=\underbrace{\frac{r-\mu_p}{\sigma_g+\epsilon}}_{W}
+\underbrace{\frac{\mu_p-\mu_g}{\sigma_g+\epsilon}}_{B}
```

```math
A_g+wA_\ell=B+\left(1+w\frac{\sigma_g+\epsilon}{\sigma_p+\epsilon}\right)W
```

Global-only、ALC、EIS 分别取 w=0、λ、1。额外 Local Advantage 仅放大序内残差 W，序间均值偏移 B 的系数保持为 1；局部零方差时 W 与 Local 均为零。

![局部权重、优势 RMS 与 CCA](research/five_arm_judge/figures/local_weight.png)

| 方法 | 平均额外 Local 权重 | 最终 Advantage RMS | 优势近零率 |
| --- | ---: | ---: | ---: |
| Global-only | 0 | 0.8492 | 27.88% |
| ALC | 0.5552 | 1.0129 | 39.02% |
| EIS | 1 | 1.1498 | 31.29% |

- **额外局部权重越大，整体外部表现越弱。** 三种方法的平均权重与实际 Advantage RMS 依次增大，四个整体组的 CCA、一致率依次下降。ALC 有 45.84% 的训练题权重饱和至 1。
- **局部修正主要改变采样权重。** 二值有效奖励的混合组中，Global 已为正确和错误采样赋予相应正负优势。EIS 进一步放大序内差异，最终 RMS 比 Global-only 高 35.4%。
- **EIS 的位置偏好加重假设。** EIS 的 AB / BA 正确率从训练采样的 51.65% / 68.73%，变为开发集的 46.64% / 88.14% 和 Claude 组的 17.41% / 92.59%。额外局部加权可能强化对训练判断模式的适应；遇到难以区分的外部回答时，既有位置偏好更容易主导选择。EIS 公式本身对 AB、BA 对称。

### 5.3 训练奖励与外部泛化

![训练奖励与末步外部 CCA](research/five_arm_judge/figures/training_vs_evaluation.png)

<!-- BEGIN TRAINING TABLE -->

|方法|平均基础奖励|单次判断正确率|双序均对|一致率 · 全部槽|
|---|---|---|---|---|
|Global-only|0.4712|58.63%|29.12%|40.84%|
|EIS|0.5025|60.19%|34.80%|49.01%|
|ALC|0.5327|61.74%|39.00%|54.19%|

<!-- END TRAINING TABLE -->

- **训练收益与外部泛化分离。** EIS、ALC 的训练期基础奖励和一致率均高于 Global-only，最终外部 CCA 却更低，呈现过度适应训练分布的特征。
- **统计口径。** 训练指标为整个 on-policy 过程的累计采样，外部指标为第 125 步模型的 greedy 评测。

### 5.4 PA-NoGate 的一致性奖励

| 同槽判断组合 | 一致性项 | 两条采样的总奖励 |
| --- | ---: | --- |
| 双对 | +1 | +2.3 / +2.3 |
| 双错 | +1 | +0.3 / +0.3 |
| 一对一错 | −1 | +0.3 / −1.7 |

**奖励冲突：** 当另一侧选错时，当前侧选对的奖励为 +1.3−1=0.3，选错为 −0.7+1=0.3。一致性奖励抵消了正确性奖励差异，使稳定选错也能获得奖励收益。

两种方法的训练统计如下（每臂 7,976 个采样槽，一致率及双错率均以全部槽为分母）：

| 训练指标 | Global-only | PA-NoGate |
| --- | ---: | ---: |
| 双对率 | 29.12% | 42.67% |
| 双错率 | 11.71% | 18.05% |
| 一致率 | 40.84% | 60.72% |

- **训练一致率提高，同时双错增加。** PA-NoGate 的一致率提高 19.88 pp，其中双错率贡献 6.34 pp。获得正一致性奖励的槽中，29.73% 为双错。

![PA 一致性奖励与行为转移](research/five_arm_judge/figures/pa_consistency.png)

- **外部收益不足。** PA-NoGate 在开发集一致率略高于 Global-only，三个外部组却均落后；外部双错数也未增加。
- **外部 CCA 损失主要来自固定选位与无效输出。** RewardBench 中，PA-NoGate 丢失 134 个原双对、新增 54 个；丢失中 90 个转为固定选位、40 个出现无效判断、4 个转为双错。

<details>
<summary>PA-NoGate 与 Global-only 的配对 bootstrap 结果</summary>

| PA−Global CCA 差值 | 差值 (pp) | 题干聚类 bootstrap 95% 区间 |
| --- | ---: | --- |
| JudgeBench GPT | −4.00 | [−7.71, −0.29] |
| JudgeBench Claude | −2.59 | [−5.93, +0.37] |
| RewardBench | −2.68 | [−3.58, −1.79] |

</details>

## 6. 讨论与后续工作

ALC 最初希望救援被全局基准低估的局部优秀采样。然而，在本项目以正确和错误两档奖励为主的场景中，只要整题同时存在两类奖励，正确采样的 Global Advantage 就为正，错误采样则为负。局部修正的主要作用实际上是改变采样之间的相对权重。加入无效输出后，有效错误采样可能出现符号冲突，但实际无效采样占比很低。

另一种思路是反向 ALC：

```math
A_{\rm Reverse}=A_g+(1-\lambda)A_\ell
```

反向 ALC 在两序差距较大时减少局部增强，保留 Global-only 的优势结构。它的代价是减弱对弱排列罕见正确采样的额外强化；二值奖励下，两序均值相同且方差非零时，反向 ALC 等价于将原优势放大至两倍。

本轮实验支持跨排列联合优势相对普通 GRPO 的收益，额外局部优势和一致性奖励的外部表现则低于 Global-only。后续围绕优势加权、训练分布适应及一致性奖励设计展开。

| 待验证问题 | 后续实验 |
| --- | --- |
| 训练收益与外部退化是否源于过拟合 | 固定样本、多 Checkpoint 评测 |
| ALC 的收益来自自适应还是平均权重降低 | 固定 Local 权重、Reverse ALC |
| 局部优势组成与整体尺度的独立作用 | RMS 匹配消融 |
| 数据匹配及一致性奖励的独立贡献 | 普通配对对照、正确性感知奖励、带门控 PA |
| 结果稳定性与标签可靠性 | 多种子、人工复审、240 道独立终评 |

实验范围：单训练种子；数据状态 `HOLD_FOR_HUMAN_REVIEW`，正式人工签署数 0；240 道独立终评处于候选生成阶段；严格匹配的逐对格式统计未公开；反向 ALC 为理论候选设计。实验限制与复现材料见[技术报告](research/five_arm_judge/FINAL_REPORT.md)及[后续研究记录](research/five_arm_judge/LIMITATIONS_AND_FUTURE_WORK.md)。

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
node research/five_arm_judge/analysis/render_comparison_bars.mjs
node research/five_arm_judge/analysis/render_position_bias.mjs
python research/five_arm_judge/analysis/render_results.py
```

历史环境为 H800 80GB、CUDA 12.4、PyTorch 2.6.0、vLLM 0.8.5 和项目修改版 verl。公开包支持源码检查、CPU 单测与聚合结果复算；完整训练还需要受控语料、原批次文件、环境及模型权重。

## 参考文献

- [Learning to Judge with Equivalent Initial State Group Relative Policy Optimization](https://aclanthology.org/2026.acl-long.67/)
- [Mitigating Selection Bias in Large Language Models via Permutation-Aware GRPO](https://aclanthology.org/2026.acl-long.1621/)
- [MATH](https://arxiv.org/abs/2103.03874) · [ReClor](https://arxiv.org/abs/2002.04326)
- [JudgeBench](https://arxiv.org/abs/2410.12784) · [RewardBench](https://arxiv.org/abs/2403.13787)
- [PA-GRPO 上游](https://github.com/ECNU-Text-Computing/PA-GRPO) · [verl](https://github.com/verl-project/verl)
