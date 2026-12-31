# LLM-as-Judge 的位置偏差与换序鲁棒性

本项目研究如何通过强化学习减少 LLM-as-Judge 在成对回答评测中的位置偏差，使模型根据回答的语义正确性而非排列顺序作出判断。以 [J4R（EIS-GRPO）](https://arxiv.org/abs/2505.13346v3) 和 [PA-GRPO](https://aclanthology.org/2026.acl-long.1621/)（实验中简称 PA）为基础，引入普通 GRPO 和 Global-only 两个对照，并提出自适应局部修正方法（Adaptive Local Correction，ALC），在统一训练条件下比较五种方法。

| 基座 | 训练方法 | 训练回答对 | Rollout 总数 | H800 训练时间 | 外部评测对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B-Instruct | 5 | 997 | 79,760 | 50.51 小时 | 3,605 |

[完整结果](research/five_arm_judge/RESULTS.md) · [领域指标](research/five_arm_judge/DOMAIN_RESULTS.md) · [技术报告](research/five_arm_judge/FINAL_REPORT.md) · [复现说明](research/five_arm_judge/README.md)

## 1. 研究背景

在 Pairwise Evaluation 中，交换两份回答的位置不应改变 Judge 对其正确性的判断。假设 AB 排列中正确回答位于 A，BA 排列中正确回答位于 B。一个始终选择 A 的 Judge 仍能取得 50% 的平均准确率，但双序一致率和双序均正确率（CCA）均为 0。因此，减少位置偏差需要同时关注判断正确性与换序稳定性。

J4R 和 PA-GRPO 都利用同一道题的不同排列进行强化学习，但对 Advantage 和 Reward 的处理有所不同。

| 论文中的机制 | J4R / EIS-GRPO | PA-GRPO |
| --- | --- | --- |
| 跨排列 Global Advantage | ✓ | ✓ |
| 排列内 Local Advantage | ✓ | — |
| 显式一致性奖励 | — | ✓ |
| 低方差门控 | — | ✓（本实验未启用，见第 2.2 节） |

J4R 将 AB 和 BA 视为等价初始状态，在全局优势上叠加局部优势。其附录 D.1 指出，当两个排列的奖励分布相差较大时，弱排列中的相对优秀采样可能被全局基准低估。原论文表 2 在 G=32 的设置下，加入 Local Advantage 后，JudgeBench Acc. 由 49.14 提高至 56.86。

PA-GRPO 则将不同排列组成 Permutation Group，通过跨排列优势和一致性奖励，鼓励模型在交换位置后选择同一底层回答。

两篇论文采用不同的实验条件。为了区分全局优势、局部修正和一致性奖励各自的贡献，本项目引入普通 GRPO 和 Global-only 两个对照，并在 EIS 的基础上提出 ALC：**如果弱排列中的优秀采样确实需要额外的局部修正，那么这种修正应随排列间的奖励差异增大，而非对所有题目使用固定权重。**

论文依据：[J4R §3.2、§5.2、附录 D.1](https://arxiv.org/html/2505.13346v3)；[PA-GRPO](https://aclanthology.org/2026.acl-long.1621/)。

### 研究目标与分析思路

本实验的核心目标是检验：**不同的 Advantage 计算方式和 Reward 设计，能否在降低位置偏差的同时，提高 Judge 对回答正确性的判断能力，并将这种能力迁移到训练集之外。** 为此，实验固定基座模型、训练数据、基础奖励与训练预算，通过五种方法之间的受控对照，将分析分为四个方面：

- **训练方法的有效性：** 比较 Vanilla GRPO 与 Global-only，考察跨排列计算优势的作用；再比较 Global-only、EIS、ALC 和 PA，分析额外局部修正、自适应权重及一致性奖励分别带来的变化。
- **判断能力与泛化：** 对比内部 MATH、ReClor 开发集、外部相关数学与逻辑推理任务，以及知识、编程等跨领域任务，结合平均准确率、CCA 和一致率分析模型学到的判断能力能否迁移。
- **位置偏差：** 从逐题固定位置选择率和整体 A/B 位置偏好两个角度，考察模型是否真正减少了对回答位置的依赖，并分析任务难度与位置偏好的关系。
- **训练机制：** 结合 Advantage 分解、优势幅度、训练奖励和双对、双错统计，解释不同方法的表现，重点讨论 ALC 的原始假设、EIS 的外部退化及 PA 一致性奖励与正确性奖励之间的关系。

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
| M5 PA | 基础奖励 + 一致性项 | 基于总奖励计算 $A_g$ |

**Vanilla GRPO。** 两个排列均参与训练，但独立计算优势。如果 Judge 始终选择 A，AB 全对、BA 全错，两个局部组的奖励方差均为零，位置偏差产生的奖励差异无法形成非零优势。M1 用于观察普通 GRPO 在换序数据增强下的表现。

**Global-only。** 将同一道题的 16 条采样合并计算优势，使两个排列之间的奖励差异得以保留。与 M1 的对照用于检验跨排列分组本身的作用。

**EIS。** 在 Global Advantage 上增加 Local Advantage，以强化弱排列中相对优秀的采样。例如，AB 七对一错、BA 一对七错时，Global 对所有正确采样赋予约 +1 的优势，而 EIS 将 BA 中唯一正确采样的优势提高至约 +3.646。这种额外加权可能有助于强化罕见的正确行为。

**ALC。** EIS 对每道题固定加入 Local Advantage，但局部救援的必要性可能因题而异。如果两个排列的平均奖励相近，全局与局部奖励基准也较为接近，额外修正可能并无必要；如果均值相差较大，弱排列中的相对优秀采样可能被全局基准低估，因而需要更强的局部修正。基于这一假设，ALC 使用标准化奖励均值差作为局部权重：

```math
\lambda=\min\left(1,\frac{|\mu_{\rm AB}-\mu_{\rm BA}|}{\sigma_g+\epsilon}\right)
```

分母使用全局标准差，使权重反映两序均值差相对于整题奖励波动的大小，并将权重限制在 [0, 1]。两序均值相同时退化为 Global-only，标准化差距达到 1 时等价于 EIS。例如，弱排列仅有少数正确采样时，ALC 试图有针对性地强化这些纠错行为。与 EIS 和 Global-only 的对照分别检验自适应修正能否改善固定局部增强，以及额外局部优势是否带来收益。

**PA。** 在基础奖励中加入同槽两序的一致性奖励。两侧选择同一底层回答时各加 1，选择不同回答时各减 1。任一侧无效时，一致性项为 0。随后对总奖励计算 Global Advantage，以检验显式一致性奖励的作用。

**低方差门控。** [PA-GRPO 论文第 3.4 节公式（12）](https://aclanthology.org/2026.acl-long.1621.pdf#page=5) 规定，当同一题目下各次采样的奖励标准差 $\sigma_G < \delta$ 时，将整组优势置零。[作者公开的优势计算代码](https://github.com/ECNU-Text-Computing/PA-GRPO/blob/0ee9abd903cb4ac4945f1176e943d20436470096/verl/trainer/ppo/ray_trainer.py#L109-L120) 对方差设置下限并裁剪优势值，未显式执行这一门控判断。[本实验的 PA 配置](research/five_arm_judge/config/five_arms.json#L346-L356) 同样未启用门控（`sigma_gate_enabled=false`）。因此，组内奖励差异很小时仍可产生非零优势，奖励完全相同时则按第 2.1 节将优势置零。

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
|PA|**59.68%**|32.57%|28.15%|70.12%|

<!-- END CCA TABLE -->

</details>

- **跨排列优势带来较一致的收益。** Global-only 在四个评测组的 CCA 和一致率均高于 Vanilla。三个外部组的 CCA 分别提高 9.14、9.63、4.72 pp，说明将同题两种排列联合计算优势，比仅使用换序数据增强更有利于换序后的正确判断。
- **额外局部修正未超过 Global-only。** 四个整体组均呈 Global-only > ALC > EIS 的排序。自适应权重改善了固定局部修正的效果，但相对只使用全局优势，仍出现了整体性能下降。
- **内部与外部表现存在差异。** PA 在开发集取得最高 CCA，但在三个外部组均低于 Global-only；JudgeBench Claude 整组甚至以基座表现最好。这些差异需要结合训练领域与评测任务的组成来理解。

**开发集上，PA 与 Global-only 的 CCA 差异未达到显著水平。** 在同一批 253 道题上，两者分别有 151 道和 149 道在两种排列下均判断正确。对五种训练方法进行两两比较后，只有 EIS 的 CCA 显著低于其余四种方法（McNemar 精确检验，Holm 校正，显著性水平 0.05）。检验仅覆盖本次单种子训练得到的模型。[CCA 五分类分解与配对检验](research/five_arm_judge/RESULTS.md#配对统计检验)

训练数据仅来自 MATH 和 ReClor，因此下面分别考察相关领域的能力迁移和知识、编程、对话等跨领域泛化。

### 4.2 内部开发集与外部相关领域

内部开发集与训练集均来自 MATH 和 ReClor，主要用于观察模型在相近任务上的学习效果。JudgeBench 的 Math、Reasoning 与这两个领域对应，但题目来源和推理形式有所不同，回答生成器也由 Qwen/Llama 变为 GPT/Claude，因此可以进一步考察相关能力能否迁移到新的回答分布。

#### 数学

![内部 MATH 与外部 GPT、Claude Math 的 CCA 和一致率](research/five_arm_judge/figures/math_bars.svg)

MATH 以竞赛数学为主，LiveBench Math 同样涉及数学解题与计算推理，但题目来源和错误类型不同。

- **内部数学任务的提升空间相对有限。** 基座在内部 MATH 的平均准确率已达 81.53%，明显高于两个外部 Math 组的 66.96% 和 54.41%。这表明内部回答对对当前 Judge 而言相对容易，可能也是训练后内部数学成绩变化较小的原因。
- **数学判断能力表现出外部迁移。** 五种方法在两个外部 Math 组的 CCA 均有提升，Global-only 分别提高约 14.29 和 17.65 pp。一个可能的解释是，严格控制长度、格式与生成器来源后，模型更多地依赖语义信息判断正确性，因此面对其他生成器的数学回答时也能获得收益。

#### 逻辑推理

![内部 ReClor 与外部 GPT、Claude Reasoning 的 CCA 和一致率](research/five_arm_judge/figures/reasoning_bars.svg)

ReClor 主要考察自然语言论证中的假设、推理漏洞及论证关系；LiveBench Reasoning 则包含真假话、约束推理和空间推理。两者都需要逻辑判断，但推理结构不同，因此这里重点考察模型学到的判断方式能否迁移到新的推理任务。

- **相比内部数学，内部逻辑推理的训练收益更加明显。** 基座在 ReClor 上的 CCA 仅为 28.87%，一致率为 42.25%，明显低于内部 MATH 的 67.57% 和 71.17%。ReClor 的回答对对基座而言更难判断，也表现出更强的换序不一致。除 EIS 外，其余四种方法均在 ReClor 上取得明显提升，其中 ALC 和 PA 的 CCA 达到 52.82%。
- **EIS 的退化主要表现为位置偏差。** 在 ReClor 上，EIS 的平均准确率与基座相近（56.69% 对 57.39%），但 AB、BA 两序准确率分别为 22.54% 和 90.85%，有 97/142 对固定选择 B。Global-only 的设计意图是利用位置变化带来的排列间奖励差异，而 EIS 额外加入 Local Advantage，增强了排列内的奖励差异，使排列间差异在最终 Advantage 中的相对占比下降。这可能削弱跨排列分组带来的纠偏收益，尤其是在较难判断的任务上，位置偏好更容易影响最终选择（见 §5.2）。
- **Global-only 的外部迁移优于 ALC 和 PA。** ALC、PA 在内部 ReClor 上的 CCA 均为 52.82%，高于 Global-only 的 50.00%，但在两个外部 Reasoning 组上均落后。Global-only 相比基座在两个外部组的一致率分别提高 26.53 和 13.73 pp，平均准确率变化较小。结合第 5 节的机制分析，额外局部修正可能削弱排列间奖励差异的相对作用，一致性奖励则同时鼓励双对和双错。相比之下，Global-only 直接以正确性为优化目标，并通过联合分组保留两序奖励差异，在本轮实验中表现出更稳定的迁移收益。

### 4.3 跨领域泛化

知识问答和编程并非本项目的直接训练任务，RewardBench 还包含对话和安全评价。**跨领域后训练可能改善原有的判断能力，也可能使其退化，具体效果取决于评测任务与回答分布。**

![JudgeBench 知识与代码任务的 CCA 和一致率](research/five_arm_judge/figures/cross_domain_bars.svg)

- **跨领域任务的表现有升有降。** 五种训练方法在知识问答和编程任务上的收益并不稳定。例如，Global-only 在 GPT Knowledge 和 Coding 上的 CCA 均高于基座，而在 Claude 的对应任务上均低于基座。
- **同一任务领域也会因回答分布不同而出现相反的结果。** 五种训练方法在 GPT Coding 上的 CCA 均有提升，而在 Claude Coding 上均由基座的 25.81% 降至 3.23%–6.45%。[JudgeBench 原论文 §4.4、图 4](https://arxiv.org/html/2410.12784v2#S4.SS4) 比较了两种生成器构建的数据集：GPT-4o Judge 在 GPT、Claude 回答对上的准确率分别为 56.6% 和 53.9%，Claude-3.5-Sonnet Judge 则为 64.3% 和 44.8%。原作者据此认为 Claude 生成的回答对整体更难区分。除了题目构成和回答风格的差异，正负回答的区分难度也可能是两组训练收益不同的原因。

![RewardBench 四类任务的 CCA 与一致率](research/five_arm_judge/figures/rewardbench_bars.svg)

- **跨领域迁移也可以产生广泛收益。** Global-only 在 RewardBench 的 Chat、Chat Hard、Safety 和 Reasoning 四类任务上均取得 CCA 提升，其中 Reasoning 提高 23.90 pp。与 JudgeBench Claude 的退化相对照，这说明训练能够改善部分其他领域的判断与换序稳定性，但收益随外部任务和回答分布而变化。

[完整领域指标](research/five_arm_judge/DOMAIN_RESULTS.md)

### 4.4 位置偏差与换序鲁棒性

#### 固定位置选择率

设双序均有效的题对数量为 $N_v$，两次均选择 A、B 的题对数量分别为 $N_{AA}$、$N_{BB}$：

```math
P_{\rm fixed}=\frac{N_{AA}+N_{BB}}{N_v}
```

![四个评测组的固定位置选择率](research/five_arm_judge/figures/fixed_position_bars.svg)

- **Global-only 在多数评测组减少了固定选位。** 开发集、JudgeBench GPT 和 RewardBench 均较基座有所改善，其中 GPT 从 57.86% 降至 46.00%；Claude 组则由 51.89% 小幅升至 52.59%。PA 同样改善了三组，但三个外部组均不及 Global-only。尽管 PA 额外引入了一致性奖励来减少固定选位，其训练阶段的一致率提升却未能充分迁移到外部任务。第 5.4 节将区分双对和双错对训练一致率的贡献。
- **额外局部优势与更严重的换序不一致相伴。** 四组固定位置选择率均呈 Global-only < ALC < EIS 的排序。EIS 在四组中均比基座更差，ALC 的改善集中于内部开发集。这一趋势与此前观察到的 CCA 变化相符：额外局部优势越强，固定位置选择率越高，CCA 越低。第 5.2 节将结合 Advantage 设计分析这一现象。

#### 整体 A/B 位置偏好

```math
D_{\rm pos}=Acc_{\rm AB}-Acc_{\rm BA}
```

正值表示偏 A，负值表示偏 B。该指标反映两序准确率的净差；固定位置选择率衡量逐题不一致的总量。

![四个评测组的整体位置偏好](research/five_arm_judge/figures/position_gap_bars.svg)

- **训练后的外部评测普遍形成 B 位置偏好。** 五种方法在三个外部组的差值均为负。尤其在 Claude 和 RewardBench 上，基座的整体位置偏好反而弱于所有训练方法。这说明逐题换序鲁棒性的改善和整体位置偏好的减弱并不总是同步。
- **任务难度可能放大位置偏好。** [J4R §4、图 3](https://arxiv.org/html/2505.13346v3#S4) 观察到，困难推理任务上的 Judge 更容易出现猜测式判断，换序一致率也更低。结合 §4.3 关于 Claude 回答对区分难度的讨论，我们提出一种解释：当模型难以根据内容判断哪份回答正确时，其原有的位置偏好更容易影响最终选择。
- **EIS 的 B 偏好尤其严重。** 在 Claude 组中，270 对回答有 207 对在换序前后均选择 B，CCA 因此仅为 15.93%。第 5.2 节进一步讨论额外局部优势与这一现象的联系。
- **PA 的净位置偏好有所改善，但逐题一致性并未同步提升。** 相比 Global-only，PA 在开发集和 RewardBench 上的整体偏好更接近零，在两个 JudgeBench 组上则更强。由于固定选 A 和固定选 B 可以相互抵消，整体偏好降低并不意味着逐题错误选位减少。第 5.4 节结合一致性奖励分析其表现。

## 5. 机制分析

### 5.1 跨排列分组如何恢复优势信号

- **局部分组可能掩盖排列间的奖励差异。** 当模型固定选择 A 时，AB 的采样全部正确、BA 全部错误。Vanilla 分别对两组进行标准化，两组内部的奖励均无变化，因而优势全部为零。将两组联合计算后，全局均值为 0.3、标准差为 1，AB 和 BA 的优势分别约为 +1 和 −1。
- **实际训练中恢复了更多非零优势。** Vanilla 与 Global-only 的非近零优势比例分别为 19.96% 和 72.12%。这与两者在 CCA 和一致率上的差异相符，为跨排列分组的收益提供了训练信号层面的解释。

### 5.2 EIS 与 ALC 的局部修正

将 Global Advantage 分解为序内残差 W 和序间均值偏移 B：

```math
A_g=\underbrace{\frac{r-\mu_p}{\sigma_g+\epsilon}}_{W}
+\underbrace{\frac{\mu_p-\mu_g}{\sigma_g+\epsilon}}_{B}
```

```math
A_g+wA_\ell=B+\left(1+w\frac{\sigma_g+\epsilon}{\sigma_p+\epsilon}\right)W
```

Global-only、ALC、EIS 分别取 w=0、λ、1。W 衡量采样相对于本排列均值的奖励差，B 衡量该排列均值相对于整题均值的偏移。因此加入 Local Advantage 会放大排列内部的相对差异，而 B 的系数保持为 1；当局部奖励恒定时，W 与 Local 均为零。

![局部权重、优势 RMS 与 CCA](research/five_arm_judge/figures/local_weight.png)

| 方法 | 平均额外 Local 权重 | 全程 Advantage RMS | 优势近零率 |
| --- | ---: | ---: | ---: |
| Global-only | 0 | 0.8492 | 27.88% |
| ALC | 0.5552 | 1.0129 | 39.02% |
| EIS | 1 | 1.1498 | 31.29% |

- **局部权重、优势幅度与外部表现呈相反趋势。** 从 Global-only 到 ALC 再到 EIS，平均局部权重和全程 Advantage RMS 依次增大，四个整体组的 CCA 和一致率却依次降低。ALC 的权重根据每道题调整，其中 45.84% 的题达到 λ=1。
- **本实验中的局部修正主要改变采样权重。** 在仅含正确与错误两档奖励的混合组中，Global Advantage 已经为正确采样赋予正优势、错误采样赋予负优势。额外的 Local Advantage 会进一步放大排列内的相对差异，例如强化弱排列中少数正确采样，同时也提高整体更新信号的幅度。EIS 的全程 RMS 比 Global-only 高 35.4%。
- **额外局部优势可能削弱跨排列分组的纠偏作用。** Global Advantage 相比普通 GRPO 的核心改进，是保留了由回答位置变化产生的排列间奖励差异。EIS 额外放大排列内成分 W，而排列间成分 B 保持不变，因此在相同采样下，B 在最终 Advantage 中的相对占比下降。结合 Global-only、ALC、EIS 的额外局部权重依次增大、固定位置选择率依次升高的现象，我们推测过强的局部修正可能削弱跨排列分组带来的纠偏收益。这里讨论的是 Advantage 的成分占比，而非实际策略梯度的占比。

<details>
<summary>查看五种方法的 Advantage RMS 随训练步数的变化</summary>

![五种方法的单步与最近 16 步 Advantage RMS](research/five_arm_judge/results/training_curves/fig5_advantage_rms.svg)

</details>

在 110 个完整的 16 步滚动窗口中，EIS 的 Advantage RMS 始终排在五种方法之首。最后一个窗口中，EIS、ALC 和 Global-only 的 RMS 分别为 1.00、0.90 和 0.72。第 5.3 节进一步比较三者在训练后期的换序表现。

### 5.3 训练轨迹与外部泛化

#### 累计训练表现

![Global-only、ALC 和 EIS 的累计训练基础奖励、准确率和一致率](research/five_arm_judge/figures/training_summary_bars.svg)

在这三种方法中，ALC 的平均基础奖励、准确率和一致率均最高，EIS 次之，Global-only 最低。按 125 步累计，EIS 的双对率为 34.80%，高于 Global-only 的 29.12%。但这一排序在训练后期发生了变化。

<details>
<summary>查看训练指标原始统计</summary>

<!-- BEGIN TRAINING TABLE -->

|方法|平均基础奖励|单次判断正确率|双序均对|一致率 · 全部槽|
|---|---|---|---|---|
|Global-only|0.4712|58.63%|29.12%|40.84%|
|EIS|0.5025|60.19%|34.80%|49.01%|
|ALC|0.5327|61.74%|39.00%|54.19%|

<!-- END TRAINING TABLE -->

</details>

#### 训练后期的表现分化

![最近 16 步的双对率和固定位置选择率。训练末段 Global-only 的双对率超过 EIS，仍低于 ALC](research/five_arm_judge/figures/training_dynamics.svg)

图中每个点汇总最近 16 步的采样，固定位置选择率沿用第 4.4 节的定义，以双序均有效的采样槽为分母。下表把 125 步分成四个不重叠的阶段，分别用该阶段的双对数除以全部采样槽数，得到训练 CCA。

| 训练 CCA | 第 1–32 步 | 第 33–64 步 | 第 65–96 步 | 第 97–125 步 |
| --- | ---: | ---: | ---: | ---: |
| Vanilla GRPO | 30.47% | 38.48% | 42.82% | 44.65% |
| Global-only | 29.49% | 18.07% | 28.42% | 41.87% |
| EIS | 25.93% | 38.28% | 42.43% | 32.31% |
| ALC | 28.32% | 39.06% | 42.53% | 46.94% |
| PA | 34.08% | 43.26% | 47.31% | 46.40% |

- **Global-only 的累计表现受训练中期低谷影响。** 第 55 步时，最近 16 步的固定位置选择率达到 80.08%，双对率仅为 12.89%。从第 65–96 步到第 97–125 步，固定位置选择率由 60.40% 降至 41.05%，双对率由 28.42% 升至 41.87%。
- **EIS 在训练后期已出现换序退化。** 同期，EIS 的固定位置选择率由 40.84% 升至 54.69%，双对率由 42.43% 降至 32.31%。仅看最后 16 步，Global-only 和 EIS 的单次判断准确率相差 0.65 pp（61.15% 和 60.50%），双对率却相差 7.80 pp（41.00% 和 33.20%）。
- **ALC 与 EIS 的差距主要在最后 29 步拉开。** 第 65–96 步，两者的双对率仅相差 0.10 pp。最后 29 步，ALC 的双对率升至 46.94%，领先 EIS 14.63 pp。全程 ALC 比 EIS 多出 335 个双对采样槽，其中 268 个（80%）来自这一阶段。结合第 5.2 节，降低局部优势的放大幅度可能有助于缓解后期退化。区分自适应权重和平均权重降低各自的作用，还需要固定权重对照。

[五臂逐步数据](research/five_arm_judge/results/TRAJECTORY_METRICS_ALL_ARMS.csv) · [五臂完整训练曲线与单项图](research/five_arm_judge/RESULTS.md#五臂完整训练曲线)

#### 训练收益能否迁移到外部任务

![累计训练采样与最终评测的 CCA 和固定位置选择率对比](research/five_arm_judge/figures/training_evaluation_comparison.svg)

**EIS 与 ALC 在外部评测中都落后于 Global-only，但训练后期的表现不同。** EIS 的双对率在训练末段已低于 Global-only。ALC 在最后 29 步仍领先 Global-only 5.08 pp，最终模型在 JudgeBench GPT、JudgeBench Claude 和 RewardBench 上的 CCA 却分别低于 Global-only 10.86、4.44 和 3.62 pp。

各步训练题目不同，训练指标来自当时策略的随机采样，评测指标来自第 125 步模型的 greedy 判断。要判断差距是否源于过拟合，需要在相同题目和解码设置下比较多个训练节点。

### 5.4 PA 的一致性奖励

PA 在 Global-only 的基础上加入一致性奖励。换序后两次都选对或两次都选错，模型都能获得一致性奖励。因此，需要同时考察一致率与 CCA，并区分新增的一致判断中有多少是双对、有多少是双错。

| 同槽判断组合 | 一致性项（每条） | 两条采样各自的总奖励 | 两条奖励之和 |
| --- | ---: | ---: | ---: |
| 双对 | +1 | +2.3 / +2.3 | +4.6 |
| 一对一错 | −1 | +0.3 / −1.7 | −1.4 |
| 双错 | +1 | +0.3 / +0.3 | +0.6 |

当另一侧已经选错时，当前侧选对或选错的单条总奖励均为 +0.3。按两条奖励之和计算，双错甚至高于一对一错。若希望奖励之和满足“双对 > 一对一错 > 双错”，可将一致性项的加减系数降至 0.5 以下，或仅对双对给予额外奖励。这一排序只描述奖励设计，具体训练效果仍需实验验证。

#### PA 在不同训练阶段的表现

下表沿用第 5.3 节的分段方式。差值均为 PA 减去 Global-only，单位为百分点（pp）。一致率差等于双对率差与双错率差之和，三者均按原始计数计算后再保留两位小数。

| 训练步数 | Global 一致率 | PA 一致率 | 一致率差 | 双对率差（CCA） | 双错率差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1–32 | 41.36% | 50.15% | +8.79 | +4.59 | +4.20 |
| 33–64 | 25.34% | 62.01% | +36.67 | +25.20 | +11.47 |
| 65–96 | 39.60% | 65.82% | +26.22 | +18.90 | +7.32 |
| 97–125 | 58.95% | 65.39% | +6.44 | +4.53 | +1.91 |
| **全程** | **40.84%** | **60.72%** | **+19.88** | **+13.54** | **+6.34** |

- **PA 在训练中期的一致率优势最大。** 第 33–64 步，PA 的一致率已达 62.01%，此时 Global-only 正处于训练低谷，两者相差 36.67 pp。最后两个阶段，PA 的一致率保持在 65% 左右，Global-only 则从 39.60% 回升到 58.95%，差距收窄至 6.44 pp。
- **四个阶段中，PA 的双对率和双错率均高于 Global-only。** 全程一致率提高了 19.88 pp，其中 13.54 pp 来自双对，6.34 pp 来自双错。最后 29 步，PA 的 CCA 仍高出 4.53 pp，双错率也高出 1.91 pp。

#### 从训练采样到最终评测

| 数据组 | Global CCA | PA CCA | Global 一致率 | PA 一致率 |
| --- | ---: | ---: | ---: | ---: |
| 训练采样（7,976 槽） | 29.12% | 42.67% | 40.84% | 60.72% |
| 内部开发集 | 58.89% | 59.68% | 71.94% | 72.33% |
| JudgeBench GPT | 36.57% | 32.57% | 54.00% | 48.29% |
| JudgeBench Claude | 30.74% | 28.15% | 47.41% | 44.44% |
| RewardBench | 72.80% | 70.12% | 81.54% | 78.86% |

上表的 CCA 与一致率均以全部采样槽或题对为分母。

**训练中的一致率和 CCA 优势没有稳定迁移到外部任务。** 与 Global-only 相比，PA 在开发集上的双对题数增加了 2 道，双错题数减少了 1 道，一致判断合计只增加了 1 道。在三个外部组上，PA 的 CCA 和一致率均低于 Global-only。在 JudgeBench GPT 和 Claude 上，PA 固定选位的题数分别多了 20 道和 8 道。在 RewardBench 上，两者的双错题数均为 261 道。PA 的双对题数少了 80 道，固定选位和至少一侧输出无效的题数分别多了 33 道和 47 道。

[完整评测与配对 bootstrap 结果](research/five_arm_judge/RESULTS.md) · [训练及行为统计](research/five_arm_judge/results/aggregate.json)

## 6. 讨论与后续工作

ALC 最初希望救援被全局基准低估的局部优秀采样。然而，在本项目以正确和错误两档奖励为主的场景中，只要整题同时存在两类奖励，正确采样的 Global Advantage 就为正，错误采样则为负。局部修正的主要作用实际上是改变采样之间的相对权重。加入无效输出后，有效错误采样可能出现符号冲突，但实际无效采样占比很低。

另一种思路是反向 ALC：

```math
A_{\rm Reverse}=A_g+(1-\lambda)A_\ell
```

反向 ALC 在两序奖励差距较大时减少局部增强，以避免过度放大排列内差异，保留排列间成分在 Advantage 中的相对作用。它的代价是减弱对弱排列罕见正确采样的额外强化；二值奖励下，两序均值相同且方差非零时，反向 ALC 等价于将原优势放大至两倍。

本轮实验中，Global-only 相比 Vanilla 在四个评测组的 CCA 均有提升，而 EIS、ALC 和 PA 在三个外部评测组的 CCA 均低于 Global-only。后续将分别检验 EIS 的后期退化、ALC 的训练收益与外部表现差异，以及 PA 的一致性奖励设计。

| 待验证问题 | 后续实验 |
| --- | --- |
| EIS 的后期退化和 ALC 的外部表现差距何时出现 | 在固定题集上用相同解码方式评测多个 Checkpoint |
| ALC 的收益来自自适应还是平均权重降低 | 固定 Local 权重、Reverse ALC |
| EIS/ALC 的优势组成与整体尺度的独立作用 | RMS 匹配消融 |
| 数据匹配及 PA 奖励的独立贡献 | 普通配对对照、正确性感知奖励、带门控 PA |
| 结果稳定性与标签可靠性 | 多种子、人工复审、240 道独立终评 |

实验范围：单训练种子；数据状态 `HOLD_FOR_HUMAN_REVIEW`，正式人工签署数 0；240 道独立终评处于候选生成阶段；严格匹配的逐对格式统计未公开；反向 ALC 为理论候选设计。实验限制与复现材料见[技术报告](research/five_arm_judge/FINAL_REPORT.md)及[后续研究记录](research/five_arm_judge/LIMITATIONS_AND_FUTURE_WORK.md)。

## 7. 代码与复现

| 内容 | 入口 |
| --- | --- |
| 算法 | [优势计算](research/five_arm_judge/permstudy/advantages.py) · [训练适配](research/five_arm_judge/permstudy/trainer_advantage.py) · [CPU 测试](research/five_arm_judge/tests) |
| 配置与评测 | [五臂配置](research/five_arm_judge/config/five_arms.json) · [推理](research/five_arm_judge/evaluation/run_public.py) · [计分](research/five_arm_judge/evaluation/score.py) |
| 数据与日志 | [aggregate.json](research/five_arm_judge/results/aggregate.json) · [五臂训练 CSV](research/five_arm_judge/results/TRAJECTORY_METRICS_ALL_ARMS.csv) · [三臂训练 CSV](research/five_arm_judge/results/TRAJECTORY_METRICS.csv) · [原始归档哈希清单](https://github.com/heziss666/PA-GRPO/blob/b6e7420617a88211b4d33084ada087f63fca33c4/research/five_arm_judge/manifest.json) |
| 研究材料 | [技术报告](research/five_arm_judge/FINAL_REPORT.md) · [复现说明](research/five_arm_judge/README.md) |

安装 Noto Sans CJK SC 等中文字体后，从仓库根目录执行以下命令重绘图表、更新自动生成的表格：

```bash
python -m pip install matplotlib==3.11.2
python research/five_arm_judge/analysis/render_readme.py
python research/five_arm_judge/analysis/render_training_dynamics.py
node research/five_arm_judge/analysis/render_comparison_bars.mjs
node research/five_arm_judge/analysis/render_position_bias.mjs
node research/five_arm_judge/analysis/render_training_comparison.mjs
python research/five_arm_judge/analysis/render_results.py
```

历史环境为 H800 80GB、CUDA 12.4、PyTorch 2.6.0、vLLM 0.8.5 和项目修改版 verl。公开包支持源码检查、CPU 单测与聚合结果复算；完整训练还需要受控语料、原批次文件、环境及模型权重。

## 参考文献

- [Learning to Judge with Equivalent Initial State Group Relative Policy Optimization](https://aclanthology.org/2026.acl-long.67/)
- [Mitigating Selection Bias in Large Language Models via Permutation-Aware GRPO](https://aclanthology.org/2026.acl-long.1621/)
- [MATH](https://arxiv.org/abs/2103.03874) · [ReClor](https://arxiv.org/abs/2002.04326)
- [JudgeBench](https://arxiv.org/abs/2410.12784) · [RewardBench](https://arxiv.org/abs/2403.13787)
- [PA-GRPO 上游](https://github.com/ECNU-Text-Computing/PA-GRPO) · [verl](https://github.com/verl-project/verl)
