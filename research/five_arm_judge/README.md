# LLM-as-Judge 的位置偏差与换序鲁棒性

一个偏好 Judge 可以在单次排序中取得较高准确率，同时对回答放在 A 还是 B 十分敏感。本项目把同一对回答交换位置，在相同模型、数据和更新预算下比较五种 GRPO 训练信号，并通过逐题配对评测检验这种敏感性。

**单 seed 实验中，Global-only 在三个外部评测分组的双序均正确率（CCA）均居五个训练臂之首。** 相比按单一排列分组的 Vanilla GRPO，JudgeBench GPT、JudgeBench Claude 和 RewardBench 分别提高 **9.14、9.63、4.72 个百分点**。冻结基座在 Claude 组仍优于所有训练臂。[完整计数与图表](RESULTS.md)

| 研究环节 | 实施 |
|---|---|
| 数据 | MATH / ReClor 同题正负回答，经独立 AI 内容筛查、题目及已知题族隔离、生成器方向与长度格式控制，冻结 997 对 |
| 训练 | Qwen2.5-7B-Instruct，LoRA，五臂共用题目批次，最终各 125 次更新 |
| 五个训练臂 | Vanilla 使用排列内优势；Global-only 使用整题优势；EIS 相加；ALC 对局部项自适应加权；PA-NoGate 在奖励中加入双序一致性后计算整题优势 |
| 评测 | 253 对开发题，3,605 对外部回答，基座及五个末步模型按 AB/BA 双序 greedy 评测 |
| 诊断 | 单序准确率、CCA、固定位置选择、无效输出、按题干配对的区间与训练优势分解 |

## 阅读入口

[GitHub 研究首页](../../README.md)汇总论文动机、对照、领域表现和机制分析。

- [研究报告、公式和训练日志分析](FINAL_REPORT.md)
- [完整结果表与关键图](RESULTS.md)
- [领域分组与双序指标](DOMAIN_RESULTS.md)
- [局限、独立终评与后续研究优先级](LIMITATIONS_AND_FUTURE_WORK.md)
- [简历表述](RESUME_PROJECT.md) · [面试问答](INTERVIEW_QA.md)

## 项目结构

| 路径 | 内容 |
|---|---|
| [优势实现](permstudy/advantages.py) / [训练适配器](permstudy/trainer_advantage.py) | 从实际五臂启动包提取的源码。标量计算、分组、零方差与 token mask |
| [算法单测](tests/test_controlled_advantages.py) | 现有 CPU 单测，包括 EIS、ALC、恒定奖励和身份约束 |
| [五臂配置](config/five_arms.json) | 实际配置的可分享字段、有效方法参数和共同批次摘要 |
| [原始公开基准推理脚本](evaluation/run_public.py) / [原始计分脚本](evaluation/score.py) | 保留历史提示词、AB/BA 构造、LoRA 哈希校验及评分协议。推理脚本依赖原 GPU 工作区的 guard997、项目解析器、权重及输入文件 |
| [计分与汇总](analysis/collect.py) / [研究首页图表](analysis/render_readme.py) / [完整结果表](analysis/render_results.py) | 从本地归档核对双序预测，并用公开聚合计数重建表图 |
| [聚合结果](results/aggregate.json) / [输入摘要](results/input_digests.json) | 按组计数、诊断、配对区间和原始归档 SHA256 |
| [训练轨迹](results/TRAJECTORY_METRICS.csv) | M2/M3/M4 每一步的计数及 16 步滚动统计 |

## 复现

在本文件所在目录运行。重建结果表与图需 Python、Matplotlib 和中文字体，例如 Noto Sans CJK SC、Noto Sans SC 或 Microsoft YaHei。

```bash
python -m pip install matplotlib==3.11.2
python analysis/render_readme.py
python analysis/render_results.py
```

在带有 PyTorch 的 CPU 环境运行算法检查。已实测 Python 3.12、PyTorch 2.6.0+cpu 和 pytest 8.4.2。

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install pytest==8.4.2
python -m pytest -q tests
```

持有原归档时可独立复算。将下例中的两个参数分别替换为含 `arms/`、`reports/`、`dev/` 的五臂末步归档，以及含 `pairs.jsonl`、`public_predictions.tgz`、`results.json` 的外评目录。输出目录可新建。发布包自带的聚合快照支持直接重画图表。

```bash
python analysis/collect.py PATH_TO_FIVE_ARM_ARCHIVE PATH_TO_PUBLIC_EVAL recomputed
```

历史训练环境为单张 H800 80GB、CUDA 12.4、PyTorch 2.6.0、vLLM 0.8.5 及项目修改版 verl。基座 revision 为 `a09a35458c702b33eeacc393d103063234e8bc28`。完整复跑需要受控训练语料、冻结批次、GPU 运行环境及权重。此目录提供 CPU 结果复现和机制核查。数据维持 `HOLD_FOR_HUMAN_REVIEW`，正式人工签署数为 0。
