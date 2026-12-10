"""Render the research README figures and tables from published aggregate records."""

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import get_font_names

ROOT = Path(__file__).resolve().parents[1]
MODES = ("base", "local_only", "global_only", "eis", "alc", "pa_controlled")
LABELS = ("基座", "Vanilla GRPO", "Global-only", "EIS", "ALC", "PA-NoGate")
GROUPS = ("dev", "gpt", "claude", "rewardbench")
GROUP_LABELS = ("开发集", "JudgeBench GPT", "JudgeBench Claude", "RewardBench")
COLORS = ("#68798B", "#86A3AA", "#00746C", "#B55035", "#574A97", "#9B691B")
OUTCOMES = (
    ("AB", "两序均正确", "#00746C"),
    ("BA", "两序均错误", "#C36C45"),
    ("AA", "固定选 A", "#7CA7C4"),
    ("BB", "固定选 B", "#55468D"),
    ("invalid", "至少一序无效", "#CED4DA"),
)
PALETTE = LinearSegmentedColormap.from_list("teal", ["#F4F7F7", "#A6D8CE", "#08665D"])
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.labelcolor": "#253444",
    "xtick.color": "#253444", "ytick.color": "#253444",
    "text.color": "#162638", "font.size": 11,
})


def configure_chinese_font():
    installed = set(get_font_names())
    families = ("Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", "Noto Sans SC", "SimHei")
    for family in families:
        if family in installed:
            plt.rcParams["font.family"] = [family, "DejaVu Sans"]
            return
    raise RuntimeError("绘制中文图表需要安装 Noto Sans CJK SC 或 Microsoft YaHei 等中文字体。")


def counts_metrics(counts):
    n = sum(counts.values())
    double_valid = sum(counts.get(k, 0) for k in ("AB", "BA", "AA", "BB"))
    consistent = counts.get("AB", 0) + counts.get("BA", 0)
    correct = sum(v * ((a == "A") + (b == "B")) for (a, b), v in counts.items())
    invalid = sum(k.count("X") * v for k, v in counts.items())
    return n, counts.get("AB", 0) / n, correct / (2*n), consistent / n, consistent / double_valid, invalid / (2*n)


def dev_metrics(values):
    n = values["cca"]["denominator"]
    valid = values["double_valid"]["numerator"]
    consistent = values["cca"]["numerator"] + values["both_wrong"]["numerator"]
    return (n, values["cca"]["numerator"]/n, values["mean_accuracy"]["numerator"]/(2*n),
            consistent/n, consistent/valid, values["invalid"]["numerator"]/(2*n))


def combined_counts(subsets, names):
    total = Counter()
    for name in names:
        total.update(subsets[name])
    return total


def save(fig, name):
    fig.savefig(ROOT / "figures" / name, dpi=150, facecolor="white")
    plt.close(fig)


def heatmap(axis, matrix, columns, title):
    axis.imshow(matrix, cmap=PALETTE, vmin=0, vmax=100, aspect="auto")
    axis.set_xticks(range(len(columns)), columns)
    axis.set_yticks(range(len(LABELS)), LABELS)
    axis.tick_params(length=0)
    axis.set_title(title, pad=12, loc="left")
    for row, values in enumerate(matrix):
        for column, value in enumerate(values):
            axis.text(column, row, f"{value:.1f}", ha="center", va="center",
                      color="white" if value >= 64 else "#162638", fontsize=10)


def markdown_table(columns, rows):
    return "\n".join(
        "|" + "|".join(map(str, row)) + "|"
        for row in (columns, ["---"] * len(columns), *rows)
    )


def pct(value):
    return f"{100*value:.2f}%"


def headline(data):
    metrics = [
        [dev_metrics(data["dev"][mode]["all"])] +
        [counts_metrics(data["public_counts"][mode][group]) for group in GROUPS[1:]]
        for mode in MODES
    ]
    titles = [f"{label} ({value[0]})" for label, value in zip(GROUP_LABELS, metrics[0])]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1), layout="constrained")
    labels = [label.replace("JudgeBench ", "JudgeBench\n") for label in GROUP_LABELS]
    for axis, index, title in zip(axes, (1, 3), ("双序均正确率 CCA (%)", "两序选中同一回答的比例 (%)")):
        heatmap(axis, [[m[index]*100 for m in row] for row in metrics], labels, title)
    save(fig, "overview.png")

    rows = []
    for i, row in enumerate(metrics):
        cells = [pct(value[1]) for value in row]
        for j, value in enumerate(row):
            if value[1] == max(m[j][1] for m in metrics):
                cells[j] = f"**{cells[j]}**"
        rows.append([LABELS[i], *cells])
    return markdown_table(["CCA", *titles], rows), metrics


def domains(data, overall):
    related = (("dev","math","开发集 MATH"), ("dev","reclor","开发集 ReClor"),
               ("gpt","livebench-math","GPT 数学"), ("claude","livebench-math","Claude 数学"),
               ("gpt","livebench-reasoning","GPT 推理"), ("claude","livebench-reasoning","Claude 推理"))
    cross = (("gpt","knowledge","GPT 知识"), ("claude","knowledge","Claude 知识"),
             ("gpt","livecodebench","GPT 编程"), ("claude","livecodebench","Claude 编程"))
    reward_weights = json.loads((ROOT/"evaluation/rewardbench_weights.json").read_bytes())
    category_labels = {"Chat":"对话", "Chat Hard":"困难对话", "Safety":"安全", "Reasoning":"推理"}
    reward = [("rewardbench", names, f"{category_labels[name]}（{name}）")
              for name, names in reward_weights["SUBSET_MAPPING"].items()]

    def metrics(mode, group, key):
        if group == "dev":
            return dev_metrics(data["dev"][mode][key])
        subsets = data["public_subset_counts"][mode][group]
        if key == "knowledge":
            key = [name for name in subsets if name.startswith("mmlu-pro-")]
        counts = subsets[key] if isinstance(key, str) else combined_counts(subsets, key)
        return counts_metrics(counts)

    fig, axes = plt.subplots(2, 1, figsize=(10.8, 7.0), layout="constrained")
    for axis, cols, title in zip(axes, (related, cross),
                                  ("训练领域及相关外部任务", "JudgeBench 跨领域任务")):
        labels = [f"{label}\n（{metrics('base', group, key)[0]} 对）" for group, key, label in cols]
        heatmap(axis, [[100*metrics(mode, group, key)[1] for group, key, _ in cols] for mode in MODES],
                labels, title + " · CCA (%)")
    save(fig, "domains.png")

    headers = ["模型", "分组", "题对", "CCA", "平均准确率", "一致率 · 全部对", "一致率 · 双序有效", "无效率"]
    doc = ["# 领域分组与双序指标", "",
           "无效判断在准确率与 CCA 的分母内。一致率同时报告全部对和双序有效对两种分母，无效率按单次判断计。"]
    for title, cols in (("整体", [(g, None, n) for g, n in zip(GROUPS, GROUP_LABELS)]),
                        ("训练领域及相关外部任务", related), ("跨领域 JudgeBench", cross), ("RewardBench 四类", reward)):
        rows = []
        for i, mode in enumerate(MODES):
            for j, (group, key, label) in enumerate(cols):
                value = overall[i][j] if key is None else metrics(mode, group, key)
                rows.append([LABELS[i], label, value[0], *(pct(v) for v in value[1:])])
        doc.extend(["", "## " + title, "", markdown_table(headers, rows)])
    doc.extend(["", "RewardBench 四类按样本数聚合。按官方子集权重的四类平均准确率见[完整结果](RESULTS.md)。"])
    (ROOT/"DOMAIN_RESULTS.md").write_bytes(("\n".join(doc)+"\n").encode())


def behavior(data):
    fig, ax = plt.subplots(figsize=(10.0, 4.2), layout="constrained")
    left = [0] * len(MODES)
    for key, label, color in OUTCOMES:
        values = []
        for mode in MODES:
            counts = data["public_counts"][mode]["claude"]
            values.append(sum(v for k, v in counts.items() if "X" in k) if key == "invalid" else counts.get(key, 0))
        ax.barh(LABELS, values, left=left, label=label, color=color)
        for i, value in enumerate(values):
            if value >= 12:
                ax.text(left[i]+value/2, i, str(value), ha="center", va="center",
                        color="#152638" if key in ("AA", "invalid") else "white")
        left = [a+b for a,b in zip(left, values)]
    assert left == [270] * len(MODES)
    ax.set(xlim=(0,270), xlabel="回答对数量", title="JudgeBench Claude 换序判断分布")
    ax.invert_yaxis()
    ax.legend(ncols=5, loc="upper center", bbox_to_anchor=(.5,-.19), frameon=False, fontsize=9)
    save(fig, "swap_behavior.png")


def mechanisms(data, overall):
    selected = ("global_only", "alc", "eis")
    x = [0, data["training"]["alc"]["lambda_mean"], 1]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), layout="constrained")
    rms = [data["training"][mode]["rms"]["final"] for mode in selected]
    axes[0].scatter(x, rms, s=62, color=[COLORS[MODES.index(mode)] for mode in selected])
    for value, y, mode in zip(x, rms, selected):
        axes[0].annotate(f"{LABELS[MODES.index(mode)]}  {y:.3f}", (value, y),
                         xytext=(0,9), textcoords="offset points", ha="center")
    axes[0].set(xlim=(-.22,1.22), ylim=(0,1.32), ylabel="最终优势 RMS", title="训练优势的幅度")
    for i, label in enumerate(GROUP_LABELS):
        values = [100*overall[MODES.index(mode)][i][1] for mode in selected]
        axes[1].plot(x, values, "o--", label=label, linewidth=1.1)
    axes[1].set(xlim=(-.1,1.1), ylim=(0,85), ylabel="CCA (%)", title="统一使用第 125 步权重的评测结果")
    axes[1].legend(ncols=2, frameon=False, fontsize=9)
    for axis in axes:
        axis.set_xticks(x, ["0", f"{x[1]:.3f}", "1"])
        axis.set_xlabel("附加局部项的平均权重")
        axis.grid(axis="y", alpha=.22)
    save(fig, "local_weight.png")

    with (ROOT/"results/TRAJECTORY_METRICS.csv").open(newline="", encoding="utf-8-sig") as file:
        steps = list(csv.DictReader(file))
    plot_training_trajectory(steps, selected)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.85), layout="constrained")
    for mode in selected:
        i = MODES.index(mode)
        rows = [r for r in steps if r["mode"] == mode and r["rolling16_reward"]]
        axes[0].plot([int(r["step"]) for r in rows], [float(r["rolling16_reward"]) for r in rows],
                     color=COLORS[i], label=LABELS[i], linewidth=2)
    axes[0].set(title="训练过程中的采样", xlabel="更新步数", ylabel="基础奖励（最近 16 步）")
    axes[0].legend(frameon=False, fontsize=9)
    for j, i in enumerate(MODES.index(mode) for mode in selected):
        axes[1].bar([k+(j-1)*.23 for k in range(3)], [100*value[1] for value in overall[i][1:]],
                    width=.22, color=COLORS[i], label=LABELS[i])
    axes[1].set_xticks(range(3), [label.replace("JudgeBench ", "JudgeBench\n") for label in GROUP_LABELS[1:]])
    axes[1].set(ylim=(0,100), ylabel="CCA (%)", title="第 125 步的外部评测结果")
    save(fig, "training_vs_evaluation.png")
    summary = []
    for mode in ("global_only", "eis", "alc"):
        rows = [r for r in steps if r["mode"] == mode]
        rollouts = sum(int(r["step_rollouts"]) for r in rows)
        slots = sum(int(r["step_slots"]) for r in rows)
        assert rollouts == data["training"][mode]["rows"] and 2*slots == rollouts
        reward = sum(float(r["step_reward"])*int(r["step_rollouts"]) for r in rows)/rollouts
        correct = sum(int(r["step_correct"]) for r in rows)
        both_correct = sum(int(r["step_double_correct"]) for r in rows)
        both_wrong = sum(int(r["step_double_wrong"]) for r in rows)
        summary.append([LABELS[MODES.index(mode)], f"{reward:.4f}", pct(correct/rollouts),
                        pct(both_correct/slots), pct((both_correct+both_wrong)/slots)])
    return markdown_table(["方法", "平均基础奖励", "单次判断正确率", "双序均对", "一致率 · 全部槽"], summary)


def plot_training_trajectory(steps, selected):
    fig, axes = plt.subplots(3, 1, figsize=(10.8, 7.2), sharex=True, layout="constrained")
    for axis, key, scale, label in zip(
        axes,
        ("rolling16_accuracy", "rolling16_disagreement", "rolling16_reward"),
        (100, 100, 1),
        ("采样正确率 (%)", "两序固定选同一位置 (%)", "平均基础奖励"),
    ):
        for mode in selected:
            i = MODES.index(mode)
            rows = [r for r in steps if r["mode"] == mode and r[key]]
            axis.plot([int(r["step"]) for r in rows], [scale*float(r[key]) for r in rows],
                      color=COLORS[i], label=LABELS[i], linewidth=1.7)
        axis.set_ylabel(label)
        axis.grid(alpha=.22)
    axes[0].set_title("不同方法的训练采样轨迹", loc="left")
    axes[0].legend(ncols=3, frameon=False)
    axes[-1].set_xlabel("训练步数（最近 16 步滚动统计）")
    save(fig, "TRAINING_TRAJECTORY.png")


def pa_diagnostics(data):
    slots = data["training"]["pa_controlled"]["slot_counts"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.55), layout="constrained", gridspec_kw={"width_ratios":[.85,1.25]})
    chart = axes[0]
    values = [slots["consistent_correct"], slots["consistent_wrong"]]
    chart.barh([OUTCOMES[0][1], OUTCOMES[1][1]], values, color=[OUTCOMES[0][2], OUTCOMES[1][2]])
    for i, v in enumerate(values):
        chart.text(v-65, i, f"{v:,} ({v/sum(values):.1%})", ha="right", va="center", color="white", fontsize=10)
    chart.set(xlim=(0,3900), xlabel="AB/BA 训练采样槽数", title="获得 +1 一致性奖励的采样槽")
    chart.invert_yaxis()
    chart = axes[1]
    transitions = data["pa_cca_transitions"]
    all_lost = [sum(transitions[group]["lost"].values()) for group in GROUPS[1:]]
    left = [0] * 3
    for label, keys, color in (("固定选位", ("AA","BB"), "#55468D"),
                               (OUTCOMES[1][1], ("BA",), OUTCOMES[1][2]), ("无效", ("invalid",), "#ABB5C0")):
        values = [sum(transitions[g]["lost"].get(k,0) for k in keys) for g in GROUPS[1:]]
        chart.barh(GROUP_LABELS[1:], values, color=color, left=left, label=label)
        left = [a+b for a,b in zip(left,values)]
    for j, (group, lost) in enumerate(zip(GROUPS[1:], all_lost)):
        chart.text(lost+3, j, f"−{lost} / +{transitions[group]['gained']}", va="center", fontsize=10)
    chart.set(xlim=(0,max(all_lost)*1.28), xlabel="丢失的双对数（右侧标注新增数）", title="Global-only 到 PA-NoGate 的结果变化")
    chart.invert_yaxis()
    chart.legend(ncols=3, loc="upper center", bbox_to_anchor=(.5,-.21), frameon=False, fontsize=9)
    save(fig,"pa_consistency.png")


def replace_table(document, name, table):
    left, right = f"<!-- BEGIN {name} -->", f"<!-- END {name} -->"
    before, marker, rest = document.partition(left)
    _, end, after = rest.partition(right)
    if not marker or not end:
        raise ValueError(f"The root README is missing the {name} table markers")
    return before+left+"\n\n"+table+"\n\n"+right+after


def main():
    configure_chinese_font()
    data = json.loads((ROOT/"results/aggregate.json").read_bytes())
    table, overall = headline(data)
    domains(data, overall)
    behavior(data)
    training = mechanisms(data, overall)
    pa_diagnostics(data)
    readme = ROOT.parents[1] / "README.md"
    document = replace_table(readme.read_text(encoding="utf-8"), "CCA TABLE", table)
    readme.write_bytes(replace_table(document, "TRAINING TABLE", training).encode())


if __name__ == "__main__":
    main()
