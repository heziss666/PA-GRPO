"""Rebuild the rolling CCA and fixed-position plots in README section 5.3."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, get_font_names
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
STYLES = {
    "global_only": ("Global-only", "#00746c", "o"),
    "alc": ("ALC", "#6653a0", "s"),
    "eis": ("EIS", "#b55035", "^"),
}
INK, NOTE, GRID = "#172638", "#506477", "#dce4eb"


def trajectories():
    """Use counts rather than means of step rates to account for the smaller last batch."""
    series = {mode: [] for mode in STYLES}
    with (ROOT / "results/TRAJECTORY_METRICS_ALL_ARMS.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            mode = row["mode"]
            if mode not in series or not row["rolling16_slots"]:
                continue
            slots = int(row["rolling16_slots"])
            valid = slots - int(row["rolling16_invalid_pair"])
            cca = int(row["rolling16_double_correct"]) / slots
            fixed = int(row["rolling16_same_position"]) / valid
            series[mode].append((int(row["step"]), 100 * cca, 100 * fixed))
    for mode, rows in series.items():
        rows.sort()
        if [r[0] for r in rows] != list(range(16, 126)):
            raise ValueError(f"Expected one full window per step from 16 to 125 for {mode}")
    return series


def main():
    series = trajectories()
    installed = set(get_font_names())
    # Some Matplotlib builds index Noto's multi-face CJK collection under JP.
    families = ("Noto Sans CJK SC", "Noto Sans SC", "Microsoft YaHei", "PingFang SC", "Noto Sans CJK JP")
    family = next((name for name in families if name in installed), None)
    if family is None:
        raise RuntimeError("请先安装 Noto Sans CJK SC 等中文字体。")

    def font(size, bold=False):
        return FontProperties(family=[family], size=size, weight="bold" if bold else "normal")

    plt.rcParams.update({
        "svg.fonttype": "path", "svg.hashsalt": "grpo53", "path.simplify": False,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    })
    fig = plt.figure(figsize=(14, 5.85), facecolor="white")

    def label(x, y, text, size, bold=False, color=INK, align="left"):
        fig.text(x, y, text, fontproperties=font(size, bold), color=color, ha=align, va="center")

    label(.026, .925, "训练后段，Global-only 的双对率反超 EIS，仍低于 ALC", 20, True)
    label(.026, .845, "按最近 16 步的样本数加权汇总，右侧数字为第 110–125 步的统计结果。", 12, color=NOTE)
    panels = [
        ("双对率（CCA）", (10, 55), [10, 20, 30, 40, 50]),
        ("固定位置选择率", (25, 85), [30, 40, 50, 60, 70, 80]),
    ]
    for i, (title, limits, ticks) in enumerate(panels):
        left = .06 + .493 * i
        ax = fig.add_axes([left, .227, .366, .473])
        label(left, .764, title, 14, True)
        ax.set(xlim=(15, 126), ylim=limits, xticks=[16, 32, 48, 64, 80, 96, 112, 125], yticks=ticks)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#acb9c6")
        ax.tick_params(colors=NOTE, labelsize=11, length=0, pad=6)
        for mode, (name, color, marker) in STYLES.items():
            steps = [row[0] for row in series[mode]]
            values = [row[i + 1] for row in series[mode]]
            ax.plot(steps, values, color=color, lw=2.15, label=name, marker=marker,
                    markersize=4.8, markevery=[16, 48, 80, 109], mec="white", mew=.5)
            ax.annotate(f"{values[-1]:.1f}%", xy=(steps[-1], values[-1]), xytext=(7, 0),
                        textcoords="offset points", fontsize=11.5, fontweight="bold",
                        color=color, ha="left", va="center")
        ax.set_xlabel("训练步数", fontproperties=font(11), color=NOTE, labelpad=4)

    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="center right", bbox_to_anchor=(.986, .844),
               fontsize=12, ncol=3, frameon=False, handletextpad=.5, columnspacing=1.1,
               labelcolor=INK, markerscale=1.5)
    fig.add_artist(Line2D([.025, .975], [.095, .095], transform=fig.transFigure, color=GRID, lw=.8))
    label(.026, .052, "双对率按全部采样槽计算，固定位置选择率按双序均有效的采样槽计算。"
          "各步题目不同，曲线反映训练采样表现。", 10.6, color=NOTE)
    label(.974, .052, "PA-GRPO   /   seed 42", 10.4, color=NOTE, align="right")
    fig.savefig(ROOT / "figures/training_dynamics.svg",
                metadata={"Date": None, "Title": "Global-only、ALC 与 EIS 的双对率和固定位置选择率"})
    plt.close(fig)


if __name__ == "__main__":
    main()
