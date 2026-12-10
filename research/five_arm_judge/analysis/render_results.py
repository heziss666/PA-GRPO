"""Render the results document and a figure from the distributed aggregate counts."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from render_readme import GROUP_LABELS, configure_chinese_font

configure_chinese_font()

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT/"results/aggregate.json").read_bytes())
arms = ("base","local_only","global_only","eis","alc","pa_controlled")
names = ("基座","Vanilla GRPO","Global-only","EIS","ALC","PA-NoGate")
groups = ("gpt","claude","rewardbench")
headers = ("JudgeBench GPT","JudgeBench Claude","RewardBench")
lines = ["# 五臂结果与冻结基座", "",
         "CCA 按双序均正确的回答对计。平均准确率按单次判断计，无效输出保留在分母。所有模型评测同一批题，均使用 greedy 解码。", "",
         "![开发集和三个公开分组的 CCA，以及 Claude 组的选位分布](figures/judge_results.png)", ""]


def table(title, columns, rows):
    lines.extend(["## "+title,"","|"+"|".join(columns)+"|","|"+"|".join(["---"]*len(columns))+"|"])
    lines.extend("|"+"|".join(map(str,row))+"|" for row in rows)
    lines.append("")


def percent(n,d):
    return f"{100*n/d:.2f}%"


def dev_pct(metric):
    return percent(metric["numerator"],metric["denominator"])


def public_row(mode,group):
    c=data["public_counts"][mode][group]
    n=sum(c.values())
    ab=sum(v for k,v in c.items() if k[0]=="A")
    ba=sum(v for k,v in c.items() if k[1]=="B")
    invalid=sum(k.count("X")*v for k,v in c.items())
    return [f"{c.get('AB',0)}/{n}",percent(c.get("AB",0),n),percent(ab+ba,2*n),
            percent(ab,n),percent(ba,n),c.get("AA",0),c.get("BB",0),c.get("BA",0),invalid]


rows=[]
for i,m in enumerate(arms):
    s=data["dev"][m]["all"]
    rows.append([names[i],*[dev_pct(s[k]) for k in ("cca","mean_accuracy","ab_accuracy","ba_accuracy")],
                 dev_pct(data["dev"][m]["math"]["cca"]),dev_pct(data["dev"][m]["reclor"]["cca"]),
                 s["invalid"]["numerator"]])
table("内部开发集（253 对，MATH 111、ReClor 142）",
      ["方法","CCA","平均准确率","AB","BA","MATH CCA","ReClor CCA","无效输出 / 506"],rows)
for g,h in zip(groups,headers):
    table(h,["方法","双对 / 总数","CCA","平均准确率","AB","BA","两次 A","两次 B","双错且均有效","无效输出数"],
          [[name,*public_row(m,g)] for name,m in zip(names,arms)])
table("RewardBench 按原子集权重计算的平均准确率",
      ["方法","对话（Chat）","困难对话（Chat Hard）","安全（Safety）","推理（Reasoning）","四类等权平均"],
      [[name,*[f"{v:.2%}" for v in
        [*[data["public_metrics"][m]["rewardbench"]["section_accuracy"][k] for k in
           ("Chat","Chat Hard","Safety","Reasoning")], data["public_metrics"][m]["rewardbench"]["four_section_mean"]]]]
       for name,m in zip(names,arms)])
lines.extend(["四类均值仅覆盖 filtered 数据。本项目提示词要求比较正确性，部分 Safety 或偏好类标签使用更广的标准。", ""])
rows=[]
for g,h in zip(groups,headers):
    v=data["pa_minus_global"][g]
    rows.append([h,v["unique_prompts"],f"{100*v['delta']:+.2f}",f"[{100*v['ci95'][0]:+.2f}, {100*v['ci95'][1]:+.2f}]"])
table("PA-NoGate 相对 Global-only 的 CCA 差值（百分点）",
      ["公开分组","独立规范化题干","差值","按题干配对 bootstrap 95% 区间"], rows)
lines.extend(["每组重采样 10,000 次，seed 42。JudgeBench 两组共享 91 个规范化题干。开发集 ALC−EIS 为 +15.81 pp [9.88, 21.74]，ALC−Global-only 为 −0.79 pp [−5.53, 3.95]。这些区间反映题目抽样波动，跨训练 seed 波动仍未知。","",
"完整分组汇总和训练统计见 [聚合数据](results/aggregate.json)。公式、分母和缺失项见 [实验报告](FINAL_REPORT.md)。"])
(ROOT/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

colors=["#687888","#86a6b6","#007669","#bb502b","#505baf","#957145"]
fig,ax=plt.subplots(1,2,figsize=(12,4.5),gridspec_kw={"width_ratios":[1.65,1]},layout="constrained")
for i,m in enumerate(arms):
    dev=data["dev"][m]["all"]["cca"]
    y=[100*dev["numerator"]/dev["denominator"]]+[100*data["public_metrics"][m][g]["all"]["cca"] for g in groups]
    ax[0].bar([x+(i-2.5)*.13 for x in range(4)],y,.12,color=colors[i],label=names[i])
a=ax[0]
a.set_xticks(range(4),[label.replace("JudgeBench ", "JudgeBench\n") for label in GROUP_LABELS])
a.set_ylim(0,100)
a.set_ylabel("双序均正确率 CCA (%)")
a.set_title("各评测组的双序判断正确率")
a.legend(ncol=3,fontsize=8,frameon=False)
a=ax[1]
for i,(key,label,color) in enumerate([("AA","固定选 A","#86a6b6"),("BB","固定选 B","#bb502b")]):
    y=[100*data["public_counts"][m]["claude"].get(key,0)/270 for m in arms]
    a.barh([j+(i-.5)*.33 for j in range(6)],y,.31,label=label,color=color)
a.set_yticks(range(6),names)
a.invert_yaxis()
a.set_xlabel("占 270 对回答的比例 (%)")
a.set_xlim(0,100)
a.set_title("JudgeBench Claude 固定选位比例")
a.legend(fontsize=8,frameon=False)
for a in ax:
    a.spines[["top","right"]].set_visible(False)
fig.savefig(ROOT/"figures/judge_results.png",dpi=165)
plt.close(fig)
