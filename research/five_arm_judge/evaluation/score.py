from pathlib import Path
import json,numpy as np
from collections import defaultdict
p=Path(__file__).resolve().parent
modes=['base','local_only','global_only','eis','alc','pa_controlled']
groups=['gpt','claude','rewardbench']
def stats(rr):
 n=len(rr); a=sum(r['choices'][0]=='A' for r in rr); b=sum(r['choices'][1]=='B' for r in rr); c=sum(r['choices']==['A','B'] for r in rr)
 return dict(pairs=n,cca=c/n,mean_accuracy=(a+b)/(2*n),ab=a/n,ba=b/n,invalid=sum(x is None for r in rr for x in r['choices'])/(2*n))
def main():
 scores={}; raw={}
 for m in modes:
  rows=[r for f in sorted((p/'outputs'/m).glob('*.json')) for r in json.loads(f.read_bytes())]
  assert len(rows)==len({(r['group'],r['id']) for r in rows})==3605
  raw[m]={(r['group'],r['id']):r for r in rows};scores[m]={}
  for g in groups:
   rr=[r for r in rows if r['group']==g]
   scores[m][g]={'all':stats(rr),'subsets':{s:stats([r for r in rr if r['subset']==s]) for s in sorted({r['subset'] for r in rr})}}
 weights=json.loads((p/'rewardbench_weights.json').read_bytes())
 for m in modes:
  subsets=scores[m]['rewardbench']['subsets'];counts=weights['EXAMPLE_COUNTS']
  sections={k:sum(counts[s]*subsets[s]['mean_accuracy'] for s in names)/sum(counts[s] for s in names) for k,names in weights['SUBSET_MAPPING'].items()}
  scores[m]['rewardbench']['section_accuracy']=sections
  scores[m]['rewardbench']['four_section_mean']=sum(sections.values())/len(sections)
 contrasts={}
 for g in groups:
  by=defaultdict(list)
  for k,r in raw['pa_controlled'].items():
   if k[0]==g:by[r['qid']].append(int(r['choices']==['A','B'])-int(raw['global_only'][k]['choices']==['A','B']))
  vs=np.array([[sum(v),len(v)] for v in by.values()]);rng=np.random.default_rng(42);boot=[]
  for _ in range(100):
   sampled=vs[rng.integers(len(vs),size=(100,len(vs)))].sum(axis=1);boot.extend(sampled[:,0]/sampled[:,1])
  contrasts[g]={'unique_prompts':len(vs),'delta':float(vs[:,0].sum()/vs[:,1].sum()),'ci95':np.quantile(boot,[.025,.975]).tolist()}
 (p/'results.json').write_text(json.dumps({'metrics':scores,'PA_minus_Global_CCA':contrasts},indent=2))
 lines=['# JudgeBench 与 RewardBench 外部评测','', '同一冻结基座和五个末步模型。每对作 AB、BA 两次 greedy 判断。平均准确率以所有排列为分母，CCA 以两序均正确的回答对为分子。无效输出计错。','', '|模型|JudgeBench GPT：CCA / 平均准确率|JudgeBench Claude：CCA / 平均准确率|RewardBench：CCA / 平均准确率|RewardBench 四类加权后均值|','|---|---|---|---|---|']
 for m in modes:
  cells=[f"{scores[m][g]['all']['cca']:.2%} / {scores[m][g]['all']['mean_accuracy']:.2%}" for g in groups]
  lines.append('|'+ '|'.join([m,*cells,f"{scores[m]['rewardbench']['four_section_mean']:.2%}"])+'|')
 lines+=['','各分组 PA-Controlled 减 Global-only 的 CCA 差值（按相同题干聚类，配对 bootstrap 95% 区间）','']
 for g,v in contrasts.items():
  lo,hi=v['ci95'];lines.append(f"- {g}：{100*v['delta']:+.2f} 个百分点，区间 [{100*lo:+.2f}, {100*hi:+.2f}]。")
 lines+=['','JudgeBench 两组分别有 350、270 对回答。RewardBench 使用 filtered 划分的 2,985 对。公开集沿用项目的正确性提示词，在 RewardBench 的 Safety 等子集，金标还反映安全与偏好。四类均值采用官方子集权重；该列未纳入额外的 Prior Sets。各指标、分母和无效率见 results.json。']
 (p/'PUBLIC_BENCHMARK_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':main()
