// Recompute charts from training trajectories and exact evaluation counts.
import {readFileSync,writeFileSync} from "node:fs";
import {fileURLToPath} from "node:url";
import {dirname,resolve} from "node:path";
function renderTrainingComparison(aggregate,csv){
 const modes=["global_only","alc","eis"],names=["Global-only","ALC","EIS"],colors=["#00746c","#6653a0","#b55035"];
 const [head,...lines]=csv.trim().split(/\r?\n/),cols=head.split(",");
 const rows=lines.map(line=>Object.fromEntries(line.split(",").map((v,i)=>[cols[i],cols[i]==="mode"?v:Number(v)])));
 const training=modes.map(m=>{
  const d=rows.filter(r=>r.mode===m),sum=k=>d.reduce((s,x)=>s+x[k],0),n=sum("step_rollouts"),slots=sum("step_slots"),valid=slots-sum("step_invalid_pair");
  if(d.length!==125||new Set(d.map(x=>x.step)).size!==125||n!==15952||slots!==7976||sum("step_double_correct")+sum("step_double_wrong")+sum("step_same_position")!==valid||sum("step_correct")+sum("step_wrong")+sum("step_invalid")!==n)throw Error("Invalid training counts "+m);
  const counts=aggregate.training[m].slot_counts;
  if(counts.consistent_correct!==sum("step_double_correct")||counts.consistent_wrong!==sum("step_double_wrong")||counts.inconsistent!==sum("step_same_position")||counts.invalid!==sum("step_invalid_pair"))throw Error("Training aggregate mismatch "+m);
  return {reward:d.reduce((s,x)=>s+x.step_reward*x.step_rollouts,0)/n,accuracy:100*sum("step_correct")/n,cca:100*sum("step_double_correct")/slots,consistency:100*(sum("step_double_correct")+sum("step_double_wrong"))/slots,fixed:100*sum("step_same_position")/valid};
 });
 const groups=[{label:"训练采样",sub:"累计 7,976 槽",values:training},{label:"内部开发集",sub:"253 对",values:modes.map(m=>{const d=aggregate.dev[m].all;return {cca:100*d.cca.numerator/d.cca.denominator,fixed:100*d.inconsistent.numerator/d.double_valid.numerator};})},...["gpt","claude","rewardbench"].map((g,i)=>{
  const label=["JudgeBench GPT","JudgeBench Claude","RewardBench"][i];
  const values=modes.map(m=>{const c=aggregate.public_counts[m][g],n=Object.values(c).reduce((a,b)=>a+b,0),valid=(c.AB||0)+(c.BA||0)+(c.AA||0)+(c.BB||0);
   if(n!==[350,270,2985][i])throw Error("Unexpected evaluation count "+g);
   return {cca:100*(c.AB||0)/n,fixed:100*((c.AA||0)+(c.BB||0))/valid};});
  return {label,sub:[350,270,2985][i].toLocaleString("en-US")+" 对",values};
 })];
 const W=1100;
 const start=(h,title,sub)=>`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${h}" viewBox="0 0 ${W} ${h}" role="img" aria-label="${title}"><rect width="${W}" height="${h}" fill="#ffffff"/><g font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" fill="#172638"><text x="25" y="34" font-size="24" font-weight="700">${title}</text><text x="25" y="58" font-size="14" fill="#526475">${sub}</text>`;
 const end="</g></svg>\n";
 const legend=(y)=>names.map((n,i)=>`<rect x="${25+i*170}" y="${y-11}" width="14" height="14" rx="2" fill="${colors[i]}"/><text x="${46+i*170}" y="${y+1}" font-size="14">${n}</text>`).join("");
 let svg=start(330,"训练期间表现：额外局部优势的收益","125 步累计 on-policy 采样，每种方法 15,952 条判断 / 7,976 个采样槽。")+legend(84);
 const metrics=[["reward","平均基础 Reward",0.6,4],["accuracy","单次判断正确率",100,2],["consistency","双序一致率",100,2]];
 for(let i=0;i<metrics.length;i++){
  const [key,label,max,dec]=metrics[i],x=25+355*i,y=105,bx=x+104,bw=170;
  svg+=`<rect x="${x}" y="${y}" width="340" height="196" rx="9" fill="#f7f9fb" stroke="#dce4eb"/><text x="${x+13}" y="${y+25}" font-size="16" font-weight="700">${label}</text>`;
  [0,max/2,max].forEach(t=>{const xx=bx+t/max*bw;svg+=`<line x1="${xx}" y1="${y+51}" x2="${xx}" y2="${y+170}" stroke="#dce4eb"/><text x="${xx}" y="${y+44}" text-anchor="middle" font-size="11" fill="#526475">${key==="reward"?t.toFixed(1):t+"%"}</text>`});
  training.forEach((d,k)=>{const yy=y+61+37*k,w=d[key]/max*bw,txt=d[key].toFixed(dec)+(key==="reward"?"":"%");svg+=`<text x="${x+13}" y="${yy+15}" font-size="13">${names[k]}</text><rect x="${bx}" y="${yy}" width="${w.toFixed(3)}" height="22" rx="3" fill="${colors[k]}"/><text x="${(bx+w+5).toFixed(3)}" y="${yy+15}" font-size="12" font-weight="${k===1?700:400}">${txt}</text>`});
 }
 svg+=`<text x="25" y="321" font-size="11" fill="#526475">数据：results/TRAJECTORY_METRICS.csv · 一致率以全部槽为分母。</text>`+end;
 const first=svg;
 svg=start(720,"训练采样与最终评测：正确性及固定选位","训练为累计随机采样，评测为第 125 步模型；关注每个数据组内的方法排序。")+legend(84);
 for(const [i,key,label] of [[0,"cca","双序均正确率（CCA，越高越好）"],[1,"fixed","固定位置选择率（越低越好）"]]){
  const x=25,y=106+i*299,px=75,py=y+48,plotW=980,plotH=184,gW=196;
  svg+=`<rect x="${x}" y="${y}" width="1050" height="288" rx="9" fill="#f7f9fb" stroke="#dce4eb"/><text x="${x+14}" y="${y+25}" font-size="17" font-weight="700">${label}</text><rect x="${px+2}" y="${py-3}" width="${gW-4}" height="${plotH+7}" fill="#eaf0f6" rx="3"/>`;
  for(const t of [0,25,50,75,100]){const yy=py+plotH*(1-t/100);svg+=`<line x1="${px}" y1="${yy}" x2="${px+plotW}" y2="${yy}" stroke="${t===0?"#8798a8":"#dce4eb"}"/><text x="${px-7}" y="${yy+4}" text-anchor="end" font-size="11" fill="#526475">${t}%</text>`;}
  groups.forEach((g,k)=>{
   const cx=px+gW*(k+.5);
   if(k===1)svg+=`<line x1="${px+gW}" y1="${py-4}" x2="${px+gW}" y2="${py+plotH+5}" stroke="#8798a8" stroke-dasharray="5 4"/>`;
   const best=(key==="cca"?Math.max:Math.min)(...g.values.map(v=>v[key]));
   g.values.forEach((v,j)=>{const val=v[key],bw=36,bh=plotH*val/100,bx=cx+(j-1)*48-bw/2,by=py+plotH-bh;svg+=`<rect x="${bx}" y="${by.toFixed(3)}" width="${bw}" height="${bh.toFixed(3)}" rx="2" fill="${colors[j]}"/><text x="${bx+bw/2}" y="${(by-5).toFixed(3)}" text-anchor="middle" font-size="12" font-weight="${val===best?700:400}">${val.toFixed(2)}</text>`;});
   svg+=`<text x="${cx}" y="${py+plotH+20}" text-anchor="middle" font-size="13" font-weight="600">${g.label}</text><text x="${cx}" y="${py+plotH+36}" text-anchor="middle" font-size="11" fill="#526475">${g.sub}</text>`;
  });
 }
 svg+=`<text x="25" y="709" font-size="11" fill="#526475">数据：TRAJECTORY_METRICS.csv / aggregate.json · CCA 以全部槽或题对为分母；固定选位率以双序均有效为分母。</text>`+end;
 return [{file:"training_summary_bars.svg",svg:first},{file:"training_evaluation_comparison.svg",svg}];
}
const root=resolve(dirname(fileURLToPath(import.meta.url)),"..");
for(const {file,svg} of renderTrainingComparison(JSON.parse(readFileSync(resolve(root,"results/aggregate.json"),"utf8")),readFileSync(resolve(root,"results/TRAJECTORY_METRICS.csv"),"utf8")))writeFileSync(resolve(root,"figures",file),svg,"utf8");
