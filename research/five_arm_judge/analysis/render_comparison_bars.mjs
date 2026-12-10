// Render README comparison charts from DOMAIN_RESULTS.md (Node.js, no dependencies).
import {readFileSync,writeFileSync} from "node:fs";
import {fileURLToPath} from "node:url";
import {dirname,resolve} from "node:path";
function renderAll(doc){
const groups=new Map();for(const l of doc.split("\n")){if(!l.startsWith("|"))continue;const a=l.split("|").slice(1,-1);if(a.length!==8||! /^\d+$/.test(a[2]))continue;const [m,g,n,cca,acc,cons]=a;const data={m,g,n:+n,cca:parseFloat(cca),acc:parseFloat(acc),cons:parseFloat(cons)};if(!groups.has(g))groups.set(g,[]);groups.get(g).push(data);}
const modes=["基座","Vanilla GRPO","Global-only","EIS","ALC","PA-NoGate"], names=["Base","Vanilla","Global","EIS","ALC","PA-NoGate"], colors=["#8995a7","#5893af","#00746c","#b55035","#6653a0","#9b691b"];
const xml=s=>String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
const sets=[
["overall_bars.svg","整体评测 · CCA 与换序一致率",["开发集","JudgeBench GPT","JudgeBench Claude","RewardBench"]],
["math_bars.svg","数学领域 · 内部与外部评测",["开发集 MATH","GPT 数学","Claude 数学"]],
["reasoning_bars.svg","推理领域 · 内部与外部评测",["开发集 ReClor","GPT 推理","Claude 推理"]],
["cross_domain_bars.svg","跨领域评测 · 知识与编程",["GPT 知识","Claude 知识","GPT 编程","Claude 编程"]],
["rewardbench_bars.svg","RewardBench · 四类任务",["对话（Chat）","困难对话（Chat Hard）","安全（Safety）","推理（Reasoning）"]]
];
return sets.map(([file,title,keys])=>{
const W=1100, panelW=520, panelH=272, rows=Math.ceil(keys.length/2), H=92+rows*panelH+38;
let svg=`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${xml(title)}"><rect width="${W}" height="${H}" fill="#ffffff"/><g font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" fill="#172638"><text x="24" y="34" font-size="22" font-weight="700">${xml(title)}</text><text x="24" y="58" font-size="12" fill="#526475">CCA = 双序均正确率；一致率 = 双对与双错之和 / 全部对 · 柱长为百分比</text>`;
for(const [idx,key] of keys.entries()){
 const raw=groups.get(key);if(!raw||raw.length!==6)throw Error("missing data: "+key);
 const vals=modes.map(m=>raw.find(r=>r.m===m));if(vals.some(v=>!v)||vals.some(v=>v.n!==vals[0].n||![v.cca,v.cons].every(t=>Number.isFinite(t)&&t>=0&&t<=100)))throw Error("invalid group "+key);
 const x=24+(idx%2)*544,y=78+Math.floor(idx/2)*panelH;
 svg+=`<rect x="${x}" y="${y}" width="${panelW}" height="252" rx="10" fill="#f7f9fb" stroke="#dce4eb"/><text x="${x+13}" y="${y+23}" font-weight="700" font-size="15">${xml(key)} · n=${vals[0].n}</text>`;
 for(const [j,[metric,label]] of [["cca","CCA (%)"],["cons","一致率 (%)"]].entries()){
 const bx=x+106+j*204,bw=156;
 svg+=`<text x="${bx}" y="${y+44}" font-size="12" font-weight="600">${label}</text>`;
 for(const t of [0,50,100]){const xx=bx+bw*t/100;svg+=`<line x1="${xx}" y1="${y+59}" x2="${xx}" y2="${y+220}" stroke="#dce4eb" stroke-width="1"/><text x="${xx}" y="${y+55}" font-size="10" text-anchor="middle" fill="#627488">${t}</text>`;}
 const max=Math.max(...vals.map(r=>r[metric]));
 for(const [i,v] of vals.entries()){
 const yy=y+65+i*26,vv=v[metric],w=bw*vv/100;
 if(j===0)svg+=`<text x="${x+13}" y="${yy+12}" font-size="12">${names[i]}</text>`;
 svg+=`<rect x="${bx}" y="${yy}" width="${w.toFixed(3)}" height="15" rx="2" fill="${colors[i]}"/><text x="${bx+w+4}" y="${yy+12}" font-size="11" font-weight="${vv===max?700:400}" fill="#172638">${vv.toFixed(2)}</text>`;
 }
 }
}
svg+=`<text x="24" y="${H-16}" font-size="11" fill="#526475">Source: DOMAIN_RESULTS.md · 按统一方法顺序展示，最高值加粗；无效输出计入分母。</text></g></svg>\n`;
return {file,svg};
});
}
const root=resolve(dirname(fileURLToPath(import.meta.url)),"..");
for(const {file,svg} of renderAll(readFileSync(resolve(root,"DOMAIN_RESULTS.md"),"utf8")))writeFileSync(resolve(root,"figures",file),svg,"utf8");
