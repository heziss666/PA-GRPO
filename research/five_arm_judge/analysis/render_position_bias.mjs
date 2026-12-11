// Generate position-bias figures directly from exact aggregate counts.
import {readFileSync,writeFileSync} from "node:fs";
import {fileURLToPath} from "node:url";
import {dirname,resolve} from "node:path";
function renderPosition(data){
 const modes=["base","local_only","global_only","eis","alc","pa_controlled"], names=["Base","Vanilla","Global-only","EIS","ALC","PA-NoGate"], colors=["#8995a7","#5893af","#00746c","#b55035","#6653a0","#9b691b"];
 const groups=[["dev","内部开发集"],["gpt","JudgeBench GPT"],["claude","JudgeBench Claude"],["rewardbench","RewardBench"]];
 const rows=groups.map(([g,label])=>({g,label,values:modes.map(m=>{
  let n,v,c,w,f,aa=0,bb=0,gap;
  if(g==="dev"){const d=data.dev[m].all;n=d.cca.denominator;v=d.double_valid.numerator;c=d.cca.numerator;w=d.both_wrong.numerator;f=d.inconsistent.numerator;gap=100*(d.ab_accuracy.numerator-d.ba_accuracy.numerator)/n;}
  else {const d=data.public_counts[m][g];n=Object.values(d).reduce((s,v)=>s+v,0);c=d.AB||0;w=d.BA||0;aa=d.AA||0;bb=d.BB||0;f=aa+bb;v=c+w+f;gap=100*Object.entries(d).reduce((s,[k,v])=>s+v*(Number(k[0]==="A")-Number(k[1]==="B")),0)/n;}
  if(c+w+f!==v||v>n||n<=0||v<=0)throw Error("Invalid counts "+g+" "+m);
  return {n,v,c,w,f,aa,bb,invalid:n-v,fixed:100*f/v,gap};
 })}));
 const esc=s=>String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
 const W=1100,H=655,pw=520,ph=255;
 function header(title,subtitle){return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title)}"><rect width="${W}" height="${H}" fill="white"/><g font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" fill="#172638"><text x="24" y="34" font-size="23" font-weight="700">${esc(title)}</text><text x="24" y="58" font-size="13" fill="#526475">${esc(subtitle)}</text>`}
 function panel(g,i){const x=24+i%2*544,y=78+Math.floor(i/2)*ph;return {x,y,s:`<rect x="${x}" y="${y}" width="${pw}" height="242" rx="10" fill="#f7f9fb" stroke="#dce4eb"/><text x="${x+13}" y="${y+23}" font-weight="700" font-size="16">${g.label} · n=${g.values[0].n}</text>`}}
 const files=[];
 for(const metric of ["fixed","gap"]){
 const fixed=metric==="fixed";
 let svg=header(fixed?"固定位置选择率（越低越好）":"整体 A/B 位置偏好（越接近 0 越好）",fixed?"双序均有效对中固定选择 A 或 B 的比例；每组最小值加粗。":"AB 准确率 − BA 准确率（pp）；负值偏 B，正值偏 A，无效判断计错。");
 rows.forEach((g,i)=>{
 const {x,y,s}=panel(g,i);svg+=s;const bx=x+115,bw=340,px=t=>fixed?bx+t*bw/100:bx+(t+100)*bw/200;const ticks=fixed?[0,25,50,75,100]:[-100,-50,0,50,100];
 for(const t of ticks){const xx=px(t);svg+=`<line x1="${xx}" y1="${y+50}" x2="${xx}" y2="${y+226}" stroke="${t===0?"#8798a8":"#dce4eb"}" stroke-width="${t===0?1.4:1}"/><text x="${xx}" y="${y+43}" font-size="11" text-anchor="middle" fill="#526475">${t>0&&!fixed?"+":""}${t}</text>`;}
 const best=Math.min(...g.values.map(v=>Math.abs(v[metric])));
 g.values.forEach((v,k)=>{
 const yy=y+58+k*27,z=v[metric],p0=px(0),p1=px(z);
 svg+=`<text x="${x+13}" y="${yy+13}" font-size="12">${names[k]}</text><rect x="${Math.min(p0,p1)}" y="${yy}" width="${Math.max(.8,Math.abs(p1-p0))}" height="17" rx="2" fill="${colors[k]}"/><text x="${fixed?Math.max(p0,p1)+5:z<0?p1-5:p1+5}" y="${yy+13}" text-anchor="${!fixed&&z<0?"end":"start"}" font-size="12" font-weight="${Math.abs(z)===best?700:400}">${!fixed&&z>0?"+":""}${z.toFixed(2)}${fixed?"%":""}</text>`;
 });
 });
 svg+=`<text x="24" y="${H-22}" font-size="12" fill="#526475">Source: results/aggregate.json · ${fixed?"分母为双序均有效对":"分母为全部题对，差值以百分点表示"}</text></g></svg>\n`;
 files.push({file:fixed?"fixed_position_bars.svg":"position_gap_bars.svg",svg});
 }
 let svg=header("四组换序行为分布","以全部回答对为分母；开发集原始汇总仅记录固定选位总数，统一合并为一类。");
 const legend=[["双对","#00746c"],["双错","#c36c45"],["固定 A","#7ca7c4"],["固定 B","#55468d"],["固定选位（开发集）","#677c91"],["无效对","#ced4da"]];
 rows.forEach((g,i)=>{
 const {x,y,s}=panel(g,i);svg+=s;const bx=x+115,bw=382;
 for(const t of [0,25,50,75,100])svg+=`<text x="${bx+bw*t/100}" y="${y+43}" font-size="10" text-anchor="middle" fill="#526475">${t}%</text>`;
 g.values.forEach((v,k)=>{const yy=y+57+k*27;svg+=`<text x="${x+13}" y="${yy+14}" font-size="12">${names[k]}</text>`;const counts=[v.c,v.w,v.aa,v.bb,g.g==="dev"?v.f:0,v.invalid];let left=bx;counts.forEach((n,j)=>{const w=n/v.n*bw;if(n){svg+=`<rect x="${left.toFixed(3)}" y="${yy}" width="${w.toFixed(3)}" height="19" fill="${legend[j][1]}"/>`;if(w>=38)svg+=`<text x="${(left+w/2).toFixed(3)}" y="${yy+13}" text-anchor="middle" font-size="10" fill="${[2,5].includes(j)?"#172638":"white"}">${(100*n/v.n).toFixed(1)}%</text>`;}left+=w;});if(Math.abs(left-bx-bw)>1e-6)throw Error("stack mismatch");});
 });
 let lx=24;for(const [label,color] of legend){svg+=`<rect x="${lx}" y="${H-49}" width="12" height="12" rx="2" fill="${color}"/><text x="${lx+17}" y="${H-39}" font-size="12">${label}</text>`;lx+=label.length*13+37;}
 svg+=`<text x="24" y="${H-16}" font-size="11" fill="#526475">Source: results/aggregate.json · 颜色表示换序结果，百分比以全部题对计。</text></g></svg>\n`;
 files.push({file:"swap_behavior_all.svg",svg});return files;
}
const root=resolve(dirname(fileURLToPath(import.meta.url)),"..");
for(const {file,svg} of renderPosition(JSON.parse(readFileSync(resolve(root,"results/aggregate.json"),"utf8"))))writeFileSync(resolve(root,"figures",file),svg,"utf8");
