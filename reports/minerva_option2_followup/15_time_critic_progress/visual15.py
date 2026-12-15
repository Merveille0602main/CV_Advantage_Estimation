"""Generate a self-contained HTML explorer from final, frozen aggregate results."""
from summary15 import *
import json
names.update({'iql_g990':'折扣 IQL','sarsa_g990':'折扣 SARSA','sampled_g990':'折扣采样 SARSA'})
tasks.update({'no_success_5s':'5 秒内均未成功','backend_WSL':'WSL','backend_EGL5090':'云端 5090'})
values={}
for r in read(out/'full'/'metrics.csv'):
    if r['group'] in tasks and r['model'] in names and int(r['h'])>=20:
        values.setdefault(r['group'],{}).setdefault(r['model'],{})[r['h']]=r
contrasts=[r for r in read(out/'full'/'contrasts.csv') if r['model']==r['baseline']=='success_5' and r['base_h']=='20']
progress=[r for r in read(out/'progress'/'coverage.csv') if r['group'] in tasks]
raw=json.dumps(dict(scores=values,methods=names,tasks=tasks,contrasts=contrasts,progress=progress),ensure_ascii=False,separators=(',',':'))
page="""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Advantage 实验 15 · 三任务对照</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#183343;background:#f3f6f6;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1070px;margin:auto;padding:30px 22px 54px}
header{padding:24px 27px;background:#113848;color:#fff;border-radius:14px}header div{font-size:12px;letter-spacing:1.4px;color:#a6dfd8;font-weight:700}
h1{font-size:clamp(22px,4vw,32px);margin:8px 0}h2{font-size:19px;margin:4px 0 13px}p{margin:10px 0}
section{background:white;border:1px solid #dde6e8;border-radius:13px;padding:20px 24px;margin:14px 0}
aside{display:flex;gap:9px;flex-wrap:wrap;margin:14px 0 10px}button,select{font:inherit;color:#183343;border:1px solid #d4ddde;background:#fff;border-radius:8px;padding:7px 13px;cursor:pointer}
button[aria-pressed=true]{background:#176f70;color:white;border-color:#176f70}select{font-weight:600}
.wrap{overflow:auto}table{border-spacing:3px;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap;text-align:center}
td,th{padding:6px 12px;border-radius:4px}thead th{background:#eaf0f2;font-size:14px}tbody th{background:#f6f8fa;text-align:left}tbody td{background:#f4f7f8}
#heat tbody td{font-weight:600}small,.note{display:block;color:#516a76;font-size:14px;margin:8px 0}
#caption{font-size:16px;font-weight:600;color:#10655e}
.swatch{display:inline-block;border-radius:3px;width:1em;height:1em;vertical-align:-2px}
a{color:#176f70}
@media(max-width:620px){main{padding:10px}section,header{padding:14px}td,th{padding:6px 8px}body,button,select{font-size:14px}}
</style>
<main>
<header><div>MINERVA &nbsp; / &nbsp; EXPERIMENT 15</div><h1>看多久，才能辨别同一起点的好动作？</h1>
<p>每个场景有 6 个候选。前 1 秒分别执行，随后原策略接管。每条候选另采 1 条轨迹用于评分，8 次配对续跑只作参考。</p></header>
<section>
<h2>学习方法与评分窗口</h2>
<aside><select id="scope" aria-label="任务或数据子集"></select><span id="tabs"></span></aside>
<div id="caption"></div><div class="note" id="detail"></div>
<div class="wrap"><table id="heat"></table></div>
<div class="note"><span class="swatch" style="background:#98ccc4"></span> 高于基准 &nbsp; <span class="swatch" style="background:#f7ceae"></span> 低于基准。颜色越深，差值绝对值越大。颜色只展示点估计。</div>
<p class="note">折扣行采用 0.99。延训为 10,000 次更新，其余方法为 1,000 次。排序取每个场景非同分对的平均正确率。选择收益为模型最高分候选比随机选择多得的参考效用。每项都以较高为好。</p>
</section>
<section>
<h2>TD-5 相比看 1 秒，变化有多大？</h2>
<div class="wrap"><table id="diff"></table></div>
<p class="note" id="uncertain"></p><div class="note" id="ends"></div></section>
<section><h2>原 1 秒片段的任务进展覆盖</h2>
<div class="wrap"><table id="physical"></table></div>
<p class="note">此表始终列出完整测试集。粗粒度的推进、停滞、退步没有给出任何同起点、不同明确等级的候选对。细分物理量按抓取、抬升、搬运、放置、关门等阶段分别判断。未知不算失败。</p>
</section>
<p class="note">分类使用相对于同组平均参考效用至少相差 0.02 的片段，模型分数也先减去组内均值。所有结果来自离线记录，不能据此推断策略上线后的成功率。<a href="README.md">实验说明</a> · <a href="results/full/metrics.csv">完整指标</a> · <a href="results/full/contrasts.csv">配对对照</a></p>
</main>
<script>
const d=__DATA__, el=id=>document.getElementById(id), metrics={auroc:'AUROC',ap:'AP',acc:'排序准确率',gain:'选择收益',success_gain:'成功率增量'};
const hs=[20,40,60,100];let metric='auroc';
const fixed=(v,n)=>Number(v).toFixed(n);
function renderTable(id,header,rows){el(id).innerHTML='<thead><tr>'+header.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map((v,i)=>i?'<td>'+v+'</td>':'<th>'+v+'</th>').join('')+'</tr>').join('')+'</tbody>'}
function update(){
 const g=el('scope').value,s=d.scores[g],row=s.success_5[20],n=metric==='gain'?5:3,ref=metric==='ap'?row.pos/row.rows:['acc','auroc'].includes(metric)?.5:0;
 const show=v=>metric==='success_gain'?fixed(v*100,2)+' 个百分点':metric==='acc'?fixed(v*100,1)+'%':fixed(v,n);
 el('caption').textContent=d.tasks[g]+' · '+row.n+' 个场景 · '+metrics[metric]+'基准 '+show(ref);
 el('detail').textContent='可分类 '+row.rows+' 段，其中 '+row.pos+' 段为正例。可排序 '+row.valid+' 个场景，共 '+row.pairs+' 对。';
 const rows=Object.entries(d.methods).filter(([k])=>k!=='random'&&s[k]).map(([k,name])=>[name,...hs.map(h=>show(s[k][h][metric]))]);
 renderTable('heat',['学习方法',...hs.map(h=>h/20+' 秒')],rows);
 const keys=Object.keys(d.methods).filter(k=>k!=='random'&&s[k]);
 el('heat').querySelectorAll('tbody tr').forEach((tr,i)=>tr.querySelectorAll('td').forEach((td,j)=>{
    const v=s[keys[i]][hs[j]][metric]-ref, alpha=Math.min(.66,Math.abs(v)/(metric.includes('gain')?.055:.16)*.66);
    td.style.background='rgba('+(v>=0?'60,160,147':'232,147,83')+','+alpha+')';
 }));
 const cc=d.contrasts.filter(c=>c.group===g);
 renderTable('diff',['观察窗口','变化','95% 下限','95% 上限'],cc.map(c=>[c.h/20+' 秒',show(c[metric]),show(c[metric+'_lo']),show(c[metric+'_hi'])]));
 el('diff').hidden=!cc.length;
 el('uncertain').textContent=cc.length?'按场景配对重采样 3,000 次。区间覆盖零时，数据仍支持两个方向的差异。未校正多重比较。':'渲染来源子集只报告点估计。';
 el('ends').textContent='评分时已直接见到成功的片段共 '+hs.map(h=>s.success_5[h].exposed).join('、')+' 条，依次对应四个窗口，每个窗口共 '+row.n*6+' 条。';
 document.querySelectorAll('#tabs button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.key===metric)));
}
for(let [key,name] of Object.entries(d.tasks)){if(d.scores[key])el('scope').add(new Option(name,key))}
el('scope').onchange=update;
for(let [key,name] of Object.entries(metrics)){const b=document.createElement('button');b.textContent=name;b.dataset.key=key;b.onclick=()=>{metric=key;update()};el('tabs').append(b,document.createTextNode(' '))}
renderTable('physical',['任务','片段','推进','停滞','退步','未知','物理量可分场景','可比对'],d.progress.map(r=>[d.tasks[r.group],r.n,r.advance,r.stall,r.regress,r.unknown,r.quantity_scenes,r.quantity_pairs]));update();
</script></html>"""
(D/'explore.html').write_text(page.replace('__DATA__',raw),encoding='utf-8')
