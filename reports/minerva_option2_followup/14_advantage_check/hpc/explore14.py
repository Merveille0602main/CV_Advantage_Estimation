"""Build a self-contained six-candidate inspector. Usage: python explore14.py /path/to/results"""
import csv
import json
import math
import sys
from pathlib import Path

MODELS = ("success_5", "hybrid", "g990_10", "cost90_5")
FIELDS = ("task", "group", "k", "backend", "event", "frame")


def build(folder):
    folder = Path(folder).resolve(strict=True)

    def rows(name):
        with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f)

    def require(ok, reason):
        if not ok:
            raise ValueError(reason)

    meta = {}
    for row in rows("metadata"):
        i = int(row["index"])
        require(i not in meta, f"Repeated metadata index {i}")
        meta[i] = row

    def identify(row):
        i = int(row["index"])
        require(all(meta[i][k] == row[k] for k in FIELDS), f"Metadata mismatch at {i}")
        return i

    selected = [identify(row) for row in rows("reference14_extremes")]
    require(len(selected) == len(set(selected)) == 12, "Expected 12 separate confirmation scenes")
    require(set(selected) == {i for i, r in meta.items() if int(r["confirmation"])},
            "Confirmation list differs from metadata")
    ids = {"held": sorted(i for i, r in meta.items() if int(r["k"]) >= 10),
           "fresh32": sorted(selected)}
    require(len(ids["held"]) == 240, "Expected 240 held scenes")
    data = {(p, i): {} for p in ids for i in ids[p]}
    for row in rows("candidates"):
        panel = row["panel"]
        if panel == "diagnostic":
            continue
        i = identify(row)
        j = int(row["j"])
        bucket = data[panel, i]
        require(j in range(6) and j not in bucket, f"Candidate ID conflict at {panel}/{i}/{j}")
        trials = 8 if panel == "held" else 32
        successes = float(row["success"]) * trials
        u = float(row["cost90"])
        vals = [float(row[k]) for k in MODELS]
        require(successes.is_integer() and 0 <= successes <= trials and
                .9 * successes/trials - 1e-11 <= u <= successes/trials + 1e-11 and
                all(math.isfinite(v) for v in vals), f"Invalid measurements at {panel}/{i}/{j}")
        bucket[j] = [int(successes), u, *vals]
    result = {}
    for p, scene_ids in ids.items():
        result[p] = []
        for i in scene_ids:
            b = data[p, i]
            require(len(b) == 6, f"Incomplete candidates for {p}/{i}")
            if p == "fresh32" and ("held", i) in data:
                require(all(data["held", i][j][2:] == b[j][2:] for j in range(6)),
                        f"Scores changed between panels for {i}")
            result[p].append(dict(i=i, **{k: meta[i][k] for k in FIELDS}, a=[b[j] for j in range(6)]))
    payload = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    dst = folder.parent / "explore.html"
    dst.write_text(HTML.replace("__DATA__", payload.replace("<", r"\u003c")), encoding="utf-8")
    return dst


HTML = r"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>六候选动作片段 · Advantage 离线检查器</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#182a40;background:#f4f7fa;font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1060px;margin:auto;padding:26px 24px 30px}h1,h2,p{margin:0}h1{font-size:26px;letter-spacing:-.5px}h2{font-size:18px}
header,.head,.nav,.wins,.buttons,.barcell{display:flex;align-items:center;gap:10px}header,.head{justify-content:space-between;flex-wrap:wrap}
.kicker{font:bold 11px/1.7 ui-monospace,monospace;letter-spacing:1.5px;color:#4c6a85}button,select{font:inherit;color:inherit;cursor:pointer;border:1px solid #d9e1ea;border-radius:8px;padding:7px 10px;background:white;min-height:39px}
button:hover,select:hover{border-color:#8295af}button:disabled{opacity:.35;cursor:default}button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #96baff}
.tabs{display:flex;background:#e4ebf2;border-radius:11px;padding:4px;gap:3px}.tabs button{border:none;font-weight:600;font-size:13px;background:transparent;color:#496074}
.tabs [aria-pressed=true]{color:#fff;background:#1b344d;box-shadow:0 2px 5px #243d5726}
.hint,small,footer{font-size:13px;color:#546a80}.hint{margin:9px 0 16px}
.filters{display:grid;grid-template-columns:1fr .85fr 1.9fr 1.4fr;gap:12px}label{font-size:12px;color:#50667a;display:block}
select{display:block;color:#182a40;width:100%;min-width:0;margin-top:4px;font-size:14px}
.card{margin:18px 0 14px;border-radius:16px;background:white;box-shadow:0 3px 12px #20374e08;border:1px solid #dfe7ef;overflow:hidden}
.head{padding:17px 21px 13px}.head small{display:block;margin-top:3px}.nav button{padding:2px 12px;font-size:17px;min-height:32px}
.wins{padding:0 21px 16px;flex-wrap:wrap}.badge{font-weight:600;border-radius:6px;padding:5px 10px;font-size:13px}
.blue{color:#214eb9;background:#edf3ff}.green{color:#056850;background:#e5f7f1}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;min-width:640px}
th,td{padding:11px 20px;text-align:left;border-top:1px solid #e9eef4}th{background:#f8fafc;font-size:12px;color:#506479;font-weight:600}
td{font:14px/1.45 ui-monospace,Consolas,monospace}td:first-child{width:12%;font-weight:bold}td:nth-child(2){width:36%}td:nth-child(3){width:16%}
td.pick{background:#f3f7ff;color:#214eb9;font-weight:bold}td.ref{background:#effaf6;color:#056850;font-weight:bold}
.barcell span:first-child{text-align:right;min-width:10ch}.track{position:relative;display:block;flex:1;height:9px;border-radius:3px;background:#ebf0f5;min-width:82px}
.track i{position:absolute;height:100%;top:0;left:0;background:#10a17d;border-radius:3px}
.diverge i{background:#4074e8}.diverge i.neg{background:#849abd}.diverge:after{content:"";position:absolute;top:-3px;left:50%;width:1px;height:15px;background:#7b8da4}
.star{color:inherit;font-size:12px;min-width:1em}.under{padding:11px 20px;border-top:1px solid #e9eef4;font-size:12px;color:#566c82}
footer p{margin:4px 0}summary{cursor:pointer;font-weight:600}details{margin-top:10px}pre{font:13px/1.6 ui-monospace,Consolas,monospace;overflow-x:auto}
@media(max-width:790px){main{padding:18px 12px}.filters{grid-template-columns:1fr 1fr;gap:8px}.head,.wins,.under{padding-left:12px;padding-right:12px}td,th{padding:10px}.tabs{max-width:100%}.tabs button{font-size:12px;padding:6px 8px}h1{font-size:22px}}
</style></head><body><main>
<header><div><div class="kicker">MINERVA &nbsp; / &nbsp; 14 · 离线仿真</div><h1>六个动作片段，模型选了哪一个？</h1></div>
<nav class="tabs" aria-label="评价批次"><button id="held" aria-pressed="true">主分析 · 240 个场景</button><button id="fresh32" aria-pressed="false">精选复核 · 12 个场景</button></nav></header>
<p id="hint" class="hint"></p>
<div class="filters">
<label>任务<select id="task"><option value="">全部任务</option><option value="0">0 · 双杯分放</option><option value="5">5 · 双物入篮</option><option value="2">2 · 微波炉关门</option></select></label>
<label>采样组<select id="group"><option value="">全部组别</option><option value="ordinary">普通组</option><option value="event">事件组</option></select></label>
<label>场景 · 按全局编号排列<select id="scene"></select></label>
<label>模型 · 统一回看 20 步<select id="model"><option>success_5</option><option>hybrid</option><option>g990_10</option><option>cost90_5</option></select></label>
</div>
<section class="card">
<div class="head"><div aria-live="polite"><h2 id="title"></h2><small id="meta"></small></div>
<div class="nav"><small id="count"></small><button id="prev" aria-label="上一场景" title="上一场景">←</button><button id="next" aria-label="下一场景" title="下一场景">→</button></div></div>
<div class="wins" aria-live="polite"><span class="badge blue" id="pick"></span><span class="badge green" id="ref"></span></div>
<div class="scroll"><table aria-label="同一起点的六个候选片段">
<thead><tr><th>候选 j</th><th>Advantage · 原始分数</th><th>成功次数 / 总数</th><th>平均参考效用 · cost90</th></tr></thead><tbody id="body"></tbody></table></div>
<p class="under">蓝条以中线为零，按当前场景最大绝对分数缩放。绿条固定从 0 到 1。★ 标记该列所有并列最高值，排名使用未格式化的原始数据。</p>
</section>
<footer><p id="method"></p><p>参考效用取仿真续跑的平均值。失败记 0，成功从第 1 步的 1 线性降至第 520 步的 0.9。每次续跑在候选之间共享后续随机种子。</p>
<p>候选编号沿用文件的 0 至 5。模型利用已经执行的片段进行离线评分，分数不代表成功概率。所有结果均来自仿真。</p>
<details><summary>查看完整数值</summary><pre id="raw"></pre></details></footer>
</main>
<script>
"use strict";
const data=__DATA__, el=id=>document.getElementById(id);
const tasks={0:"双杯分放",5:"双物入篮",2:"微波炉关门"},groups={ordinary:"普通组",event:"事件组"};
const events={ordinary:"按时间采样",scheduled_fallback:"未触发，改用预定时刻",pre_close:"闭爪前",initial_lift:"初始抬升",pre_release:"释放前",next_close:"再次闭爪前",cup_placed_pre_door:"放杯后关门前",dropped_before_goal:"到达目标前滑落",no_lift:"未提起物体",release_missed:"释放未达目标",next_attempt:"后续尝试"};
const methods=["以任务成功为目标训练五步 TD。","融合五步 TD 与双头模型的成功概率，再考虑成功时的预计耗时。","以折扣因子 0.99 的回报为目标训练十步 TD。","以成功与用时综合效用为目标训练五步 TD。"];
let panel="held", rows=[];
function label(s){return "#"+String(s.i).padStart(3,"0")+" · "+tasks[s.task]+" · "+groups[s.group]+" "+s.k}
function filter(){
  const old=el("scene").value;
  rows=data[panel].filter(s=>(!el("task").value||s.task===el("task").value)&&(!el("group").value||s.group===el("group").value));
  el("scene").replaceChildren(...rows.map(s=>new Option(label(s),String(s.i))));
  if(rows.some(s=>String(s.i)===old))el("scene").value=old;
  draw();
}
function bar(v,scale,div,top){
  const part=div?Math.abs(v)*50/scale:v*100, left=div?(v<0?50-part:50):0;
  return '<div class="barcell"><span title="'+v+'">'+(div&&v>0?"+":"")+v.toFixed(6)+'</span><span aria-hidden="true" class="track '+(div?"diverge":"")+'"><i class="'+(v<0?"neg":"")+'" style="left:'+left+'%;width:'+part+'%"></i></span><span class="star">'+(top?"★":"")+'</span></div>';
}
function draw(){
  const ix=el("scene").selectedIndex, s=rows[ix], m=el("model").selectedIndex, n=panel==="held"?8:32;
  el("hint").textContent=n===8?"主分析使用每组编号 10 至 49 的场景，每个候选配对续跑 8 次。":"精选复核只含 12 个 EGL 场景，每个候选另用 32 个新种子。场景经过筛选，不与主分析合并。";
  el("title").textContent=label(s);
  el("meta").textContent=(events[s.event]||s.event)+"  ·  分叉帧 "+s.frame+"  ·  "+s.backend+"  ·  "+n+" 次配对续跑";
  el("prev").disabled=ix<=0; el("next").disabled=ix>=rows.length-1;
  el("count").textContent=(ix+1)+" / "+rows.length;
  const scores=s.a.map(a=>a[m+2]), util=s.a.map(a=>a[1]), best=Math.max(...scores), ref=Math.max(...util);
  const names=(a,b)=>a.every(v=>v===b)?"全部并列":a.flatMap((v,j)=>v===b?[j]:[]).join("、");
  el("pick").textContent="模型最高分  ·  "+names(scores,best);el("ref").textContent="参考效用最高  ·  "+names(util,ref);
  const scale=Math.max(...scores.map(Math.abs))||1;
  el("body").innerHTML=s.a.map(([ok,u],j)=>'<tr><td>'+j+'</td><td class="'+(scores[j]===best?"pick":"")+'">'+bar(scores[j],scale,true,scores[j]===best)+'</td><td>'+ok+" / "+n+'</td><td class="'+(u===ref?"ref":"")+'">'+bar(u,1,false,u===ref)+'</td></tr>').join("");
  el("method").textContent=el("model").value+"  ·  "+methods[m];
  el("raw").textContent=["j    Advantage    成功次数    cost90",...s.a.map((a,j)=>[j,scores[j],a[0]+"/"+n,a[1]].join("    "))].join("\n");
}
for(const name of ["held","fresh32"])el(name).onclick=()=>{
  panel=name; for(const id of ["held","fresh32"])el(id).setAttribute("aria-pressed",String(panel===id));filter();
};
for(const id of ["task","group"])el(id).onchange=filter;
for(const id of ["scene","model"])el(id).onchange=draw;
el("prev").onclick=()=>{el("scene").selectedIndex--;draw()};
el("next").onclick=()=>{el("scene").selectedIndex++;draw()};
filter();
</script></body></html>"""


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python explore14.py /path/to/results")
    print(build(sys.argv[1]))
