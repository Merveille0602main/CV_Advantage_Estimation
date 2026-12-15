"""Assemble auditable tables from analyzed results; no refitting or model selection."""
from pathlib import Path
import csv
from collections import defaultdict

D=Path(__file__).resolve().parent
A=D.parents[2]/'artifacts'/'option2_stage15'
out=D/'results'
def read(f):
    with f.open(encoding='utf-8-sig') as z:return list(csv.DictReader(z))
def indexed(f,keys):
    return {tuple(r[k] for k in keys):r for r in read(f)}
def fmt(v,k=3):
    if str(v).lower() in ('none','nan',''):return '—'
    return f'{float(v):.{k}f}'
def ci(r,key,k=3):
    return f"{fmt(r[key],k)} [{fmt(r[key+'_lo'],k)}, {fmt(r[key+'_hi'],k)}]"
def table(title,columns,body):
    rows=['## '+title,'','| '+' | '.join(columns)+' |','|'+('|'.join(['---']+['---:']*(len(columns)-1)))+'|']
    for row in body:rows.append('| '+' | '.join(map(str,row))+' |')
    return '\n'.join(rows)+'\n'
names={'success_5':'TD-5','success_10':'TD-10','cost90_5':'时间成本 TD-5','g990_5':'折扣 TD-5','g990_10':'折扣 TD-10',
    'mc':'MC','dual':'双头','hybrid':'双头融合 TD-5','iql_success':'IQL','sarsa_success':'论文 SARSA','sampled_success':'采样 SARSA',
    'iql_10k_success':'IQL 延训','sarsa_10k_success':'论文 SARSA 延训','random':'随机'}
tasks={'all':'全部','task_0':'双杯分放','task_5':'双物入篮','task_2':'杯入微波炉关门'}
def load(dir):
    return indexed(out/dir/'metrics.csv',['group','model','h']),indexed(out/dir/'contrasts.csv',['group','model','h','baseline','base_h'])

def generate(mode='full'):
    base,cf=load('one')
    full,cp=load(mode)
    single=indexed(out/'one'/'single.csv',['group','model','h'])
    n=full['all','success_5','20']['n']
    window='六候选长窗口部分将在独立续跑完成后更新。' if mode=='one' else f'下方六候选长窗口只比较四个时间点均有记录的同一批 {n} 个场景。'
    chunks=['# 实验数据表 · 时间、Value 学习与进展评价',
        f'六候选测试集共 240 个场景。{window}其余表按各自标明的场景范围统计。表内的排序、AUROC 和 AP 均用 0 到 1 表示。收益按 cost90 原始分值报告。破折号表示没有足够的可判定数据。']
    rows=[]
    for g,t in tasks.items():
        for h in ['20','40','60','100']:
            if (g,'success_5',h) not in full:continue
            r=full[g,'success_5',h]
            rows.append([t,r['n'],int(h)//20,r['exposed'],fmt(r['auroc']),fmt(r['ap']),fmt(r['acc']),fmt(r['gain'],5)])
    chunks.append(table('同一批候选，TD-5 评分窗口变化',['范围','场景','秒','已成功片段','AUROC','AP','排序','收益'],rows))
    chunks.append('“已成功片段”指独立评分轨迹在窗口末之前或恰好在窗口末完成的数量。成功后不再自举。前 1 秒由候选决定，之后仍由原策略执行。每条评分轨迹与 8 次参考续跑使用不同的后续噪声。')
    rows=[]
    for g,group in [('all','全部'),('no_success_5s','全组六条均未提前成功')]:
        for h in ['40','60','100']:
            if (g,'success_5',h,'success_5','20') not in cp:continue
            r=cp[g,'success_5',h,'success_5','20']
            rows.append([group,r['n'],int(h)//20,ci(r,'auroc'),ci(r,'acc'),ci(r,'gain',5)])
    chunks.append(table('相对看 1 秒的配对差值和 95% 区间',['范围','场景','秒','AUROC 变化','排序变化','收益变化'],rows))
    chunks.append('按场景配对重采样 3,000 次，任务、采样组别和后端的数量固定。各项区间没有多重比较校正。按是否观察到成功筛选的子集只作诊断。')
    rows=[]
    for method in ['success_5','success_10','g990_5','g990_10','mc','dual','hybrid','iql_success','sarsa_success','sampled_success','iql_10k_success','sarsa_10k_success']:
        if ('all',method,'100') not in full:continue
        rs=[full['all',method,str(h)] for h in (20,40,60,100)]
        rows.append([names[method]]+[' / '.join((fmt(r['auroc']),fmt(r['ap']))) for r in rs])
    chunks.append(table('组内居中后的 AUROC 与 AP，前者在左',['方法','1 秒','2 秒','3 秒','5 秒'],rows))
    if mode=='one':chunks=chunks[:2]
    rows=[]
    for g,task in tasks.items():
        for method,name in names.items():
            if (g,method,'20') not in base:continue
            r=base[g,method,'20'];s=single[g,method,'20']
            rows.append([task,name,r['rows'],r['pos'],fmt(r['auroc']),fmt(r['ap']),fmt(r['acc']),fmt(r['gain'],5),fmt(s['auroc'])])
    chunks.append(table('原 1 秒片段，240 个场景的学习方法对照',['任务','方法','可分类','正例','AUROC','AP','排序','收益','单段 AUROC'],rows))
    chunks.append('主分类先对模型分数做组内中心化。单段 AUROC 直接用原始 Advantage，两个口径使用完全相同的成本参考标签。每个任务有 80 个独立场景，六候选共用起点。随机行的 AP 为正例比例。')
    rows=[]
    for method,basekey in [('iql_success','success_5'),('sarsa_success','success_5'),('sampled_success','success_5'),
                           ('iql_10k_success','iql_success'),('sarsa_10k_success','sarsa_success'),
                           ('iql_10k_success','success_5'),('sarsa_10k_success','success_5')]:
        if ('all',method,'20',basekey,'20') not in cf:continue
        r=cf['all',method,'20',basekey,'20']
        rows.append([names[method],names[basekey],ci(r,'auroc'),ci(r,'ap'),ci(r,'acc'),ci(r,'gain',5)])
    chunks.append(table('相同 1 秒下的配对差值和 95% 区间',['方法','基准','AUROC 变化','AP 变化','排序变化','收益变化'],rows))
    chunks.append('除标有延训的行外，每个训练种子更新 1,000 次。延训更新 10,000 次。普通行的评分使用同一套在线 Value 作起点和终点估计。另在原始表中保留了目标网络终点估计和首个动作的直接打分。')
    rows=[]
    for method in ['iql_success','sarsa_success','sampled_success','iql_10k_success','sarsa_10k_success']:
        if ('all',method,'20') not in base:continue
        for suffix,name in [('','在线终点'),('_target','目标网络终点'),('_qv','仅首个动作')]:
            r=base['all',method+suffix,'0' if suffix=='_qv' else '20']
            rows.append([names[method],name,fmt(r['auroc']),fmt(r['ap']),fmt(r['acc']),fmt(r['gain'],5)])
    chunks.append(table('同一训练模型的三种打分',['方法','所用信息','AUROC','AP','排序','收益'],rows))
    co=read(out/'progress'/'coverage.csv')
    rows=[[tasks[r['group']],r['n'],r['advance'],r['stall'],r['regress'],r['unknown'],r['ordinal_scenes'],r['ordinal_pairs'],r['quantity_scenes'],r['quantity_pairs'],r['matched']] for r in co if r['group'] in tasks]
    chunks.append(table('1 秒进展证据覆盖',['范围','片段','推进','停滞','退步','未知','可排场景','可排对','物理场景','物理对','跨场景匹配'],rows))
    pro=indexed(out/'progress'/'metrics.csv',['group','model'])
    rows=[]
    for method,name in list(names.items())+[('cost90_reference','参考效用'),('success_reference','参考成功率')]:
        if ('all',method) not in pro:continue
        r=pro['all',method]
        rows.append([name]+[fmt(r[x]) for x in ['prevalence','auroc','ap','matched_macro','ordinal_order','quantity_order']])
    chunks.append(table('进展识别与排序',['依据','推进比例','跨场景 AUROC','跨场景 AP','同阶段匹配','同场景进展','同场景物理量'],rows))
    chunks.append('推进为正，停滞或退步为负，未知不参与。跨场景分类使用单段分数。同阶段匹配在同任务和阶段内按起点视觉上下文距离配对，两场景不可重复。每对比较各自具有相应标签的候选均分，先按阶段、再按任务平均。进展排序只比较同一起点、两条均可判断且等级不同的候选。物理量排序另按阶段特有的方向和阈值判定。')
    prev=read(D/'paired12'/'summary.csv')
    rows=[]
    for v in prev:
        if v['method']=='success_td5' and v['group']=='test' and v['h'] in ['20','40','60','100','200']:
            rows.append([tasks['task_'+v['task']],int(v['h'])//20,v['n_init'],fmt(v['terminal_rate']),fmt(v['accuracy']),fmt(v['gain'],5)])
    chunks.append(table('补充对照，旧双候选测试集',['任务','秒','初态','已终止占比','排序','收益'],rows))
    chunks.append('此表仅含旧常规测试组，每个初态对八条记录轮流留一条评分，其余七条建立参考。微波炉仅有开发样本，不在表中。与六候选样本不合并。')
    (D/'TABLES.md').write_text('\n\n'.join(chunks)+'\n',encoding='utf-8')

if __name__=='__main__':
    import sys
    generate(*sys.argv[1:])
