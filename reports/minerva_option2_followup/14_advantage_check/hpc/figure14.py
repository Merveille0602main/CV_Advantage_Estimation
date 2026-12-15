"""Render an overview from the locked results, with no network or model access."""
from pathlib import Path
import sys, csv
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
src=Path(sys.argv[1]).resolve()
dest=src.parent/'overview.png'
def font(bold=False):
    for p in ['/mnt/c/Windows/Fonts','C:/Windows/Fonts']:
        f=Path(p)/('msyhbd.ttc' if bold else 'msyh.ttc')
        if f.exists():return FontProperties(fname=str(f))
    return FontProperties(family='Noto Sans CJK SC',weight='bold' if bold else 'normal')
f=font();b=font(True)
def table(k):
    with (src/(k+'.csv')).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
metrics=table('metrics')
main={(r['subgroup'],r['model']):r for r in metrics if r['panel']=='held' and r['h']=='20'}
coverage={r['subgroup']:r for r in table('coverage') if r['panel']=='held'}
D='#122e47'; gray='#4b6173'; teal='#00786D'; blue='#235ca6'; orange='#AE5423'
bg='#f3f6f8'; fig=plt.figure(figsize=(14.6,9.3),facecolor=bg)
def txt(x,y,s,z=12,c=D,bold=False,ha='left'):
    fig.text(x,y,s,fontsize=z,fontproperties=b if bold else f,va='center',ha=ha,color=c)
def card(x,y,w,h,col='white'):
    fig.add_artist(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.006,rounding_size=0.013',fc=col,ec='none',transform=fig.transFigure,zorder=-5))
txt(.043,.943,'模型能判断部分先后，六选一的成功率增益仍不确定',23,D,True)
txt(.044,.888,'三任务离线评估     /     240 个留出场景     /     同一起点 6 段自然动作     /     评分看前 20 步，参考来自后续 8 次配对仿真',12,gray)
card(.036,.426,.928,.406)
txt(.055,.787,'同一组片段，两种问题',15,D,True)
txt(.944,.786,'点为场景均值，横线为 95% 区间',10,gray,ha='right')
txt(.055,.725,'评分模型',12,gray,True)
txt(.313,.725,'两段比较，哪一段更好？',12,gray,True)
txt(.657,.725,'选最高分，比随机多成功多少？',12,gray,True)
spec=[('success_5','成功奖励  TD-5',teal),('hybrid','双头融合  新模型',blue),
      ('g990_10','折扣 0.99   TD-10',D),('translation','累计平移幅度',gray)]
for j,(key,title,c) in enumerate(spec):
    txt(.055,.664-j*.056,title,12,c,True)
for x,width,lim,ticks,key,base,unit in [(.31,.213,(46,60),[46,50,55,60],'acc',50,'%'),(.656,.207,(-3.2,3.2),[-3,0,3],'success_gain',0,'')]:
    ax=fig.add_axes([x,.468,width,.224],facecolor='none')
    ax.set_xlim(*lim);ax.set_ylim(-.5,3.5)
    ax.set_xticks(ticks,[f'{v}{unit}' for v in ticks]);ax.set_yticks([])
    ax.tick_params(axis='x',length=0,pad=4,labelsize=10,colors=gray)
    for s in ax.spines.values():s.set_visible(False)
    ax.grid(axis='x',color='#e4ebef',linewidth=1)
    ax.axvline(base,ls='--',color='#6a8192',linewidth=1.25)
    for j,(model,_,c) in enumerate(spec):
        q=main['all',model];v,lo,hi=[100*float(q[key+a]) for a in ('','_lo','_hi')]
        ax.plot([lo,hi],[3-j,3-j],color=c,lw=2.7,solid_capstyle='round')
        ax.scatter([v],[3-j],s=75,facecolors=c,edgecolors='white',linewidths=1,zorder=4)
        txt(x+width+.018,.664-j*.056,f'{v:.2f}%' if unit else f'{v:+.2f}',12,c,True)
txt(.938,.451,'百分点',9,gray,ha='right')
card(.036,.111,.928,.28)
txt(.055,.349,'成功率差异集中在少数场景',15,D,True)
txt(.943,.349,'80 个场景 / 任务',10,gray,ha='right')
for x,col,title in [(.058,teal,'观察到成功率差异'),(.252,'#96b6d0','仅用时有差异'),(.417,'#d7e2e9','完全并列')]:
    fig.text(x,.298,'■',color=col,fontsize=13,va='center')
    txt(x+.018,.298,title,10,gray)
txt(.695,.298,'成功 TD-5 的成功率增益',10,gray,True)
for j,(g,label) in enumerate([('task_0','双杯分放'),('task_5','双物入篮'),('task_2','杯入微波炉并关门')]):
    row=coverage[g];n=int(row['n']); v=int(row['variable']); p=int(row['any_success_gap'])
    yy=.245-j*.049
    txt(.057,yy,label,11,D,True)
    ax=fig.add_axes([.214,yy-.014,.443,.028],facecolor='none')
    ax.axis('off');ax.set_xlim(0,n);ax.set_ylim(-.5,.5)
    xx=0
    for length,col,fg in [(p,teal,'white'),(v-p,'#96b6d0',D),(n-v,'#d7e2e9',D)]:
        ax.barh([0],[length],height=1,left=xx,color=col,edgecolor='white')
        ax.text(xx+length/2,0,str(length),color=fg,fontsize=10,va='center',ha='center',fontweight='bold')
        xx+=length
    q=main[g,'success_5']; d,lo,hi=[100*float(q['success_gain'+a]) for a in ('','_lo','_hi')]
    txt(.697,yy,f'{d:+.2f}',12,teal if d>0 else orange,True)
    txt(.762,yy,f'[{lo:+.2f}, {hi:+.2f}]  个百分点',10,gray)
txt(.044,.068,'排序在 225 个有差异的场景内按非平局对计算。六选一使用全部 240 个场景，随机基线成功率为 83.02%。',11,gray)
txt(.044,.033,'仅衡量已有片段的离线选择效果。各片段的仿真续跑结果仅用于评估，未用于训练。',10,gray)
fig.savefig(dest,dpi=162)
print('FIGURE',dest,dest.stat().st_size)
