"""Render the Small waveform comparison from aggregate results only."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent/'events'
d = pd.read_csv(root/'small_waveform_scores.csv')
group = d.groupby('model').age_auc.mean()
c = pd.read_csv(root/'small_waveform_vs_structure.csv')
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei'],
                     'font.size':14,'axes.unicode_minus':False})
ink,grey,green,orange = '#122E43','#456173','#00796E','#B34326'
fig = plt.figure(figsize=(16,9),facecolor='white')
def text(x,y,msg,sz,col=ink,bold=False):
    fig.text(x,y,msg,fontsize=sz,color=col,weight='bold' if bold else 'normal')
text(.055,.922,'Moody PhysioNet 2026   /   Small 原始波形实验',15,green,True)
text(.055,.83,'加入睡眠事件、脑电和血氧后，三个中心的变化方向不一致',25,ink,True)
text(.055,.768,'同一批 1,063 名受试者，83 人阳性。每轮留出一个中心，用另外两个中心训练。',16,grey)
text(.055,.672,'五种模型的年龄条件 AUROC',18,ink,True)
text(.555,.672,'联合模型相对睡眠结构基线的变化',18,ink,True)
text(.055,.617,'三中心等权平均，分数越高越好',13,grey)
text(.555,.617,'点为差值，线段为固定预测下的 95% 区间',13,grey)
ax=fig.add_axes([.193,.228,.275,.348])
bx=fig.add_axes([.635,.228,.305,.348])
for a in (ax,bx):
    a.spines[:].set_visible(False)
    a.tick_params(axis='both',length=0,pad=10,labelcolor=grey)
    a.grid(axis='x',color='#D8E2E7',linewidth=1)
    a.set_axisbelow(True)
ax.set_xlim(.68,.713)
ax.set_xticks([.68,.69,.70,.71])
ax.set_ylim(-.5,4.5)
ax.set_yticks([4,3,2,1,0],['睡眠结构基线','结构 + 事件','结构 + 事件 + 血氧','结构 + 事件 + 脑电','全部联合'])
for y,k in enumerate(['F_both','F_eeg','F_oxygen','F','D']):
    x = group[k]
    col = green if k=='D' else ink
    ax.scatter(x,y,s=105,color=col)
    ax.text(x+.0014,y,f'{x:.4f}',va='center',weight='bold',color=col)
bx.set_ylim(-.5,3.5)
bx.set_xlim(-.251,.30)
bx.set_xticks([-.2,-.1,0,.1,.2])
bx.axvline(0,color=grey,lw=1.4)
bx.set_yticks([3,2,1,0],['I0002','I0006','S0001','中心等权'])
for i,r in enumerate(c.itertuples()):
    color = green if r.low>0 else orange if r.high<0 else ink
    bx.plot([r.low,r.high],[3-i,3-i],lw=3,color=color)
    bx.scatter(r.both_minus_D,3-i,s=100,color=color,marker='D' if i==3 else 'o')
    bx.text(.201,3-i,f'{r.both_minus_D:+.4f}',va='center',color=color,weight='bold')
text(.055,.102,'联合模型在 I0006 提高 0.0974，在人数最多的 S0001 下降 0.0694。',16,ink,True)
text(.055,.049,'中心内按结局分层，以受试者为单位配对重采样 2,000 次。区间未计入重新训练的波动。结果仅用于本地开发验证。',13,grey)
fig.savefig(root/'small_waveforms.png',dpi=160)
