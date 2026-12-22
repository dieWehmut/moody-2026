"""Render the course comparison with matplotlib and a Chinese font."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

path = Path(__file__).parent/'events'
df = pd.read_csv(path/'scale_summary.csv').set_index(['training','model'])
site = pd.read_csv(path/'scale_intervals.csv')
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei'],
                     'axes.unicode_minus':False, 'font.size':14})
ink,muted,teal,blue = '#142D41','#425F72','#007F79','#5267B3'
fig = plt.figure(figsize=(16,9),facecolor='white')
def label(x,y,s,size=15,c=ink,bold=False):
    fig.text(x,y,s,fontsize=size,color=c,weight='bold' if bold else 'normal')

label(.055,.918,'Moody PhysioNet 2026    /    跨中心验证',15,teal,True)
label(.055,.831,'扩大训练集后，加入睡眠事件的模型提升更明显',29,ink,True)
label(.055,.772,'只在 Large 新增的 5,401 人上测试，其中 412 人阳性。每轮留出一个中心，其余两个中心用于训练。',16,muted)
label(.055,.656,'训练规模与年龄条件 AUROC',18,ink,True)
label(.55,.656,'事件模型扩大训练集后的变化',18,ink,True)
a=fig.add_axes([.14,.237,.304,.333])
b=fig.add_axes([.638,.237,.284,.333])
for ax in [a,b]:
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='both',length=0,pad=12,labelcolor=muted)
    ax.grid(axis='x',color='#DCE5EA',linewidth=1)
    ax.set_axisbelow(True)
a.set_xlim(.535,.681)
a.set_xticks([.55,.58,.61,.64,.67])
a.set_ylim(-.55,2.55)
a.set_yticks([2,1,0],['年龄、性别','+ 睡眠结构','+ 全部事件'])
for i,k in enumerate(['A','D','F']):
    x1,x2 = [df.loc[v,k].age_auc for v in ('Small','Large')]
    y=2-i
    a.plot([x1,x2],[y+.12,y-.12],color='#C9D7DF',lw=3,zorder=1)
    for x,off,color,marker in [(x1,.12,blue,'o'),(x2,-.12,teal,'D')]:
        a.scatter(x,y+off,color=color,marker=marker,s=95,zorder=4)
        a.text(x+.005,y+off,f'{x:.4f}',ha='left',va='center',color=color,fontsize=13,weight='bold')
label(.142,.591,'●  Small 训练',13,blue,True)
label(.278,.591,'◆  Large 训练',13,teal,True)
label(.55,.591,'分数差值及配对 bootstrap 95% 区间',13,muted)
b.set_xlim(-.08,.191)
b.axvline(0,color=muted,lw=1.4)
b.set_xticks([-.05,0,.05,.10,.15])
b.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
b.set_ylim(-.55,3.55)
b.set_yticks([3,2,1,0],['I0002','I0006','S0001','中心等权'])
for i,r in enumerate(site.query("comparison == 'more_data_F'").itertuples()):
    col=teal if i==3 else ink
    b.plot([r.low,r.high],[3-i,3-i],lw=3,color=col,solid_capstyle='round')
    b.scatter(r.delta,3-i,color=col,s=105,marker='D' if i==3 else 'o')
    b.text(.143,3-i,f'{r.delta:+.4f}',va='center',fontsize=14,weight='bold',color=col)
label(.055,.104,'事件模型在三个中心的分数均上升，最大中心 S0001 只提升了 0.0065。',16,ink,True)
label(.055,.05,'固定预测后在中心内按阳性、阴性分层重采样 2,000 次。区间未计入重训波动。结果来自本地开发验证。',13,muted)
fig.savefig(path/'training_scale.png',dpi=160)
