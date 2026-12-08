from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import MaxNLocator
from v1_analyze import PILOT, p

out=Path('output')
font_path=p/'NotoSansCJK-SC.otf'
fm.fontManager.addfont(font_path)
font=fm.FontProperties(fname=font_path)
plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.labelcolor':'#183347','text.color':'#183347',
                     'xtick.color':'#375365','ytick.color':'#375365','figure.facecolor':'white'})
colors=['#127E8A','#BE553A']

def pilot_figure():
    t=pd.read_csv(p/f'{PILOT}_v1_pilot.csv')
    t['speed']=t.mean_speed_cm_s.clip(lower=0)
    fig,ax=plt.subplots(figsize=(9,5.5))
    fig.subplots_adjust(left=.11,right=.96,top=.80,bottom=.22)
    fig.text(.11,.92,'同一只小鼠看低、高对比度光栅时的放电',fontsize=20,fontweight='bold')
    fig.text(.11,.86,'Allen 记录 839557629   ·   61 个 V1 单元   ·   600 次试验',fontsize=11,color='#496371')
    for (level,g),color in zip(t.groupby('contrast'),colors):
        ax.scatter(np.log2(1+g.speed),g.stimulus_hz,s=25,alpha=.45,c=color,
                   label=f'{level:.0%} 对比度（{len(g)} 次）',edgecolors='none')
    ticks=np.array([0,1,3,7,15,31,63])
    ax.set_xticks(np.log2(1+ticks),ticks.astype(str))
    ax.set_xlabel('试验中的平均跑速（cm/s，非等距刻度）',labelpad=9)
    ax.set_ylabel('V1 单元的平均放电率（Hz）',labelpad=9)
    ax.grid(axis='y',color='#DCE5E9')
    ax.set_axisbelow(True)
    ax.legend(loc='upper left',frameon=False,ncol=2,fontsize=10,markerscale=1.4)
    fig.text(.11,.073,'每个点是一轮刺激。公开原始记录的试跑图，包含所有刺激方向和两个记录时段。',fontsize=10)
    fig.text(.11,.033,'正式比较在相同方向、时段以及两种对比度都有数据的跑速范围内进行。',fontsize=10)
    fig.savefig(out/'Allen_第一只小鼠_跑速与V1放电.png',dpi=200)
    plt.close(fig)


def result_figure():
    from v1_analyze import bootstrap
    table=pd.read_csv(p/'v1_results.csv')
    m=table[~table.pilot].dropna(subset=['slope_difference']).sort_values('slope_difference')
    fig=plt.figure(figsize=(9,6.8))
    gs=fig.add_gridspec(2,1,left=.16,right=.95,top=.83,bottom=.16,hspace=.58,height_ratios=[2,1])
    ax=fig.add_subplot(gs[0])
    ay=fig.add_subplot(gs[1])
    fig.text(.16,.94,'对比度与跑速关联的逐鼠比较',fontsize=21,fontweight='bold')
    fig.text(.16,.88,'主分析的总体均值接近零，鼠与鼠之间的估计有差异',fontsize=11,color='#496371')
    ax.scatter(m.slope_difference,np.arange(len(m)),c='#127E8A',s=30,zorder=3)
    ax.set_ylim(-1,len(m))
    ax.set_yticks([])
    ax.set_ylabel('逐鼠估计\n每点代表一只小鼠')
    ax.set_xlim(-2.75,1.05)
    ax.tick_params(axis='x',labelsize=10)
    ax.set_xlabel('80% 减 10% 的斜率差（Hz／log2 跑速单位）',fontsize=10)
    a=m.iloc[0]
    ax.annotate(f'记录 {a.session_id}',xy=(a.slope_difference,0),xytext=(-2.1,3.1),fontsize=9,
                arrowprops={'arrowstyle':'-','color':'#496371'})
    for name,color,y in [('slope_difference','#127E8A',1),('adjusted_difference','#BE553A',0)]:
        n,mean,lo,hi=bootstrap(m[name])
        ay.errorbar(mean,y,xerr=[[mean-lo],[hi-mean]],linestyle='none',fmt='o',color=color,capsize=4)
    ay.set_yticks([0,1],['减去刺激前放电','主分析'])
    ay.set_ylim(-.45,1.45)
    ay.set_xlim(-.65,.88)
    ay.set_xlabel('平均斜率差及 95% bootstrap 区间（19 只小鼠）',fontsize=10)
    for axes in [ax,ay]:
        axes.axvline(0,color='#81929C',ls='--',lw=1,zorder=1)
        axes.grid(axis='x',color='#E4ECEF')
        axes.set_axisbelow(True)
    fig.text(.16,.039,'斜率差为正，表示高对比度下放电随跑速上升的趋势更强。两种分析采用同一批小鼠。',fontsize=10)
    fig.savefig(out/'Allen_逐鼠结果与基线对照.png',dpi=200)
    plt.close(fig)

if __name__=='__main__':
    pilot_figure()
    result_figure()
