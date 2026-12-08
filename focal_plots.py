"""Plot trial order, direction-specific fits, and unit influence for 778998620."""
import argparse
import json
import os
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def main(source,out):
    source,out=source.resolve(),out.resolve()
    os.chdir(source)
    sys.path.insert(0,str(source/'build/allen'))
    import v1_analyze as v
    sid=778998620
    t=pd.read_csv(v.p/f'{sid}_v1_pilot.csv').sort_values('start_time').reset_index(drop=True)
    t['presentation']=np.arange(1,len(t)+1)
    t['speed']=t.mean_speed_cm_s.clip(lower=0)
    t['log_speed']=np.log2(1+t.speed)
    invalid=json.loads((v.p/'v1_invalid_times.json').read_text())[str(sid)]
    t=v.remove_invalid_trials(t,invalid)
    selected=v.select_trials(t)
    palette={.1:'#15707b',.8:'#a64123'}
    fig,axes=plt.subplots(3,1,sharex=True,layout='constrained',figsize=(8,6))
    for c,g in t.groupby('contrast'):
        for ax,key in zip(axes,['contrast','speed','stimulus_hz']):
            ax.scatter(g.presentation,g[key],s=6,alpha=.65,color=palette[c],label=f'{c:.0%}')
    axes[0].set(yticks=[.1,.8],yticklabels=['10%','80%'],ylabel='Contrast')
    axes[1].set_ylabel('Speed (cm/s)')
    axes[2].set(ylabel='V1 population rate (Hz)',xlabel='Trial order')
    axes[2].plot(t.presentation,t.baseline_hz,color='#68707b',lw=.55,alpha=.65,label='Prestimulus')
    axes[2].legend(loc='upper left',fontsize=8)
    for ax in axes:
        for boundary in t.loc[t.segment.ne(t.segment.shift()),'presentation'].iloc[1:]:
            ax.axvline(boundary,ls=':',color='#737b82')
    fig.savefig(out/'focal_trial_order.png',dpi=230,facecolor='white')
    plt.close(fig)
    fig,axes=plt.subplots(4,2,figsize=(8,9),layout='constrained')
    stats=[]
    for i,(key,g) in enumerate(selected.groupby(v.KEYS)):
        for c,h in g.groupby('contrast'):
            fit=np.polyfit(h.log_speed,h.stimulus_hz,1)
            pred=np.polyval(fit,h.log_speed)
            predx=np.linspace(h.log_speed.min(),h.log_speed.max(),30)
            axes[i,0].scatter(h.log_speed,h.stimulus_hz,color=palette[c],s=12)
            axes[i,0].plot(predx,np.polyval(fit,predx),color=palette[c],label=f'{c:.0%}, n={len(h)}')
            axes[i,1].scatter(h.log_speed,h.stimulus_hz-pred,color=palette[c],s=12)
            stats.append(dict(segment=key[0],direction=key[1],contrast=c,trials=len(h),slope=fit[0],
                              observed_x_width=h.log_speed.max()-h.log_speed.min()))
        axes[i,0].set(ylabel=f'{key[1]:.0f}° rate (Hz)')
        axes[i,1].set_ylabel('Residual (Hz)')
        axes[i,1].axhline(0,ls=':',color='#737b82')
        axes[i,0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel('Transformed speed')
    fig.savefig(out/'focal_layer_fits.png',dpi=230,facecolor='white')
    plt.close(fig)
    pd.DataFrame(stats).to_csv(out/'focal_layers.csv',index=False)
    f=out/f'{sid}_unit_slopes.csv'
    if f.exists():
        data=pd.read_csv(f)
        fig,ax=plt.subplots(figsize=(7,3.6),layout='constrained')
        ax.hist(data.delta,bins='auto',color='#15707b')
        ax.axvline(0,ls=':',color='black',label='Zero')
        ax.axvline(data.delta.median(),color='#a64123',label='Median')
        ax.set(xlabel='80% minus 10% unit slope (Hz per transformed speed unit)',
               ylabel='Units (n=75)')
        ax.legend()
        fig.savefig(out/'focal_unit_slope_histogram.png',dpi=230,facecolor='white')
        plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    main(a.source,a.out)
