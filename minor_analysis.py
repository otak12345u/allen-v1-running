"""Reproduce the manuscript and compute the minor-revision exhibits."""
import argparse
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from scipy.stats import binomtest

def centered(df):
    xy=df[['log_speed','stimulus_hz']]
    return xy-xy.groupby([df[c] for c in ['segment','orientation','contrast']]).transform('mean')

def save(fig,path):
    fig.savefig(path,dpi=660,facecolor='white',transparent=False)
    plt.close(fig)

def main(source,out):
    source=source.resolve()
    out=out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    os.chdir(source)
    sys.path.insert(0,str(source/'build/allen'))
    import v1_analyze as v
    from PIL import Image
    invalid=json.loads((v.p/'v1_invalid_times.json').read_text())
    archive=pd.read_csv(v.p/'v1_results.csv')
    rng=np.random.default_rng(821469666)
    desc=[]; full={}; sel={}; fit=[]; axis_data=[]; speed_spans=[]
    common=archive.query('not pilot').dropna(subset=['slope_difference','grouped_difference'])
    for row in archive.itertuples():
        sid=row.session_id
        raw=pd.read_csv(v.p/f'{sid}_v1_pilot.csv')
        data=v.remove_invalid_trials(raw,invalid[str(sid)])
        data['speed']=data.mean_speed_cm_s.clip(lower=0)
        data['log_speed']=np.log2(1+data.speed)
        main=v.select_trials(data)
        zero_free=v.select_trials(data[data.speed.gt(0)])
        strata=main.groupby(v.KEYS).ngroups
        eligible=strata>=4 and not row.pilot
        desc.append(dict(session_id=sid, mouse_id=row.mouse_id, units=row.units,
            status='试跑' if row.pilot else ('纳入' if eligible else '合格层不足'),
            qc_n=len(data),kept=len(main),kept_fraction=len(main)/len(data),strata=strata,
            zero_qc=int(data.speed.eq(0).sum()),zero_main=int(main.speed.eq(0).sum()),
            mean_hz=main.stimulus_hz.mean(),median_hz=main.stimulus_hz.median(),
            median_speed=main.speed.median(),min_speed=main.speed.min(),max_speed=main.speed.max(),
            positive_strata=zero_free.groupby(v.KEYS).ngroups,positive_n=len(zero_free)))
        full[sid]=data;sel[sid]=main
        assert len(data)==row.available_trials and len(main)==row.trials_low+row.trials_high
        if eligible:
            low,high=v.slopes(main,'stimulus_hz')
            assert np.allclose([low,high],[row.slope_low,row.slope_high],atol=1e-12)
            restricted=main[main.speed.gt(0)]
            fixed_delta=np.diff(v.slopes(restricted,'stimulus_hz'))[0]
            if zero_free.groupby(v.KEYS).ngroups>=4:
                positive_delta=np.diff(v.slopes(zero_free,'stimulus_hz'))[0]
            else:
                positive_delta=np.nan
            fit.append(dict(session_id=sid,low=low,high=high,delta=high-low,
                            adjusted=row.adjusted_difference,fixed_positive_delta=fixed_delta,
                            reselected_positive_delta=positive_delta))
            axis_data.append(main.join(centered(main).add_suffix('_centered')).assign(sid=sid))
        if sid in set(common.session_id):
            spans=[]
            for _,g in data[data.state.isin(['run','still'])].groupby(v.KEYS):
                counts=g.groupby(['contrast','state']).size()
                if len(counts)==4 and counts.min()>=5:
                    means=g.groupby(['contrast','state']).log_speed.mean().unstack()
                    spans.append((means['run']-means['still']).mean())
            speed_spans.append((sid,np.mean(spans)))
    summ=pd.DataFrame(desc)
    stats=pd.DataFrame(fit)
    spans=pd.DataFrame(speed_spans,columns=['session_id','state_log_speed_span'])
    assert len(summ)==24 and summ.qc_n.sum()==14380
    assert len(stats)==19 and summ.query('status=="纳入"').kept.sum()==7110
    ci=v.bootstrap(stats.delta)
    assert np.allclose(ci[1:],[.011,-.298,.212],atol=.0005)
    assert np.allclose(v.bootstrap(stats.adjusted)[1:],[.281,.039,.597],atol=.0005)
    assert len(spans)==16
    max_ix=stats.delta.idxmin()
    example=int(stats.loc[(stats.delta-stats.delta.median()).abs().idxmin(),'session_id'])
    medboot=np.quantile(np.median(rng.choice(stats.delta,(20000,len(stats)),replace=True),axis=1),[.025,.975])
    dd=dict(primary=ci,sd_low=stats.low.std(),sd_high=stats.high.std(),
            positive_low=int(stats.low.gt(0).sum()),positive_high=int(stats.high.gt(0).sum()),
            zero_qc=int(summ.zero_qc.sum()),zero_main=int(summ.query('status=="纳入"').zero_main.sum()),
            fixed=v.bootstrap(stats.fixed_positive_delta),reselected=v.bootstrap(stats.reselected_positive_delta),
            reselected_trials=int(summ[summ.session_id.isin(stats.dropna(subset=['reselected_positive_delta']).session_id)].positive_n.sum()),
            median=float(stats.delta.median()),median_ci=medboot.tolist(),sign_p=float(binomtest(int(stats.delta.gt(0).sum()),len(stats)).pvalue),
            state_span=float(spans.state_log_speed_span.mean()),
            common_map=float(spans.merge(stats,on='session_id').eval('delta * state_log_speed_span').mean()),
            example=example,example_kept=len(sel[example]),example_total=len(full[example]),
            example_low=int(sel[example].contrast.eq(.1).sum()),example_high=int(sel[example].contrast.eq(.8).sum()))
    (out/'stats.json').write_text(json.dumps(dd,indent=2))
    summ.to_csv(out/'mouse_descriptives.csv',index=False)
    stats.to_csv(out/'mouse_estimates.csv',index=False)
    spans.to_csv(out/'common_mouse_speed_spans.csv',index=False)

    font=next((p for p in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'] if Path(p).exists()),None)
    if font:
        font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name() if font else 'sans-serif',
        'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
    cols={.1:'#167787',.8:'#ab472b'}
    fig,(a,b)=plt.subplots(1,2,figsize=(7.4,3.05),layout='constrained')
    data=full[example]; kept=sel[example]
    left=data.drop(index=kept.index)
    a.scatter(left.speed,left.stimulus_hz,c='#a9afb3',s=12,alpha=.65,label='未纳入')
    xy=kept.join(centered(kept).add_suffix('_c'))
    vals=v.slopes(kept,'stimulus_hz')
    for (c,g),slope in zip(xy.groupby('contrast'),vals):
        a.scatter(g.speed,g.stimulus_hz,c=cols[c],s=13,alpha=.65,label=f'{c:.0%}')
        b.scatter(g.log_speed_c,g.stimulus_hz_c,c=cols[c],s=12,alpha=.5,label=f'{c:.0%}')
        x=np.array([g.log_speed_c.min(),g.log_speed_c.max()])
        b.plot(x,x*slope,color=cols[c],lw=2)
    a.set(xlabel='跑速（cm/s，线性刻度）',ylabel='V1 群体放电率（Hz）',title='A  质检后试次与共同跑速筛选')
    b.set(xlabel='层内中心化后的变换跑速',ylabel='层内中心化后的放电率（Hz）',title='B  保留试次与层内拟合')
    a.legend(frameon=False,fontsize=8)
    for ax in (a,b):
        ax.grid(alpha=.19)
        ax.set_axisbelow(True)
    save(fig,out/'fig_2_1.png')

    fig,ax=plt.subplots(figsize=(7.4,4.15),layout='constrained')
    pooled=pd.concat(axis_data)
    pooled['bin']=np.floor(pooled.log_speed_centered*2).astype(int)*.5+.25
    all_bins=[]
    for c,contrast in pooled.groupby('contrast'):
        samples=contrast.groupby(['sid','bin']).stimulus_hz_centered.mean().reset_index()
        aggregated=samples.groupby('bin').stimulus_hz_centered.agg(['count','mean','sem']).reset_index()
        aggregated=aggregated[aggregated['count'].ge(5)]
        all_bins.append(aggregated.assign(contrast=c))
        sample=samples[samples['bin'].isin(aggregated['bin'])]
        ax.scatter(sample.bin+(.035 if c==.8 else -.035),sample.stimulus_hz_centered,
                   color=cols[c],s=9,alpha=.19)
        ax.errorbar(aggregated.bin,aggregated['mean'],yerr=aggregated['sem'],fmt='o',ms=4,
                    color=cols[c],capsize=2,label=f'{c:.0%} 分箱均值 ± 标准误')
        x=np.linspace(aggregated.bin.min(),aggregated.bin.max(),130)
        values=stats['low' if c==.1 else 'high'].to_numpy()
        boot=rng.choice(values,(20000,len(stats)),replace=True).mean(axis=1)
        lo,hi=np.quantile(boot[:,None]*x,[.025,.975],axis=0)
        ax.plot(x,values.mean()*x,color=cols[c],lw=1.7)
        ax.fill_between(x,lo,hi,color=cols[c],alpha=.16)
    ax.axhline(0,color='#999999',lw=.7)
    ax.set(xlabel='层内中心化后的变换跑速（分箱宽度 0.5）',
           ylabel='层内中心化后的放电率（Hz）',
           title='19 只鼠等权拟合，平均斜率差 0.011（95% CI：−0.298 至 0.212）')
    ax.grid(alpha=.17)
    ax.set_axisbelow(True)
    ax.legend(frameon=False,fontsize=9)
    save(fig,out/'fig_3_1.png')
    pd.concat(all_bins).to_csv(out/'centered_speed_bins.csv',index=False)

    order=stats.sort_values('delta')
    fig,(a,b)=plt.subplots(2,1,sharex=True,figsize=(7.4,4.15),layout='constrained',gridspec_kw={'height_ratios':[2,1]})
    y=np.arange(len(order))
    a.scatter(order.delta,y,s=20,color='#167787')
    ix=int(np.where(order.index==max_ix)[0][0])
    a.scatter(order.iloc[ix].delta,ix,color='#ab472b',s=34)
    a.annotate('记录 778998620',(order.iloc[ix].delta,ix),xytext=(-2.2,3),
               arrowprops={'arrowstyle':'-','color':'#555555'},fontsize=9)
    a.set_yticks([])
    a.set_title('A  逐鼠刺激期斜率差（19 只鼠）',loc='left')
    for k,(column,color) in enumerate([('adjusted','#ab472b'),('delta','#167787')]):
        _,mu,l,h=v.bootstrap(stats[column])
        b.errorbar(mu,k,xerr=[[mu-l],[h-mu]],fmt='o',capsize=3,color=color)
    b.set_yticks([0,1],['扣除基线','刺激期'])
    b.set(ylim=(-.5,1.5),xlim=(-2.72,.86),xlabel='80% 减 10% 的斜率差（Hz／变换后跑速单位）')
    b.set_title('B  群体均值与 95% 置信区间',loc='left')
    for ax in (a,b):
        ax.axvline(0,color='#7b8790',ls='--',lw=.8)
        ax.grid(axis='x',alpha=.16)
        ax.set_axisbelow(True)
    save(fig,out/'fig_3_2.png')
    with PdfPages(out/'all_19_mouse_fits.pdf') as pages:
        for row in stats.itertuples():
            fig,(a,b)=plt.subplots(1,2,figsize=(8.27,3.8),layout='constrained')
            d=full[row.session_id]
            k=sel[row.session_id]
            omit=d.drop(index=k.index)
            a.scatter(omit.speed,omit.stimulus_hz,s=11,c='#a9afb3',alpha=.55,label='未纳入')
            frame=k.join(centered(k).add_suffix('_c'))
            for (c,g),slope in zip(frame.groupby('contrast'),[row.low,row.high]):
                a.scatter(g.speed,g.stimulus_hz,s=11,c=cols[c],alpha=.58,label=f'{c:.0%}')
                b.scatter(g.log_speed_c,g.stimulus_hz_c,s=11,c=cols[c],alpha=.45)
                x=np.array([g.log_speed_c.min(),g.log_speed_c.max()])
                b.plot(x,slope*x,c=cols[c],label=f'{c:.0%}   {slope:+.3f}')
            a.set(xlabel='跑速（cm/s）',ylabel='放电率（Hz）',title='A  刺激期试次与筛选')
            b.set(xlabel='层内中心化后的变换跑速',ylabel='层内中心化后的放电率（Hz）',title='B  保留试次与拟合')
            a.legend(frameon=False); b.legend(frameon=False)
            fig.suptitle(f'记录 {row.session_id}    保留 {len(k)}／{len(d)} 个试次')
            pages.savefig(fig,facecolor='white')
            plt.close(fig)
    for path in out.glob('fig*.png'):
        with Image.open(path) as im:
            assert im.width >= 3350 and im.info['dpi'][0]>=600
            rgb=im.convert('RGB')
            rgb.save(path,dpi=(660,660))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    main(args.source,args.output)
