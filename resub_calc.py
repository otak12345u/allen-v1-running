"""Supplementary plots, tables and model checks for the rebuttal package."""
import argparse
import json
import os
from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import statsmodels
import statsmodels.formula.api as smf

SEED=821469666
STYLES={'orig':(.1,.9,2,10,'raw'),'M8 all relaxed':(.05,.95,1,5,'raw'),
        'quantile only':(.05,.95,2,10,'raw'),'width only':(.1,.9,1,10,'raw'),
        'n only':(.1,.9,2,5,'raw'),'log 0.6':(.1,.9,.6,10,'log'),'log 0.8':(.1,.9,.8,10,'log')}

def save(fig,out,name):
    fig.savefig(out/f'{name}.pdf',facecolor='white',bbox_inches='tight')
    fig.savefig(out/f'{name}.png',dpi=620,facecolor='white',bbox_inches='tight')
    plt.close(fig)

def screen(t,keys,limits):
    q1,q2,minw,minn,mode=limits
    accepted=[]; details=[]; inside=0
    for key,g in t.groupby(keys):
        q=g.groupby('contrast').speed.quantile([q1,q2]).unstack()
        if len(q)!=2 or q.isna().any().any():
            continue
        lo,hi=q[q1].max(),q[q2].min()
        h=g[g.speed.between(lo,hi)]
        inside+=len(h)
        n=h.contrast.value_counts().reindex([.1,.8],fill_value=0)
        width=hi-lo
        wx=np.log2(1+hi)-np.log2(1+lo)
        if (wx if mode=='log' else width)>=minw and n.min()>=minn:
            accepted.append(h);details.append((*key,lo,hi,width,wx,*n))
    return inside, pd.concat(accepted) if accepted else t.iloc[:0],details

def forest_ci(t,v,rng,number=4000):
    # Resample consecutive groups of 8 selected trials, jointly across contrasts.
    # Recompute centered sums within each original stratum and contrast.
    xy_total=np.zeros((number,2,2))
    for _,g in t.sort_values('start_time').groupby(v.KEYS):
        block=np.arange(len(g))//8
        x=g.log_speed.to_numpy(); y=g.stimulus_hz.to_numpy()
        vals=np.column_stack([np.ones(len(g)),x,y,x*x,x*y])
        data=[]
        for label in (.1,.8):
            is_level=g.contrast.eq(label).to_numpy()
            agg=np.zeros((block.max()+1,5))
            np.add.at(agg,block[is_level],vals[is_level])
            data.append(agg)
        draws=rng.integers(0,len(data[0]),size=(number,len(data[0])))
        for j,stats in enumerate(data):
            n,sx,sy,sxx,sxy=stats[draws].sum(axis=1).T
            safe=np.maximum(n,1)
            xy_total[:,j,0]+=np.maximum(sxx-sx*sx/safe,0)
            xy_total[:,j,1]+=sxy-sx*sy/safe
    good=(xy_total[:,:,0]>1e-10).all(axis=1)
    if good.sum()<.95*number:
        raise RuntimeError(f'Only {good.sum()} valid within-mouse replicates')
    delta=np.diff(xy_total[good,:,1]/xy_total[good,:,0],axis=1).ravel()
    return *np.quantile(delta,[.025,.975]),int(good.sum())

def models(frame,out):
    records=[]
    for label,random in [('reviewed','1+log_speed'),('random_intercept','1'),
                          ('random_interaction','1+log_speed+log_speed:high')]:
        model=smf.mixedlm('stimulus_hz ~ log_speed * high',frame,groups=frame.session_id,
                          re_formula=random,vc_formula={'layer':'0+C(layer)'})
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter('always')
            fit=model.fit(reml=True,method='lbfgs',maxiter=300,full_output=True)
        term='log_speed:high'
        result=dict(model=label,re_formula=random,fixed='stimulus_hz ~ log_speed * high',
                    cluster='session_id',layer_vc='0 + C(layer) within session', nobs=int(fit.nobs),
                    group_count=frame.session_id.nunique(), converged=bool(fit.converged),
                    llf=float(fit.llf), point=float(fit.params[term]), ci=fit.conf_int().loc[term].tolist(),
                    cov_re=fit.cov_re.to_numpy().tolist(),cov_re_names=list(fit.cov_re.index),
                    eigenvalues=np.linalg.eigvalsh(fit.cov_re).tolist(), layer_variance=float(fit.vcomp[0]),
                    residual_variance=float(fit.scale), warnings=[str(w.message) for w in warned])
        hist=fit.hist[0]
        result['iterations']=int(hist['iterations'])
        result['max_abs_optimizer_gradient']=float(np.max(np.abs(hist['gopt'])))
        records.append(result)
        (out/f'model_{label}.txt').write_text(fit.summary().as_text(),encoding='utf-8')
    assert records[0]['converged'] and np.isclose(records[0]['point'],.152295954,atol=2e-5)
    (out/'mixed_models.json').write_text(json.dumps(records,indent=2),encoding='utf-8')

def main(source,out):
    source,out=source.resolve(),out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(source/'build/allen'))
    os.chdir(source)
    import v1_analyze as v
    arch=pd.read_csv(v.p/'v1_results.csv')
    cohort=arch.query('not pilot').dropna(subset=['slope_difference'])
    ids=set(cohort.session_id)
    invalid=json.loads((v.p/'v1_invalid_times.json').read_text())
    frames={}; included={}; span=[]; frows=[]
    rng=np.random.default_rng(SEED)
    for row in arch.itertuples():
        sid=row.session_id
        t=v.remove_invalid_trials(pd.read_csv(v.p/f'{sid}_v1_pilot.csv'),invalid[str(sid)])
        frames[sid]=t.assign(speed=t.mean_speed_cm_s.clip(lower=0), log_speed=np.log2(1+t.mean_speed_cm_s.clip(lower=0)))
        if sid not in ids:
            continue
        _,h,details=screen(frames[sid],v.KEYS,STYLES['orig'])
        included[sid]=h
        assert set(h.id)==set(v.select_trials(frames[sid]).id)
        span.extend((sid,*item) for item in details)
        delta=np.diff(v.slopes(h,'stimulus_hz')).item()
        assert abs(delta-row.slope_difference)<1e-9
        frows.append((sid,len(h),delta,*forest_ci(h,v,rng)))
    assert len(span)==119 and sum(len(h) for h in included.values())==7110
    s=pd.DataFrame(span,columns=['session_id','segment','orientation','speed_min','speed_max','speed_width','x_width','n_low','n_high'])
    s.to_csv(out/'图S2_逐层跨度.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,3.7),layout='constrained')
    s=s.sort_values('x_width').reset_index(drop=True)
    focal=s.session_id.eq(778998620)
    for mask,label,col in [(~focal,'Other primary strata','#167482'),(focal,'778998620','#ad482b')]:
        ax.scatter(np.flatnonzero(mask)+1,s.loc[mask,'x_width'],color=col,label=label,s=14)
    for ref in [.6,.8]:ax.axhline(ref,color='#787e86',ls=':',lw=.8)
    ax.set(xlabel='Within-mouse strata, sorted by width (n=119)',ylabel='Overlap width in x = log₂(1 + speed)')
    ax.legend(frameon=False)
    save(fig,out,'图S2_逐层跨度')
    f=pd.DataFrame(frows,columns=['session_id','trials','delta','lower','upper','valid_bootstrap']).sort_values('delta',ascending=False)
    f.to_csv(out/'图S3_逐鼠森林图.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,6.7),layout='constrained')
    yy=np.arange(len(f))
    for k,item in zip(yy,f.itertuples()):
        col='#ad482b' if item.session_id==778998620 else '#167482'
        ax.hlines(k,item.lower,item.upper,color=col,lw=1)
        ax.scatter(item.delta,k,color=col,s=22,zorder=3)
    ax.set_yticks(yy, [f'{r.session_id}  (n={r.trials})' for r in f.itertuples()])
    ax.axvline(0,ls=':',lw=1,color='#7c8287')
    ax.set(xlabel='80% − 10% slope (Hz per transformed speed unit)',ylabel='Allen session ID and trial count')
    ax.grid(axis='x',alpha=.2)
    save(fig,out,'图S3_逐鼠森林图')
    thresh=[]; flow=[]
    for label,limits in STYLES.items():
        subset=[];fixed=[];hits=[]
        for sid,t in frames.items():
            n,h,groups=screen(t,v.KEYS,limits)
            eligible=sid!=v.PILOT and len(groups)>=4
            flow.append((label,sid,len(t),n,len(h),len(groups),eligible))
            if eligible:
                d=np.diff(v.slopes(h,'stimulus_hz')).item()
                subset.append(d);hits.append(len(h))
                if sid in ids:fixed.append(d)
        for subset_name,vals in [('重新筛选',subset),('与原19鼠取交集',fixed)]:
            thresh.append((label,*limits,subset_name,sum(hits) if subset_name=='重新筛选' else None,*v.bootstrap(vals)))
    pd.DataFrame(thresh,columns=['setting','q_low','q_high','width','n_min','scale','cohort','trials','mice','mean','low','high']).to_csv(out/'表S3_阈值敏感性.csv',index=False)
    pd.DataFrame(flow,columns=['setting','session_id','post_qc','in_overlap','layer_pass','layers','included']).to_csv(out/'表S2_逐鼠筛选流水.csv',index=False)
    flow_total=pd.DataFrame([
       ('有合格单元且具有试次',14400,24),('剔除无效时段后',14380,24),
       ('落入共同速度区间',11671,24),('通过层内跨度与试次门槛',7966,23),
       ('应用鼠级层数门槛并单列试跑鼠',7110,19)],columns=['stage','trials','mice'])
    flow_total['from_previous_loss']=flow_total.trials.shift(1)-flow_total.trials
    flow_total['fraction_of_previous']=flow_total.trials/flow_total.trials.shift(1)
    flow_total['fraction_of_input']=flow_total.trials/14400
    flow_total.to_csv(out/'表S2_筛选流失汇总.csv',index=False)
    frame=pd.concat([h.assign(layer=h.segment.astype(str)+'_'+h.orientation.astype(str)) for h in included.values()],ignore_index=True)
    frame['high']=frame.contrast.eq(.8).astype(int)
    models(frame,out)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    main(args.source,args.out)
