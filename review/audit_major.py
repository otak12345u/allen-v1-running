from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

root=Path.cwd()
original=root/'review/original'
sys.path.insert(0,str(original/'build/allen'))
sys.path.insert(0,str(root/'review/timing'))
import os
os.chdir(original)
import v1_analyze as orig
centers=(np.arange(-9,19)+.5)/10
base=(centers>=-.5)&(centers<0)
www=root/'review/timing/timing'
arch=pd.read_csv(orig.p/'v1_results.csv')
by_sid=arch.set_index('session_id')
orig_ids=set(arch.query('not pilot').dropna(subset=['slope_difference']).session_id)
invalid=json.loads((orig.p/'v1_invalid_times.json').read_text())
focal=778998620

def screen(t,q1,q2,minw,minn,variable):
    inside_n=0
    accepted=[]
    det=[]
    for key,g in t.groupby(orig.KEYS):
        qs=g.groupby('contrast').speed.quantile([q1,q2]).unstack()
        if len(qs)!=2 or qs.isna().to_numpy().any():
            continue
        lo,hi=qs[q1].max(),qs[q2].min()
        h=g[g.speed.between(lo,hi)]
        inside_n+=len(h)
        n=h.contrast.value_counts().reindex(orig.LEVELS,fill_value=0)
        xwidth=np.log2(1+hi)-np.log2(1+lo)
        width=xwidth if variable=='log' else hi-lo
        if width>=minw and n.min()>=minn:
            accepted.append(h)
            det.append((*key,lo,hi,xwidth,*n))
    return inside_n,pd.concat(accepted) if accepted else t.iloc[:0],det

modes={'orig':(.1,.9,2,10,'raw'),'M8 all relaxed':(.05,.95,1,5,'raw'),
       'quantile only':(.05,.95,2,10,'raw'),'width only':(.1,.9,1,10,'raw'),
       'n only':(.1,.9,2,5,'raw'),'log 0.6':(.1,.9,.6,10,'log'),'log 0.8':(.1,.9,.8,10,'log')}
records={}
out={}
for row in arch.itertuples():
    sid=row.session_id
    q=orig.remove_invalid_trials(pd.read_csv(orig.p/f'{sid}_v1_pilot.csv'),invalid[str(sid)])
    q['speed']=q.mean_speed_cm_s.clip(lower=0)
    q['log_speed']=np.log2(1+q.speed)
    records[sid]=q
for label,mode in modes.items():
    results=[]
    for sid,q in records.items():
        n,sel,layer=screen(q,*mode)
        if label=='orig':
            check=orig.select_trials(q)
            assert set(check.id)==set(sel.id) and len(layer)==by_sid.loc[sid].eligible_strata
            if sid==focal:print('focal layers',layer,flush=True)
        delta=np.diff(orig.slopes(sel,'stimulus_hz'))[0] if len(layer)>=4 else np.nan
        results.append((sid,len(q),n,len(sel),len(layer),delta))
    tab=pd.DataFrame(results,columns=['sid','valid','intersection','layer_trials','n_layer','delta']).set_index('sid')
    tab_no=tab.drop(index=orig.PILOT)
    active=tab_no.dropna(subset=['delta'])
    fixed=active.reindex(sorted(orig_ids))
    print(label,'flow',tab[['valid','intersection','layer_trials']].sum().tolist(),
          'final',int(active.layer_trials.sum()),int(active.n_layer.sum()),
          'bootstrap',orig.bootstrap(active.delta),'fixed',orig.bootstrap(fixed.delta),
          'focal',tab.loc[focal].tolist(),flush=True)
    out[label]=tab
keep=[]; excluded=[]; exclusion_reasons={}
for sid,q in records.items():
    kept=orig.select_trials(q)
    selected=q.loc[q.id.isin(kept.id)] if sid in orig_ids else q.iloc[:0]
    keep.append(selected);excluded.append(q.loc[~q.id.isin(selected.id)])
for name,t in [('retained',pd.concat(keep)),('excluded all',pd.concat(excluded)),
               ('excluded within same 19',pd.concat([q for sid,q in zip(records,excluded) if sid in orig_ids]))]:
    print(name,len(t), t[['speed','stimulus_hz']].median().to_dict(),t.speed.eq(0).mean(),flush=True)
print('orig noneligible total',out['orig'].loc[~out['orig'].index.isin(orig_ids),'layer_trials'].sum(),flush=True)
traj=[]
for row in arch[arch.session_id.isin(orig_ids)].itertuples():
    sid=row.session_id
    trials=orig.select_trials(records[sid]).sort_values('start_time').reset_index(drop=True)
    path=www/f'{sid}.npz'
    d=np.load(path)
    np.testing.assert_array_equal(trials.id,d['trial_id'])
    mask=d['valid']&np.isfinite(d['running']).all(axis=1)
    t=trials.loc[mask].copy().reset_index(drop=True)
    t['pre_speed']=d['running'][mask][:,base].mean(axis=1)
    x=t.log_speed.copy()
    delta_orig=np.diff(orig.slopes(t,'baseline_hz')).item()
    t['log_speed']=np.log2(1+t.pre_speed.clip(lower=0))
    delta_pre=np.diff(orig.slopes(t,'baseline_hz')).item()
    traj.append((sid,len(t),t[['speed','pre_speed']].corr().iloc[0,1],delta_orig,delta_pre))
d=pd.DataFrame(traj,columns=['sid','n','r','delta_same_during','delta_using_pre'])
print('M4 pairwise seconds', int(d.n.sum()),d.r.min(),d.r.median(),d.r.max(),d.loc[d.sid.eq(focal)].to_dict(orient='records'),flush=True)
for c in ['delta_same_during','delta_using_pre']:
    print('M4',c,orig.bootstrap(d[c]),flush=True)
time_rows=[]
for sid,q in records.items():
    if sid not in orig_ids:
        continue
    raw=pd.read_csv(orig.p/f'{sid}_v1_pilot.csv').sort_values('start_time').reset_index(drop=True)
    raw['order_block']=np.arange(len(raw))//100+1
    bins=pd.crosstab(raw.order_block,raw.contrast)
    q=orig.select_trials(q).copy()
    group=q.groupby(orig.KEYS)
    q['minutes_centered']=(q.start_time-group.start_time.transform('mean'))/60
    q['x_time']=q.log_speed*q.minutes_centered
    y=[]
    for covs in [['log_speed'],['log_speed','minutes_centered'],
                 ['log_speed','minutes_centered','x_time']]:
        estimates=[]
        for _,g in q.groupby('contrast'):
            cols=covs+['stimulus_hz']
            dm=g[cols]-g.groupby(orig.KEYS)[cols].transform('mean')
            estimate,_,rank,_=np.linalg.lstsq(dm[covs],dm.stimulus_hz,rcond=None)
            assert rank==len(covs),(sid,covs,rank)
            estimates.append(estimate[0])
        y.append(estimates[1]-estimates[0])
    time_rows.append((sid,*y))
    if sid==focal:
        print('M5 focal low/high per chronological 100',bins.values.tolist(),flush=True)
        print('M5 focal',y,flush=True)
t=pd.DataFrame(time_rows,columns=['sid','orig','time','interaction'])
for col in ['orig','time','interaction']:
    print('M5',col,orig.bootstrap(t[col]),flush=True)
