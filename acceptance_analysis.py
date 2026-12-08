from pathlib import Path
import argparse
import json
import os
import sys
import numpy as np
import pandas as pd

def main(source, out):
    source, out = source.resolve(), out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(source)
    sys.path.insert(0,str(source/'build/allen'))
    import v1_analyze as v
    archived=pd.read_csv(v.p/'v1_results.csv').query('not pilot').dropna(subset=['slope_difference'])
    invalid=json.loads((v.p/'v1_invalid_times.json').read_text())
    rows=[]; sums=[]; trial_frames=[]
    for sid in archived.session_id:
        t=v.remove_invalid_trials(pd.read_csv(v.p/f'{sid}_v1_pilot.csv'),invalid[str(sid)])
        t['speed']=t.mean_speed_cm_s.clip(lower=0)
        t['log_speed']=np.log2(1+t.speed)
        s=v.select_trials(t)
        groups=['segment','orientation','contrast']
        values=s[['log_speed','stimulus_hz']]
        xy=values-values.groupby([s[c] for c in groups]).transform('mean')
        s=s.assign(xx=xy.log_speed**2,xy=xy.log_speed*xy.stimulus_hz)
        stat=s.groupby('contrast')[['xx','xy']].sum().to_numpy()
        sums.append(stat)
        trial_frames.append(s.assign(layer=s.segment.astype(str)+'_'+s.orientation.astype(str)))
        retained=[]
        for _,h in s.groupby(v.KEYS):
            by=h.groupby('contrast').log_speed.agg(['min','max'])
            lo,hi=by['min'].max(),by['max'].min()
            if lo>=hi:
                continue
            mid=(lo+hi)/2
            g=h[h.log_speed.between(lo,hi)].assign(fast=lambda x:x.log_speed.gt(mid))
            counts=g.groupby(['fast','contrast']).size()
            if len(counts)==4 and counts.min()>=5:
                retained.append(g)
        if retained:
            g=pd.concat(retained)
            diffs=[]
            for _,part in g.groupby('fast'):
                diffs.append(np.diff(v.slopes(part,'stimulus_hz')).item())
            rows.append(dict(session_id=sid,layers=g.groupby(v.KEYS).ngroups,trials=len(g),
                             slow=diffs[0],fast=diffs[1],slow_minus_fast=diffs[0]-diffs[1]))
    result=pd.DataFrame(rows)
    pooled=np.array(sums)
    assert np.allclose(np.diff(pooled[:,:,1]/pooled[:,:,0],axis=1).ravel(),archived.slope_difference)
    rng=np.random.default_rng(821469666)
    resampled=pooled[rng.integers(len(pooled),size=(20000,len(pooled)))].sum(axis=1)
    bootstrap=np.diff(resampled[:,:,1]/resampled[:,:,0],axis=1).ravel()
    full=pooled.sum(axis=0)
    report=dict(H2=v.bootstrap(result.slow_minus_fast),H2_trials=int(result.trials.sum()),
                H2_layers=int(result.layers.sum()),
                pooled=dict(n=len(pooled), point=np.diff(full[:,1]/full[:,0]).item(),
                            interval=np.quantile(bootstrap,[.025,.975]).tolist()))
    print(report,flush=True)
    (out/'additional_tests.json').write_text(json.dumps(report,indent=2))
    result.to_csv(out/'h2_split_speed.csv',index=False)
    if args.mixed:
        import warnings
        import statsmodels.formula.api as smf
        frame=pd.concat(trial_frames,ignore_index=True)
        frame['high']=frame.contrast.eq(.8).astype(int)
        model=smf.mixedlm('stimulus_hz ~ log_speed * high',frame,groups=frame.session_id,
                          re_formula='~log_speed',vc_formula={'layer':'0 + C(layer)'})
        with warnings.catch_warnings(record=True) as warn:
            warnings.simplefilter('always')
            fit=model.fit(reml=True,method='lbfgs',maxiter=300)
        term='log_speed:high'
        report['mixed']=dict(converged=bool(fit.converged),point=float(fit.params[term]),
                      interval=fit.conf_int().loc[term].tolist(),warnings=[str(w.message) for w in warn])
        (out/'additional_tests.json').write_text(json.dumps(report,indent=2))
        print(report['mixed'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--mixed',action='store_true')
    args=p.parse_args()
    main(args.source,args.output)
