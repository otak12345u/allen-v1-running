"""Extract the selected V1 spike-rate matrix for a single Allen session."""
import argparse
import json
import os
from pathlib import Path
import sys
import h5py
import numpy as np
import pandas as pd

def main(source, out, sid):
    source,out=source.resolve(),out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(source/'build/allen'))
    os.chdir(source)
    import v1_analyze as v
    from peek import BASE, RangeFile
    record=pd.read_csv(v.p/f'{sid}_v1_pilot.csv')
    invalid=json.loads((v.p/'v1_invalid_times.json').read_text())[str(sid)]
    trials=v.remove_invalid_trials(record,invalid)
    trials['speed']=trials.mean_speed_cm_s.clip(lower=0)
    trials['log_speed']=np.log2(1+trials.speed)
    trials=v.select_trials(trials).sort_values('id').reset_index(drop=True)
    assert trials.groupby(v.KEYS).ngroups>=4
    a,b=trials.start_time.to_numpy(),trials.stop_time.to_numpy()
    ids=set(v.v1_units.loc[v.v1_units.ecephys_session_id.eq(sid),'id'])
    path=out/f'{sid}_unit_rates.npz'
    if path.exists():
        with np.load(path) as z:
            assert set(z['unit_id'])==ids
            np.testing.assert_array_equal(z['trial_id'],trials.id)
            labels=z['unit_id']
            rate=z['rate']
    else:
        data=[]; labels=[]
        with RangeFile(BASE+f'session_{sid}/session_{sid}.nwb',block=2**20) as remote, h5py.File(remote,'r') as nwb:
            group=nwb['units']
            ix=np.r_[0,group['spike_times_index'][:]]
            spikes=group['spike_times']
            units=group['id'][:]
            for i,label in enumerate(units):
                if label not in ids:
                    continue
                times=spikes[ix[i]:ix[i+1]]
                if not np.all(np.diff(times)>=0):
                    raise ValueError(f'Unsorted spikes U{label}')
                labels.append(label)
                data.append((np.searchsorted(times,b)-np.searchsorted(times,a))/(b-a))
                if len(labels)%10==0:
                    print(f'{sid} extracted {len(labels)}/{len(ids)} units',flush=True)
        assert set(labels)==ids
        rate=np.array(data).T
        np.savez_compressed(path,unit_id=labels,trial_id=trials.id.to_numpy(),rate=rate)
    np.testing.assert_allclose(rate.mean(axis=1),trials.stimulus_hz,rtol=1e-8,atol=1e-8)
    slopes=[]
    for u,values in zip(labels,rate.T):
        lo,hi=v.slopes(trials.assign(unit_hz=values),'unit_hz')
        slopes.append((u,lo,hi,hi-lo))
    results=pd.DataFrame(slopes,columns=['unit_id','slope_low','slope_high','delta'])
    d=results.delta
    raw=np.diff(v.slopes(trials,'stimulus_hz')).item()
    np.testing.assert_allclose(d.mean(),raw,atol=1e-10)
    sd=rate.std(axis=0)
    informative=sd>0
    standardized=((rate[:,informative]-rate[:,informative].mean(axis=0))/sd[informative]).mean(axis=1)
    zdelta=np.diff(v.slopes(trials.assign(z=standardized),'z')).item()
    k=min(5,len(d)-1)
    summ=dict(units=len(d),trials=len(trials),raw=raw,median=d.median(),p25=d.quantile(.25),
              p75=d.quantile(.75),positive=int(d.gt(0).sum()),negative=int(d.lt(0).sum()),
              zero=int(d.eq(0).sum()),z_units=int(informative.sum()),zdelta=zdelta,
              excluding_5_most_negative=d.sort_values().iloc[k:].mean(),
              leave_one_range=[float((d.sum()-d.max())/(len(d)-1)),float((d.sum()-d.min())/(len(d)-1))])
    results.to_csv(out/f'{sid}_unit_slopes.csv',index=False)
    (out/f'{sid}_unit_summary.json').write_text(json.dumps(summ,indent=2))
    print(summ,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--sid',type=int,default=778998620)
    args=p.parse_args()
    main(args.source,args.out,args.sid)
