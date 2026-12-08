from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from peek import open_session
from count import trial_speed
from v1_candidates import v1_units

ROOT=Path('build/allen')
def verify(sid):
    t=pd.read_csv(ROOT/f'{sid}_v1_pilot.csv')
    ids=set(v1_units.loc[v1_units.ecephys_session_id.eq(sid),'id'])
    chosen=np.r_[0, 1, 17, 77, 125, 180, 243, 299, 300, 357, 435, 497, 597, 599]
    q=t.iloc[chosen]
    a,b=q.start_time.to_numpy(),q.stop_time.to_numpy()
    with open_session(sid) as f,h5py.File(f,'r') as h:
        stim=h['intervals/drifting_gratings_75_repeats_presentations']
        stim_ids=stim['id'][:]
        ix=pd.Index(stim_ids).get_indexer(t.id)
        assert len(set(ix))==len(t) and min(ix)>=0
        def numbers(field):
            return pd.to_numeric(stim[field][:][ix].astype(str),errors='coerce')
        for field in ['start_time','stop_time','contrast','orientation']:
            np.testing.assert_allclose(numbers(field),t[field],atol=1e-8,rtol=0)
        assert len(t)==600
        print(sid,'stim rows',len(stim_ids),'timing min gap',min(t.start_time.to_numpy()[1:]-t.stop_time.to_numpy()[:-1]), 'near other intervals',list(h['intervals']),flush=True)
        w=h['processing/running']
        speed=w['running_speed/data'][:].ravel()
        s=w['running_speed/timestamps'][:]
        e=w['running_speed_end_times/timestamps'][:]
        ref=[trial_speed((s+e)/2,speed,x,y) for x,y in zip(t.start_time,t.stop_time)]
        assert np.array_equal([x[0] for x in ref],t.state)
        np.testing.assert_allclose([x[1] for x in ref],t.mean_speed_cm_s,atol=1e-8,rtol=0)
        u=h['units']
        nwb_units=u['id'][:]
        positions=np.r_[0,u['spike_times_index'][:]]
        raw=u['spike_times']
        ixs=[i for i,x in enumerate(nwb_units) if x in ids]
        assert len(ixs)==len(ids)
        ev=np.zeros(len(a))
        base=np.zeros(len(a))
        earlier=np.zeros(len(a))
        for i in ixs:
            spikes=raw[positions[i]:positions[i+1]]
            spikes=spikes[(spikes>=a.min()-1)&(spikes<b.max())]
            ev+=((spikes[:,None]>=a)&(spikes[:,None]<b)).sum(axis=0)
            base+=((spikes[:,None]>=a-.5)&(spikes[:,None]<a)).sum(axis=0)
            earlier+=((spikes[:,None]>=a-.9)&(spikes[:,None]<a-.4)).sum(axis=0)
        np.testing.assert_allclose(ev/len(ids)/(b-a),q.stimulus_hz,rtol=0,atol=1e-9)
        np.testing.assert_allclose(base/len(ids)/.5,q.baseline_hz,rtol=0,atol=1e-9)
    print(sid,'pass',len(ids),'units',len(q),'checked spike windows','and all',len(t),'stimuli and running trials',flush=True)

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(verify,[778998620,839557629,840012044]))
