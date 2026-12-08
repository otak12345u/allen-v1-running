import h5py
import numpy as np
import pandas as pd
from peek import open_session
from v1_screen import load_trials
from v1_candidates import v1_units

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import os
import sys

def extract(sid):
    path = Path(f'build/allen/{sid}_v1_pilot.csv')
    if path.exists():
        return sid, len(pd.read_csv(path))
    t = load_trials(sid)
    starts = t.start_time.to_numpy()
    ends = t.stop_time.to_numpy()
    ids = set(v1_units.loc[v1_units.ecephys_session_id.eq(sid),'id'])
    with open_session(sid) as remote, h5py.File(remote,'r') as nwb:
        group = nwb['units']
        indexes = np.r_[0,group['spike_times_index'][:]]
        spikes = group['spike_times']
        rates = []
        bases = []
        for i, uid in enumerate(group['id'][:]):
            if uid not in ids:
                continue
            st = spikes[indexes[i]:indexes[i+1]]
            assert np.all(np.diff(st)>=0)
            at_start = np.searchsorted(st,starts)
            rates.append((np.searchsorted(st,ends)-at_start)/(ends-starts))
            bases.append((at_start-np.searchsorted(st,starts-.5))/.5)
    assert len(rates)==len(ids)
    t['stimulus_hz'] = np.mean(rates,axis=0)
    t['baseline_hz'] = np.mean(bases,axis=0)
    t.to_csv(path.with_suffix('.tmp'),index=False)
    os.replace(path.with_suffix('.tmp'),path)
    return sid, len(t)

if __name__ == '__main__':
    ids = list(map(int,sys.argv[1:])) or list(v1_units.ecephys_session_id.unique())
    with ProcessPoolExecutor(max_workers=6) as pool:
        jobs = {pool.submit(extract,sid):sid for sid in ids}
        for future in as_completed(jobs):
            try:
                print(*future.result(), flush=True)
            except Exception as e:
                print(jobs[future], repr(e), flush=True)
