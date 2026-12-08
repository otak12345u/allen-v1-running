from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import h5py
from peek import open_session

def trial_speed(time, velocity, start, stop, smoothed=True):
    grid=np.arange(start,stop,.01)+.005
    grid=grid[grid<stop]
    right=np.searchsorted(time,grid).clip(1,len(time)-1)
    valid=(time[right]-time[right-1]<=.12)&(grid>=time[0])&(grid<=time[-1])
    valid &= np.isfinite(velocity[right]) & np.isfinite(velocity[right-1])
    if valid.mean()<.9: return 'missing_speed',np.nan
    v=np.interp(grid,time,velocity)
    if smoothed:
        x=np.arange(-11,12)*.01
        kernel=np.exp(-.5*(x/.035)**2)
        kernel=kernel/kernel.sum()
        use=np.isfinite(v)&valid
        v=np.convolve(np.where(use,v,0),kernel,mode='same')/np.maximum(np.convolve(use,kernel,mode='same'),1e-12)
    v=v[valid]
    mean=v.mean()
    if np.abs(v).mean()<.5 and (np.abs(v)<3).mean()>=.75: return 'still',mean
    if mean>3 and (v>.5).mean()>=.75: return 'run',mean
    return 'mixed',mean

def process(sid):
    with open_session(sid) as remote, h5py.File(remote,'r') as nwb:
        running=nwb['processing/running/running_speed']
        speed=running['data'][:].ravel()
        start=running['timestamps'][:]
        stop=nwb['processing/running/running_speed_end_times/timestamps'][:]
        assert start.shape==speed.shape and (np.diff(start)>=0).all() and (np.diff(stop)>=0).all()
        mid=(start+stop)/2
        np.savez_compressed(f'build/allen/{sid}_speed.npz',time=mid,velocity=speed)
        out=[]
        for block in ('drifting_gratings_75_repeats','drifting_gratings_contrast'):
            group=nwb[f'intervals/{block}_presentations']
            table=pd.DataFrame({key:group[key][:] for key in ['id','start_time','stop_time','contrast','orientation']})
            for col in ['contrast','orientation']:
                table[col]=pd.to_numeric(table[col].map(lambda x:x.decode() if isinstance(x,bytes) else x),errors='coerce')
            table=table.dropna(subset=['contrast','orientation'])
            table['session_id']=sid
            table['block']=block
            table[['state','mean_speed_cm_s']]=[trial_speed(mid,speed,a,b) for a,b in zip(table.start_time,table.stop_time)]
            out.append(table)
        return pd.concat(out,ignore_index=True)

def candidates(d):
    s=pd.read_csv(d/'sessions.csv').query("session_type == 'functional_connectivity' and has_nwb")
    p=pd.read_csv(d/'probes.csv',usecols=['id','ecephys_session_id'])
    c=pd.read_csv(d/'channels.csv',usecols=['ecephys_probe_id','ecephys_structure_acronym'])
    areas=c.merge(p,left_on='ecephys_probe_id',right_on='id').groupby('ecephys_session_id').ecephys_structure_acronym.agg(set)
    return s[s.id.map(areas).map(lambda x:isinstance(x,set) and {'VISp','LGd'}<=x)]

if __name__=='__main__':
    d=Path('build/allen')
    ids=list(map(int,sys.argv[1:])) if len(sys.argv)>1 else list(candidates(d).id)
    with ProcessPoolExecutor(max_workers=min(8,len(ids))) as pool:
        jobs={pool.submit(process,sid):sid for sid in ids if not (d/f'{sid}.csv').exists()}
        for f in as_completed(jobs):
            sid=jobs[f]
            try:
                t=f.result()
                t.to_csv(d/f'{sid}.csv',index=False)
                print(sid,len(t),t.groupby('block').contrast.unique().to_dict(),flush=True)
            except Exception as e: print(sid,type(e).__name__,str(e),flush=True)
