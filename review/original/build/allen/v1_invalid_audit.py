from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import h5py
import numpy as np
import pandas as pd
from peek import open_session
from v1_candidates import p,v1_units

def verify(record):
    t=pd.read_csv(p/f'{record}_v1_pilot.csv')
    with open_session(record) as f,h5py.File(f,'r') as h:
        if 'intervals/invalid_times' not in h:
            return record, [],[]
        table=h['intervals/invalid_times']
        tags=table['tags'][:] if 'tags' in table else []
        end_idx=table['tags_index'][:] if 'tags_index' in table else []
        tag_groups=np.split(tags,end_idx[:-1]) if len(end_idx) else np.repeat('unavailable',len(table['start_time']))
        overlap=[]
        times=[]
        for a,b,tag in zip(table['start_time'][:],table['stop_time'][:],tag_groups):
            ids=tuple(t.loc[t.start_time.sub(.5).lt(b)&t.stop_time.gt(a),'id'])
            times.append((a,b,str(tag)))
            if ids:
                overlap.append((a,b,str(tag),len(ids),ids[:10]))
        return record,times,overlap

if __name__=='__main__':
    values=[]
    with ProcessPoolExecutor(max_workers=8) as pool:
        fs={pool.submit(verify,record):record for record in v1_units.ecephys_session_id.unique()}
        for f in as_completed(fs):
            try:
                row=f.result()
                print(row,flush=True)
                values.append(row)
            except Exception as e:
                print('error',fs[f],str(e),flush=True)
    print('Sessions audited:',len(values))
    print('With invalid times:',sum(bool(x[1]) for x in values))
    print('With overlaps:',sum(bool(x[2]) for x in values))
    if len(values)!=len(fs):
        raise RuntimeError('Incomplete audit; interval list was not written')
    intervals={int(session):times for session,times,_ in values}
    (p/'v1_invalid_times.json').write_text(json.dumps(intervals,indent=2)+'\n')
