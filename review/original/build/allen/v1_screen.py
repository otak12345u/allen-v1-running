import pandas as pd
from v1_candidates import p, v1_units

def load_trials(sid):
    t = pd.read_csv(p/f'{sid}.csv')
    t = t[t.block.eq('drifting_gratings_75_repeats')].sort_values('start_time').copy()
    t['segment'] = t.start_time.diff().gt(30).cumsum()
    return t.dropna(subset=['mean_speed_cm_s'])

def common_support(trials):
    q = trials.groupby('contrast').mean_speed_cm_s.quantile([.1,.9]).unstack()
    lo,hi = q[.1].max(),q[.9].min()
    return lo,hi,trials[trials.mean_speed_cm_s.between(lo,hi)].copy()

if __name__ == '__main__':
    rows=[]
    for sid,u in v1_units.groupby('ecephys_session_id'):
        if not (p/f'{sid}.csv').exists():
            continue
        t=load_trials(sid)
        lo,hi,t=common_support(t)
        groups=t.groupby(['segment','orientation','contrast']).size().unstack(fill_value=0).reindex(columns=[.1,.8],fill_value=0)
        rows.append((sid,u.specimen_id.iloc[0],len(u),lo,hi,len(t),len(groups),groups.min().min()))
    z=pd.DataFrame(rows,columns=['session','mouse','units','lo','hi','n','strata','min_cell'])
    print(z.to_string(index=False))
    print('sessions',len(z),'mice',z.mouse.nunique(),'complete', ((z.strata==8)&(z.min_cell>=10)).sum())
