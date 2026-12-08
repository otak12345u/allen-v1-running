import json
import numpy as np
import pandas as pd
from v1_candidates import p, v1_units

PILOT = 839557629
LEVELS = [.1,.8]
KEYS = ['segment','orientation']
LEVEL_KEY = KEYS + ['contrast']

def select_trials(t):
    accepted = []
    for _, trial_group in t.groupby(KEYS):
        q = trial_group.groupby('contrast').speed.quantile([.1,.9]).unstack()
        if len(q) != 2:
            continue
        lo, hi = q[.1].max(), q[.9].min()
        in_range = trial_group[trial_group.speed.between(lo,hi)]
        n = in_range.contrast.value_counts().reindex(LEVELS,fill_value=0)
        if hi-lo >= 2 and n.min() >= 10:
            accepted.append(in_range)
    return pd.concat(accepted) if accepted else t.iloc[:0]

def slopes(t, response):
    slopes_by_level = []
    for _, g in t.groupby('contrast'):
        within = g[['log_speed',response]] - g.groupby(KEYS)[['log_speed',response]].transform('mean')
        x, y = within.log_speed, within[response]
        slopes_by_level.append(np.dot(x,y)/np.dot(x,x))
    return np.array(slopes_by_level)

def grouped(t):
    estimates=[]
    for _, g in t[t.state.isin(['run','still'])].groupby(KEYS):
        cells = g.groupby(['contrast','state']).stimulus_hz.agg(['size','mean'])
        if len(cells)==4 and cells['size'].min() >= 5:
            means = cells['mean']
            estimates.append((means.loc[.8,'run']-means.loc[.8,'still'])-
                             (means.loc[.1,'run']-means.loc[.1,'still']))
    return len(estimates), np.mean(estimates) if estimates else np.nan

def bootstrap(x):
    x=np.asarray(pd.Series(x).dropna())
    if len(x)<2:
        return [len(x), float(np.mean(x)) if len(x) else None, None, None]
    rng=np.random.default_rng(821469666)
    means=rng.choice(x,(20000,len(x)),replace=True).mean(axis=1)
    return [len(x),float(x.mean()),*map(float,np.quantile(means,[.025,.975]))]

def remove_invalid_trials(trials, intervals):
    invalid = np.zeros(len(trials), dtype=bool)
    for start, stop, _tags in intervals:
        invalid |= (trials.start_time - .5 < stop) & (trials.stop_time > start)
    return trials.loc[~invalid].copy()

def run_analysis():
    invalid_times = json.loads((p/'v1_invalid_times.json').read_text())
    rows=[]
    for sid,u in v1_units.groupby('ecephys_session_id'):
        path=p/f'{sid}_v1_pilot.csv'
        if not path.exists():
            continue
        t=pd.read_csv(path)
        assert t.session_id.eq(sid).all()
        assert t.contrast.value_counts().reindex(LEVELS).max()<=300
        assert (t.stimulus_hz>=0).all() and (t.baseline_hz>=0).all()
        total_trials = len(t)
        t = remove_invalid_trials(t, invalid_times[str(sid)])
        t['speed']=t.mean_speed_cm_s.clip(lower=0)
        t['log_speed']=np.log2(1+t.speed)
        t['adjusted_hz']=t.stimulus_hz-t.baseline_hz
        selected=select_trials(t)
        strata=selected.groupby(KEYS).ngroups
        main=slopes(selected,'stimulus_hz') if strata>=4 else [np.nan]*2
        adjusted=slopes(selected,'adjusted_hz') if strata>=4 else [np.nan]*2
        group_n,group_diff=grouped(t)
        rows.append(dict(session_id=sid, mouse_id=u.specimen_id.iloc[0], units=len(u),pilot=sid==PILOT,
                         available_trials=len(t), invalid_trials=total_trials-len(t), eligible_strata=strata,
                         trials_low=(selected.contrast==.1).sum(),trials_high=(selected.contrast==.8).sum(),
                         slope_low=main[0],slope_high=main[1],slope_difference=main[1]-main[0],
                         adjusted_difference=adjusted[1]-adjusted[0], grouped_strata=group_n,grouped_difference=group_diff))
    result=pd.DataFrame(rows)
    result.to_csv(p/'v1_results.csv',index=False)
    main=result[~result.pilot]
    common=main.dropna(subset=['grouped_difference','slope_difference'])
    estimates={
        'primary':bootstrap(main.slope_difference),
        'low':bootstrap(main.slope_low),
        'high':bootstrap(main.slope_high),
        'adjusted':bootstrap(main.adjusted_difference),
        'includes_pilot':bootstrap(result.slope_difference),
        'binary':bootstrap(main.grouped_difference),
        'common_continuous':bootstrap(common.slope_difference),
        'common_binary':bootstrap(common.grouped_difference),
    }
    print(result.to_string(index=False))
    print(estimates)
    return result,estimates

if __name__=='__main__':
    run_analysis()
