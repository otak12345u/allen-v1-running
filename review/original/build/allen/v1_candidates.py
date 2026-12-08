from pathlib import Path
import pandas as pd

p = Path('build/allen')
if (p/'v1_unit_manifest.csv').exists():
    v1_units = pd.read_csv(p/'v1_unit_manifest.csv')
else:
    sessions = pd.read_csv(p/'sessions.csv').query("session_type == 'functional_connectivity' and has_nwb")
    probes = pd.read_csv(p/'probes.csv', usecols=['id','ecephys_session_id']).rename(columns={'id':'ecephys_probe_id'})
    channels = pd.read_csv(p/'channels.csv', usecols=['id','ecephys_probe_id','ecephys_structure_acronym']).query("ecephys_structure_acronym == 'VISp'").rename(columns={'id':'ecephys_channel_id'}).merge(probes)
    units = pd.read_csv(p/'units.csv', usecols=['id','ecephys_channel_id','quality','amplitude_cutoff','presence_ratio','isi_violations'])
    v1_units = units.query("quality=='good' and amplitude_cutoff <= .1 and presence_ratio >= .9 and isi_violations <= .5").merge(channels).merge(sessions[['id','specimen_id']].rename(columns={'id':'ecephys_session_id'}))
if __name__ == '__main__':
    print(' '.join(map(str,v1_units.ecephys_session_id.unique())))
