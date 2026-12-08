"""Run unit normalization across all 19 mice and summarize equal-mouse slopes."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=5)
    a=p.parse_args()
    archive=pd.read_csv(a.source/'build/allen/v1_results.csv').query('not pilot').dropna(subset=['slope_difference'])
    assert len(archive)==19
    extractor=Path(__file__).with_name('focal_units.py').resolve()
    def read(sid):
        cmd=[sys.executable,str(extractor),str(a.source),str(a.out),'--sid',str(sid)]
        r=subprocess.run(cmd,capture_output=True,text=True)
        if r.returncode != 0:
            r=subprocess.run(cmd,capture_output=True,text=True)
        if r.returncode != 0:
            print(sid,r.stderr,flush=True)
            return None
        print(sid,'verified',flush=True)
        return dict(session_id=sid,**json.loads((a.out/f'{sid}_unit_summary.json').read_text()))
    with ThreadPoolExecutor(a.workers) as executor:
        rows=list(executor.map(read,map(int,archive.session_id)))
    result=pd.DataFrame([r for r in rows if r is not None])
    if not len(result):
        raise RuntimeError('No sessions extracted')
    result.to_csv(a.out/'cohort_unit_z.csv',index=False)
    gate=result.merge(archive,on='session_id')
    np.testing.assert_allclose(gate.raw,gate.slope_difference,atol=1e-9)
    x=result.zdelta.to_numpy()
    draws=np.random.default_rng(821469666).choice(x,(20000,len(x)),replace=True).mean(axis=1)
    summary=dict(n=len(result),units=int(result.units.sum()),z_units=int(result.z_units.sum()),
                 positive=int((x>0).sum()),estimate=float(x.mean()),
                 interval=np.quantile(draws,[.025,.975]).tolist())
    (a.out/'cohort_unit_z.json').write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)
    if len(result)!=19:
        raise RuntimeError('Reporting complete estimates requires all 19 mice')
