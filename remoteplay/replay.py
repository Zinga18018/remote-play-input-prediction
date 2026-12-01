"""Score logged shadow predictions at their intended horizons and simulated host deadlines."""
import json
from pathlib import Path
import numpy as np
from .data import HORIZONS


def score(recording, predictions, upstream_ms=100, tolerance_ms=20):
    """A prediction is assumed sent after inference, with the same upstream delay as input.

    Compare to the delayed last observation, not the undelayed true action. This is
    an offline proxy: it cannot reproduce how the player reacts to a changed game.
    """
    with np.load(recording,allow_pickle=False) as d:
        t,a=d['time_ns'],d['actions']
    results={str(h):{'errors':[],'baseline':[],'leads':[],'late':0,'unmatched':0} for h in HORIZONS}
    for line in Path(predictions).read_text().splitlines():
        row=json.loads(line); obs=row['observation_ns']; total=row['total_ms']
        last_idx=np.searchsorted(t,obs,side='right')-1
        for i,h in enumerate(HORIZONS):
            r=results[str(h)]
            target=obs+h*1_000_000
            idx=np.searchsorted(t,target)
            if last_idx<0 or idx>=len(t) or t[idx]-target>tolerance_ms*1_000_000:
                r['unmatched']+=1; continue
            # Earliest predicted arrival relative to actual input arrival = inference minus horizon.
            # Equal upstream delay cancels in the lead; it caps compensation for late actions.
            lead=min(upstream_ms,max(0,h-total))
            if lead<=0:
                r['late']+=1; continue
            m=np.asarray(row['mean'][i]); r['errors'].append(float(np.abs(m-a[idx]).mean()))
            r['baseline'].append(float(np.abs(a[last_idx]-a[idx]).mean())); r['leads'].append(lead)
    out={}
    for h,r in results.items():
        out[h]={'matched_on_time':len(r['errors']),'late':r['late'],'unmatched':r['unmatched'],
                'model_mae':float(np.mean(r['errors'])) if r['errors'] else None,
                'persistence_mae':float(np.mean(r['baseline'])) if r['baseline'] else None,
                'mean_ideal_lead_ms':float(np.mean(r['leads'])) if r['leads'] else None}
    return {'upstream_assumption_ms':upstream_ms,'horizons':out,'note':'Potential lead only; not actual gameplay latency. Assumes equal network delay for actual and predicted packets.'}
