"""Causal forecast panels by target, horizon and group. Each origin is midnight."""
import numpy as np,pandas as pd
from .paths import CACHE,GROUPS,key
from .tables import write
from backend.data import activate
from backend.analytics import panels,FLOW
from backend.forecast import classic,flow_daily
from backend.rolling import TARGETS,HORIZONS,base_name,holt

def encode(a):
    # Integer hundredths. None represents inadequate history/unknown future.
    return np.where(np.isfinite(a),np.rint(np.nan_to_num(a)*100).astype(int).astype(object),None).tolist()

def ensemble(y,b,n,h):
    # alpha_t is calibrated only on forecasts whose last day has ended by t.
    weights=np.arange(21)/20
    errors=pd.DataFrame(np.abs(y[:,None]-(b[:,None]*weights+n[:,None]*(1-weights))))
    losses=errors.shift(h).rolling(56,min_periods=28).mean()
    ready=losses[0].notna().to_numpy()
    w=np.where(ready,weights[losses.fillna(0).to_numpy().argmin(axis=1)],.5)
    return w,ready

def group(ds,g):
    a,_=panels(ds,g)
    idx=np.arange(len(a))
    bundle=np.load(CACHE/(key(g)+'.npz'))
    count=0
    for k in TARGETS:
        damped=holt(a[k],30)
        for h in HORIZONS:
            y,opts=classic(ds,g,h,k)
            y=y.to_numpy()
            out={name:v.to_numpy(dtype=float).copy() for name,v in opts.items()}
            future={}
            for method in out:
                minimum={'season':7,'weekday4':28,'balance14':14,'balance56':56,'no_rule':56,'identity':28}.get(method,1)
                out[method][idx<minimum]=np.nan
            if k=='incoming':
                for m in out:
                    future[m]=np.stack([s.to_numpy() for s in flow_daily(a[k],h,m)],axis=1)
            def add(m,z):
                out[m]=z.sum(1) if k in FLOW else z[:,-1]
                if k=='incoming':future[m]=z
            add('holt',damped[:,:h])
            add('chronos',bundle[k][:,:h,1])
            if k!='incoming':add('hybrid',bundle['balance_'+k][:,:h])
            basis=base_name(k)
            b=out[basis]
            if k=='incoming':
                add('correct',np.maximum(0,future[basis]+bundle['error_incoming_1'][:,:h]))
            else:
                out['correct']=np.maximum(0,b+bundle[f'error_{k}_{h}'])
            w,cal=ensemble(y,b,out['chronos'],h)
            out['blend']=w*b+(1-w)*out['chronos']
            if k=='incoming':
                future['blend']=w[:,None]*future[basis]+(1-w[:,None])*future['chronos']
            # Usable before the first complete h-day interval. Explicitly distinct from last h.
            if h>1 and k in FLOW:
                out['flat']=a[k].to_numpy(dtype=float)*h
                if k=='incoming':future['flat']=np.repeat(a[k].to_numpy()[:,None],h,axis=1)
            data=dict(version='v3.0',group=key(g),target=k,horizon=h,origin0=ds.info['first'],fact=encode(y),weight=encode(w),trained=cal.astype(int).tolist(),series={})
            scores={}
            for m,z in out.items():
                z[0]=np.nan
                e=pd.Series(y-z).shift(h)
                window=e.rolling(56,min_periods=28)
                l=np.maximum(0,z+window.quantile(.1).to_numpy())
                u=np.maximum(l,z+window.quantile(.9).to_numpy())
                if m=='chronos' and (k not in FLOW or h==1):
                    l,u=bundle[k][:,h-1,0],bundle[k][:,h-1,2]
                ok=np.isfinite(z)
                series=dict(v=encode(z),lo=encode(np.where(ok,l,np.nan)),hi=encode(np.where(ok,u,np.nan)),error=encode(z-y))
                if k=='incoming':
                    assert np.allclose(future[m][ok].sum(1),z[ok])
                    # Only incoming needs future daily paths for resource apportionment.
                    series['path']=encode(np.where(ok[:,None],future[m],np.nan))
                data['series'][m]=series
                if m not in ('no_rule','identity'):
                    scores[m]=e.abs().rolling(56,min_periods=28).mean().where(ok)
                count+=int(ok.sum())
            auto=pd.DataFrame(scores).fillna(np.inf)
            data['best']=[next((m for m in row.sort_values(kind='stable').index if np.isfinite(out[m][i])),None) for i,row in auto.iterrows()]
            assert all(data['best'][1:])
            write(f'{key(g)}-{k}-{h}',data)
    print(key(g),count,flush=True)
if __name__=='__main__':
    ds=activate()
    for g in GROUPS:group(ds,g)
