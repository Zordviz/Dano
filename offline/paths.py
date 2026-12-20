"""One inference per unique time series/context; never imported by ASGI."""
import numpy as np
from backend.analytics import panels
from backend.data import activate
from backend.forecast import classic
from backend.rolling import daily,infer,base_name,TARGETS,HORIZONS
from backend.storage import ROOT

CACHE=ROOT/'offline_cache'
GROUPS=['*',*'123456']
def key(g):
    return 'all' if g=='*' else g
def run(ds,g):
    a,_=panels(ds,g)
    origins=a.index[128:]
    dr,hy=daily(ds,g,origins,30)
    dest={}
    def padded(z,begin):
        full=np.full((len(a),*z.shape[1:]),np.nan)
        full[begin:]=z
        return full
    for k in TARGETS:
        dest[k]=padded(dr[k],128)
        dest['balance_'+k]=padded(hy[k],128)
        for h in ([1] if k=='incoming' else HORIZONS):
            y,opts=classic(ds,g,h,k)
            err=(y-opts[base_name(k)]).shift(h)
            first=max(1,err.notna().to_numpy().argmax())+127
            resid=infer(err,np.arange(first,len(a)),30)[:,:,1]
            dest[f'error_{k}_{h}']=padded(resid if k=='incoming' else resid[:,h-1],first)
        print(key(g),k,flush=True)
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(CACHE/(key(g)+'.npz'),**dest)
if __name__=='__main__':
    ds=activate()
    assert ds.info['reference']
    for g in GROUPS: run(ds,g)
