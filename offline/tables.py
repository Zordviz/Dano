"""Aggregate public slices. No raw features, client or application keys in output."""
import json,gzip,base64
import numpy as np
from backend.storage import ROOT
from backend.analytics import panels,TAGS,day,D
from backend.data import activate
from backend.reference import linked,START,END
from backend.simulation import Scenario,prepare,budget,compare
from .paths import GROUPS,key

OUT=ROOT/'frontend'/'v3'
def write(name,data):
    OUT.mkdir(exist_ok=True)
    raw=json.dumps(data,allow_nan=False,ensure_ascii=False,separators=(',',':')).encode()
    (OUT/(name+'.txt')).write_bytes(base64.b64encode(gzip.compress(raw,mtime=0)))

def summary(ds):
    write('meta',dict(first=ds.info['first'],last=ds.info['through'],end=ds.info['end'],rows=ds.info['rows'],start=day(START),stop=day(END-D),version='3.0'))
    for g in GROUPS:
        a,_=panels(ds,g)
        x=ds.subset(g)
        repeats=x.loc[x.repeat,'created'].dt.normalize().value_counts().reindex(a.index-D,fill_value=0)
        v=a.assign(repeats=repeats.to_numpy())
        assert (v.total==v[TAGS].sum(axis=1)).all()
        write(key(g),v.to_dict(orient='list'))
    q=linked(ds)
    assert len(q)==3805 and q.label.sum()==315
    for track in 'AB':
        # Keep anonymous ranges of ranks (minimum five records). Never export individual scores.
        groups=[]
        for d,v in q.groupby('day'):
            z=v.reset_index().sort_values([track,'created','id'],ascending=[False,True,True])
            assert len(z)>=5
            groups.append([[len(ix),round(float(z[track].iloc[ix].mean()),5),int(z.label.iloc[ix].sum())]
                    for ix in np.array_split(np.arange(len(z)),len(z)//5)])
        assert len(groups)==81
        write('rank'+track,groups)
    # Separately check frozen CBMs. Reconstructed inputs are NOT the reference ranking.
    from backend.h14 import adapters
    x=ds.x.set_index('id').loc[q.index].reset_index()
    for tr,adapter in adapters.items():
        p=adapter.score_applications(ds,x)
        assert len(p)==len(q) and np.isfinite(list(p.values())).all()
        print('Reconstructed (not served)',tr,len(p),'mean abs difference',np.mean(abs(np.array(list(p.values()))-q[tr].values)),flush=True)

def simulations(ds):
    p=Scenario(start=START.date(),end=(END-D).date())
    raw=prepare(ds,p)
    for wait in [3,0,1,2,7]:
        grid=[]
        for cap in range(61):
            arg=p.model_copy(update=dict(cap=cap,wait=wait or 3,batch=not wait,high=max(36,cap)))
            results=compare(raw,arg,budget(arg,raw['n']),detail=(cap==24))
            row={}
            for k,z in results.items():
                assert z['success']==315 and z['slots']==81*cap
                row[k]=[z['hits'],z['selected']]
                if cap==24 and wait:
                    row[k]+=[round(z['mean'],2),z['closed'],z['expired'],z['pending']]
            grid.append(row)
        print('Wait',wait,grid[24],flush=True)
        if wait in (0,3):
            expected={'S1':163,'S4':223,'B':276} if not wait else dict(S1=293,S2=257,S3=257,S4=263,S5=261,S6=262,HF=294)
            assert all(grid[24][k][0]==v for k,v in expected.items())
        write('sim'+str(wait),grid)
if __name__=='__main__':
    ds=activate()
    summary(ds)
    simulations(ds)
