"""Recreate unsaved historical XGBoost/Ridge baselines in the audit only."""
import sys,pickle,json
from pathlib import Path
from copy import deepcopy
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import pandapower as pp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

sc=pd.read_parquet(ROOT/'grid_dataset/scenarios_input.parquet',filters=[('scenario','==','50pct')])
res=pd.read_parquet(ROOT/'grid_dataset/grid_results_50pct.parquet')
with open(ROOT/'grid_dataset/net_case14.pkl','rb') as f:template=pickle.load(f)
template.gen['vm_pu']=1.;template.ext_grid['vm_pu']=1.
dates=res.index[res.index.year<=2019]
base=np.zeros(28)
for r in template.load.itertuples():base[int(r.bus)]+=r.p_mw;base[14+int(r.bus)]+=r.q_mvar
loads=np.tile(base,(len(dates),1))
for i,ts in enumerate(dates):
    for r in sc.loc[ts].itertuples():loads[i,int(r.bus_id)]=r.p_mw;loads[i,14+int(r.bus_id)]=r.q_mvar
heldout=[0,4,8,12,15,19]
sample100=np.linspace(0,len(dates)-1,100,dtype=int)
allx,ally=[],[];solver_log=[]


def solve(code,indices):
    net=deepcopy(template)
    if code is not None:
        if code<15:net.line.at[code,'in_service']=False
        else:net.trafo.at[code-15,'in_service']=False
    buses=net.load.bus.to_numpy(dtype=int);xs,ys=[],[]
    for i in indices:
        x=loads[i];net.load['p_mw']=x[buses];net.load['q_mvar']=x[14+buses]
        try:
            pp.runpp(net,numba=True,init='flat')
            y=net.res_bus.vm_pu.to_numpy().copy()
            if not np.isfinite(y).all():continue
        except pp.LoadflowNotConverged:continue
        ind=np.zeros(20)
        if code is not None:ind[code]=1
        xs.append(np.r_[x,ind]);ys.append(y)
    solver_log.append(dict(code=code,attempted=len(indices),valid=len(xs)))
    print('Classical reconstruction topology',code,'valid',len(xs),flush=True)
    return np.asarray(xs),np.asarray(ys)


xi,yi=solve(None,np.arange(len(loads)))
allx.append(xi);ally.append(yi)
for c in range(20):
    if c in heldout or c==18:continue
    x,y=solve(c,sample100[:50]);allx.append(x);ally.append(y)
xt,yt=np.concatenate(allx),np.concatenate(ally)
s=StandardScaler().fit(xt);xx=s.transform(xt)
ridge=Ridge(alpha=1).fit(s.transform(xi)[:,:28],yi)
indicator=Ridge(alpha=1).fit(xx,yt)
xgb=[XGBRegressor(n_estimators=50,max_depth=4,random_state=seed,n_jobs=2).fit(xx,yt)
     for seed in [42,123,456,789,2026]]
out=[]
for c in [None,*heldout]:
    z=np.load(OUT/f'ac_recheck_{c}.npz');x=z['loads'];y=z['signed_target']
    ind=np.zeros((len(x),20))
    if c is not None:ind[:,c]=1
    xscaled=s.transform(np.c_[x,ind])
    xp=[m.predict(xscaled) for m in xgb]
    predictions={'Historical Ridge intact':ridge.predict(xscaled[:,:28]),
                 'Historical Ridge + indicator':indicator.predict(xscaled),
                 'Historical XGBoost':xp[0] if c is None else np.mean(xp,axis=0)}
    if c is not None:
        xo,yo=solve(c,sample100)
        ro=Ridge(alpha=1).fit(s.transform(xo)[:,:28],yo)
        predictions['Ridge topology-specific oracle']=ro.predict(xscaled[:,:28])
    variable=np.var(y,axis=0)>1e-10
    for name,p in predictions.items():
        out.append(dict(model=name,code=-1 if c is None else c,n=len(y),
            R2=r2_score(y.ravel(),p.ravel()),temporal_R2=r2_score(y[:,variable],p[:,variable]),
            RMSE=float(np.sqrt(np.mean((y-p)**2)))))
    print('Evaluated classical baseline',c,flush=True)
pd.DataFrame(out).to_csv(OUT/'classical_reconstruction_metrics.csv',index=False)
(OUT/'classical_reconstruction_protocol.json').write_text(json.dumps(dict(
    note='Recreated from existing settings because original tabular checkpoints were not saved; no tuning',
    seeds=[42,123,456,789,2026],training_rows=len(yt),solver_counts=solver_log,
    oracle_note='Topology-specific oracle trains on the evaluation topology at training dates; not an unseen-topology competitor'),indent=2))
print(pd.DataFrame(out).to_string(index=False),flush=True)
