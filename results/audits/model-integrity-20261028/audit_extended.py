"""Additional audit: full intact holdout, PPO artifacts, and 33-bus leakage."""
import ast, json, pickle, sys
from copy import deepcopy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import joblib
import torch
import pandapower as pp
import pandapower.networks as pn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from stable_baselines3 import PPO
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from physics_voltage_estimator import PhysicsHybridEstimator
from hybrid_voltage_estimator import HybridVoltageEstimator
from voltage_mlp import MLPVoltageEstimator, features_for_rows
torch.set_num_threads(2)
physics,hybrid,mlp=PhysicsHybridEstimator(),HybridVoltageEstimator(),MLPVoltageEstimator()
b,h=physics.bundle,hybrid.bundle
cache=joblib.load(ROOT/'results/runs/state-estimation-optimization-20261028/scenario_cache.joblib')
train_mean=np.stack([r[1] for r in cache['train_intact']]).astype(float).mean(0)
tree=ast.parse((OUT/'audit_models.py').read_text())
for name in ['graph_predict','predict_all']:
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),name,'exec'),globals())
sc=pd.read_parquet(ROOT/'grid_dataset/scenarios_input.parquet',filters=[('scenario','==','50pct')])
res=pd.read_parquet(ROOT/'grid_dataset/grid_results_50pct.parquet')
with open(ROOT/'grid_dataset/net_case14.pkl','rb') as f: template=pickle.load(f)
template.gen['vm_pu']=1.;template.ext_grid['vm_pu']=1.
base=np.zeros(28,dtype=np.float32)
for r in template.load.itertuples():base[int(r.bus)]+=r.p_mw;base[14+int(r.bus)]+=r.q_mvar
dates=res.index[(res.index.year==2020)&(res.index.month>=4)]
x=np.tile(base,(len(dates),1))
for i,ts in enumerate(dates):
    for r in sc.loc[ts].itertuples():x[i,int(r.bus_id)]=r.p_mw;x[i,14+int(r.bus_id)]=r.q_mvar
y=res.loc[dates,[f'vm_pu_bus{i}' for i in range(1,15)]].to_numpy()
pred=predict_all(x,None)
variable=np.var(y,axis=0)>1e-10
full=[]
for name,p in pred.items():
    full.append(dict(model=name,n=len(y),R2=r2_score(y.ravel(),p.ravel()),
                     temporal_R2=r2_score(y[:,variable],p[:,variable]),RMSE=float(np.sqrt(np.mean((y-p)**2)))))
pd.DataFrame(full).to_csv(OUT/'full_intact_holdout.csv',index=False)
print('Full intact holdout',pd.DataFrame(full).to_string(index=False),flush=True)

# PPO checkpoint routing: replay the same existing controller function without
# executing its full pipeline or writing into any original results directory.
SITE_BUS_MAP={str(v):v for v in (3,4,8,9,11,12,13)}
tree=ast.parse((ROOT/'step_final_part_d_e.py').read_text(encoding='utf-8'))
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_controller_step')
exec(compile(ast.Module(body=[node],type_ignores=[]),'controller_replay','exec'),globals())
policies={'API default PPO':PPO.load(ROOT/'ppo_voltage_controller.zip',device='cpu'),
          'Audited PPO':PPO.load(ROOT/'results/runs/20261027T175116Z/models/ppo_voltage_controller.zip',device='cpu')}
state=[m.policy.state_dict() for m in policies.values()]
route=dict(weights_identical=all(torch.equal(state[0][k],state[1][k]) for k in state[0]),
           action_lower_bounds={name:m.action_space.low.tolist() for name,m in policies.items()})
(OUT/'ppo_checkpoint_routing.json').write_text(json.dumps(route,indent=2))
controller_rows=[]
selected=np.linspace(0,len(dates)-1,200,dtype=int)
for ii,i in enumerate(selected):
    ev=np.zeros(14)
    for r in sc.loc[dates[i]].itertuples():ev[int(r.bus_id)]=r.ev_mw
    for name,model in [('No control',None),('Fixed +0.01 pu rule',None),*policies.items()]:
        kind='none' if name=='No control' else 'fixed_rule' if name.startswith('Fixed') else 'ppo'
        v,nv,mv,depth,served,curt,q,loss=run_controller_step(deepcopy(template),x[i,:14],x[i,14:],ev,kind,model)
        controller_rows.append(dict(model=name,timestamp=str(dates[i]),violations=nv,min_voltage=mv,
                                    curtail_MW=curt,demand_MW=float(ev.sum())))
    if (ii+1)%50==0: print('Controller replay',ii+1,'/200',flush=True)
c=pd.DataFrame(controller_rows)
c.to_csv(OUT/'controller_replay_cases.csv',index=False)
cs=c.groupby('model').agg(violation_cases=('violations',lambda v:int((v>0).sum())),
    bus_violations=('violations','sum'),min_voltage=('min_voltage','min'),curtail_sum_MW=('curtail_MW','sum'))
cs.to_csv(OUT/'controller_replay_summary.csv')
print('Controller replay:',cs.to_string(),flush=True)

# Recreate the small 33-bus experiment, comparing the original all-data scaler
# to a scaler fitted solely on the first-half training rows.
clean=pd.read_csv(ROOT/'output_final/site_load_15min_clean.csv',index_col=0,parse_dates=True)
map33=dict(zip(['California_Garage_01','California_Garage_02','N_Wilson_Garage_01',
               'Arroyo_Garage_01','S_Wilson_Garage_01','LIGO_01','Parking_Lot_01'],[12,14,18,22,25,29,32]))
n33=pn.case33bw();factor=.5*n33.load.p_mw.sum()*1000/clean.sum(axis=1).max()
xx,yy=[],[]
for ts in clean.index[::20][:150]:
    net=deepcopy(n33);row=np.zeros(33)
    for site,bus in map33.items():
        p=clean.loc[ts,site]*factor/1000;row[bus]=p;pp.create_load(net,bus,p_mw=p,q_mvar=p*.3287)
    pp.runpp(net,numba=True);xx.append(row);yy.append(net.res_bus.vm_pu.to_numpy().copy())
xx,yy=np.array(xx),np.array(yy);half=len(xx)//2
results=[]
for mode in ['original_full_data_scaler','train_only_scaler','training_bus_mean']:
    if mode=='training_bus_mean':p=np.broadcast_to(yy[:half].mean(0),yy[half:].shape)
    else:
        s=StandardScaler().fit(xx if mode=='original_full_data_scaler' else xx[:half])
        m=Ridge(alpha=1).fit(s.transform(xx[:half]),yy[:half]);p=m.predict(s.transform(xx[half:]))
    variable=np.var(yy[half:],axis=0)>1e-10
    results.append(dict(model=mode,test_samples=len(p),R2=r2_score(yy[half:].ravel(),p.ravel()),
        temporal_R2=r2_score(yy[half:,variable],p[:,variable]),RMSE=float(np.sqrt(np.mean((yy[half:]-p)**2)))))
pd.DataFrame(results).to_csv(OUT/'case33_scaler_recheck.csv',index=False)
print('33-bus',pd.DataFrame(results).to_string(index=False),flush=True)

# Data-distribution context and training-only MLP preprocessing verification.
summary={}
for split,mask in [('train',clean.index.year<=2019),('validation',(clean.index.year==2020)&(clean.index.month<=3)),
                   ('test',(clean.index.year==2020)&(clean.index.month>=4))]:
    total=clean.loc[mask].sum(axis=1)
    summary[split]=dict(rows=len(total),mean_EV_kW=float(total.mean()),max_EV_kW=float(total.max()),zero_EV_fraction=float((total==0).mean()))
rows=cache['train_intact']+cache['train_outages'];features=features_for_rows(rows)
model=mlp.models[0]
summary['mlp_preprocessing']=dict(input_scaler_mean_max_difference=float(abs(model.x_scaler.mean_-features[:,model.input_mask].mean(0)).max()),
    ignored_heldout_indicator_codes=[c for c in cache['signature']['test_codes'] if not model.input_mask[28+c]],
    optimizer_iterations=[m.model.n_iter_ for m in mlp.models])
summary['global_EV_max_timestamp']=str(clean.sum(axis=1).idxmax())
(OUT/'data_distribution.json').write_text(json.dumps(summary,indent=2))
