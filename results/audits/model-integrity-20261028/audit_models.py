"""Independent, read-only audit of existing models; writes only to this folder.

Run from the project root with venv/Scripts/python.exe -B <this file>.
No model fitting or hyperparameter selection occurs here.
"""
import ast
import hashlib
import json
import pickle
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import pandas as pd
import pandapower as pp
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv
from sklearn.metrics import r2_score
from physics_voltage_estimator import PhysicsHybridEstimator
from hybrid_voltage_estimator import HybridVoltageEstimator
from voltage_mlp import MLPVoltageEstimator, features_for_rows

torch.set_num_threads(2)
OLD = ROOT / 'results/runs/state-estimation-optimization-20261028'
NEW = ROOT / 'results/runs/outage-physics-20261028'
cache = joblib.load(OLD / 'scenario_cache.joblib')
physics = PhysicsHybridEstimator()
hybrid = HybridVoltageEstimator()
mlp = MLPVoltageEstimator()
b, h = physics.bundle, hybrid.bundle
with open(ROOT / 'grid_dataset/net_case14.pkl', 'rb') as f:
    template = pickle.load(f)
template.gen['vm_pu'] = 1.0
template.ext_grid['vm_pu'] = 1.0
pq = ~b['physics'].topology(None)['fixed']
train_y = np.stack([r[1] for r in cache['train_intact']]).astype(float)
train_mean = train_y.mean(0)
train_x = np.stack([r[0] for r in cache['train_intact']])
train_hashes = set(map(bytes, train_x))
records, per_bus, checks, duplicates = [], [], [], []
protected = list(ROOT.glob('*.py')) + list((ROOT/'grid_dataset').glob('*'))
protected += list((OLD/'models').glob('*')) + list((NEW/'models').glob('*'))
protected += [OLD/'scenario_cache.joblib']
before = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
          for p in protected if p.is_file()}
(OUT/'source_hashes_before.json').write_text(json.dumps(before, indent=2))


def measure(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    err = pred-y
    tv, pv = (y < .95) | (y > 1.05), (pred < .95) | (pred > 1.05)
    tp, fp, fn = int((tv & pv).sum()), int((~tv & pv).sum()), int((tv & ~pv).sum())
    near = np.minimum(abs(y-.95), abs(y-1.05)) <= .01
    return dict(samples=len(y), R2=r2_score(y.ravel(), pred.ravel()),
                temporal_R2=r2_score(y[:,pq], pred[:,pq]),
                PQ_pooled_R2=r2_score(y[:,pq].ravel(), pred[:,pq].ravel()),
                RMSE=float(np.sqrt(np.mean(err**2))), MAE=float(np.abs(err).mean()),
                PQ_RMSE=float(np.sqrt(np.mean(err[:,pq]**2))),
                max_error=float(np.abs(err).max()), p99_error=float(np.quantile(abs(err[:,pq]),.99)),
                near_limit_RMSE=float(np.sqrt(np.mean(err[near]**2))) if near.any() else np.nan,
                true_violations=int(tv.sum()), TP=tp, FP=fp, FN=fn,
                recall=tp/(tp+fn) if tp+fn else np.nan,
                precision=tp/(tp+fp) if tp+fp else np.nan)


def score(split, code, name, y, pred):
    records.append(dict(split=split, outage_code=-1 if code is None else code, model=name, **measure(y,pred)))
    if split in ('test','signed_ac'):
        for j in np.flatnonzero(pq):
            per_bus.append(dict(split=split, outage_code=-1 if code is None else code, model=name, bus=j+1,
                R2=r2_score(y[:,j],pred[:,j]), RMSE=float(np.sqrt(np.mean((y[:,j]-pred[:,j])**2)))))


def graph_predict(models, nodes, edges, edge_attr, mask=None):
    graphs = [Data(x=torch.tensor(x,dtype=torch.float32), edge_index=edges,
                   edge_attr=edge_attr, pq_mask=torch.tensor(mask,dtype=torch.float32) if mask is not None else None)
              for x in nodes]
    outputs=[]
    with torch.no_grad():
        for model in models:
            vals=[]
            for batch in DataLoader(graphs,batch_size=256,shuffle=False):
                args=(batch.x,batch.edge_index,batch.edge_attr)
                z=model(*args, batch.pq_mask) if mask is not None else model(*args)
                if z.ndim == 2 and z.shape[-1] == 2:
                    z=z[:,0]
                vals.append(z.reshape(-1,14).numpy())
            outputs.append(np.concatenate(vals))
    return np.mean(outputs,axis=0)


# Load historical architectures by AST extraction, avoiding training-script side effects.
tree=ast.parse((ROOT/'step6_train_pignn.py').read_text(encoding='utf-8'))
klass=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PowerGridGNN')
exec(compile(ast.Module(body=[klass],type_ignores=[]),'historical_architecture','exec'),globals())
legacy={}
for name,fn in [('Historical GNN','standard_gnn.pt'),('Historical PI-GNN','physics-informed_gnn.pt')]:
    model=PowerGridGNN()
    model.load_state_dict(torch.load(ROOT/'results/runs/topology-refinement-20261028/models'/fn,weights_only=True))
    legacy[name]=model.eval()


def predict_all(x,code,include_legacy=False):
    x=np.asarray(x,dtype=np.float32)
    ridge=h['ridge_model'].predict(h['input_scaler'].transform(x)).astype(np.float32)
    f=features_for_rows([(z,None,code) for z in x])
    preds={'Ridge':ridge,'Corrected MLP':np.mean([m.predict(f) for m in mlp.models],axis=0)}
    keep=np.ones(40,dtype=bool)
    if code is not None:
        keep[[code,code+20]]=False
    ei=torch.tensor(np.stack([h['edge_from'][keep],h['edge_to'][keep]]),dtype=torch.long)
    ea=torch.tensor(((h['raw_edge_attr']-h['edge_mean'])/h['edge_scale'])[keep],dtype=torch.float32)
    if code is None and h['gate_intact']:
        preds['Previous hybrid']=ridge
    else:
        nodes=np.concatenate([x[:,:14,None],x[:,14:,None],ridge[:,:,None],
                              np.broadcast_to(np.eye(14),(len(x),14,14))],axis=-1).astype(np.float32)
        nodes[:,:,:3]=(nodes[:,:,:3]-h['node_mean'][:3])/h['node_scale'][:3]
        preds['Previous hybrid']=ridge+h['correction_shrink']*h['residual_scale']*graph_predict(hybrid.models,nodes,ei,ea)
    base,nodes=b['physics'].features(x,code)
    top=b['physics'].topology(code)
    pei=torch.tensor(top['edge_index'],dtype=torch.long)
    pea=torch.tensor((top['edge_attr']-b['edge_mean'])/b['edge_scale'],dtype=torch.float32)
    correction=graph_predict(physics.models,(nodes-b['node_mean'])/b['node_scale'],pei,pea,~top['fixed'])
    preds['Linear AC']=base
    preds['Physics GNN']=base+b['shrink']*b['correction_scale']*correction
    preds['Training bus mean']=np.broadcast_to(train_mean,(len(x),14))
    if include_legacy:
        nodes=np.stack([x[:,:14],x[:,14:]],axis=-1)
        for name,model in legacy.items():
            preds[name]=graph_predict([model],nodes,ei,ea)
    return preds


groups=[]
for split in ('train','val','test'):
    groups.append((split,None,cache[f'{split}_intact']))
    outages=cache[f'{split}_outages']
    if isinstance(outages,dict):
        groups.extend((split,c,rs) for c,rs in outages.items())
    else:
        groups.extend((split,c,[r for r in outages if r[2]==c]) for c in sorted({r[2] for r in outages}))

test_predictions={}
for split,code,rows in groups:
    x=np.stack([r[0] for r in rows]);y=np.stack([r[1] for r in rows])
    pred=predict_all(x,code,include_legacy=split=='test')
    seen=np.array([bytes(v) in train_hashes for v in x])
    duplicates.append(dict(split=split,code=-1 if code is None else code,n=len(x),
                           unique_loads=len(set(map(bytes,x))),loads_seen_in_intact_training=int(seen.sum())))
    for name,p in pred.items():
        score(split,code,name,y,p)
        if split=='test' and (~seen).sum()>1:
            score('test_without_repeated_train_loads',code,name,y[~seen],p[~seen])
    if split=='test':
        test_predictions[code]=(x,y,pred)
        stored=np.load(NEW/'evidence'/f'predictions_{code}.npz')
        oldfile='intact_predictions.npz' if code is None else f'outage_{code}_predictions.npz'
        oldstored=np.load(OLD/'evidence'/oldfile)
        mlpstored=np.load(OLD/'evidence'/f'mlp_{code}_predictions.npz')
        pairs=[('Physics GNN',stored['physics_gnn']),('Linear AC',stored['linear_ac']),
               ('Previous hybrid',stored['old_hybrid']),('Ridge',oldstored['ridge']),('Corrected MLP',mlpstored['prediction'])]
        for name,saved in pairs:
            checks.append(dict(check='recomputed_vs_saved',code=str(code),model=name,max_abs_diff=float(abs(pred[name]-saved).max())))
        for i in [0,len(x)//2,len(x)-1]:
            for name,est in [('Physics GNN',physics),('Previous hybrid',hybrid),('Corrected MLP',mlp)]:
                live=est.predict(x[i,:14],x[i,14:],code)
                checks.append(dict(check='single_vs_batch',code=str(code),model=name,max_abs_diff=float(abs(live-pred[name][i]).max())))
        if code is None:
            shuffled=pred['Physics GNN'][np.random.default_rng(28610).permutation(len(y))]
            score('test_shuffled_predictions',code,'Physics GNN (negative control)',y,shuffled)
    print(f'Evaluated {split} topology={code}, n={len(x)}',flush=True)

pd.DataFrame(records).to_csv(OUT/'independent_metrics.csv',index=False)
pd.DataFrame(per_bus).to_csv(OUT/'per_bus_metrics.csv',index=False)
pd.DataFrame(checks).to_csv(OUT/'prediction_consistency.csv',index=False)
pd.DataFrame(duplicates).to_csv(OUT/'duplicate_loads.csv',index=False)

# Verify all test labels against independent flat-start AC solves. Test both
# signed-Q inputs and the original intact-only clipping convention.
label_checks=[]
for code,(x,y,pred) in test_predictions.items():
    net=deepcopy(template)
    if code is not None:
        if code<15: net.line.at[code,'in_service']=False
        else: net.trafo.at[code-15,'in_service']=False
    buses=net.load.bus.to_numpy(dtype=int)
    signed,clipped=[],[]
    for i,z in enumerate(x):
        net.load['p_mw']=z[buses].astype(float)
        net.load['q_mvar']=z[14+buses].astype(float)
        for mode in ('signed','clipped') if code is None else ('signed',):
            if mode=='clipped':
                net.load['q_mvar']=np.maximum(z[14+buses],0).astype(float)
            try:
                pp.runpp(net,numba=True,init='flat',calculate_voltage_angles=True)
                vm=net.res_bus.vm_pu.to_numpy().copy()
            except pp.LoadflowNotConverged:
                vm=np.full(14,np.nan)
            (signed if mode=='signed' else clipped).append(vm)
        if (i+1)%100==0: print(f'AC verification topology={code}: {i+1}/{len(x)}',flush=True)
    signed=np.asarray(signed);valid=np.isfinite(signed).all(1)
    label_checks.append(dict(code=str(code),convention='signed',valid=int(valid.sum()),attempted=len(x),
                             max_label_difference=float(np.max(abs(signed[valid]-y[valid]))),
                             label_RMSE=float(np.sqrt(np.mean((signed[valid]-y[valid])**2)))))
    for name,p in pred.items(): score('signed_ac',code,name,signed[valid],p[valid])
    if code is None:
        clipped=np.asarray(clipped)
        label_checks.append(dict(code=str(code),convention='clipped',valid=int(np.isfinite(clipped).all(1).sum()),attempted=len(x),
                                 max_label_difference=float(np.nanmax(abs(clipped-y))),label_RMSE=float(np.sqrt(np.nanmean((clipped-y)**2)))))
    np.savez_compressed(OUT/f'ac_recheck_{code}.npz',loads=x,original_target=y,signed_target=signed,
                        clipped_target=np.asarray(clipped),**{k.replace(' ','_'):v for k,v in pred.items()})
pd.DataFrame(label_checks).to_csv(OUT/'label_verification.csv',index=False)
pd.DataFrame(records).to_csv(OUT/'independent_metrics.csv',index=False)
pd.DataFrame(per_bus).to_csv(OUT/'per_bus_metrics.csv',index=False)

# Check data chronology and scalers directly from fitted artifacts.
res=pd.read_parquet(ROOT/'grid_dataset/grid_results_50pct.parquet')
tr=res[pd.to_datetime(res.index).year<=2019]
stats=dict(fixed_voltage_buses_1based=(np.flatnonzero(~pq)+1).tolist(),
           training_constant_input_columns=np.flatnonzero(np.std(train_x.astype(float),axis=0)<1e-8).tolist(),
           ridge_scaler_mean_max_difference=float(abs(h['input_scaler'].mean_-train_x.mean(0,dtype=float)).max()),
           reference_vm_max_difference=float(abs(b['physics'].reference_vm-tr[[f'vm_pu_bus{i}' for i in range(1,15)]].mean().values).max()),
           date_ranges={},input_hashes_match=all(hashlib.sha256((ROOT/'grid_dataset'/k).read_bytes()).hexdigest()==v for k,v in cache['signature']['input_hashes'].items()))
dates=pd.to_datetime(res.index)
for split,mask in [('train',dates.year<=2019),('val',(dates.year==2020)&(dates.month<=3)),('test',(dates.year==2020)&(dates.month>=4))]:
    stats['date_ranges'][split]=dict(start=str(dates[mask].min()),end=str(dates[mask].max()),n=int(mask.sum()))
stats['unchanged_protected_files']=all(hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==v for k,v in before.items())
(OUT/'integrity_checks.json').write_text(json.dumps(stats,indent=2))
print('Label verification:',pd.DataFrame(label_checks).to_string(index=False),flush=True)
df=pd.DataFrame(records)
print('Test means:',df.query("split=='test' and outage_code>=0").groupby('model')[['R2','temporal_R2','RMSE','PQ_RMSE']].mean().to_string(),flush=True)
print('Integrity:',stats,flush=True)
