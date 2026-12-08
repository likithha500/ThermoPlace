"""Frozen-model comparison on new workload realizations, not held-out traces."""
import copy, csv, hashlib, json, os, sys, time, statistics, subprocess
from pathlib import Path
from dataclasses import asdict
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from src.bitbrains_loader import BitbrainsLoader
from src.datacenter import DataCenter
from src.diagnostics import export_rejection_diagnostics_csv
from src.placement.first_fit import FirstFitPlacement
from src.placement.random_feasible import RandomFeasiblePlacement
from src.qlearning.agent import QLearningPlacementAgent
from src.qlearning.strategy import QLearningSimulatorStrategy
from src.simulator import Simulator
from src.thermal import ThermalConfig, ThermalModel
from src.workload import TraceWorkloadGenerator
OUT = Path('results/phase7/unseen_validation')
BASE = Path('models/qlearning/phase6/final_training')
SEEDS = [46,47,48,49,50]
FS = 'cpu_ram_disk'
MODELS = {'Q42': (42,'87ea23c4dc834738b52951499aebc9d9c3f56c9cb7a27555e93cca9656fa73d5'), 'Q45': (45,'dc6b49c39085b71ae6ade99641aa7b653da8fd26752df3c825d9d38fa7dcf272')}
NAMES = ['FirstFit','RandomFeasible','Q42','Q45']
KEYS = ['acceptance_rate','total_placed_vms','total_rejected_vms','peak_temperature_c','average_thermal_imbalance_std','cumulative_hotspot_events','average_total_power_w','fragmentation_rejections','aggregate_exhaustion_rejections']
def require(ok, msg):
    if not ok: raise RuntimeError(msg)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def fingerprint(s):
    h=hashlib.sha256()
    for t,vms in sorted(s.items()):
        h.update(json.dumps([t,[asdict(v) for v in vms]],sort_keys=True).encode())
    return h.hexdigest()
def write(p, obj):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8'); tmp.replace(p)
def table(p, rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
    tmp.replace(p)
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    paths={}
    for name,(seed,digest) in MODELS.items():
        p=BASE/'best'/f'ED995_s{seed}_ep150.json'; original=BASE/f'ED995_s{seed}'/'checkpoint_ep150.json'
        require(sha(p)==sha(original)==digest, f'Model integrity failed: {name}'); paths[name]=p
    report=BitbrainsLoader().load_with_report('dataset/bitbrains/fastStorage/2013-8',max_traces=1250,recursive=True)
    require(len(report.valid_traces)==1250,'Expected 1250 traces')
    config={'seeds':SEEDS,'models':MODELS,'features':FS,'steps':1000,'racks':50,'hosts_per_rack':4,'cpu':16,'ram':64,'disk':100000,'ambient':25,'hotspot':75,'lambda':2,'scope':'new realizations of same trace pool','git':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()}
    config=json.loads(json.dumps(config)); cp=OUT/'experiment_config.json'
    if cp.exists(): require(json.loads(cp.read_text())==config,'Existing configuration differs; preserve old results before rerun')
    write(cp,config)
    rows=[]; fingerprints={}
    for seed in SEEDS:
        schedule=TraceWorkloadGenerator(traces=report.valid_traces,arrival_rate_lambda=2.0,max_arrival_time=1000,seed=seed).generate_schedule_by_step(total_time_steps=1000)
        fp=fingerprint(schedule); fingerprints[str(seed)]=fp
        for name in NAMES:
            p=OUT/f'{name}_seed{seed}.json'; diag=OUT/f'{name}_seed{seed}_rejections.csv'
            digest=sha(paths[name]) if name in paths else None
            if p.exists() and diag.exists():
                row=json.loads(p.read_text()); require(row['workload_fingerprint']==fp and row['model_hash']==digest and row['strategy']==name and row['eval_seed']==seed,'Resume mismatch'); rows.append(row); print('Skipped',name,seed,flush=True); continue
            agent=None
            if name=='FirstFit': strategy=FirstFitPlacement(feature_set=FS)
            elif name=='RandomFeasible': strategy=RandomFeasiblePlacement(seed=seed,feature_set=FS)
            else:
                agent=QLearningPlacementAgent.load_from_file(paths[name],feature_set=FS); agent.epsilon=0.0
                before=dict(agent.q_table); strategy=QLearningSimulatorStrategy(agent=agent,training=False)
            dc=DataCenter.create_standard_datacenter(num_racks=50,hosts_per_rack=4,cpu_per_host=16,ram_per_host=64,disk_io_per_host=100000.0,initial_temperature_c=25.0)
            sim=Simulator(datacenter=dc,thermal_model=ThermalModel(ThermalConfig(ambient_temperature_c=25.0,hotspot_threshold_c=75.0)))
            workload=copy.deepcopy(schedule); require(fingerprint(workload)==fp,'Workload mismatch')
            start=time.perf_counter(); metrics=sim.run(workload_schedule=workload,strategy=strategy,total_steps=1000)
            row=metrics.summary(); row.update(strategy=name,eval_seed=seed,workload_fingerprint=fp,model_hash=digest,eval_time_s=time.perf_counter()-start)
            require(row['total_placed_vms']+row['total_rejected_vms']==1250,'VM count mismatch')
            if agent is not None:
                require(strategy.stats.total_q_updates==0 and dict(agent.q_table)==before and agent.epsilon==0 and sha(paths[name])==digest,'Frozen model changed')
                row.update(total_q_updates=0,q_table_entries=len(before),cumulative_reward=strategy.stats.cumulative_reward)
            export_rejection_diagnostics_csv(metrics.rejection_diagnostics,diag)
            write(p,row); rows.append(row); print(name,seed,f"Acceptance={row['acceptance_rate']*100:.2f}% Peak={row['peak_temperature_c']:.2f} C",flush=True)
    table(OUT/'per_run_results.csv',rows); write(OUT/'workload_fingerprints.json',fingerprints)
    write(OUT/'model_integrity.json',{n:{'expected':MODELS[n][1],'after':sha(p),'match':sha(p)==MODELS[n][1]} for n,p in paths.items()})
    summary=[]; paired=[]
    for name in NAMES:
        group=[r for r in rows if r['strategy']==name]; s={'strategy':name,'n':len(group)}
        for k in KEYS:
            vals=[r[k] for r in group if k in r]
            if len(vals)==len(group): s.update({k+'_mean':statistics.mean(vals),k+'_std':statistics.stdev(vals),k+'_min':min(vals),k+'_max':max(vals)})
        summary.append(s)
    for seed in SEEDS:
        by={r['strategy']:r for r in rows if r['eval_seed']==seed}
        for q in ['Q42','Q45']:
            for b in NAMES[:2]:
                a,c=by[q],by[b]; r={'eval_seed':seed,'model':q,'baseline':b,'acceptance_improvement_pp':100*(a['acceptance_rate']-c['acceptance_rate'])}
                for k in KEYS[2:]:
                    if k in a and k in c: r[k+'_reduction']=c[k]-a[k]
                paired.append(r)
    table(OUT/'strategy_summary.csv',summary); table(OUT/'paired_comparison.csv',paired)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for k in KEYS:
        if not all(k+'_mean' in s for s in summary): continue
        factor=100 if k=='acceptance_rate' else 1
        fig,ax=plt.subplots(figsize=(8,5)); ax.bar(NAMES,[s[k+'_mean']*factor for s in summary],yerr=[s[k+'_std']*factor for s in summary],capsize=4); ax.set_ylabel('Acceptance (%)' if factor==100 else k.replace('_',' ')); fig.tight_layout(); fig.savefig(OUT/f'{k}_comparison.png',dpi=300); plt.close(fig)
    print('[OK] Phase 7 complete:',len(rows),'evaluations',flush=True)
if __name__=='__main__': main()
