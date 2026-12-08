"""Frozen-policy stress and topology transfer experiments; run from scripts/."""
import argparse
import copy
import json
import statistics
import time
import subprocess
from pathlib import Path
from run_phase7_unseen_validation import (
    BASE, MODELS, NAMES, KEYS, FS, require, sha, fingerprint, write, table,
    BitbrainsLoader, TraceWorkloadGenerator, DataCenter, Simulator,
    ThermalModel, ThermalConfig, FirstFitPlacement, RandomFeasiblePlacement,
    QLearningPlacementAgent, QLearningSimulatorStrategy, export_rejection_diagnostics_csv,
)
OUT = Path('results/phase8/stress_testing')
SCENARIOS = {'reference': (25,200,1000), 'ambient30': (30,200,1000),
             'ambient35': (35,200,1000), 'ambient40': (40,200,1000),
             'hosts100': (25,100,1000), 'hosts300': (25,300,1000),
             'hosts400': (25,400,1000), 'arrival750': (25,200,750),
             'arrival500': (25,200,500)}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true',help='One seed, all scenarios, separate output')
    args=parser.parse_args()
    out=OUT/'smoke' if args.smoke else OUT
    out.mkdir(parents=True,exist_ok=True)
    seeds=[46] if args.smoke else list(range(46,51))
    paths={n:BASE/'best'/f'ED995_s{s}_ep150.json' for n,(s,d) in MODELS.items()}
    for n,p in paths.items(): require(sha(p)==MODELS[n][1],f'Model hash mismatch: {n}')
    report=BitbrainsLoader().load_with_report('dataset/bitbrains/fastStorage/2013-8',max_traces=1250,recursive=True)
    require(len(report.valid_traces)==1250,'Expected 1250 traces')
    config=json.loads(json.dumps(dict(scenarios=SCENARIOS,seeds=seeds,models=MODELS,features=FS,steps=1000,cpu=16,ram=64,disk=100000,hotspot=75,arrival_lambda=2,git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),runner_hash=sha(Path(__file__)),scope='same trace pool; frozen policy topology transfer')))
    cp=out/'experiment_config.json'
    if cp.exists(): require(json.loads(cp.read_text())==config,'Configuration changed; preserve existing output before rerun')
    write(cp,config)
    rows=[]; fps={}
    for scenario,(ambient,hosts,window) in SCENARIOS.items():
        for seed in seeds:
            schedule=TraceWorkloadGenerator(traces=report.valid_traces,arrival_rate_lambda=2.0,max_arrival_time=window,seed=seed).generate_schedule_by_step(total_time_steps=window)
            schedule.update({t:[] for t in range(window,1000)})
            require(sum(map(len,schedule.values()))==1250,'Workload count mismatch')
            fp=fingerprint(schedule); fps[f'{scenario}_{seed}']=fp
            for name in NAMES:
                stem=f'{scenario}_{name}_seed{seed}'
                p=out/f'{stem}.json'; diag=out/f'{stem}_rejections.csv'
                digest=sha(paths[name]) if name in paths else None
                meta=dict(scenario=scenario,ambient_c=ambient,hosts=hosts,arrival_window=window,strategy=name,eval_seed=seed,workload_fingerprint=fp,model_hash=digest)
                if p.exists() and diag.exists():
                    row=json.loads(p.read_text()); require(all(row.get(k)==v for k,v in meta.items()),'Resume mismatch: '+stem)
                    if name in paths: require(row.get('total_q_updates')==0 and row.get('frozen_verified') is True,'Invalid frozen metadata')
                    rows.append(row); print('Skipped',stem,flush=True); continue
                agent=None
                if name=='FirstFit': strategy=FirstFitPlacement(feature_set=FS)
                elif name=='RandomFeasible': strategy=RandomFeasiblePlacement(seed=seed,feature_set=FS)
                else:
                    agent=QLearningPlacementAgent.load_from_file(paths[name],feature_set=FS); agent.epsilon=0.0
                    before=copy.deepcopy(dict(agent.q_table)); strategy=QLearningSimulatorStrategy(agent=agent,training=False)
                dc=DataCenter.create_standard_datacenter(num_racks=hosts//4,hosts_per_rack=4,cpu_per_host=16,ram_per_host=64,disk_io_per_host=100000.0,initial_temperature_c=float(ambient))
                sim=Simulator(datacenter=dc,thermal_model=ThermalModel(ThermalConfig(ambient_temperature_c=float(ambient),hotspot_threshold_c=75.0)))
                workload=copy.deepcopy(schedule); require(fingerprint(workload)==fp,'Workload mismatch')
                start=time.perf_counter(); metrics=sim.run(workload_schedule=workload,strategy=strategy,total_steps=1000)
                row=metrics.summary(); row.update(meta,eval_time_s=time.perf_counter()-start)
                require(row['total_placed_vms']+row['total_rejected_vms']==1250,'VM count mismatch')
                if agent is not None:
                    require(strategy.stats.total_q_updates==0 and dict(agent.q_table)==before and agent.epsilon==0 and sha(paths[name])==digest,'Frozen model changed')
                    row.update(total_q_updates=0,frozen_verified=True,q_table_entries=len(before),cumulative_reward=strategy.stats.cumulative_reward)
                export_rejection_diagnostics_csv(metrics.rejection_diagnostics,diag)
                write(p,row); rows.append(row)
                print(stem,f"Acceptance={row['acceptance_rate']*100:.2f}% Peak={row['peak_temperature_c']:.2f} C Hotspots={row['cumulative_hotspot_events']}",flush=True)
    require(len(rows)==len(SCENARIOS)*len(seeds)*len(NAMES),'Incomplete experiment')
    table(out/'per_run_results.csv',rows); write(out/'workload_fingerprints.json',fps)
    integrity={n:dict(expected=MODELS[n][1],after=sha(p),match=sha(p)==MODELS[n][1]) for n,p in paths.items()}
    require(all(x['match'] for x in integrity.values()),'Final integrity failed'); write(out/'model_integrity.json',integrity)
    summary=[]; paired=[]
    for scenario in SCENARIOS:
        for name in NAMES:
            group=[r for r in rows if r['scenario']==scenario and r['strategy']==name]
            s=dict(scenario=scenario,strategy=name,n=len(group),ambient_c=group[0]['ambient_c'],hosts=group[0]['hosts'],arrival_window=group[0]['arrival_window'])
            for k in list(KEYS)+['eval_time_s']:
                vals=[r[k] for r in group]; s.update({k+'_mean':statistics.mean(vals),k+'_std':statistics.stdev(vals) if len(vals)>1 else None,k+'_min':min(vals),k+'_max':max(vals)})
            summary.append(s)
        for seed in seeds:
            by={r['strategy']:r for r in rows if r['scenario']==scenario and r['eval_seed']==seed}
            for q in ['Q42','Q45']:
                for b in NAMES[:2]:
                    a,c=by[q],by[b]; r=dict(scenario=scenario,eval_seed=seed,model=q,baseline=b,acceptance_improvement_pp=100*(a['acceptance_rate']-c['acceptance_rate']))
                    r.update({k+'_reduction':c[k]-a[k] for k in KEYS[2:]}); paired.append(r)
    table(out/'strategy_summary.csv',summary); table(out/'paired_comparison.csv',paired)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for k in ['acceptance_rate','peak_temperature_c','cumulative_hotspot_events','average_thermal_imbalance_std','eval_time_s']:
        fig,ax=plt.subplots(figsize=(12,5)); factor=100 if k=='acceptance_rate' else 1
        for name in NAMES:
            group=[s for s in summary if s['strategy']==name]; ax.plot([s['scenario'] for s in group],[s[k+'_mean']*factor for s in group],marker='o',label=name)
        ax.set_ylabel('Acceptance (%)' if factor==100 else k.replace('_',' ')); ax.tick_params(axis='x',rotation=35); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{k}_comparison.png',dpi=200); plt.close(fig)
    print('[OK] Phase 8 complete:',len(rows),'evaluations',flush=True)

if __name__=='__main__': main()
