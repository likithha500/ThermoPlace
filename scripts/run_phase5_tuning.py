"""Phase 5 Stage C: Controlled Hyperparameter Optimization runner for ThermoPlace.

Supports staged tuning (C1: learning rate, C2: discount factor, C3: epsilon decay,
C4: candidate confirmation) with fresh Q-table initialization, checkpointing,
resume support, and greedy multi-seed validation (epsilon=0, Q-updates=0).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.bitbrains_loader import BitbrainsLoader
from src.datacenter import DataCenter
from src.diagnostics import export_rejection_diagnostics_csv
from src.qlearning.agent import QLearningPlacementAgent
from src.qlearning.strategy import QLearningSimulatorStrategy
from src.qlearning.trainer import QLearningTrainer, TrainingConfig
from src.simulator import Simulator
from src.thermal import ThermalConfig, ThermalModel
from src.workload import TraceWorkloadGenerator


DATASET_DIR = "dataset/bitbrains/fastStorage/2013-8"
TUNING_RESULTS_DIR = Path("results/phase5/hyperparameter_tuning")
TUNING_MODELS_DIR = Path("models/qlearning/phase5/tuning")
PILOT_EP25_CKPT = Path("models/qlearning/phase5/pilot/checkpoint_ep25.json")

DEFAULT_C1_CONFIGS = [
    {"exp_id": "LR01", "alpha": 0.01, "gamma": 0.95, "epsilon_decay": 0.995, "episodes": 25},
    {"exp_id": "LR05", "alpha": 0.05, "gamma": 0.95, "epsilon_decay": 0.995, "episodes": 25},
    {"exp_id": "LR10", "alpha": 0.10, "gamma": 0.95, "epsilon_decay": 0.995, "episodes": 25},
    {"exp_id": "LR20", "alpha": 0.20, "gamma": 0.95, "epsilon_decay": 0.995, "episodes": 25},
]

LR01_EP25_CKPT = Path("models/qlearning/phase5/tuning/learning_rate/LR01/checkpoint_ep25.json")

DEFAULT_C2_CONFIGS = [
    {"exp_id": "G00", "alpha": 0.01, "gamma": 0.00, "epsilon_decay": 0.995, "episodes": 25},
    {"exp_id": "G50", "alpha": 0.01, "gamma": 0.50, "epsilon_decay": 0.995, "episodes": 25},
    {"exp_id": "G90", "alpha": 0.01, "gamma": 0.90, "epsilon_decay": 0.995, "episodes": 25},
    {"exp_id": "G95", "alpha": 0.01, "gamma": 0.95, "epsilon_decay": 0.995, "episodes": 25},
    {"exp_id": "G99", "alpha": 0.01, "gamma": 0.99, "epsilon_decay": 0.995, "episodes": 25},
]


def _git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=_ROOT, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _load_status(status_path: Path) -> Dict[str, Any]:
    if status_path.exists():
        return json.loads(status_path.read_text(encoding="utf-8"))
    return {"training_completed": False, "evaluations_completed": {}}


def _save_status(status_path: Path, status: Dict[str, Any]) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")


def run_single_experiment(
    exp_id: str,
    stage_subdir: str,
    alpha: float,
    gamma: float,
    epsilon_decay: float,
    episodes: int = 25,
    train_seed: int = 42,
    eval_seeds: Optional[List[int]] = None,
    checkpoint_episodes: Optional[List[int]] = None,
    reuse_ckpt: Optional[Path] = None,
    resume: bool = True,
) -> Dict[str, Any]:
    """Runs training (or reuses compatible checkpoint) and greedy multi-seed evaluation."""
    if eval_seeds is None:
        eval_seeds = [42, 43, 44]
    if checkpoint_episodes is None:
        checkpoint_episodes = [5, 10, 25] if episodes <= 25 else [5, 10, 25, 50]

    exp_res_dir = TUNING_RESULTS_DIR / stage_subdir / exp_id
    exp_mod_dir = TUNING_MODELS_DIR / stage_subdir / exp_id
    exp_res_dir.mkdir(parents=True, exist_ok=True)
    exp_mod_dir.mkdir(parents=True, exist_ok=True)
    status_path = exp_res_dir / "experiment_status.json"
    status = _load_status(status_path) if resume else {"training_completed": False, "evaluations_completed": {}}

    final_ckpt = exp_mod_dir / f"checkpoint_ep{episodes}.json"
    train_time_s = status.get("training_time_s", 0.0)

    # 1. Training or compatible checkpoint reuse
    if status.get("training_completed") and final_ckpt.exists():
        print(f"[{exp_id}] Resuming: training already completed ({final_ckpt}).")
    elif reuse_ckpt is not None and reuse_ckpt.exists():
        print(f"[{exp_id}] Reusing compatible checkpoint: {reuse_ckpt}")
        shutil.copy2(reuse_ckpt, final_ckpt)
        status["training_completed"] = True
        status["reused_from"] = str(reuse_ckpt)
        status["training_time_s"] = 0.0
        _save_status(status_path, status)
    else:
        print(f"[{exp_id}] Starting {episodes}-episode training (alpha={alpha}, gamma={gamma}, decay={epsilon_decay}, seed={train_seed})...")
        cfg = TrainingConfig(
            episodes=episodes,
            learning_rate=alpha,
            discount_factor=gamma,
            initial_epsilon=1.0,
            min_epsilon=0.05,
            epsilon_decay=epsilon_decay,
            seed=train_seed,
            dataset_dir=DATASET_DIR,
            max_vms=1250,
            steps=1000,
            racks=50,
            hosts_per_rack=4,
            cpu_per_host=16,
            ram_per_host=64,
            features="cpu_ram_disk",
            hotspot_threshold=75.0,
            output_dir=str(exp_res_dir),
            plots_dir=str(exp_res_dir / "plots"),
            model_path=str(final_ckpt),
            overwrite=True,
            save_plots=False,
            save_model=True,
        )
        trainer = QLearningTrainer(config=cfg)
        t0 = time.perf_counter()
        for ep in range(1, episodes + 1):
            rec = trainer.run_episode(ep)
            trainer.history.append(rec)
            if ep in checkpoint_episodes:
                ckpt_p = exp_mod_dir / f"checkpoint_ep{ep}.json"
                trainer.agent.save(ckpt_p)
            if ep % 5 == 0 or ep == 1:
                print(
                    f"  [{exp_id} Ep {ep:>2}/{episodes}] Reward: {rec.cumulative_reward:8.2f} | "
                    f"Placed: {rec.successful_placements:3d} | Eps: {rec.epsilon:.4f} | Q: {rec.q_table_entries}"
                )
        train_time_s = round(time.perf_counter() - t0, 2)
        trainer.save_history_csv()
        status["training_completed"] = True
        status["training_time_s"] = train_time_s
        status["final_epsilon"] = trainer.agent.epsilon
        status["q_table_entries"] = len(trainer.agent.q_table)
        _save_status(status_path, status)

    # 2. Greedy evaluation across seeds
    report = BitbrainsLoader().load_with_report(DATASET_DIR, max_traces=1250, recursive=True)
    seed_results: List[Dict[str, Any]] = []

    for eseed in eval_seeds:
        seed_key = str(eseed)
        eval_json = exp_res_dir / f"eval_seed{eseed}.json"
        if status.get("evaluations_completed", {}).get(seed_key) and eval_json.exists():
            print(f"  [{exp_id}] Resuming: eval seed {eseed} already completed.")
            seed_results.append(json.loads(eval_json.read_text(encoding="utf-8")))
            continue

        gen = TraceWorkloadGenerator(
            traces=report.valid_traces,
            arrival_rate_lambda=2.0,
            max_arrival_time=1000,
            seed=eseed,
        )
        schedule = gen.generate_schedule_by_step(total_time_steps=1000)

        agent = QLearningPlacementAgent.load_from_file(final_ckpt, feature_set="cpu_ram_disk")
        agent.epsilon = 0.0
        strategy = QLearningSimulatorStrategy(agent=agent, training=False)

        dc = DataCenter.create_standard_datacenter(
            num_racks=50,
            hosts_per_rack=4,
            cpu_per_host=16,
            ram_per_host=64,
            disk_io_per_host=100000.0,
            initial_temperature_c=25.0,
        )
        thermal_model = ThermalModel(ThermalConfig(ambient_temperature_c=25.0, hotspot_threshold_c=75.0))
        sim = Simulator(datacenter=dc, thermal_model=thermal_model)

        t_eval = time.perf_counter()
        metrics = sim.run(workload_schedule=schedule, strategy=strategy, total_steps=1000)
        eval_time_s = round(time.perf_counter() - t_eval, 2)

        summary = metrics.summary()
        summary.update({
            "exp_id": exp_id,
            "alpha": alpha,
            "gamma": gamma,
            "epsilon_decay": epsilon_decay,
            "episodes": episodes,
            "train_seed": train_seed,
            "eval_seed": eseed,
            "q_table_entries": strategy.q_table_size,
            "total_q_updates": strategy.stats.total_q_updates,
            "cumulative_reward": strategy.stats.cumulative_reward,
            "training_time_s": train_time_s,
            "eval_time_s": eval_time_s,
            "git_commit": _git_commit(),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        })
        eval_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        export_rejection_diagnostics_csv(
            metrics.rejection_diagnostics,
            exp_res_dir / f"eval_seed{eseed}_rejection_diagnostics.csv",
        )
        status.setdefault("evaluations_completed", {})[seed_key] = True
        _save_status(status_path, status)
        seed_results.append(summary)
        print(
            f"  [{exp_id} Eval seed={eseed}] Placed: {summary['total_placed_vms']} | "
            f"Acc: {summary['acceptance_rate']*100:.2f}% | "
            f"Frag: {summary['fragmentation_rejections']} | "
            f"PeakT: {summary['peak_temperature_c']:.2f}°C"
        )

    return {"exp_id": exp_id, "seed_results": seed_results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 Stage C Hyperparameter Tuning")
    parser.add_argument("--stage", choices=["c1", "c2"], default="c1", help="Tuning stage to run")
    parser.add_argument("--exp-id", type=str, default=None, help="Run a single experiment ID (e.g. LR01)")
    parser.add_argument("--no-resume", action="store_true", help="Do not resume completed steps")
    args = parser.parse_args()

    if args.stage == "c1":
        configs = DEFAULT_C1_CONFIGS
        stage_subdir = "learning_rate"
        comp_filename = "validation_seed_comparison.csv"
    else:
        configs = DEFAULT_C2_CONFIGS
        stage_subdir = "discount_factor"
        comp_filename = "c2_validation_seed_comparison.csv"

    if args.exp_id:
        configs = [c for c in configs if c["exp_id"] == args.exp_id]
        if not configs:
            raise ValueError(f"Unknown exp_id: {args.exp_id}")

    all_rows: List[Dict[str, Any]] = []
    for cfg in configs:
        reuse = None
        if cfg["exp_id"] == "LR10":
            reuse = PILOT_EP25_CKPT
        elif cfg["exp_id"] == "G95":
            reuse = LR01_EP25_CKPT
        res = run_single_experiment(
            exp_id=cfg["exp_id"],
            stage_subdir=stage_subdir,
            alpha=cfg["alpha"],
            gamma=cfg["gamma"],
            epsilon_decay=cfg["epsilon_decay"],
            episodes=cfg["episodes"],
            reuse_ckpt=reuse,
            resume=not args.no_resume,
        )
        all_rows.extend(res["seed_results"])

    # Save aggregated comparison CSV
    comp_csv = TUNING_RESULTS_DIR / "comparison" / comp_filename
    comp_csv.parent.mkdir(parents=True, exist_ok=True)
    if all_rows:
        keys = [
            "exp_id", "alpha", "gamma", "epsilon_decay", "episodes", "train_seed", "eval_seed",
            "total_placed_vms", "total_rejected_vms", "acceptance_rate",
            "peak_temperature_c", "average_thermal_imbalance_std", "cumulative_hotspot_events",
            "average_total_power_w", "fragmentation_rejections", "aggregate_exhaustion_rejections",
            "q_table_entries", "cumulative_reward", "training_time_s", "eval_time_s",
        ]
        with comp_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"[*] Saved Stage C1 comparison CSV: {comp_csv}")


if __name__ == "__main__":
    main()
