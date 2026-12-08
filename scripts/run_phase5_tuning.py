"""Phase 5 Stage C: Controlled Hyperparameter Optimization runner for ThermoPlace.

Supports staged tuning:
- c1: Learning rate screening
- c2: Discount factor screening
- c3: Epsilon decay screening
- c4: Extended candidate confirmation (100 episodes, seeds 42 & 45)
- c3-c4: Sequential execution of C3 followed by automatic C4 candidate selection & run
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
LR01_EP25_CKPT = Path("models/qlearning/phase5/tuning/learning_rate/LR01/checkpoint_ep25.json")
G90_EP25_CKPT = Path("models/qlearning/phase5/tuning/discount_factor/G90/checkpoint_ep25.json")

DEFAULT_C1_CONFIGS = [
    {"exp_id": "LR01", "alpha": 0.01, "gamma": 0.95, "epsilon_decay": 0.995, "episodes": 25},
    {"exp_id": "LR05", "alpha": 0.05, "gamma": 0.95, "epsilon_decay": 0.995, "episodes": 25},
    {"exp_id": "LR10", "alpha": 0.10, "gamma": 0.95, "epsilon_decay": 0.995, "episodes": 25},
    {"exp_id": "LR20", "alpha": 0.20, "gamma": 0.95, "epsilon_decay": 0.995, "episodes": 25},
]

DEFAULT_C2_CONFIGS = [
    {"exp_id": "G00", "alpha": 0.01, "gamma": 0.00, "epsilon_decay": 0.995, "episodes": 25},
    {"exp_id": "G50", "alpha": 0.01, "gamma": 0.50, "epsilon_decay": 0.995, "episodes": 25},
    {"exp_id": "G90", "alpha": 0.01, "gamma": 0.90, "epsilon_decay": 0.995, "episodes": 25},
    {"exp_id": "G95", "alpha": 0.01, "gamma": 0.95, "epsilon_decay": 0.995, "episodes": 25},
    {"exp_id": "G99", "alpha": 0.01, "gamma": 0.99, "epsilon_decay": 0.995, "episodes": 25},
]

DEFAULT_C3_CONFIGS = [
    {"exp_id": "ED90", "alpha": 0.01, "gamma": 0.90, "epsilon_decay": 0.900, "episodes": 25},
    {"exp_id": "ED95", "alpha": 0.01, "gamma": 0.90, "epsilon_decay": 0.950, "episodes": 25},
    {"exp_id": "ED98", "alpha": 0.01, "gamma": 0.90, "epsilon_decay": 0.980, "episodes": 25},
    {"exp_id": "ED995", "alpha": 0.01, "gamma": 0.90, "epsilon_decay": 0.995, "episodes": 25},
    {"exp_id": "ED999", "alpha": 0.01, "gamma": 0.90, "epsilon_decay": 0.999, "episodes": 25},
]

C4_CHECKPOINT_EPISODES = [5, 10, 25, 50, 75, 100]
C4_EVAL_CHECKPOINTS = [25, 50, 75, 100]
C4_TRAIN_SEEDS = [42, 45]


def _git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=_ROOT, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _load_status(status_path: Path) -> Dict[str, Any]:
    if status_path.exists():
        return json.loads(status_path.read_text(encoding="utf-8"))
    return {"config": {}, "training_completed": False, "evaluations_completed": {}}


def _save_status(status_path: Path, status: Dict[str, Any]) -> None:
    _atomic_write_text(status_path, json.dumps(status, indent=2))


def validate_checkpoint_compatibility(
    ckpt_path: Path,
    expected_alpha: float,
    expected_gamma: float,
    expected_decay: float,
    expected_feature_set: str = "cpu_ram_disk",
) -> Tuple[bool, str]:
    """Validates that a checkpoint exists and matches the target hyperparameters."""
    if not ckpt_path.exists():
        return False, f"Checkpoint not found: {ckpt_path}"
    try:
        raw = json.loads(ckpt_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"Corrupted JSON in {ckpt_path}: {exc}"

    if str(raw.get("version", "1.0")) == "1.0":
        return False, f"Incompatible v1.0 checkpoint: {ckpt_path}"
    if raw.get("feature_set") != expected_feature_set:
        return False, f"Feature set mismatch: {raw.get('feature_set')} != {expected_feature_set}"

    hp = raw.get("hyperparameters", {})
    if hp:
        if abs(float(hp.get("learning_rate", -1)) - expected_alpha) > 1e-9:
            return False, f"Alpha mismatch: {hp.get('learning_rate')} != {expected_alpha}"
        if abs(float(hp.get("discount_factor", -1)) - expected_gamma) > 1e-9:
            return False, f"Gamma mismatch: {hp.get('discount_factor')} != {expected_gamma}"
        if abs(float(hp.get("epsilon_decay", -1)) - expected_decay) > 1e-9:
            return False, f"Epsilon decay mismatch: {hp.get('epsilon_decay')} != {expected_decay}"
    return True, "OK"


def merge_comparison_csv(csv_path: Path, new_rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    """Merges new_rows into csv_path without overwriting unrelated experiments."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    existing: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (
                    str(row.get("exp_id", "")),
                    str(row.get("train_seed", "")),
                    str(row.get("checkpoint_episode", "")),
                    str(row.get("eval_seed", "")),
                )
                existing[key] = row

    for row in new_rows:
        key = (
            str(row.get("exp_id", "")),
            str(row.get("train_seed", "")),
            str(row.get("checkpoint_episode", "")),
            str(row.get("eval_seed", "")),
        )
        existing[key] = row

    tmp_path = csv_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(existing.values())
    os.replace(tmp_path, csv_path)


def select_c4_candidates(c3_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Selects deduplicated C4 candidates from C3 validation seeds (43, 44)."""
    val_rows = [r for r in c3_rows if int(r["eval_seed"]) in (43, 44)]
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for r in val_rows:
        by_id.setdefault(str(r["exp_id"]), []).append(r)

    ranked = []
    for eid, rows in by_id.items():
        acc_mean = sum(float(r["acceptance_rate"]) for r in rows) / len(rows)
        peak_t_mean = sum(float(r["peak_temperature_c"]) for r in rows) / len(rows)
        ranked.append({
            "exp_id": eid,
            "alpha": float(rows[0]["alpha"]),
            "gamma": float(rows[0]["gamma"]),
            "epsilon_decay": float(rows[0]["epsilon_decay"]),
            "acc_mean": acc_mean,
            "peak_t_mean": peak_t_mean,
        })

    ranked.sort(key=lambda x: (-x["acc_mean"], x["peak_t_mean"]))
    selected: List[Dict[str, Any]] = []
    seen_decays = set()

    for cand in ranked[:2]:
        if cand["epsilon_decay"] not in seen_decays:
            seen_decays.add(cand["epsilon_decay"])
            selected.append(cand)

    # Candidate C: Reference alpha=0.01, gamma=0.90, epsilon_decay=0.995
    if 0.995 not in seen_decays:
        seen_decays.add(0.995)
        selected.append({
            "exp_id": "ED995",
            "alpha": 0.01,
            "gamma": 0.90,
            "epsilon_decay": 0.995,
        })

    return selected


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
    eval_checkpoints: Optional[List[int]] = None,
    reuse_ckpt: Optional[Path] = None,
    resume: bool = True,
) -> Dict[str, Any]:
    """Runs training (or reuses compatible checkpoint) and greedy multi-seed evaluation."""
    if eval_seeds is None:
        eval_seeds = [42, 43, 44]
    if checkpoint_episodes is None:
        checkpoint_episodes = [5, 10, 25] if episodes <= 25 else C4_CHECKPOINT_EPISODES
    if eval_checkpoints is None:
        eval_checkpoints = [episodes]

    exp_res_dir = TUNING_RESULTS_DIR / stage_subdir / exp_id
    exp_mod_dir = TUNING_MODELS_DIR / stage_subdir / exp_id
    exp_res_dir.mkdir(parents=True, exist_ok=True)
    exp_mod_dir.mkdir(parents=True, exist_ok=True)
    status_path = exp_res_dir / "experiment_status.json"

    expected_cfg = {
        "exp_id": exp_id,
        "alpha": alpha,
        "gamma": gamma,
        "epsilon_decay": epsilon_decay,
        "episodes": episodes,
        "train_seed": train_seed,
        "feature_set": "cpu_ram_disk",
    }

    status = _load_status(status_path) if resume else {"config": expected_cfg, "training_completed": False, "evaluations_completed": {}}
    if status.get("config") and status.get("config") != expected_cfg:
        print(f"[{exp_id}] Config changed; resetting incomplete/mismatched status.")
        status = {"config": expected_cfg, "training_completed": False, "evaluations_completed": {}}
    status["config"] = expected_cfg

    final_ckpt = exp_mod_dir / f"checkpoint_ep{episodes}.json"
    train_time_s = status.get("training_time_s", 0.0)

    # 1. Training or compatible checkpoint reuse
    if status.get("training_completed") and final_ckpt.exists():
        print(f"[{exp_id}] Resuming: training already completed ({final_ckpt}).")
    elif reuse_ckpt is not None:
        ok, msg = validate_checkpoint_compatibility(reuse_ckpt, alpha, gamma, epsilon_decay)
        if not ok:
            raise ValueError(f"[{exp_id}] Checkpoint reuse validation failed: {msg}")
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
            if ep in checkpoint_episodes or ep == episodes:
                ckpt_p = exp_mod_dir / f"checkpoint_ep{ep}.json"
                trainer.agent.save(ckpt_p)
            if ep % 5 == 0 or ep == 1:
                print(
                    f"  [{exp_id} Ep {ep:>3}/{episodes}] Reward: {rec.cumulative_reward:8.2f} | "
                    f"Placed: {rec.successful_placements:3d} | Eps: {rec.epsilon:.4f} | Q: {rec.q_table_entries}"
                )
        train_time_s = round(time.perf_counter() - t0, 2)
        trainer.save_history_csv()
        status["training_completed"] = True
        status["training_time_s"] = train_time_s
        status["final_epsilon"] = trainer.agent.epsilon
        status["q_table_entries"] = len(trainer.agent.q_table)
        _save_status(status_path, status)

    # 2. Greedy evaluation across requested checkpoints and seeds
    report = BitbrainsLoader().load_with_report(DATASET_DIR, max_traces=1250, recursive=True)
    seed_results: List[Dict[str, Any]] = []

    for ckpt_ep in eval_checkpoints:
        ckpt_path = exp_mod_dir / f"checkpoint_ep{ckpt_ep}.json"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"[{exp_id}] Missing checkpoint for evaluation: {ckpt_path}")

        seeds_for_ckpt = eval_seeds if ckpt_ep == episodes else [s for s in eval_seeds if s in (43, 44)]
        for eseed in seeds_for_ckpt:
            eval_key = f"ep{ckpt_ep}_seed{eseed}"
            eval_json = exp_res_dir / f"eval_{eval_key}.json"
            if status.get("evaluations_completed", {}).get(eval_key) and eval_json.exists():
                print(f"  [{exp_id}] Resuming: eval {eval_key} already completed.")
                seed_results.append(json.loads(eval_json.read_text(encoding="utf-8")))
                continue

            gen = TraceWorkloadGenerator(
                traces=report.valid_traces,
                arrival_rate_lambda=2.0,
                max_arrival_time=1000,
                seed=eseed,
            )
            schedule = gen.generate_schedule_by_step(total_time_steps=1000)

            agent = QLearningPlacementAgent.load_from_file(ckpt_path, feature_set="cpu_ram_disk")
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
                "checkpoint_episode": ckpt_ep,
                "train_seed": train_seed,
                "eval_seed": eseed,
                "final_training_epsilon": status.get("final_epsilon", ""),
                "q_table_entries": strategy.q_table_size,
                "total_q_updates": strategy.stats.total_q_updates,
                "cumulative_reward": strategy.stats.cumulative_reward,
                "training_time_s": train_time_s,
                "eval_time_s": eval_time_s,
                "git_commit": _git_commit(),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            })
            _atomic_write_text(eval_json, json.dumps(summary, indent=2))
            export_rejection_diagnostics_csv(
                metrics.rejection_diagnostics,
                exp_res_dir / f"eval_{eval_key}_rejection_diagnostics.csv",
            )
            status.setdefault("evaluations_completed", {})[eval_key] = True
            _save_status(status_path, status)
            seed_results.append(summary)
            print(
                f"  [{exp_id} Eval {eval_key}] Placed: {summary['total_placed_vms']} | "
                f"Acc: {summary['acceptance_rate']*100:.2f}% | "
                f"Frag: {summary['fragmentation_rejections']} | "
                f"PeakT: {summary['peak_temperature_c']:.2f}°C"
            )

    return {"exp_id": exp_id, "seed_results": seed_results}


def _csv_fieldnames() -> List[str]:
    return [
        "exp_id", "alpha", "gamma", "epsilon_decay", "episodes", "checkpoint_episode",
        "train_seed", "eval_seed", "total_placed_vms", "total_rejected_vms", "acceptance_rate",
        "peak_temperature_c", "average_thermal_imbalance_std", "cumulative_hotspot_events",
        "average_total_power_w", "fragmentation_rejections", "aggregate_exhaustion_rejections",
        "q_table_entries", "final_training_epsilon", "cumulative_reward",
        "training_time_s", "eval_time_s",
    ]


def run_stage_c3(exp_id_filter: Optional[str] = None, resume: bool = True) -> List[Dict[str, Any]]:
    """Executes Stage C3: Epsilon decay screening."""
    configs = DEFAULT_C3_CONFIGS
    if exp_id_filter:
        configs = [c for c in configs if c["exp_id"] == exp_id_filter]
        if not configs:
            raise ValueError(f"Unknown C3 exp_id: {exp_id_filter}")

    all_rows: List[Dict[str, Any]] = []
    for cfg in configs:
        reuse = G90_EP25_CKPT if cfg["exp_id"] == "ED995" else None
        res = run_single_experiment(
            exp_id=cfg["exp_id"],
            stage_subdir="epsilon_decay",
            alpha=cfg["alpha"],
            gamma=cfg["gamma"],
            epsilon_decay=cfg["epsilon_decay"],
            episodes=cfg["episodes"],
            train_seed=42,
            eval_seeds=[42, 43, 44],
            checkpoint_episodes=[5, 10, 25],
            eval_checkpoints=[25],
            reuse_ckpt=reuse,
            resume=resume,
        )
        all_rows.extend(res["seed_results"])

    comp_csv = TUNING_RESULTS_DIR / "comparison" / "c3_validation_seed_comparison.csv"
    merge_comparison_csv(comp_csv, all_rows, _csv_fieldnames())
    print(f"[*] Saved Stage C3 comparison CSV: {comp_csv}")
    return all_rows


def run_stage_c4(
    candidates: Optional[List[Dict[str, Any]]] = None,
    resume: bool = True,
) -> List[Dict[str, Any]]:
    """Executes Stage C4: Extended 100-episode candidate confirmation."""
    if candidates is None:
        c3_csv = TUNING_RESULTS_DIR / "comparison" / "c3_validation_seed_comparison.csv"
        if c3_csv.exists():
            with c3_csv.open("r", newline="", encoding="utf-8") as f:
                c3_rows = list(csv.DictReader(f))
            candidates = select_c4_candidates(c3_rows)
        else:
            candidates = [{"exp_id": "ED995", "alpha": 0.01, "gamma": 0.90, "epsilon_decay": 0.995}]

    print("[*] Selected Stage C4 candidates:", [c["exp_id"] for c in candidates])
    all_rows: List[Dict[str, Any]] = []
    for cand in candidates:
        for tseed in C4_TRAIN_SEEDS:
            run_id = f"{cand['exp_id']}_s{tseed}"
            res = run_single_experiment(
                exp_id=run_id,
                stage_subdir="candidate_confirmation",
                alpha=cand["alpha"],
                gamma=cand["gamma"],
                epsilon_decay=cand["epsilon_decay"],
                episodes=100,
                train_seed=tseed,
                eval_seeds=[42, 43, 44],
                checkpoint_episodes=C4_CHECKPOINT_EPISODES,
                eval_checkpoints=C4_EVAL_CHECKPOINTS,
                reuse_ckpt=None,
                resume=resume,
            )
            all_rows.extend(res["seed_results"])

    comp_csv = TUNING_RESULTS_DIR / "comparison" / "c4_validation_seed_comparison.csv"
    merge_comparison_csv(comp_csv, all_rows, _csv_fieldnames())
    print(f"[*] Saved Stage C4 comparison CSV: {comp_csv}")
    return all_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 Stage C Hyperparameter Tuning")
    parser.add_argument(
        "--stage",
        choices=["c1", "c2", "c3", "c4", "c3-c4"],
        default="c1",
        help="Tuning stage to run",
    )
    parser.add_argument("--exp-id", type=str, default=None, help="Run a single experiment ID")
    parser.add_argument("--no-resume", action="store_true", help="Do not resume completed steps")
    args = parser.parse_args()
    resume = not args.no_resume

    if args.stage in ("c1", "c2"):
        configs = DEFAULT_C1_CONFIGS if args.stage == "c1" else DEFAULT_C2_CONFIGS
        stage_subdir = "learning_rate" if args.stage == "c1" else "discount_factor"
        comp_filename = "validation_seed_comparison.csv" if args.stage == "c1" else "c2_validation_seed_comparison.csv"
        if args.exp_id:
            configs = [c for c in configs if c["exp_id"] == args.exp_id]
        all_rows: List[Dict[str, Any]] = []
        for cfg in configs:
            reuse = PILOT_EP25_CKPT if cfg["exp_id"] == "LR10" else (LR01_EP25_CKPT if cfg["exp_id"] == "G95" else None)
            res = run_single_experiment(
                exp_id=cfg["exp_id"],
                stage_subdir=stage_subdir,
                alpha=cfg["alpha"],
                gamma=cfg["gamma"],
                epsilon_decay=cfg["epsilon_decay"],
                episodes=cfg["episodes"],
                reuse_ckpt=reuse,
                resume=resume,
            )
            all_rows.extend(res["seed_results"])
        comp_csv = TUNING_RESULTS_DIR / "comparison" / comp_filename
        merge_comparison_csv(comp_csv, all_rows, _csv_fieldnames())
        print(f"[*] Saved Stage {args.stage.upper()} comparison CSV: {comp_csv}")
    elif args.stage == "c3":
        run_stage_c3(exp_id_filter=args.exp_id, resume=resume)
    elif args.stage == "c4":
        run_stage_c4(resume=resume)
    elif args.stage == "c3-c4":
        c3_rows = run_stage_c3(exp_id_filter=args.exp_id, resume=resume)
        candidates = select_c4_candidates(c3_rows)
        run_stage_c4(candidates=candidates, resume=resume)


if __name__ == "__main__":
    main()
