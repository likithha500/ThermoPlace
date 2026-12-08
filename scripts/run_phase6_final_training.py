"""Phase 6: Final ThermoPlace Q-Learning Training and Checkpoint Selection.

Trains fresh 500-episode Q-learning models for seeds 42 and 45 using the
selected ED995 hyperparameters (alpha=0.01, gamma=0.90, epsilon_decay=0.995),
saves checkpoints at [25, 50, 75, 100, 150, 200, 250, 300, 350, 400, 450, 500],
evaluates every checkpoint greedily on validation seeds 43 and 44, and selects
the best common checkpoint duration.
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
PHASE6_RESULTS_DIR = Path("results/phase6/final_training")
PHASE6_MODELS_DIR = Path("models/qlearning/phase6/final_training")

CHECKPOINT_EPISODES = [25, 50, 75, 100, 150, 200, 250, 300, 350, 400, 450, 500]
TRAIN_SEEDS = [42, 45]
VAL_SEEDS = [43, 44]

HYPERPARAMS = {
    "alpha": 0.01,
    "gamma": 0.90,
    "initial_epsilon": 1.0,
    "min_epsilon": 0.05,
    "epsilon_decay": 0.995,
    "episodes": 500,
    "feature_set": "cpu_ram_disk",
}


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
    return {"config": {}, "training_completed": False, "checkpoint_epsilons": {}, "evaluations_completed": {}}


def _save_status(status_path: Path, status: Dict[str, Any]) -> None:
    _atomic_write_text(status_path, json.dumps(status, indent=2))


def select_best_checkpoint(eval_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Selects the best common checkpoint episode across training and validation seeds.

    Excludes any checkpoint with hotspot events > 0, then ranks by:
    1. Mean acceptance rate (descending)
    2. Mean thermal imbalance (ascending)
    3. Mean peak temperature (ascending)
    4. Acceptance std across runs (ascending)
    """
    by_ep: Dict[int, List[Dict[str, Any]]] = {}
    for r in eval_rows:
        ep = int(r["checkpoint_episode"])
        by_ep.setdefault(ep, []).append(r)

    summary_rows: List[Dict[str, Any]] = []
    for ep, rows in sorted(by_ep.items()):
        n = len(rows)
        accs = [float(r["acceptance_rate"]) for r in rows]
        mean_acc = sum(accs) / n
        std_acc = (sum((a - mean_acc) ** 2 for a in accs) / max(1, n - 1)) ** 0.5 if n > 1 else 0.0
        mean_placed = sum(float(r["total_placed_vms"]) for r in rows) / n
        mean_rej = sum(float(r["total_rejected_vms"]) for r in rows) / n
        mean_peak_t = sum(float(r["peak_temperature_c"]) for r in rows) / n
        mean_imbal = sum(float(r["average_thermal_imbalance_std"]) for r in rows) / n
        total_hotspots = sum(int(r["cumulative_hotspot_events"]) for r in rows)
        mean_power = sum(float(r["average_total_power_w"]) for r in rows) / n
        mean_frag = sum(float(r["fragmentation_rejections"]) for r in rows) / n
        mean_exhaust = sum(float(r["aggregate_exhaustion_rejections"]) for r in rows) / n
        mean_reward = sum(float(r["cumulative_reward"]) for r in rows) / n
        mean_q = sum(float(r["q_table_entries"]) for r in rows) / n

        summary_rows.append({
            "checkpoint_episode": ep,
            "num_eval_runs": n,
            "mean_acceptance_rate": round(mean_acc, 6),
            "std_acceptance_rate": round(std_acc, 6),
            "mean_placed_vms": round(mean_placed, 2),
            "mean_rejected_vms": round(mean_rej, 2),
            "mean_peak_temperature_c": round(mean_peak_t, 4),
            "mean_thermal_imbalance_std": round(mean_imbal, 4),
            "total_hotspot_events": total_hotspots,
            "mean_total_power_w": round(mean_power, 2),
            "mean_fragmentation_rejections": round(mean_frag, 2),
            "mean_exhaustion_rejections": round(mean_exhaust, 2),
            "mean_cumulative_reward": round(mean_reward, 2),
            "mean_q_table_entries": round(mean_q, 1),
        })

    safe_rows = [r for r in summary_rows if r["total_hotspot_events"] == 0]
    candidates = safe_rows if safe_rows else summary_rows
    candidates.sort(
        key=lambda r: (
            -r["mean_acceptance_rate"],
            r["mean_thermal_imbalance_std"],
            r["mean_peak_temperature_c"],
            r["std_acceptance_rate"],
        )
    )
    best = candidates[0]
    return {
        "best_checkpoint_episode": best["checkpoint_episode"],
        "best_metrics": best,
        "all_checkpoint_summaries": summary_rows,
        "selection_criteria": "max mean_acceptance_rate (hotspots==0), tie-break: min thermal_imbalance, min peak_temp, min std_acc",
        "git_commit": _git_commit(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


def train_and_evaluate_seed(
    train_seed: int,
    resume: bool = True,
    episodes: int = 500,
    checkpoint_episodes: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """Runs fresh 500-episode training for one seed and evaluates all checkpoints."""
    if checkpoint_episodes is None:
        checkpoint_episodes = CHECKPOINT_EPISODES

    exp_id = f"ED995_s{train_seed}"
    res_dir = PHASE6_RESULTS_DIR / exp_id
    mod_dir = PHASE6_MODELS_DIR / exp_id
    res_dir.mkdir(parents=True, exist_ok=True)
    mod_dir.mkdir(parents=True, exist_ok=True)
    status_path = res_dir / "experiment_status.json"

    expected_cfg = {**HYPERPARAMS, "episodes": episodes, "train_seed": train_seed}
    status = _load_status(status_path) if resume else {
        "config": expected_cfg, "training_completed": False, "checkpoint_epsilons": {}, "evaluations_completed": {}
    }
    if status.get("config") and status.get("config") != expected_cfg:
        status = {"config": expected_cfg, "training_completed": False, "checkpoint_epsilons": {}, "evaluations_completed": {}}
    status["config"] = expected_cfg

    final_ckpt = mod_dir / f"checkpoint_ep{episodes}.json"
    train_time_s = status.get("training_time_s", 0.0)

    if status.get("training_completed") and final_ckpt.exists():
        print(f"[{exp_id}] Resuming: 500-episode training already completed.")
    else:
        print(f"[{exp_id}] Starting fresh {episodes}-episode training (seed={train_seed})...")
        cfg = TrainingConfig(
            episodes=episodes,
            learning_rate=HYPERPARAMS["alpha"],
            discount_factor=HYPERPARAMS["gamma"],
            initial_epsilon=HYPERPARAMS["initial_epsilon"],
            min_epsilon=HYPERPARAMS["min_epsilon"],
            epsilon_decay=HYPERPARAMS["epsilon_decay"],
            seed=train_seed,
            dataset_dir=DATASET_DIR,
            max_vms=1250,
            steps=1000,
            racks=50,
            hosts_per_rack=4,
            cpu_per_host=16,
            ram_per_host=64,
            features=HYPERPARAMS["feature_set"],
            hotspot_threshold=75.0,
            output_dir=str(res_dir),
            plots_dir=str(res_dir / "plots"),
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
                ckpt_p = mod_dir / f"checkpoint_ep{ep}.json"
                trainer.agent.save(ckpt_p)
                status.setdefault("checkpoint_epsilons", {})[str(ep)] = float(rec.epsilon)
            if ep % 25 == 0 or ep == 1:
                print(
                    f"  [{exp_id} Ep {ep:>3}/{episodes}] Reward: {rec.cumulative_reward:8.2f} | "
                    f"Placed: {rec.successful_placements:3d} | Eps: {rec.epsilon:.4f} | Q: {rec.q_table_entries}"
                )
        train_time_s = round(time.perf_counter() - t0, 2)
        trainer.save_history_csv()
        status["training_completed"] = True
        status["training_time_s"] = train_time_s
        _save_status(status_path, status)

    # Evaluate every checkpoint greedily on VAL_SEEDS
    report = BitbrainsLoader().load_with_report(DATASET_DIR, max_traces=1250, recursive=True)
    eval_rows: List[Dict[str, Any]] = []

    for ckpt_ep in checkpoint_episodes:
        ckpt_path = mod_dir / f"checkpoint_ep{ckpt_ep}.json"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"[{exp_id}] Missing checkpoint: {ckpt_path}")

        ckpt_eps = status.get("checkpoint_epsilons", {}).get(str(ckpt_ep), "")
        for eseed in VAL_SEEDS:
            eval_key = f"ep{ckpt_ep}_seed{eseed}"
            eval_json = res_dir / f"eval_{eval_key}.json"
            if status.get("evaluations_completed", {}).get(eval_key) and eval_json.exists():
                eval_rows.append(json.loads(eval_json.read_text(encoding="utf-8")))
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
            assert strategy.stats.total_q_updates == 0, "Greedy evaluation must perform 0 Q-updates!"

            summary = metrics.summary()
            summary.update({
                "exp_id": exp_id,
                "train_seed": train_seed,
                "checkpoint_episode": ckpt_ep,
                "checkpoint_training_epsilon": ckpt_eps,
                "eval_seed": eseed,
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
                res_dir / f"eval_{eval_key}_rejection_diagnostics.csv",
            )
            status.setdefault("evaluations_completed", {})[eval_key] = True
            _save_status(status_path, status)
            eval_rows.append(summary)
            print(
                f"  [{exp_id} Eval {eval_key}] Placed: {summary['total_placed_vms']} | "
                f"Acc: {summary['acceptance_rate']*100:.2f}% | "
                f"PeakT: {summary['peak_temperature_c']:.2f}°C | "
                f"Imbal: {summary['average_thermal_imbalance_std']:.4f}°C"
            )

    return eval_rows


def generate_phase6_plots(eval_rows: List[Dict[str, Any]], summary_rows: List[Dict[str, Any]]) -> None:
    """Generates Phase 6 training and checkpoint evaluation plots."""
    plots_dir = PHASE6_RESULTS_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    eps = [r["checkpoint_episode"] for r in summary_rows]
    accs = [r["mean_acceptance_rate"] * 100.0 for r in summary_rows]
    rewards = [r["mean_cumulative_reward"] for r in summary_rows]
    peak_ts = [r["mean_peak_temperature_c"] for r in summary_rows]
    imbals = [r["mean_thermal_imbalance_std"] for r in summary_rows]
    qs = [r["mean_q_table_entries"] for r in summary_rows]

    def _save_single(x, y, title, ylabel, fname, color="#2ca02c"):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(x, y, marker="o", color=color, linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("Training Episode")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.5)
        fig.tight_layout()
        fig.savefig(plots_dir / fname, dpi=150)
        plt.close(fig)

    _save_single(eps, accs, "Phase 6: Greedy Acceptance Rate vs. Episode", "Acceptance Rate (%)", "acceptance_vs_episode.png", "#2ca02c")
    _save_single(eps, rewards, "Phase 6: Greedy Cumulative Reward vs. Episode", "Cumulative Reward", "reward_vs_episode.png", "#1f77b4")
    _save_single(eps, peak_ts, "Phase 6: Mean Peak Temperature vs. Episode", "Peak Temperature (°C)", "thermal_performance.png", "#d62728")
    _save_single(eps, qs, "Phase 6: Q-Table Growth vs. Episode", "Q-Table Entries", "qtable_growth.png", "#9467bd")

    # Training-seed stability comparison
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for tseed, col in [(42, "#1f77b4"), (45, "#ff7f0e")]:
        s_rows = [r for r in eval_rows if int(r["train_seed"]) == tseed]
        by_ep: Dict[int, List[float]] = {}
        for r in s_rows:
            by_ep.setdefault(int(r["checkpoint_episode"]), []).append(float(r["acceptance_rate"]) * 100.0)
        sx = sorted(by_ep.keys())
        sy = [sum(by_ep[e]) / len(by_ep[e]) for e in sx]
        ax.plot(sx, sy, marker="o", color=col, linewidth=2, label=f"Train Seed {tseed}")
    ax.set_title("Phase 6: Training-Seed Stability (Validation Seeds 43 & 44)")
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Mean Acceptance Rate (%)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "seed_stability_comparison.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 Final Training & Checkpoint Selection")
    parser.add_argument("--no-resume", action="store_true", help="Do not resume completed runs")
    args = parser.parse_args()
    resume = not args.no_resume

    PHASE6_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PHASE6_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    all_eval_rows: List[Dict[str, Any]] = []
    for tseed in TRAIN_SEEDS:
        all_eval_rows.extend(train_and_evaluate_seed(tseed, resume=resume))

    # Save consolidated checkpoint comparison CSV
    comp_csv = PHASE6_RESULTS_DIR / "checkpoint_comparison.csv"
    fields = [
        "exp_id", "train_seed", "checkpoint_episode", "checkpoint_training_epsilon",
        "eval_seed", "total_placed_vms", "total_rejected_vms", "acceptance_rate",
        "peak_temperature_c", "average_thermal_imbalance_std", "cumulative_hotspot_events",
        "average_total_power_w", "fragmentation_rejections", "aggregate_exhaustion_rejections",
        "q_table_entries", "total_q_updates", "cumulative_reward", "training_time_s", "eval_time_s",
    ]
    with comp_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_eval_rows)

    selection = select_best_checkpoint(all_eval_rows)
    _atomic_write_text(PHASE6_RESULTS_DIR / "best_checkpoint_selection.json", json.dumps(selection, indent=2))

    # Save validation summary CSV
    val_csv = PHASE6_RESULTS_DIR / "validation_summary.csv"
    sum_rows = selection["all_checkpoint_summaries"]
    if sum_rows:
        with val_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
            writer.writeheader()
            writer.writerows(sum_rows)

    # Preserve both trained models at the selected best checkpoint duration
    best_ep = selection["best_checkpoint_episode"]
    best_dir = PHASE6_MODELS_DIR / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    for tseed in TRAIN_SEEDS:
        src = PHASE6_MODELS_DIR / f"ED995_s{tseed}" / f"checkpoint_ep{best_ep}.json"
        if src.exists():
            shutil.copy2(src, best_dir / f"ED995_s{tseed}_ep{best_ep}.json")

    generate_phase6_plots(all_eval_rows, sum_rows)
    print(f"\n[OK] Phase 6 complete. Best checkpoint episode: {best_ep}")


if __name__ == "__main__":
    main()

