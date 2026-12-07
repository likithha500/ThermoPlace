"""Phase 5 Stage B: 50-episode pilot training and greedy checkpoint evaluation.

Trains a fresh optimized Q-table for 50 episodes using the 1,250-VM, 200-host
configuration, saves checkpoints at episodes 5, 10, 25, and 50, evaluates each
checkpoint independently in greedy mode (epsilon=0, Q-updates=0), and saves
separate diagnostics CSVs, plots, and a comparison table.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.bitbrains_loader import BitbrainsLoader
from src.datacenter import DataCenter
from src.diagnostics import (
    export_rejection_diagnostics_csv,
    generate_rejection_diagnostic_plots,
)
from src.qlearning.agent import QLearningPlacementAgent
from src.qlearning.strategy import QLearningSimulatorStrategy
from src.qlearning.trainer import QLearningTrainer, TrainingConfig
from src.simulator import Simulator
from src.thermal import ThermalConfig, ThermalModel
from src.workload import TraceWorkloadGenerator


CHECKPOINT_EPISODES = [5, 10, 25, 50]
DATASET_DIR = "dataset/bitbrains/fastStorage/2013-8"
PILOT_RESULTS_DIR = Path("results/phase5/pilot")
PILOT_MODELS_DIR = Path("models/qlearning/phase5/pilot")


def verify_checkpointing() -> None:
    """Verifies Q-table save/load round-trip before starting 50-episode training."""
    test_path = PILOT_MODELS_DIR / "_verify_checkpoint.json"
    test_path.parent.mkdir(parents=True, exist_ok=True)
    agent = QLearningPlacementAgent(
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=0.5,
        min_epsilon=0.05,
        epsilon_decay=0.995,
        seed=42,
        feature_set="cpu_ram_disk",
    )
    agent.q_table[(("SMALL", "SMALL", "SMALL", "LOW", "LOW", "LOW", "COOL", "COOL"), "R0_H0")] = 1.234
    agent.save(test_path)
    loaded = QLearningPlacementAgent.load_from_file(test_path, feature_set="cpu_ram_disk")
    assert len(loaded.q_table) == 1
    test_path.unlink(missing_ok=True)
    print("[OK] Checkpoint save/load verification passed.")


def evaluate_checkpoint(ckpt_path: Path, ep: int, schedule: dict) -> dict:
    """Evaluates a single checkpoint in greedy mode (epsilon=0, no updates)."""
    t0 = time.perf_counter()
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
    Simulator.reset_workload(schedule)

    metrics = sim.run(workload_schedule=schedule, strategy=strategy, total_steps=1000)
    elapsed = time.perf_counter() - t0
    summary = metrics.summary()
    summary["checkpoint_episode"] = ep
    summary["q_table_entries"] = strategy.q_table_size
    summary["total_q_updates"] = strategy.stats.total_q_updates
    summary["cumulative_reward"] = strategy.stats.cumulative_reward
    summary["eval_time_s"] = round(elapsed, 2)

    # Save per-checkpoint metrics JSON
    json_path = PILOT_RESULTS_DIR / f"eval_ep{ep}_metrics.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save per-checkpoint rejection diagnostics CSV
    export_rejection_diagnostics_csv(
        metrics.rejection_diagnostics,
        PILOT_RESULTS_DIR / f"eval_ep{ep}_rejection_diagnostics.csv",
    )

    # Save per-checkpoint diagnostic plots
    generate_rejection_diagnostic_plots(
        summary=summary,
        snapshots=metrics.snapshots,
        output_dir=PILOT_RESULTS_DIR / "plots",
        algorithm_slug=f"pilot_ep{ep}",
    )

    print(
        f"  [Eval Ep {ep:>2}] Placed: {summary['total_placed_vms']} | "
        f"Rej: {summary['total_rejected_vms']} | "
        f"Acc: {summary['acceptance_rate']*100:.2f}% | "
        f"Frag: {summary['fragmentation_rejections']} | "
        f"Exhaust: {summary['aggregate_exhaustion_rejections']} | "
        f"PeakT: {summary['peak_temperature_c']:.2f}°C | "
        f"Imbal: {summary['average_thermal_imbalance_std']:.4f}°C | "
        f"Time: {elapsed:.1f}s"
    )
    return summary


def plot_checkpoint_comparison(eval_rows: list[dict]) -> None:
    """Generates greedy evaluation performance vs. training episode plots."""
    plots_dir = PILOT_RESULTS_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    eps = [r["checkpoint_episode"] for r in eval_rows]
    placed = [r["total_placed_vms"] for r in eval_rows]
    frag = [r["fragmentation_rejections"] for r in eval_rows]
    exhaust = [r["aggregate_exhaustion_rejections"] for r in eval_rows]
    peak_t = [r["peak_temperature_c"] for r in eval_rows]
    imbal = [r["average_thermal_imbalance_std"] for r in eval_rows]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(eps, placed, marker="o", color="#2ca02c", linewidth=2, label="Q-Learning (Pilot)")
    axes[0, 0].axhline(837, color="#1f77b4", linestyle="--", label="First Fit (837)")
    axes[0, 0].axhline(847, color="#ff7f0e", linestyle=":", label="Orig Q-Learning 500ep (847)")
    axes[0, 0].set_title("Greedy Successful Placements vs. Episode")
    axes[0, 0].set_xlabel("Training Episode")
    axes[0, 0].set_ylabel("Placed VMs (count)")
    axes[0, 0].legend()
    axes[0, 0].grid(True, linestyle="--", alpha=0.5)

    axes[0, 1].plot(eps, frag, marker="s", color="#d62728", linewidth=2, label="Fragmentation")
    axes[0, 1].plot(eps, exhaust, marker="^", color="#9467bd", linewidth=2, label="Aggregate Exhaustion")
    axes[0, 1].set_title("Rejection Breakdown vs. Episode")
    axes[0, 1].set_xlabel("Training Episode")
    axes[0, 1].set_ylabel("Rejected VMs (count)")
    axes[0, 1].legend()
    axes[0, 1].grid(True, linestyle="--", alpha=0.5)

    axes[1, 0].plot(eps, peak_t, marker="o", color="#e377c2", linewidth=2)
    axes[1, 0].set_title("Peak Temperature vs. Episode")
    axes[1, 0].set_xlabel("Training Episode")
    axes[1, 0].set_ylabel("Peak Temperature (°C)")
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)

    axes[1, 1].plot(eps, imbal, marker="o", color="#17becf", linewidth=2)
    axes[1, 1].set_title("Average Thermal Imbalance vs. Episode")
    axes[1, 1].set_xlabel("Training Episode")
    axes[1, 1].set_ylabel("Thermal Imbalance Std (°C)")
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)

    fig.suptitle("Phase 5 Stage B: Pilot Greedy Checkpoint Evaluation (1,250 VMs, 200 Hosts)", fontsize=13)
    fig.tight_layout()
    out_path = plots_dir / "pilot_checkpoint_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[*] Saved checkpoint comparison plot: {out_path}")


def main() -> None:
    PILOT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PILOT_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    verify_checkpointing()

    cfg = TrainingConfig(
        episodes=50,
        learning_rate=0.1,
        discount_factor=0.95,
        initial_epsilon=1.0,
        min_epsilon=0.05,
        epsilon_decay=0.995,
        seed=42,
        dataset_dir=DATASET_DIR,
        max_vms=1250,
        steps=1000,
        racks=50,
        hosts_per_rack=4,
        cpu_per_host=16,
        ram_per_host=64,
        features="cpu_ram_disk",
        hotspot_threshold=75.0,
        output_dir=str(PILOT_RESULTS_DIR),
        plots_dir=str(PILOT_RESULTS_DIR / "plots"),
        model_path=str(PILOT_MODELS_DIR / "q_table_pilot.json"),
        overwrite=True,
        save_plots=True,
        save_model=True,
    )

    trainer = QLearningTrainer(config=cfg)
    t_start = time.perf_counter()
    print("=" * 80)
    print("  Phase 5 Stage B: 50-Episode Pilot Training")
    print("=" * 80)

    for ep in range(1, 51):
        rec = trainer.run_episode(ep)
        trainer.history.append(rec)
        if ep % 5 == 0 or ep == 1:
            print(
                f"  Ep {ep:>2}/50 | Reward: {rec.cumulative_reward:8.2f} | "
                f"Placed: {rec.successful_placements:3d} | Rej: {rec.rejected_vms:3d} | "
                f"Hotspots: {rec.total_hotspots:2d} | MaxT: {rec.max_host_temperature:5.1f}°C | "
                f"Imbal: {rec.thermal_imbalance:5.2f} | Eps: {rec.epsilon:.4f} | Q-size: {rec.q_table_entries}"
            )
        if ep in CHECKPOINT_EPISODES:
            ckpt_path = PILOT_MODELS_DIR / f"checkpoint_ep{ep}.json"
            trainer.agent.save(ckpt_path)
            print(f"  [*] Saved checkpoint: {ckpt_path}")

    train_elapsed = time.perf_counter() - t_start
    print(f"[OK] 50-episode pilot training finished in {train_elapsed:.1f}s")

    # Save training history CSV, final model, and training plots
    trainer._save_history_csv()
    trainer.agent.save(PILOT_MODELS_DIR / "q_table_pilot.json")
    trainer._generate_plots()

    # Build deterministic evaluation workload schedule
    report = BitbrainsLoader().load_with_report(DATASET_DIR, max_traces=1250, recursive=True)
    gen = TraceWorkloadGenerator(
        traces=report.valid_traces,
        arrival_rate_lambda=2.0,
        max_arrival_time=1000,
        seed=42,
    )
    eval_schedule = gen.generate_schedule_by_step(total_time_steps=1000)

    print("\n" + "=" * 80)
    print("  Evaluating Pilot Checkpoints (Greedy Mode: epsilon=0, Q-updates=0)")
    print("=" * 80)
    eval_rows = []
    for ep in CHECKPOINT_EPISODES:
        ckpt_path = PILOT_MODELS_DIR / f"checkpoint_ep{ep}.json"
        eval_rows.append(evaluate_checkpoint(ckpt_path, ep, eval_schedule))

    # Save checkpoint comparison CSV
    comp_csv = PILOT_RESULTS_DIR / "checkpoint_comparison.csv"
    fieldnames = [
        "checkpoint_episode",
        "total_placed_vms",
        "total_rejected_vms",
        "acceptance_rate",
        "peak_temperature_c",
        "average_max_temperature_c",
        "average_thermal_imbalance_std",
        "cumulative_hotspot_events",
        "average_total_power_w",
        "fragmentation_rejections",
        "aggregate_exhaustion_rejections",
        "q_table_entries",
        "total_q_updates",
        "cumulative_reward",
        "eval_time_s",
    ]
    with comp_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(eval_rows)
    print(f"[*] Saved checkpoint comparison CSV: {comp_csv}")

    plot_checkpoint_comparison(eval_rows)
    print("\n[OK] Stage B complete.")


if __name__ == "__main__":
    main()
