"""Evaluates the 4 saved Phase 5 Stage B pilot checkpoints in greedy mode."""

import csv
import shutil
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.bitbrains_loader import BitbrainsLoader
from src.workload import TraceWorkloadGenerator
from scripts.run_phase5_pilot import (
    CHECKPOINT_EPISODES,
    DATASET_DIR,
    PILOT_MODELS_DIR,
    PILOT_RESULTS_DIR,
    evaluate_checkpoint,
    plot_checkpoint_comparison,
)


def main() -> None:
    PILOT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # Copy ep50 to q_table_pilot.json
    shutil.copy2(PILOT_MODELS_DIR / "checkpoint_ep50.json", PILOT_MODELS_DIR / "q_table_pilot.json")

    report = BitbrainsLoader().load_with_report(DATASET_DIR, max_traces=1250, recursive=True)
    gen = TraceWorkloadGenerator(
        traces=report.valid_traces,
        arrival_rate_lambda=2.0,
        max_arrival_time=1000,
        seed=42,
    )
    eval_schedule = gen.generate_schedule_by_step(total_time_steps=1000)

    print("=" * 80)
    print("  Evaluating Pilot Checkpoints (Greedy Mode: epsilon=0, Q-updates=0)")
    print("=" * 80)
    eval_rows = []
    for ep in CHECKPOINT_EPISODES:
        ckpt_path = PILOT_MODELS_DIR / f"checkpoint_ep{ep}.json"
        eval_rows.append(evaluate_checkpoint(ckpt_path, ep, eval_schedule))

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
    print("[OK] Stage B checkpoint evaluation complete.")


if __name__ == "__main__":
    main()
