"""Unit tests for Phase 6 final training and checkpoint selection."""

import unittest

from scripts.run_phase6_final_training import (
    CHECKPOINT_EPISODES,
    HYPERPARAMS,
    TRAIN_SEEDS,
    VAL_SEEDS,
    select_best_checkpoint,
)


class TestPhase6FinalTraining(unittest.TestCase):
    """Tests checkpoint selection, hotspot filtering, and Phase 6 configuration."""

    def test_phase6_constants(self):
        self.assertEqual(HYPERPARAMS["alpha"], 0.01)
        self.assertEqual(HYPERPARAMS["gamma"], 0.90)
        self.assertEqual(HYPERPARAMS["epsilon_decay"], 0.995)
        self.assertEqual(HYPERPARAMS["episodes"], 500)
        self.assertEqual(TRAIN_SEEDS, [42, 45])
        self.assertEqual(VAL_SEEDS, [43, 44])
        self.assertEqual(
            CHECKPOINT_EPISODES,
            [25, 50, 75, 100, 150, 200, 250, 300, 350, 400, 450, 500],
        )

    def test_select_best_checkpoint_excludes_hotspots(self):
        rows = [
            {
                "checkpoint_episode": 100,
                "acceptance_rate": 0.80,
                "total_placed_vms": 1000,
                "total_rejected_vms": 250,
                "peak_temperature_c": 76.0,
                "average_thermal_imbalance_std": 2.0,
                "cumulative_hotspot_events": 3,
                "average_total_power_w": 31000.0,
                "fragmentation_rejections": 100,
                "aggregate_exhaustion_rejections": 150,
                "cumulative_reward": 3800.0,
                "q_table_entries": 10000,
            },
            {
                "checkpoint_episode": 150,
                "acceptance_rate": 0.78,
                "total_placed_vms": 975,
                "total_rejected_vms": 275,
                "peak_temperature_c": 65.0,
                "average_thermal_imbalance_std": 1.9,
                "cumulative_hotspot_events": 0,
                "average_total_power_w": 31000.0,
                "fragmentation_rejections": 120,
                "aggregate_exhaustion_rejections": 155,
                "cumulative_reward": 3700.0,
                "q_table_entries": 12000,
            },
        ]
        sel = select_best_checkpoint(rows)
        self.assertEqual(sel["best_checkpoint_episode"], 150)

    def test_select_best_checkpoint_tiebreaks_by_thermal_imbalance(self):
        rows = [
            {
                "checkpoint_episode": 200,
                "acceptance_rate": 0.785,
                "total_placed_vms": 981,
                "total_rejected_vms": 269,
                "peak_temperature_c": 66.0,
                "average_thermal_imbalance_std": 2.1,
                "cumulative_hotspot_events": 0,
                "average_total_power_w": 31000.0,
                "fragmentation_rejections": 120,
                "aggregate_exhaustion_rejections": 149,
                "cumulative_reward": 3700.0,
                "q_table_entries": 13000,
            },
            {
                "checkpoint_episode": 250,
                "acceptance_rate": 0.785,
                "total_placed_vms": 981,
                "total_rejected_vms": 269,
                "peak_temperature_c": 65.0,
                "average_thermal_imbalance_std": 1.9,
                "cumulative_hotspot_events": 0,
                "average_total_power_w": 31000.0,
                "fragmentation_rejections": 120,
                "aggregate_exhaustion_rejections": 149,
                "cumulative_reward": 3750.0,
                "q_table_entries": 14000,
            },
        ]
        sel = select_best_checkpoint(rows)
        self.assertEqual(sel["best_checkpoint_episode"], 250)


if __name__ == "__main__":
    unittest.main()

