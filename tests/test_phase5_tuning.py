"""Unit tests for Phase 5 Stage C3 & C4 tuning runner."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_phase5_tuning import (
    C4_CHECKPOINT_EPISODES,
    C4_EVAL_CHECKPOINTS,
    C4_TRAIN_SEEDS,
    DEFAULT_C3_CONFIGS,
    merge_comparison_csv,
    select_c4_candidates,
    validate_checkpoint_compatibility,
)
from src.qlearning.agent import QLearningPlacementAgent


class TestPhase5TuningRunner(unittest.TestCase):
    """Tests for Stage C3/C4 configurations, checkpoint validation, CSV merge, and candidate selection."""

    def test_c3_configs_and_c4_constants(self):
        ids = [c["exp_id"] for c in DEFAULT_C3_CONFIGS]
        self.assertEqual(ids, ["ED90", "ED95", "ED98", "ED995", "ED999"])
        for c in DEFAULT_C3_CONFIGS:
            self.assertEqual(c["alpha"], 0.01)
            self.assertEqual(c["gamma"], 0.90)
            self.assertEqual(c["episodes"], 25)
        self.assertEqual(C4_CHECKPOINT_EPISODES, [5, 10, 25, 50, 75, 100])
        self.assertEqual(C4_EVAL_CHECKPOINTS, [25, 50, 75, 100])
        self.assertEqual(C4_TRAIN_SEEDS, [42, 45])

    def test_checkpoint_reuse_validation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "ckpt.json"
            ok, _ = validate_checkpoint_compatibility(p, 0.01, 0.90, 0.995)
            self.assertFalse(ok)

            agent = QLearningPlacementAgent(
                learning_rate=0.01,
                discount_factor=0.90,
                epsilon_decay=0.995,
                feature_set="cpu_ram_disk",
            )
            agent.save(p)
            ok, msg = validate_checkpoint_compatibility(p, 0.01, 0.90, 0.995)
            self.assertTrue(ok, msg)

            ok_bad_alpha, _ = validate_checkpoint_compatibility(p, 0.05, 0.90, 0.995)
            self.assertFalse(ok_bad_alpha)

            ok_bad_decay, _ = validate_checkpoint_compatibility(p, 0.01, 0.90, 0.950)
            self.assertFalse(ok_bad_decay)

    def test_merge_comparison_csv_preserves_existing_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_p = Path(tmpdir) / "comp.csv"
            fields = ["exp_id", "train_seed", "checkpoint_episode", "eval_seed", "acceptance_rate"]
            merge_comparison_csv(csv_p, [
                {"exp_id": "ED90", "train_seed": 42, "checkpoint_episode": 25, "eval_seed": 43, "acceptance_rate": 0.75},
            ], fields)
            merge_comparison_csv(csv_p, [
                {"exp_id": "ED95", "train_seed": 42, "checkpoint_episode": 25, "eval_seed": 43, "acceptance_rate": 0.78},
            ], fields)
            with csv_p.open("r", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual({r["exp_id"] for r in rows}, {"ED90", "ED95"})

    def test_select_c4_candidates_deduplicates_reference(self):
        c3_rows = [
            {"exp_id": "ED995", "alpha": 0.01, "gamma": 0.90, "epsilon_decay": 0.995, "eval_seed": 43, "acceptance_rate": 0.78, "peak_temperature_c": 65.0},
            {"exp_id": "ED995", "alpha": 0.01, "gamma": 0.90, "epsilon_decay": 0.995, "eval_seed": 44, "acceptance_rate": 0.77, "peak_temperature_c": 66.0},
            {"exp_id": "ED95", "alpha": 0.01, "gamma": 0.90, "epsilon_decay": 0.950, "eval_seed": 43, "acceptance_rate": 0.76, "peak_temperature_c": 64.0},
            {"exp_id": "ED95", "alpha": 0.01, "gamma": 0.90, "epsilon_decay": 0.950, "eval_seed": 44, "acceptance_rate": 0.76, "peak_temperature_c": 64.0},
        ]
        selected = select_c4_candidates(c3_rows)
        self.assertEqual(len(selected), 2)
        self.assertEqual([c["exp_id"] for c in selected], ["ED995", "ED95"])


if __name__ == "__main__":
    unittest.main()
