"""Unit and integration tests for Phase 4: Improved Learning Formulation.

Covers:
1. Incoming VM disk demand in the Q-learning state representation.
2. State and action representation consistency across training and evaluation.
3. Action feasibility filtering under CPU, RAM, and disk constraints.
4. Reviewed reward weight calculations (balance, overload, energy, no blind CPU packing, no double-counting).
5. Isolated thermal reward attribution across single and multi-VM steps.
6. Versioned checkpoint saving with automatic backups.
7. Checkpoint loading preserving learning parameters and state configuration.
8. Incompatible checkpoint detection (schema version 1.0, dimensions, thresholds, feature sets).
9. Restoring an agent checkpoint and continuing training (trainer & progressive training).
"""

import json
from pathlib import Path
import tempfile
import unittest

from src.datacenter import DataCenter
from src.qlearning.agent import QLearningPlacementAgent, StateDiscretizerConfig
from src.qlearning.reward import RewardConfig, ThermalRewardCalculator
from src.qlearning.strategy import QLearningSimulatorStrategy
from src.qlearning.trainer import QLearningTrainer, TrainingConfig
from src.simulator import Simulator
from src.thermal import ThermalConfig, ThermalModel
from src.workload import VM
from train_progressive import find_last_valid_checkpoint, run_progressive_training


class TestPhase4StateAndActionFormulation(unittest.TestCase):
    """Tasks 1 & 2: VM disk demand in state, consistency, and feasibility."""

    def test_incoming_vm_disk_demand_included_in_state(self):
        agent = QLearningPlacementAgent(feature_set="cpu_ram_disk", epsilon=0.0)
        dc = DataCenter.create_standard_datacenter(
            num_racks=1, hosts_per_rack=2, cpu_per_host=8, ram_per_host=16, disk_io_per_host=100000.0,
            feature_set="cpu_ram_disk",
        )
        vm_light = VM(vm_id="light", cpu_demand=2, ram_demand=4, arrival_time=0, duration=5, disk_io_demand=500.0)
        vm_med = VM(vm_id="med", cpu_demand=2, ram_demand=4, arrival_time=0, duration=5, disk_io_demand=5000.0)
        vm_heavy = VM(vm_id="heavy", cpu_demand=2, ram_demand=4, arrival_time=0, duration=5, disk_io_demand=25000.0)

        s_light = agent.discretize_state(vm_light, dc.hosts[0], dc)
        s_med = agent.discretize_state(vm_med, dc.hosts[0], dc)
        s_heavy = agent.discretize_state(vm_heavy, dc.hosts[0], dc)

        self.assertEqual(len(s_light), 8)
        self.assertEqual(s_light[2], "SMALL")
        self.assertEqual(s_med[2], "MEDIUM")
        self.assertEqual(s_heavy[2], "LARGE")
        self.assertNotEqual(s_light, s_heavy)

    def test_disk_read_and_write_modes_extract_matching_vm_disk_demand(self):
        vm = VM(
            vm_id="rw",
            cpu_demand=2,
            ram_demand=4,
            arrival_time=0,
            duration=5,
            disk_read_demand=500.0,    # SMALL
            disk_write_demand=20000.0,  # LARGE
            disk_io_demand=20500.0,     # LARGE
        )
        dc = DataCenter.create_standard_datacenter(
            num_racks=1, hosts_per_rack=1, cpu_per_host=8, ram_per_host=16, disk_io_per_host=100000.0
        )
        agent_read = QLearningPlacementAgent(feature_set="cpu_ram_disk_read")
        agent_write = QLearningPlacementAgent(feature_set="cpu_ram_disk_write")

        self.assertEqual(agent_read.discretize_state(vm, dc.hosts[0], dc)[2], "SMALL")
        self.assertEqual(agent_write.discretize_state(vm, dc.hosts[0], dc)[2], "LARGE")

    def test_disk_demand_influences_host_selection(self):
        agent = QLearningPlacementAgent(feature_set="cpu_ram_disk", epsilon=0.0, seed=42)
        dc = DataCenter.create_standard_datacenter(
            num_racks=1, hosts_per_rack=2, cpu_per_host=8, ram_per_host=16, disk_io_per_host=100000.0,
            feature_set="cpu_ram_disk",
        )
        vm_light = VM(vm_id="l", cpu_demand=2, ram_demand=4, arrival_time=0, disk_io_demand=500.0)
        vm_heavy = VM(vm_id="h", cpu_demand=2, ram_demand=4, arrival_time=0, disk_io_demand=25000.0)

        # Teach distinct preferences per incoming VM disk demand level
        s_light_h0 = agent.discretize_state(vm_light, dc.hosts[0], dc)
        s_light_h1 = agent.discretize_state(vm_light, dc.hosts[1], dc)
        agent.set_q_value(s_light_h0, "R0_H0", 10.0)
        agent.set_q_value(s_light_h1, "R0_H1", 2.0)

        s_heavy_h0 = agent.discretize_state(vm_heavy, dc.hosts[0], dc)
        s_heavy_h1 = agent.discretize_state(vm_heavy, dc.hosts[1], dc)
        agent.set_q_value(s_heavy_h0, "R0_H0", 1.0)
        agent.set_q_value(s_heavy_h1, "R0_H1", 12.0)

        self.assertEqual(agent.select_host(vm_light, dc).host_id, "R0_H0")
        self.assertEqual(agent.select_host(vm_heavy, dc).host_id, "R0_H1")

    def test_state_consistency_between_training_and_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "consistent.json"
            vm = VM(vm_id="c1", cpu_demand=4, ram_demand=8, arrival_time=0, disk_io_demand=8000.0)
            dc = DataCenter.create_standard_datacenter(
                num_racks=1, hosts_per_rack=2, cpu_per_host=8, ram_per_host=16, disk_io_per_host=100000.0,
                feature_set="cpu_ram_disk",
            )
            train_agent = QLearningPlacementAgent(feature_set="cpu_ram_disk", epsilon=0.0, seed=7)
            s_train = train_agent.discretize_state(vm, dc.hosts[0], dc)
            train_agent.set_q_value(s_train, "R0_H0", 9.0)
            train_agent.save(ckpt)

            eval_agent = QLearningPlacementAgent.load_from_file(ckpt, feature_set="cpu_ram_disk")
            eval_strategy = QLearningSimulatorStrategy(agent=eval_agent, training=False)
            s_eval = eval_strategy.agent.discretize_state(vm, dc.hosts[0], dc)

            self.assertEqual(s_train, s_eval)
            self.assertEqual(eval_strategy.agent.get_state_schema(), train_agent.get_state_schema())
            self.assertEqual(eval_strategy.select_host(vm, dc).host_id, "R0_H0")

    def test_action_feasibility_filters_cpu_ram_disk(self):
        agent = QLearningPlacementAgent(feature_set="cpu_ram_disk", epsilon=0.0)
        dc = DataCenter.create_standard_datacenter(
            num_racks=1, hosts_per_rack=3, cpu_per_host=8, ram_per_host=16, disk_io_per_host=10000.0,
            feature_set="cpu_ram_disk",
        )
        # H0 lacks CPU, H1 lacks disk, H2 is feasible
        dc.hosts[0].used_cpu = 7
        dc.hosts[1].used_disk_io = 9000.0
        vm = VM(vm_id="req", cpu_demand=2, ram_demand=4, arrival_time=0, disk_io_demand=3000.0)

        next_states, next_actions = agent.build_next_state_actions(vm, dc)
        self.assertEqual(next_actions, ["R0_H2"])
        self.assertEqual(list(next_states.keys()), ["R0_H2"])

        # Saturate H2 RAM -> only REJECT feasible
        dc.hosts[2].used_ram = 14
        rej_states, rej_actions = agent.build_next_state_actions(vm, dc)
        self.assertEqual(rej_actions, [agent.REJECT_ACTION])
        self.assertIn(agent.REJECT_ACTION, rej_states)


class TestPhase4RewardAndThermalAttribution(unittest.TestCase):
    """Tasks 3 & 4: Reviewed reward weights and isolated thermal attribution."""

    def test_default_reward_weights_encourage_balance_and_penalize_overload(self):
        calc = ThermalRewardCalculator()  # Use Phase 4 defaults
        self.assertEqual(calc.config.w_util, 0.0)
        self.assertGreater(calc.config.w_resource_balance, 0.0)
        self.assertGreater(calc.config.w_overload, 0.0)
        self.assertGreater(calc.config.w_disk_penalty, 0.0)
        self.assertGreater(calc.config.w_energy, 0.0)

        # Balanced, safe utilization outperforms skewed or near-saturated host
        balanced = calc.compute_reward(
            placement_success=True,
            host_temp_c=40.0,
            host_temp_before_c=39.0,
            host_util=0.50,
            host_ram_util=0.50,
            host_disk_util=0.50,
            include_disk_in_balance=True,
            host_power_w=250.0,
            host_power_before_w=230.0,
            was_host_idle=False,
        )
        overloaded = calc.compute_reward(
            placement_success=True,
            host_temp_c=40.0,
            host_temp_before_c=39.0,
            host_util=0.95,
            host_ram_util=0.20,
            host_disk_util=0.90,
            include_disk_in_balance=True,
            host_power_w=340.0,
            host_power_before_w=230.0,
            was_host_idle=False,
        )

        self.assertGreater(balanced.total_reward, 0.0)
        self.assertEqual(balanced.resource_balance_penalty, 0.0)
        self.assertEqual(balanced.overload_penalty, 0.0)
        self.assertGreater(overloaded.overload_penalty, 0.0)
        self.assertGreater(overloaded.disk_penalty, 0.0)
        self.assertGreater(overloaded.resource_balance_penalty, 0.0)
        self.assertGreater(balanced.total_reward, overloaded.total_reward)

    def test_new_hotspot_not_double_counted_with_active_hotspot(self):
        calc = ThermalRewardCalculator()
        b_new = calc.compute_reward(
            placement_success=True,
            host_temp_c=76.0,
            host_util=0.5,
            is_new_hotspot=True,
            is_existing_hotspot=False,
        )
        self.assertAlmostEqual(b_new.hotspot_penalty, calc.config.w_new_hotspot)
        self.assertLess(b_new.total_reward, 0.0)

    def test_thermal_attribution_isolates_per_host_hotspot_and_imbalance(self):
        """A cool placement on H1 is NOT penalized for a hotspot created on H0 in the same step."""
        dc = DataCenter.create_standard_datacenter(
            num_racks=1, hosts_per_rack=2, cpu_per_host=8, ram_per_host=16
        )
        dc.hosts[0].simulated_temperature_c = 73.0  # Near hotspot
        dc.hosts[1].simulated_temperature_c = 30.0  # Very cool

        vm_hot = VM(vm_id="hot", cpu_demand=8, ram_demand=16, arrival_time=0, duration=5)
        vm_cool = VM(vm_id="cool", cpu_demand=1, ram_demand=2, arrival_time=0, duration=5)

        agent = QLearningPlacementAgent(learning_rate=1.0, discount_factor=0.0, epsilon=0.0)
        s_h0 = agent.discretize_state(vm_hot, dc.hosts[0], dc)
        s_h1 = agent.discretize_state(vm_cool, dc.hosts[1], dc)
        agent.set_q_value(s_h0, "R0_H0", 50.0)
        agent.set_q_value(s_h1, "R0_H1", 50.0)

        # Configure tau=1.0 and R_th=0.16 so H0 crosses 75°C after 8 CPU while H1 stays cool (~38°C)
        tm = ThermalModel(
            ThermalConfig(
                thermal_time_constant_tau=1.0,
                thermal_resistance_c_per_w=0.16,
                hotspot_threshold_c=75.0,
            )
        )
        strategy = QLearningSimulatorStrategy(agent=agent, reward_config=RewardConfig(), training=True)
        sim = Simulator(datacenter=dc, thermal_model=tm)

        sim.run({0: [vm_hot, vm_cool]}, strategy=strategy, total_steps=1)

        # With alpha=1.0, gamma=0.0, final Q equal exact immediate rewards!
        q_hot = agent.get_q_value(s_h0, "R0_H0")
        q_cool = agent.get_q_value(s_h1, "R0_H1")

        # H0 crossed 75°C -> severe hotspot penalty (< 0)
        self.assertGreaterEqual(dc.hosts[0].simulated_temperature_c, 75.0)
        self.assertLess(dc.hosts[1].simulated_temperature_c, 75.0)
        self.assertLess(q_hot, 0.0)
        # vm_cool on H1 stayed well below hotspot and improved imbalance -> strictly positive reward!
        self.assertGreater(q_cool, 0.0)

    def test_same_host_multi_vm_attribution_no_double_counting(self):
        """Two VMs placed on the same host share temperature delta attribution."""
        dc = DataCenter.create_standard_datacenter(
            num_racks=1, hosts_per_rack=2, cpu_per_host=16, ram_per_host=32
        )
        agent = QLearningPlacementAgent(learning_rate=1.0, discount_factor=0.0, epsilon=0.0)
        rcfg = RewardConfig(
            w_success=10.0, w_util=0.0, w_resource_balance=0.0, w_overload=0.0,
            w_energy=0.0, w_temp=0.0, w_temp_delta=4.0, temp_delta_scale_c=10.0,
            w_new_hotspot=0.0, w_hotspot_active=0.0, w_imbalance=0.0, w_disk_penalty=0.0,
        )
        strategy = QLearningSimulatorStrategy(agent=agent, reward_config=rcfg, training=True)
        tm = ThermalModel(ThermalConfig(thermal_time_constant_tau=2.0))
        sim = Simulator(datacenter=dc, thermal_model=tm)

        # Force both VMs onto R0_H0 by filling R0_H1
        dc.hosts[1].used_cpu = 16
        vm_a = VM(vm_id="a", cpu_demand=2, ram_demand=4, arrival_time=0, duration=5)
        vm_b = VM(vm_id="b", cpu_demand=6, ram_demand=8, arrival_time=0, duration=5)

        sim.run({0: [vm_a, vm_b]}, strategy=strategy, total_steps=1)

        s_a = ("SMALL", "SMALL", "LOW", "LOW", "COOL", "COOL")
        s_b = ("LARGE", "MEDIUM", "LOW", "LOW", "COOL", "COOL")
        r_a = agent.get_q_value(s_a, "R0_H0")
        r_b = agent.get_q_value(s_b, "R0_H0")

        # Larger CPU VM (6 vs 2 cores) bears larger share of host temperature rise -> lower reward
        self.assertGreater(r_a, r_b)
        # Sum of temperature penalties matches single full host temperature jump (no double-counting!)
        dT = dc.hosts[0].simulated_temperature_c - 25.0
        expected_total_p_delta = 4.0 * min(2.0, dT / 10.0)
        actual_sum_p_delta = (10.0 - r_a) + (10.0 - r_b)
        self.assertAlmostEqual(actual_sum_p_delta, expected_total_p_delta, places=5)


class TestPhase4CheckpointingAndResume(unittest.TestCase):
    """Task 5: Versioned checkpoint saving, loading, validation, and progressive resume."""

    def test_checkpoint_save_backup_and_load_preserves_params(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "model.json"
            agent = QLearningPlacementAgent(
                learning_rate=0.25,
                discount_factor=0.88,
                epsilon=0.42,
                min_epsilon=0.02,
                epsilon_decay=0.98,
                seed=99,
                feature_set="cpu_ram_disk",
            )
            s = ("SMALL", "MEDIUM", "LARGE", "LOW", "MEDIUM", "LOW", "COOL", "COOL")
            agent.set_q_value(s, "R0_H1", 7.65)
            b1 = agent.save(ckpt)
            self.assertIsNone(b1)

            # Second save must back up the first checkpoint before replacing
            agent.set_q_value(s, "R0_H1", 9.99)
            b2 = agent.save(ckpt, backup_existing=True)
            self.assertIsNotNone(b2)
            self.assertTrue(b2.exists())

            with open(ckpt, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.assertEqual(payload["version"], QLearningPlacementAgent.CHECKPOINT_VERSION)
            self.assertEqual(payload["state_dim"], 8)
            self.assertIn("vm_disk", payload["state_schema"])
            self.assertIn("vm_disk_thresholds", payload["state_config"])

            restored = QLearningPlacementAgent.load_from_file(ckpt, validate_config=True)
            self.assertAlmostEqual(restored.learning_rate, 0.25)
            self.assertAlmostEqual(restored.discount_factor, 0.88)
            self.assertAlmostEqual(restored.epsilon, 0.42)
            self.assertAlmostEqual(restored.get_q_value(s, "R0_H1"), 9.99)

    def test_incompatible_old_checkpoint_detected_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_ckpt = Path(tmp) / "legacy_v1.json"
            # Simulate an old Phase 3/5 v1.0 disk checkpoint (7-tuple without vm_disk)
            legacy_payload = {
                "version": "1.0",
                "algorithm": "Q-Learning",
                "feature_set": "cpu_ram_disk",
                "hyperparameters": {"learning_rate": 0.1, "discount_factor": 0.95, "epsilon": 0.1},
                "state_config": {
                    "vm_cpu_thresholds": [2.0, 4.0],
                    "vm_ram_thresholds": [4.0, 16.0],
                    "host_cpu_thresholds": [0.4, 0.7],
                    "host_ram_thresholds": [0.4, 0.7],
                    "host_disk_thresholds": [0.4, 0.7],
                    "host_temp_thresholds": [55.0, 65.0, 75.0],
                    "hotspot_threshold_c": 75.0,
                    "warm_threshold_c": 65.0,
                },
                "entries": [
                    {
                        "state": ["SMALL", "SMALL", "LOW", "LOW", "LOW", "COOL", "COOL"],
                        "action": "R0_H0",
                        "q_value": 10.0,
                    }
                ],
            }
            old_ckpt.write_text(json.dumps(legacy_payload), encoding="utf-8")

            agent = QLearningPlacementAgent(feature_set="cpu_ram_disk")
            agent.set_q_value(("SMALL", "SMALL", "SMALL", "LOW", "LOW", "LOW", "COOL", "COOL"), "R0_H1", 3.0)

            with self.assertRaises(ValueError) as ctx:
                agent.load(old_ckpt, validate_config=True)
            self.assertIn("version", str(ctx.exception).lower())
            # Existing Q-table must not be corrupted when validation fails
            self.assertEqual(len(agent.q_table), 1)

            with self.assertRaises(ValueError):
                QLearningPlacementAgent.load_from_file(old_ckpt, validate_config=True)

            # Also verify vm_disk_thresholds mismatch is caught on v2.0 checkpoints
            v2_ckpt = Path(tmp) / "v2_mismatch.json"
            agent.save(v2_ckpt)
            other_cfg = StateDiscretizerConfig(vm_disk_thresholds=(500.0, 5000.0))
            agent_other = QLearningPlacementAgent(feature_set="cpu_ram_disk", state_config=other_cfg)
            with self.assertRaises(ValueError) as ctx2:
                agent_other.load(v2_ckpt, validate_config=True)
            self.assertIn("vm_disk_thresholds", str(ctx2.exception))

    def test_resume_checkpoint_and_continue_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "resume_model.json"
            schedule = {
                0: [VM(vm_id="v0", cpu_demand=2, ram_demand=4, arrival_time=0, duration=5, disk_io_demand=2000.0)],
                1: [VM(vm_id="v1", cpu_demand=2, ram_demand=4, arrival_time=1, duration=5, disk_io_demand=3000.0)],
            }
            cfg1 = TrainingConfig(
                episodes=2,
                steps=3,
                racks=1,
                hosts_per_rack=2,
                features="cpu_ram_disk",
                learning_rate=0.2,
                discount_factor=0.9,
                output_dir=str(Path(tmp) / "out1"),
                plots_dir=str(Path(tmp) / "plots1"),
                model_path=str(ckpt),
                overwrite=True,
                save_plots=False,
                save_model=True,
            )
            t1 = QLearningTrainer(config=cfg1, schedule=schedule)
            t1.train(verbose=False)
            eps_after_stage1 = t1.agent.epsilon
            q_size_stage1 = len(t1.agent.q_table)
            self.assertGreater(q_size_stage1, 0)

            cfg2 = TrainingConfig(
                episodes=2,
                steps=3,
                racks=1,
                hosts_per_rack=2,
                features="cpu_ram_disk",
                output_dir=str(Path(tmp) / "out2"),
                plots_dir=str(Path(tmp) / "plots2"),
                model_path=str(ckpt),
                resume_checkpoint=str(ckpt),
                overwrite=True,
                save_plots=False,
                save_model=True,
            )
            t2 = QLearningTrainer(config=cfg2, schedule=schedule)
            self.assertAlmostEqual(t2.agent.learning_rate, 0.2)
            self.assertAlmostEqual(t2.agent.discount_factor, 0.9)
            self.assertAlmostEqual(t2.agent.epsilon, eps_after_stage1)

            t2.train(verbose=False)
            # Epsilon continued decaying from restored checkpoint
            self.assertLess(t2.agent.epsilon, eps_after_stage1)
            self.assertGreaterEqual(len(t2.agent.q_table), q_size_stage1)

    def test_progressive_workflow_skips_incompatible_and_resumes_valid_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            base_models = Path(tmp) / "models"
            base_out = Path(tmp) / "results"
            stages = [2, 4, 6]

            # Put an incompatible v1.0 checkpoint in stage_2_vms -> must be safely ignored
            s1_ckpt = base_models / "stage_2_vms" / "q_table.json"
            s1_ckpt.parent.mkdir(parents=True, exist_ok=True)
            s1_ckpt.write_text(json.dumps({"version": "1.0", "feature_set": "cpu_ram_disk", "entries": []}), encoding="utf-8")

            next_idx, loaded, _ = find_last_valid_checkpoint(stages, base_models, feature_set="cpu_ram_disk")
            self.assertEqual(next_idx, 0)
            self.assertIsNone(loaded)

            # Save a valid v2.0 checkpoint in stage_4_vms -> resume should pick stage index 2 (stage 3 = 6 VMs)
            s2_ckpt = base_models / "stage_4_vms" / "q_table.json"
            valid_agent = QLearningPlacementAgent(feature_set="cpu_ram_disk", epsilon=0.65, learning_rate=0.15)
            state_key = ("SMALL", "SMALL", "SMALL", "LOW", "LOW", "LOW", "COOL", "COOL")
            valid_agent.set_q_value(state_key, "R0_H0", 4.5)
            valid_agent.save(s2_ckpt)

            next_idx2, loaded2, found_path = find_last_valid_checkpoint(stages, base_models, feature_set="cpu_ram_disk")
            self.assertEqual(next_idx2, 2)
            self.assertEqual(found_path, s2_ckpt)
            self.assertAlmostEqual(loaded2.get_q_value(state_key, "R0_H0"), 4.5)

            # Run tiny progressive training resuming from stage 3 using real dataset traces (6 VMs, 2 episodes)
            final_agent = run_progressive_training(
                dataset_dir="dataset/bitbrains/fastStorage/2013-8",
                features="cpu_ram_disk",
                vm_stages=stages,
                episodes_per_stage=2,
                steps=10,
                seed=42,
                base_output=base_out,
                base_models=base_models,
                resume=True,
                save_plots=False,
                verbose=False,
            )
            self.assertIsNotNone(final_agent)
            self.assertTrue((base_models / "stage_6_vms" / "q_table.json").exists())
            self.assertAlmostEqual(final_agent.learning_rate, 0.15)
            self.assertLess(final_agent.epsilon, 0.65)


if __name__ == "__main__":
    unittest.main()
