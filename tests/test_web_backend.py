"""Integration tests for ThermoPlace FastAPI backend, RandomFeasiblePlacement, and Optimization Lab."""

import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import app
from src.datacenter import DataCenter
from src.placement.random_feasible import RandomFeasiblePlacement
from src.workload import VM


class TestRandomFeasiblePlacement(unittest.TestCase):
    def test_filters_ineligible_hosts_and_is_reproducible(self):
        dc1 = DataCenter.create_standard_datacenter(num_racks=1, hosts_per_rack=3, cpu_per_host=8, ram_per_host=16)
        dc2 = DataCenter.create_standard_datacenter(num_racks=1, hosts_per_rack=3, cpu_per_host=8, ram_per_host=16)

        # Saturate host 0 in both DCs
        dc1.hosts[0].used_cpu = 7
        dc2.hosts[0].used_cpu = 7

        vm = VM(vm_id=1, cpu_demand=2, ram_demand=4, arrival_time=0)
        s1 = RandomFeasiblePlacement(seed=99)
        s2 = RandomFeasiblePlacement(seed=99)

        choices1 = [s1.select_host(vm, dc1).host_id for _ in range(5)]
        choices2 = [s2.select_host(vm, dc2).host_id for _ in range(5)]

        self.assertEqual(choices1, choices2)
        self.assertNotIn("R0_H0", choices1)

    def test_returns_none_when_no_host_feasible(self):
        dc = DataCenter.create_standard_datacenter(num_racks=1, hosts_per_rack=2, cpu_per_host=4, ram_per_host=8)
        for h in dc.hosts:
            h.used_cpu = 4
        vm = VM(vm_id=2, cpu_demand=2, ram_demand=2, arrival_time=0)
        strat = RandomFeasiblePlacement(seed=42)
        self.assertIsNone(strat.select_host(vm, dc))


class TestWebBackendAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def _poll_job(self, path: str, timeout_s: float = 45.0):
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            res = self.client.get(path)
            self.assertEqual(res.status_code, 200)
            body = res.json()
            if body["status"] in ("completed", "failed", "cancelled"):
                return body
            time.sleep(0.15)
        self.fail(f"Job polling timed out on {path}")

    def test_01_meta_and_validation(self):
        res = self.client.get("/api/meta")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertGreaterEqual(len(data["datasets"]), 1)
        self.assertEqual(len(data["algorithms"]), 3)
        self.assertFalse(data["limitations"]["pue_supported"])

        # Reject path traversal / unknown dataset
        bad = self.client.post("/api/simulations", json={"dataset_id": "../../etc/passwd"})
        self.assertEqual(bad.status_code, 400)

        # Reject invalid power bounds
        bad_pwr = self.client.post("/api/simulations", json={"idle_power_w": 400, "max_power_w": 200})
        self.assertEqual(bad_pwr.status_code, 422)

    def test_02_preset_save_list_delete(self):
        res = self.client.post(
            "/api/configs",
            json={
                "name": "Test Preset Smoke",
                "description": "Validation preset",
                "config": {
                    "dataset_id": "bitbrains_faststorage_2013_8",
                    "max_vms": 15,
                    "steps": 30,
                    "racks": 2,
                    "hosts_per_rack": 2,
                    "algorithm": "first_fit",
                },
            },
        )
        self.assertEqual(res.status_code, 200)
        preset_id = res.json()["preset"]["id"]

        listed = self.client.get("/api/configs").json()["presets"]
        self.assertTrue(any(p["id"] == preset_id for p in listed))

        deleted = self.client.delete(f"/api/configs/{preset_id}")
        self.assertEqual(deleted.status_code, 200)

    def test_03_simulation_algorithms_parameters_and_non_overwrite(self):
        # Run 1: First Fit with custom topology 2x3 = 6 hosts, 20 VMs, 30 steps, custom ambient 28°C
        r1 = self.client.post(
            "/api/simulations",
            json={
                "dataset_id": "bitbrains_faststorage_2013_8",
                "max_vms": 20,
                "steps": 30,
                "racks": 2,
                "hosts_per_rack": 3,
                "ambient_temp": 28.0,
                "warm_threshold": 60.0,
                "hotspot_threshold": 75.0,
                "idle_power_w": 120.0,
                "max_power_w": 300.0,
                "algorithm": "first_fit",
                "feature_set": "cpu_ram_disk",
                "seed": 42,
            },
        )
        self.assertEqual(r1.status_code, 200)
        job1 = self._poll_job(f"/api/simulations/{r1.json()['job_id']}")
        self.assertEqual(job1["status"], "completed", job1.get("error"))
        res1 = job1["result"]
        self.assertEqual(len(res1["hosts"]), 6)
        self.assertEqual(len(res1["racks"]), 2)
        self.assertEqual(res1["summary"]["algorithm"], "First-Fit")
        self.assertEqual(res1["summary"]["total_arrived_vms"], 20)
        self.assertGreaterEqual(res1["summary"]["min_temperature_c"], 28.0 - 1e-6)
        self.assertGreater(res1["summary"]["total_energy_kwh"], 0.0)

        # Run 2: Random Feasible on same config creates separate ID without overwriting Run 1
        r2 = self.client.post(
            "/api/simulations",
            json={
                "dataset_id": "bitbrains_faststorage_2013_8",
                "max_vms": 20,
                "steps": 30,
                "racks": 2,
                "hosts_per_rack": 3,
                "ambient_temp": 28.0,
                "algorithm": "random_feasible",
                "feature_set": "cpu_ram_disk",
                "seed": 42,
            },
        )
        self.assertEqual(r2.status_code, 200)
        job2 = self._poll_job(f"/api/simulations/{r2.json()['job_id']}")
        self.assertEqual(job2["status"], "completed", job2.get("error"))
        self.assertNotEqual(job1["job_id"], job2["job_id"])
        self.assertEqual(job2["result"]["summary"]["algorithm"], "Random-Feasible")

        # Verify Run 1 can still be reopened from history
        reopened = self.client.get(f"/api/history/{res1['exp_id']}")
        self.assertEqual(reopened.status_code, 200)
        self.assertEqual(reopened.json()["exp_id"], res1["exp_id"])

    def test_04_qlearning_train_and_eval_and_3way_comparison(self):
        # Train+Eval Q-Learning on small workload
        r_ql = self.client.post(
            "/api/simulations",
            json={
                "dataset_id": "bitbrains_faststorage_2013_8",
                "max_vms": 15,
                "steps": 25,
                "racks": 2,
                "hosts_per_rack": 2,
                "algorithm": "q_learning",
                "q_learning_mode": "train",
                "episodes": 2,
                "feature_set": "cpu_ram_disk",
                "seed": 42,
            },
        )
        self.assertEqual(r_ql.status_code, 200)
        job_ql = self._poll_job(f"/api/simulations/{r_ql.json()['job_id']}")
        self.assertEqual(job_ql["status"], "completed", job_ql.get("error"))
        res_ql = job_ql["result"]
        self.assertEqual(len(res_ql["training_history"]), 2)
        self.assertIsNotNone(res_ql["summary"]["cumulative_reward"])
        self.assertTrue(Path(res_ql["checkpoint_ref"]).exists())

        # Synchronized 3-way comparison
        r_cmp = self.client.post(
            "/api/comparisons/run",
            json={
                "base_config": {
                    "dataset_id": "bitbrains_faststorage_2013_8",
                    "max_vms": 15,
                    "steps": 25,
                    "racks": 2,
                    "hosts_per_rack": 2,
                    "feature_set": "cpu_ram_disk",
                    "seed": 42,
                },
                "q_train_episodes": 2,
            },
        )
        self.assertEqual(r_cmp.status_code, 200)
        job_cmp = self._poll_job(f"/api/simulations/{r_cmp.json()['job_id']}")
        self.assertEqual(job_cmp["status"], "completed", job_cmp.get("error"))
        algos = [r["summary"]["algorithm"] for r in job_cmp["result"]["runs"]]
        self.assertEqual(algos, ["First-Fit", "Random-Feasible", "Q-Learning"])

    def test_05_optimization_lab_small_search_and_phase5(self):
        # Reject train_seed inside eval_seeds
        bad_opt = self.client.post(
            "/api/optimizations",
            json={
                "train_seed": 42,
                "eval_seeds": [42, 43],
            },
        )
        self.assertEqual(bad_opt.status_code, 422)

        # Valid 2-configuration parameter search
        r_opt = self.client.post(
            "/api/optimizations",
            json={
                "search_strategy": "grid",
                "objectives": ["energy_kwh", "thermal_imbalance", "rejection_rate"],
                "algorithm": "q_learning",
                "base_config": {
                    "dataset_id": "bitbrains_faststorage_2013_8",
                    "max_vms": 15,
                    "steps": 25,
                    "racks": 2,
                    "hosts_per_rack": 2,
                    "feature_set": "cpu_ram_disk",
                    "seed": 42,
                },
                "learning_rates": [0.05, 0.1],
                "discount_factors": [0.95],
                "initial_epsilons": [1.0],
                "epsilon_decays": [0.99],
                "w_temp_values": [4.0],
                "w_imbalance_values": [3.0],
                "w_new_hotspot_values": [15.0],
                "w_energy_values": [1.0],
                "w_resource_balance_values": [1.5],
                "w_disk_penalty_values": [2.0],
                "max_configurations": 2,
                "train_episodes": 2,
                "train_seed": 42,
                "eval_seeds": [101],
            },
        )
        self.assertEqual(r_opt.status_code, 200)
        opt_job = self._poll_job(f"/api/optimizations/{r_opt.json()['opt_id']}", timeout_s=60.0)
        self.assertEqual(opt_job["status"], "completed", opt_job.get("error"))
        self.assertEqual(len(opt_job["trials"]), 2)
        self.assertGreaterEqual(len(opt_job["pareto_ids"]), 1)

        # Verify Phase 5 summary endpoint reads actual Phase 5 files
        p5 = self.client.get("/api/phase5/summary")
        self.assertEqual(p5.status_code, 200)
        self.assertIn("pilot_checkpoint_comparison", p5.json())


if __name__ == "__main__":
    unittest.main()
