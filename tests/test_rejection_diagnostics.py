"""Unit and integration tests for Phase 2: Resource Rejection and Fragmentation Analysis."""

import tempfile
import unittest
from pathlib import Path

from src.datacenter import DataCenter, Host, Rack
from src.diagnostics import (
    CAT_COMBINED,
    CAT_CPU_DISK,
    CAT_CPU_ONLY,
    CAT_CPU_RAM,
    CAT_CPU_RAM_DISK,
    CAT_DISK_ONLY,
    CAT_NO_HOSTS,
    CAT_RAM_DISK,
    CAT_RAM_ONLY,
    CAT_UNEXPECTED_FAILURE,
    analyze_vm_rejection,
    export_rejection_diagnostics_csv,
    generate_rejection_diagnostic_plots,
)
from src.placement.base import BasePlacementStrategy
from src.placement.first_fit import FirstFitPlacement
from src.simulator import Simulator
from src.thermal import ThermalConfig, ThermalModel
from src.workload import VM


def _make_dc(hosts):
    rack = Rack(rack_id=0, hosts=hosts)
    return DataCenter(racks=[rack])


class _AlwaysRejectStrategy(BasePlacementStrategy):
    """Test strategy that returns None even when eligible hosts exist."""

    def __init__(self, feature_set: str = "cpu_ram"):
        super().__init__(name="AlwaysReject")
        self.feature_set = feature_set

    def select_host(self, vm: VM, datacenter: DataCenter):
        return None


class TestRejectionClassification(unittest.TestCase):
    """Tests mutually exclusive rejection classification and fragmentation detection."""

    def test_empty_datacenter(self):
        dc = DataCenter(racks=[])
        vm = VM(vm_id="v1", cpu_demand=2, ram_demand=4, arrival_time=0, duration=5)
        diag = analyze_vm_rejection(vm, dc, time_step=0, algorithm="First-Fit", feature_set="cpu_ram")
        self.assertEqual(diag.rejection_category, CAT_NO_HOSTS)
        self.assertFalse(diag.is_fragmentation)
        self.assertFalse(diag.is_aggregate_exhaustion)
        self.assertFalse(diag.is_oversized_vm)

    def test_cpu_only_rejection(self):
        h1 = Host("R0_H0", 0, 0, total_cpu=4, total_ram=64, total_disk_io=100000.0)
        h1.used_cpu = 4  # 0 CPU left, 64 RAM left
        dc = _make_dc([h1])
        vm = VM(vm_id="v1", cpu_demand=2, ram_demand=4, arrival_time=0, duration=5)
        diag = analyze_vm_rejection(vm, dc, time_step=0, algorithm="First-Fit", feature_set="cpu_ram")
        self.assertEqual(diag.rejection_category, CAT_CPU_ONLY)
        self.assertTrue(diag.cpu_involved)
        self.assertFalse(diag.ram_involved)
        self.assertFalse(diag.disk_involved)
        self.assertTrue(diag.is_aggregate_exhaustion)

    def test_ram_only_rejection(self):
        h1 = Host("R0_H0", 0, 0, total_cpu=16, total_ram=8, total_disk_io=100000.0)
        h1.used_ram = 8
        dc = _make_dc([h1])
        vm = VM(vm_id="v1", cpu_demand=2, ram_demand=4, arrival_time=0, duration=5)
        diag = analyze_vm_rejection(vm, dc, time_step=0, algorithm="First-Fit", feature_set="cpu_ram")
        self.assertEqual(diag.rejection_category, CAT_RAM_ONLY)
        self.assertFalse(diag.cpu_involved)
        self.assertTrue(diag.ram_involved)
        self.assertFalse(diag.disk_involved)

    def test_disk_only_rejection(self):
        h1 = Host("R0_H0", 0, 0, total_cpu=16, total_ram=64, total_disk_io=1000.0)
        h1.used_disk_io = 900.0
        dc = _make_dc([h1])
        vm = VM(vm_id="v1", cpu_demand=2, ram_demand=4, arrival_time=0, duration=5, disk_io_demand=200.0)
        diag = analyze_vm_rejection(vm, dc, time_step=0, algorithm="First-Fit", feature_set="cpu_ram_disk")
        self.assertEqual(diag.rejection_category, CAT_DISK_ONLY)
        self.assertFalse(diag.cpu_involved)
        self.assertFalse(diag.ram_involved)
        self.assertTrue(diag.disk_involved)

    def test_combined_cpu_ram_disk_rejections(self):
        h1 = Host("R0_H0", 0, 0, total_cpu=4, total_ram=8, total_disk_io=1000.0)
        h1.used_cpu = 4
        h1.used_ram = 8
        h1.used_disk_io = 1000.0
        dc = _make_dc([h1])
        vm = VM(vm_id="v1", cpu_demand=2, ram_demand=4, arrival_time=0, duration=5, disk_io_demand=100.0)
        diag = analyze_vm_rejection(vm, dc, time_step=0, algorithm="First-Fit", feature_set="cpu_ram_disk")
        self.assertEqual(diag.rejection_category, CAT_CPU_RAM_DISK)
        self.assertTrue(diag.cpu_involved)
        self.assertTrue(diag.ram_involved)
        self.assertTrue(diag.disk_involved)

    def test_combined_resource_constraints_and_fragmentation(self):
        # Host 0 has CPU (8 avail) but no RAM (0 avail)
        h0 = Host("R0_H0", 0, 0, total_cpu=8, total_ram=8, total_disk_io=1000.0)
        h0.used_ram = 8
        # Host 1 has RAM (8 avail) but no CPU (0 avail)
        h1 = Host("R0_H1", 0, 1, total_cpu=8, total_ram=8, total_disk_io=1000.0)
        h1.used_cpu = 8
        dc = _make_dc([h0, h1])

        vm = VM(vm_id="v1", cpu_demand=4, ram_demand=4, arrival_time=0, duration=5)
        diag = analyze_vm_rejection(vm, dc, time_step=0, algorithm="First-Fit", feature_set="cpu_ram")
        self.assertEqual(diag.rejection_category, CAT_COMBINED)
        self.assertTrue(diag.is_fragmentation)
        self.assertFalse(diag.is_aggregate_exhaustion)
        self.assertFalse(diag.is_oversized_vm)
        self.assertEqual(diag.hosts_satisfying_cpu, 1)
        self.assertEqual(diag.hosts_satisfying_ram, 1)
        self.assertEqual(diag.hosts_satisfying_all, 0)

    def test_oversized_vm_request(self):
        h0 = Host("R0_H0", 0, 0, total_cpu=4, total_ram=8, total_disk_io=1000.0)
        h1 = Host("R0_H1", 0, 1, total_cpu=4, total_ram=8, total_disk_io=1000.0)
        dc = _make_dc([h0, h1])
        # VM needs 6 CPU, which exceeds every empty host (4 CPU), even though aggregate is 8 CPU
        vm = VM(vm_id="v_big", cpu_demand=6, ram_demand=4, arrival_time=0, duration=5)
        diag = analyze_vm_rejection(vm, dc, time_step=0, algorithm="First-Fit", feature_set="cpu_ram")
        self.assertEqual(diag.rejection_category, CAT_CPU_ONLY)
        self.assertTrue(diag.is_oversized_vm)
        self.assertFalse(diag.is_fragmentation)
        self.assertFalse(diag.is_aggregate_exhaustion)

    def test_unexpected_allocation_failure(self):
        h0 = Host("R0_H0", 0, 0, total_cpu=16, total_ram=64, total_disk_io=100000.0)
        dc = _make_dc([h0])
        vm = VM(vm_id="v1", cpu_demand=2, ram_demand=4, arrival_time=0, duration=5)
        diag = analyze_vm_rejection(vm, dc, time_step=0, algorithm="AlwaysReject", feature_set="cpu_ram")
        self.assertEqual(diag.rejection_category, CAT_UNEXPECTED_FAILURE)
        self.assertEqual(diag.hosts_satisfying_all, 1)


class TestSimulatorDiagnosticsIntegration(unittest.TestCase):
    """Tests simulator integration, counter aggregation, CSV export, and plots."""

    def test_zero_rejection_simulation(self):
        dc = DataCenter.create_standard_datacenter(num_racks=1, hosts_per_rack=2, cpu_per_host=16, ram_per_host=64)
        sim = Simulator(datacenter=dc, thermal_model=ThermalModel(ThermalConfig()))
        strategy = FirstFitPlacement(feature_set="cpu_ram")
        schedule = {0: [VM(vm_id="v1", cpu_demand=2, ram_demand=4, arrival_time=0, duration=5)]}
        metrics = sim.run(schedule, strategy, total_steps=3)
        summary = metrics.summary()
        self.assertEqual(summary["total_rejected_vms"], 0)
        self.assertEqual(summary["fragmentation_rejection_percentage"], 0.0)
        self.assertEqual(sum(summary["rejection_category_counts"].values()), 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_p = export_rejection_diagnostics_csv(metrics.rejection_diagnostics, Path(tmpdir) / "diag.csv")
            self.assertTrue(csv_p.exists())
            plots = generate_rejection_diagnostic_plots(summary, metrics.snapshots, Path(tmpdir) / "plots", "ff")
            self.assertEqual(len(plots), 4)
            for p in plots:
                self.assertTrue(p.exists())

    def test_disk_rejection_counter_propagated_and_categories_sum_correctly(self):
        dc = DataCenter.create_standard_datacenter(
            num_racks=1, hosts_per_rack=1, cpu_per_host=16, ram_per_host=64, disk_io_per_host=1000.0
        )
        sim = Simulator(datacenter=dc, thermal_model=ThermalModel(ThermalConfig()))
        strategy = FirstFitPlacement(feature_set="cpu_ram_disk")
        schedule = {
            0: [
                VM(vm_id="v1", cpu_demand=2, ram_demand=4, arrival_time=0, duration=5, disk_io_demand=800.0),
                VM(vm_id="v2", cpu_demand=2, ram_demand=4, arrival_time=0, duration=5, disk_io_demand=500.0),
            ]
        }
        metrics = sim.run(schedule, strategy, total_steps=2)
        summary = metrics.summary()
        self.assertEqual(summary["total_placed_vms"], 1)
        self.assertEqual(summary["total_rejected_vms"], 1)
        self.assertEqual(summary["disk_rejected_vms"], 1)
        self.assertEqual(summary["disk_only_rejections"], 1)
        self.assertEqual(sum(summary["rejection_category_counts"].values()), summary["total_rejected_vms"])

    def test_unexpected_failure_via_simulator(self):
        dc = DataCenter.create_standard_datacenter(num_racks=1, hosts_per_rack=1)
        sim = Simulator(datacenter=dc, thermal_model=ThermalModel(ThermalConfig()))
        strategy = _AlwaysRejectStrategy(feature_set="cpu_ram")
        schedule = {0: [VM(vm_id="v1", cpu_demand=2, ram_demand=4, arrival_time=0, duration=5)]}
        metrics = sim.run(schedule, strategy, total_steps=2)
        summary = metrics.summary()
        self.assertEqual(summary["unexpected_placement_failures"], 1)
        self.assertEqual(sum(summary["rejection_category_counts"].values()), 1)


if __name__ == "__main__":
    unittest.main()
