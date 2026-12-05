"""VM Rejection Diagnostics and Resource Fragmentation Analysis for ThermoPlace.

Provides mutually exclusive rejection classification, overlapping resource
involvement tracking, resource fragmentation vs. aggregate capacity exhaustion
vs. oversized VM detection, CSV export, and diagnostic visualizations.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.datacenter import DataCenter, Host


# Mutually exclusive rejection categories
CAT_CPU_ONLY = "CPU capacity rejection"
CAT_RAM_ONLY = "RAM capacity rejection"
CAT_DISK_ONLY = "Disk I/O capacity rejection"
CAT_CPU_RAM = "CPU and RAM capacity rejection"
CAT_CPU_DISK = "CPU and disk capacity rejection"
CAT_RAM_DISK = "RAM and disk capacity rejection"
CAT_CPU_RAM_DISK = "CPU, RAM and disk capacity rejection"
CAT_COMBINED = "Combined resource constraints"
CAT_UNEXPECTED_FAILURE = "Placement or allocation failure despite an eligible host"
CAT_NO_HOSTS = "No available hosts in the data center"

ALL_REJECTION_CATEGORIES: List[str] = [
    CAT_CPU_ONLY,
    CAT_RAM_ONLY,
    CAT_DISK_ONLY,
    CAT_CPU_RAM,
    CAT_CPU_DISK,
    CAT_RAM_DISK,
    CAT_CPU_RAM_DISK,
    CAT_COMBINED,
    CAT_UNEXPECTED_FAILURE,
    CAT_NO_HOSTS,
]


def _get_vm_disk_demand(vm: Any, feature_set: str) -> float:
    """Returns the active disk demand for a VM under the given feature set."""
    if feature_set == "cpu_ram_disk_read":
        return float(getattr(vm, "disk_read_demand", 0.0))
    if feature_set == "cpu_ram_disk_write":
        return float(getattr(vm, "disk_write_demand", 0.0))
    if feature_set == "cpu_ram_disk":
        return float(getattr(vm, "disk_io_demand", 0.0))
    return 0.0


def _get_host_used_disk(host: Host, feature_set: str) -> float:
    """Returns the active used disk I/O for a host under the given feature set."""
    if feature_set == "cpu_ram_disk_read":
        return float(getattr(host, "used_disk_read", 0.0))
    if feature_set == "cpu_ram_disk_write":
        return float(getattr(host, "used_disk_write", 0.0))
    if feature_set == "cpu_ram_disk":
        return float(getattr(host, "used_disk_io", 0.0))
    return 0.0


def _is_disk_active(feature_set: str) -> bool:
    """Returns True if disk I/O is an active admission constraint."""
    return feature_set in ("cpu_ram_disk_read", "cpu_ram_disk_write", "cpu_ram_disk")


@dataclass
class RejectionDiagnostic:
    """Detailed diagnostic record for a single rejected VM."""

    time_step: int
    vm_id: str
    algorithm: str
    feature_set: str
    rejection_category: str
    cpu_demand: int
    ram_demand: int
    disk_demand: float
    total_avail_cpu: int
    total_avail_ram: int
    total_avail_disk: float
    max_host_avail_cpu: int
    max_host_avail_ram: int
    max_host_avail_disk: float
    hosts_satisfying_cpu: int
    hosts_satisfying_ram: int
    hosts_satisfying_disk: int
    hosts_satisfying_all: int
    is_fragmentation: bool
    is_aggregate_exhaustion: bool
    is_oversized_vm: bool
    cpu_involved: bool
    ram_involved: bool
    disk_involved: bool

    def to_csv_row(self) -> Dict[str, Any]:
        """Converts the diagnostic record to a flat dict for CSV export."""
        return {
            "simulation_step": self.time_step,
            "vm_id": self.vm_id,
            "placement_algorithm": self.algorithm,
            "feature_set": self.feature_set,
            "rejection_category": self.rejection_category,
            "cpu_demand": self.cpu_demand,
            "ram_demand": self.ram_demand,
            "disk_demand_kbps": round(self.disk_demand, 4),
            "total_available_cpu": self.total_avail_cpu,
            "total_available_ram_gb": self.total_avail_ram,
            "total_available_disk_kbps": round(self.total_avail_disk, 4),
            "max_host_available_cpu": self.max_host_avail_cpu,
            "max_host_available_ram_gb": self.max_host_avail_ram,
            "max_host_available_disk_kbps": round(self.max_host_avail_disk, 4),
            "hosts_satisfying_cpu": self.hosts_satisfying_cpu,
            "hosts_satisfying_ram": self.hosts_satisfying_ram,
            "hosts_satisfying_disk": self.hosts_satisfying_disk,
            "hosts_satisfying_all": self.hosts_satisfying_all,
            "fragmentation_indicator": int(self.is_fragmentation),
            "aggregate_exhaustion_indicator": int(self.is_aggregate_exhaustion),
            "oversized_vm_indicator": int(self.is_oversized_vm),
            "cpu_involved": int(self.cpu_involved),
            "ram_involved": int(self.ram_involved),
            "disk_involved": int(self.disk_involved),
        }


def analyze_vm_rejection(
    vm: Any,
    datacenter: DataCenter,
    time_step: int,
    algorithm: str,
    feature_set: str = "cpu_ram",
) -> RejectionDiagnostic:
    """Inspects all hosts at rejection time and produces a RejectionDiagnostic.

    Must be called immediately when a VM is rejected, before any subsequent
    VM placement changes the datacenter resource state.
    """
    hosts = datacenter.hosts
    disk_active = _is_disk_active(feature_set)
    cpu_demand = int(getattr(vm, "cpu_demand", 0))
    ram_demand = int(getattr(vm, "ram_demand", 0))
    disk_demand = _get_vm_disk_demand(vm, feature_set)

    if not hosts:
        return RejectionDiagnostic(
            time_step=time_step,
            vm_id=str(getattr(vm, "vm_id", "")),
            algorithm=algorithm,
            feature_set=feature_set,
            rejection_category=CAT_NO_HOSTS,
            cpu_demand=cpu_demand,
            ram_demand=ram_demand,
            disk_demand=disk_demand,
            total_avail_cpu=0,
            total_avail_ram=0,
            total_avail_disk=0.0,
            max_host_avail_cpu=0,
            max_host_avail_ram=0,
            max_host_avail_disk=0.0,
            hosts_satisfying_cpu=0,
            hosts_satisfying_ram=0,
            hosts_satisfying_disk=0,
            hosts_satisfying_all=0,
            is_fragmentation=False,
            is_aggregate_exhaustion=False,
            is_oversized_vm=False,
            cpu_involved=False,
            ram_involved=False,
            disk_involved=False,
        )

    total_avail_cpu = 0
    total_avail_ram = 0
    total_avail_disk = 0.0
    max_host_avail_cpu = 0
    max_host_avail_ram = 0
    max_host_avail_disk = 0.0

    hosts_sat_cpu = 0
    hosts_sat_ram = 0
    hosts_sat_disk = 0
    hosts_sat_all = 0

    for h in hosts:
        avail_cpu = max(0, h.total_cpu - h.used_cpu)
        avail_ram = max(0, h.total_ram - h.used_ram)
        avail_disk = max(0.0, h.total_disk_io - _get_host_used_disk(h, feature_set)) if disk_active else 0.0

        total_avail_cpu += avail_cpu
        total_avail_ram += avail_ram
        total_avail_disk += avail_disk

        if avail_cpu > max_host_avail_cpu:
            max_host_avail_cpu = avail_cpu
        if avail_ram > max_host_avail_ram:
            max_host_avail_ram = avail_ram
        if avail_disk > max_host_avail_disk:
            max_host_avail_disk = avail_disk

        cpu_ok = (h.used_cpu + cpu_demand) <= h.total_cpu
        ram_ok = (h.used_ram + ram_demand) <= h.total_ram
        disk_ok = ((_get_host_used_disk(h, feature_set) + disk_demand) <= h.total_disk_io) if disk_active else True

        if cpu_ok:
            hosts_sat_cpu += 1
        if ram_ok:
            hosts_sat_ram += 1
        if disk_ok:
            hosts_sat_disk += 1
        if cpu_ok and ram_ok and disk_ok:
            hosts_sat_all += 1

    # Oversized check: VM exceeds total capacity of every empty host
    is_oversized = all(
        (cpu_demand > h.total_cpu)
        or (ram_demand > h.total_ram)
        or (disk_active and disk_demand > h.total_disk_io)
        for h in hosts
    )

    # Aggregate capacity sufficiency check
    agg_cpu_ok = total_avail_cpu >= cpu_demand
    agg_ram_ok = total_avail_ram >= ram_demand
    agg_disk_ok = (not disk_active) or (total_avail_disk >= disk_demand)
    agg_all_ok = agg_cpu_ok and agg_ram_ok and agg_disk_ok

    if hosts_sat_all > 0:
        category = CAT_UNEXPECTED_FAILURE
        is_fragmentation = False
        is_aggregate_exhaustion = False
        cpu_involved = False
        ram_involved = False
        disk_involved = False
    else:
        cpu_insuff = hosts_sat_cpu == 0
        ram_insuff = hosts_sat_ram == 0
        disk_insuff = disk_active and (hosts_sat_disk == 0)

        if cpu_insuff and ram_insuff and disk_insuff:
            category = CAT_CPU_RAM_DISK
        elif cpu_insuff and ram_insuff:
            category = CAT_CPU_RAM
        elif cpu_insuff and disk_insuff:
            category = CAT_CPU_DISK
        elif ram_insuff and disk_insuff:
            category = CAT_RAM_DISK
        elif cpu_insuff:
            category = CAT_CPU_ONLY
        elif ram_insuff:
            category = CAT_RAM_ONLY
        elif disk_insuff:
            category = CAT_DISK_ONLY
        else:
            category = CAT_COMBINED

        is_fragmentation = (not is_oversized) and agg_all_ok
        is_aggregate_exhaustion = (not is_oversized) and (not agg_all_ok)

        cpu_involved = hosts_sat_cpu < len(hosts)
        ram_involved = hosts_sat_ram < len(hosts)
        disk_involved = disk_active and (hosts_sat_disk < len(hosts))

    return RejectionDiagnostic(
        time_step=time_step,
        vm_id=str(getattr(vm, "vm_id", "")),
        algorithm=algorithm,
        feature_set=feature_set,
        rejection_category=category,
        cpu_demand=cpu_demand,
        ram_demand=ram_demand,
        disk_demand=disk_demand,
        total_avail_cpu=total_avail_cpu,
        total_avail_ram=total_avail_ram,
        total_avail_disk=total_avail_disk,
        max_host_avail_cpu=max_host_avail_cpu,
        max_host_avail_ram=max_host_avail_ram,
        max_host_avail_disk=max_host_avail_disk,
        hosts_satisfying_cpu=hosts_sat_cpu,
        hosts_satisfying_ram=hosts_sat_ram,
        hosts_satisfying_disk=hosts_sat_disk,
        hosts_satisfying_all=hosts_sat_all,
        is_fragmentation=is_fragmentation,
        is_aggregate_exhaustion=is_aggregate_exhaustion,
        is_oversized_vm=is_oversized,
        cpu_involved=cpu_involved,
        ram_involved=ram_involved,
        disk_involved=disk_involved,
    )


def export_rejection_diagnostics_csv(
    diagnostics: Sequence[RejectionDiagnostic],
    output_path: Path,
) -> Path:
    """Exports per-rejection diagnostics to a CSV file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "simulation_step",
        "vm_id",
        "placement_algorithm",
        "feature_set",
        "rejection_category",
        "cpu_demand",
        "ram_demand",
        "disk_demand_kbps",
        "total_available_cpu",
        "total_available_ram_gb",
        "total_available_disk_kbps",
        "max_host_available_cpu",
        "max_host_available_ram_gb",
        "max_host_available_disk_kbps",
        "hosts_satisfying_cpu",
        "hosts_satisfying_ram",
        "hosts_satisfying_disk",
        "hosts_satisfying_all",
        "fragmentation_indicator",
        "aggregate_exhaustion_indicator",
        "oversized_vm_indicator",
        "cpu_involved",
        "ram_involved",
        "disk_involved",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for diag in diagnostics:
            writer.writerow(diag.to_csv_row())

    return output_path


def generate_rejection_diagnostic_plots(
    summary: Dict[str, Any],
    snapshots: Sequence[Any],
    output_dir: Path,
    algorithm_slug: str,
) -> List[Path]:
    """Generates the 4 Phase 2 diagnostic visualizations.

    1. VM rejection reason distribution.
    2. Resource fragmentation versus capacity exhaustion.
    3. CPU, RAM and disk rejection counts.
    4. Cumulative VM rejections over simulation time.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    alg_name = summary.get("algorithm", algorithm_slug)
    saved_paths: List[Path] = []

    # 1. VM rejection reason distribution
    cat_counts: Dict[str, int] = summary.get("rejection_category_counts", {})
    non_zero = {k: v for k, v in cat_counts.items() if v > 0}
    fig, ax = plt.subplots(figsize=(9, 5))
    if non_zero:
        labels = list(non_zero.keys())
        values = list(non_zero.values())
        ax.barh(labels, values, color="#4C72B0")
        ax.set_xlabel("Rejected VMs (count)")
        ax.set_title(f"{alg_name} — VM Rejection Reason Distribution")
        ax.grid(axis="x", linestyle="--", alpha=0.5)
    else:
        ax.text(0.5, 0.5, "Zero VM Rejections Recorded", ha="center", va="center", fontsize=12)
        ax.set_title(f"{alg_name} — VM Rejection Reason Distribution")
        ax.set_axis_off()
    fig.tight_layout()
    p1 = output_dir / f"{algorithm_slug}_rejection_reason_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Resource fragmentation versus capacity exhaustion
    frag = summary.get("fragmentation_rejections", 0)
    exhaust = summary.get("aggregate_exhaustion_rejections", 0)
    oversized = summary.get("oversized_vm_rejections", 0)
    unexpected = summary.get("unexpected_placement_failures", 0)
    fig, ax = plt.subplots(figsize=(7, 5))
    cats = ["Fragmentation", "Aggregate Exhaustion", "Oversized VM", "Unexpected Failure"]
    vals = [frag, exhaust, oversized, unexpected]
    colors = ["#DD8452", "#C44E52", "#8172B3", "#937860"]
    ax.bar(cats, vals, color=colors)
    ax.set_ylabel("Rejected VMs (count)")
    ax.set_title(f"{alg_name} — Fragmentation vs. Capacity Exhaustion")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    p2 = output_dir / f"{algorithm_slug}_fragmentation_vs_exhaustion.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. CPU, RAM and disk rejection counts (overlapping involvement)
    cpu_inv = summary.get("cpu_involved_rejections", 0)
    ram_inv = summary.get("ram_involved_rejections", 0)
    disk_inv = summary.get("disk_involved_rejections", 0)
    fig, ax = plt.subplots(figsize=(7, 5))
    res_labels = ["CPU (cores)", "RAM (GB)", "Disk I/O (KB/s)"]
    res_vals = [cpu_inv, ram_inv, disk_inv]
    ax.bar(res_labels, res_vals, color=["#4C72B0", "#55A868", "#C44E52"])
    ax.set_ylabel("Rejections Involving Resource (count)")
    ax.set_title(f"{alg_name} — CPU, RAM and Disk Rejection Involvement")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    p3 = output_dir / f"{algorithm_slug}_resource_rejection_counts.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Cumulative VM rejections over simulation time
    fig, ax = plt.subplots(figsize=(8, 5))
    if snapshots:
        steps = [s.time_step for s in snapshots]
        cum_rej = []
        running = 0
        for s in snapshots:
            running += s.num_vms_rejected
            cum_rej.append(running)
        ax.plot(steps, cum_rej, color="#C44E52", linewidth=2, label="Cumulative Rejections")
        ax.set_xlabel("Simulation Step")
        ax.set_ylabel("Cumulative Rejected VMs (count)")
        ax.set_title(f"{alg_name} — Cumulative VM Rejections Over Time")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.5)
    else:
        ax.text(0.5, 0.5, "No Simulation Steps Recorded", ha="center", va="center", fontsize=12)
        ax.set_title(f"{alg_name} — Cumulative VM Rejections Over Time")
        ax.set_axis_off()
    fig.tight_layout()
    p4 = output_dir / f"{algorithm_slug}_cumulative_rejections.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_paths.append(p4)

    return saved_paths
