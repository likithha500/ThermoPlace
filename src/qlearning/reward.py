"""Thermal-aware reward function module for ThermoPlace Q-Learning placement.

Evaluates the quality of virtual machine (VM) placements considering:
1. Placement Success: Base positive reward for accommodating workloads.
2. Resource Efficiency: Modest incentive for efficient CPU utilization.
3. Host Temperature Penalty: Normalized penalty proportional to thermal elevation.
4. Hotspot Penalties: Strong penalty for triggering or worsening thermal hotspots.
5. Thermal Imbalance Penalty / Benefit: Reward for reducing spatial variance across hosts,
   penalty for increasing thermal divergence.
6. Rejection Penalty: Negative penalty ensuring placement is preferred over rejection.

Mathematical Structure:
    R = R_success - P_temperature - P_hotspot - P_imbalance
"""

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional
import numpy as np

from src.datacenter import DataCenter, Host


@dataclass
class RewardConfig:
    """Configurable weights and physical thresholds for the reward function.

    Weight Design & Justification (Phase 4):
    - w_success (10.0) & w_reject (10.0): Base positive placement incentive vs symmetric
      rejection penalty so valid placements are strongly preferred (+20 swing) over drops.
    - w_util (0.0): Blind linear CPU reward is disabled by default so the agent does
      not greedily push hosts to 100% CPU saturation.
    - w_resource_balance (1.5): Penalizes multi-resource imbalance std([CPU, RAM, Disk])
      to discourage resource stranding and fragmentation.
    - w_overload (2.5) at overload_threshold (0.85): Penalizes CPU/RAM saturation above
      85% without penalizing healthy moderate utilization.
    - w_disk_penalty (2.0) at disk_saturation_threshold (0.80): Discourages disk I/O
      bottlenecks independently of CPU/RAM overload (no double-counting).
    - w_energy (1.0): Penalizes incremental/wake-up host power ratio to favor consolidating
      onto already-active cool hosts when thermally safe.
    - w_temp (4.0) & w_temp_delta (2.0): Penalizes both elevated host temperature and
      placement-caused temperature rises (T_after - T_before).
    - w_new_hotspot (15.0) & w_hotspot_active (5.0): Applied mutually exclusively so
      creating a new hotspot is severely penalized without double-counting.
    - w_imbalance (3.0): Penalizes/rewards isolated thermal imbalance changes across hosts.
    """
    w_success: float = 10.0
    w_util: float = 0.0
    w_resource_balance: float = 1.5
    w_overload: float = 2.5
    overload_threshold: float = 0.85
    w_energy: float = 1.0
    w_temp: float = 4.0
    w_temp_delta: float = 2.0
    temp_delta_scale_c: float = 10.0
    w_new_hotspot: float = 15.0
    w_hotspot_active: float = 5.0
    w_imbalance: float = 3.0
    w_reject: float = 10.0
    ambient_temp_c: float = 25.0
    hotspot_threshold_c: float = 75.0
    imbalance_scale_c: float = 5.0
    w_disk_penalty: float = 2.0
    disk_saturation_threshold: float = 0.80


@dataclass
class RewardBreakdown:
    """Detailed decomposition of individual reward components for a placement outcome."""
    total_reward: float
    success_reward: float
    temperature_penalty: float
    hotspot_penalty: float
    imbalance_penalty: float
    rejection_penalty: float
    is_successful: bool
    is_new_hotspot: bool
    host_temperature_c: float
    imbalance_delta: float
    disk_penalty: float = 0.0
    host_disk_util: float = 0.0
    resource_balance_penalty: float = 0.0
    overload_penalty: float = 0.0
    energy_penalty: float = 0.0
    temp_delta_penalty: float = 0.0
    host_temp_delta_c: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Converts reward breakdown to a dictionary for logging and telemetry."""
        return asdict(self)


class ThermalRewardCalculator:
    """Calculates modular thermal-aware rewards for VM placement actions."""

    def __init__(self, config: Optional[RewardConfig] = None):
        """Initializes calculator with configurable reward weights.

        Args:
            config: Optional RewardConfig instance. If None, uses default weights.
        """
        self.config = config or RewardConfig()

    def compute_reward(
        self,
        placement_success: bool,
        host_temp_c: float = 25.0,
        host_util: float = 0.0,
        is_new_hotspot: bool = False,
        is_existing_hotspot: bool = False,
        imbalance_before: float = 0.0,
        imbalance_after: float = 0.0,
        host_disk_util: float = 0.0,
        host_ram_util: Optional[float] = None,
        include_disk_in_balance: Optional[bool] = None,
        host_temp_before_c: Optional[float] = None,
        host_power_w: Optional[float] = None,
        host_power_before_w: Optional[float] = None,
        host_max_power_w: float = 350.0,
        was_host_idle: Optional[bool] = None,
    ) -> RewardBreakdown:
        """Computes the scalar reward and component breakdown from numerical observations."""
        cfg = self.config

        # 1. Rejection Case: No host allocated
        if not placement_success:
            total = -float(cfg.w_reject)
            return RewardBreakdown(
                total_reward=total,
                success_reward=0.0,
                temperature_penalty=0.0,
                hotspot_penalty=0.0,
                imbalance_penalty=0.0,
                rejection_penalty=float(cfg.w_reject),
                is_successful=False,
                is_new_hotspot=False,
                host_temperature_c=float(host_temp_c),
                imbalance_delta=0.0,
                disk_penalty=0.0,
                host_disk_util=float(host_disk_util),
            )

        # 2. Success Reward: Base reward plus optional legacy utilization bonus
        util_clamped = min(1.0, max(0.0, float(host_util)))
        r_success = cfg.w_success + (cfg.w_util * util_clamped)

        # 3. Normalized Host Temperature Penalty
        safe_range = max(1.0, cfg.hotspot_threshold_c - cfg.ambient_temp_c)
        temp_elevation = max(0.0, float(host_temp_c) - cfg.ambient_temp_c)
        normalized_temp = temp_elevation / safe_range
        p_temp = cfg.w_temp * normalized_temp

        # 4. Attributed Host Temperature Rise Penalty
        temp_delta_c = 0.0
        p_temp_delta = 0.0
        if host_temp_before_c is not None:
            temp_delta_c = float(host_temp_c) - float(host_temp_before_c)
            pos_rise = max(0.0, temp_delta_c)
            delta_scale = max(0.5, cfg.temp_delta_scale_c)
            p_temp_delta = float(cfg.w_temp_delta * min(2.0, pos_rise / delta_scale))

        # 5. Hotspot Penalties (mutually exclusive to avoid double-counting)
        p_hotspot = 0.0
        if is_new_hotspot:
            p_hotspot = float(cfg.w_new_hotspot)
        elif is_existing_hotspot or host_temp_c >= cfg.hotspot_threshold_c:
            p_hotspot = float(cfg.w_hotspot_active)

        # 6. Normalized Thermal Imbalance Penalty / Benefit
        imbalance_delta = float(imbalance_after - imbalance_before)
        imbalance_scale = max(0.1, cfg.imbalance_scale_c)
        normalized_imbalance_delta = imbalance_delta / imbalance_scale
        p_imbalance = cfg.w_imbalance * normalized_imbalance_delta

        # 7. Disk I/O Saturation Penalty
        disk_u = min(1.0, max(0.0, float(host_disk_util)))
        p_disk = 0.0
        if cfg.w_disk_penalty > 0.0 and disk_u > cfg.disk_saturation_threshold:
            denom = max(0.01, 1.0 - cfg.disk_saturation_threshold)
            excess = (disk_u - cfg.disk_saturation_threshold) / denom
            p_disk = float(cfg.w_disk_penalty * excess)

        # 8. Multi-Resource Balance & CPU/RAM Overload Penalties
        p_balance = 0.0
        p_overload = 0.0
        ram_u = min(1.0, max(0.0, float(host_ram_util))) if host_ram_util is not None else None

        if ram_u is not None and cfg.w_resource_balance > 0.0:
            use_disk_bal = bool(include_disk_in_balance)
            dims = [util_clamped, ram_u] + ([disk_u] if use_disk_bal else [])
            # Max std over values in [0, 1] is 0.5 -> normalize cleanly to [0, 1]
            p_balance = float(cfg.w_resource_balance * (float(np.std(dims)) / 0.5))

        if cfg.w_overload > 0.0:
            ov_thresh = min(0.99, max(0.0, float(cfg.overload_threshold)))
            ov_denom = max(0.01, 1.0 - ov_thresh)
            cpu_excess = max(0.0, util_clamped - ov_thresh) / ov_denom
            ram_excess = (max(0.0, ram_u - ov_thresh) / ov_denom) if ram_u is not None else 0.0
            p_overload = float(cfg.w_overload * max(cpu_excess, ram_excess))

        # 9. Energy Efficiency Penalty (incremental power or waking an idle host)
        p_energy = 0.0
        if cfg.w_energy > 0.0 and host_power_w is not None:
            p_max = max(1.0, float(host_max_power_w))
            if was_host_idle:
                norm_p = min(1.0, max(0.0, float(host_power_w) / p_max))
            elif host_power_before_w is not None:
                norm_p = min(1.0, max(0.0, (float(host_power_w) - float(host_power_before_w)) / p_max))
            else:
                norm_p = min(1.0, max(0.0, float(host_power_w) / p_max))
            p_energy = float(cfg.w_energy * norm_p)

        # Total Composite Reward
        total_reward = (
            r_success
            - p_temp
            - p_temp_delta
            - p_hotspot
            - p_imbalance
            - p_disk
            - p_balance
            - p_overload
            - p_energy
        )

        return RewardBreakdown(
            total_reward=float(total_reward),
            success_reward=float(r_success),
            temperature_penalty=float(p_temp),
            hotspot_penalty=float(p_hotspot),
            imbalance_penalty=float(p_imbalance),
            rejection_penalty=0.0,
            is_successful=True,
            is_new_hotspot=bool(is_new_hotspot),
            host_temperature_c=float(host_temp_c),
            imbalance_delta=float(imbalance_delta),
            disk_penalty=float(p_disk),
            host_disk_util=float(disk_u),
            resource_balance_penalty=float(p_balance),
            overload_penalty=float(p_overload),
            energy_penalty=float(p_energy),
            temp_delta_penalty=float(p_temp_delta),
            host_temp_delta_c=float(temp_delta_c),
        )

    def calculate_from_states(
        self,
        placement_success: bool,
        host: Optional[Host] = None,
        hosts_before: Optional[List[Host]] = None,
        hosts_after: Optional[List[Host]] = None,
        datacenter_before: Optional[DataCenter] = None,
        datacenter_after: Optional[DataCenter] = None,
    ) -> RewardBreakdown:
        """Extracts observations from Host and DataCenter snapshots and computes reward."""
        if not placement_success or host is None:
            return self.compute_reward(placement_success=False)

        host_temp = getattr(host, "simulated_temperature_c", self.config.ambient_temp_c)
        host_util = getattr(host, "cpu_utilization", 0.0)
        host_ram_util = getattr(host, "ram_utilization", None)
        host_fs = getattr(host, "feature_set", "cpu_ram")
        include_disk = (host_fs != "cpu_ram")
        if host_fs == "cpu_ram_disk_read":
            host_disk_util = getattr(host, "disk_read_utilization", 0.0)
        elif host_fs == "cpu_ram_disk_write":
            host_disk_util = getattr(host, "disk_write_utilization", 0.0)
        else:
            host_disk_util = getattr(host, "disk_io_utilization", 0.0)

        h_list_before = hosts_before or (datacenter_before.hosts if datacenter_before else [])
        h_list_after = hosts_after or (datacenter_after.hosts if datacenter_after else [])

        host_temp_before = None
        if h_list_before:
            temps_before = [h.simulated_temperature_c for h in h_list_before]
            imbalance_before = float(np.std(temps_before)) if len(temps_before) > 1 else 0.0
            for hb in h_list_before:
                if hb.host_id == host.host_id:
                    host_temp_before = hb.simulated_temperature_c
                    break
        else:
            imbalance_before = 0.0

        if h_list_after:
            temps_after = [h.simulated_temperature_c for h in h_list_after]
            imbalance_after = float(np.std(temps_after)) if len(temps_after) > 1 else 0.0
        else:
            imbalance_after = imbalance_before

        if host_temp_before is not None:
            is_new_hotspot = (host_temp_before < self.config.hotspot_threshold_c) and (
                host_temp >= self.config.hotspot_threshold_c
            )
            is_existing_hotspot = (host_temp_before >= self.config.hotspot_threshold_c) and (
                host_temp >= self.config.hotspot_threshold_c
            )
        else:
            is_new_hotspot = host_temp >= self.config.hotspot_threshold_c
            is_existing_hotspot = False

        return self.compute_reward(
            placement_success=True,
            host_temp_c=host_temp,
            host_util=host_util,
            is_new_hotspot=is_new_hotspot,
            is_existing_hotspot=is_existing_hotspot,
            imbalance_before=imbalance_before,
            imbalance_after=imbalance_after,
            host_disk_util=host_disk_util,
            host_ram_util=host_ram_util,
            include_disk_in_balance=include_disk,
            host_temp_before_c=host_temp_before,
        )
