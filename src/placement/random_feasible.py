"""Random Feasible VM placement strategy for ThermoPlace.

Selects uniformly at random among all physical hosts that satisfy active
capacity constraints (CPU, RAM, and optional Disk I/O) using a deterministic
random seed for reproducible comparisons.
"""

import random
from typing import Optional

from src.datacenter import DataCenter, Host
from src.placement.base import BasePlacementStrategy
from src.workload import VM


class RandomFeasiblePlacement(BasePlacementStrategy):
    """Places arriving VMs uniformly at random onto any capacity-feasible host."""

    def __init__(
        self,
        seed: Optional[int] = 42,
        feature_set: str = "cpu_ram",
        name: str = "Random-Feasible",
    ) -> None:
        super().__init__(name=name)
        self.seed = seed
        self.feature_set = feature_set
        self.rng = random.Random(seed)

    def select_host(self, vm: VM, datacenter: DataCenter) -> Optional[Host]:
        """Filters eligible hosts and selects one uniformly at random.

        Args:
            vm: Virtual Machine requesting placement.
            datacenter: Current state of the data center.

        Returns:
            A randomly selected Host capable of accommodating the VM, or None.
        """
        eligible = [
            host
            for host in datacenter.hosts
            if host.can_accommodate(vm, feature_set=self.feature_set)
        ]
        if not eligible:
            return None
        return self.rng.choice(eligible)
